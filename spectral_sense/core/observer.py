"""UI-independent observer processing worker.

Two modes (config["mode"]):

    manual  stays on one channel (set_manual_channel) and only moves when told to
    auto    hops through the selected channels; channels marked for demod are
            checked before channels that are only recorded, and the worker
            stays on a channel for as long as it transmits

Per channel visit:

    tune (channel placed away from the SDR's DC spike)
      -> wait for activity (in-band power vs the noise next to the channel)
      -> isolate the channel (channel_isolator) with the STORED centre and bandwidth
      -> one burst = one capture_N.wav via ChannelManager.append_capture()

Optional (REFINE_CHANNELS = True, off by default): measure the real centre and
bandwidth once when the channel turns active, save them through
ChannelManager.refine_channel_by_center(), and measure again the next time.

Samples are the unit of collection: in auto mode a channel is finished once
target_samples have been saved across all recordings for that channel.

THREADING: the worker calls the ChannelManager from its own thread while the
GUI may edit it. Give ChannelManager an RLock (see the note in the reply).
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np

from . import features as feat
from .channel_isolator import ChannelConfig, ChannelIsolator
from .device import DeviceManager
from .events import EventBus


# ======================================================================
# Constants (edit here)
# ======================================================================

# --- streaming ---------------------------------------------------------
STREAM_CHUNK = 131072              # samples per read (multiple of 256), ~55 ms at 2.4 MS/s
QUEUE_CHUNKS = 64#16                  # buffered chunks; overflow = gap in the stream
SETTLE_SAMPLES = 16384             # thrown away after every retune

# --- centre / bandwidth ------------------------------------------------
# False: the observer uses each channel's centre and bandwidth exactly as stored
#        (from the scanner, or typed in by hand) and NEVER changes them.
# True:  when a transmission starts, measure its centre and bandwidth and store
#        the result through ChannelManager.refine_channel_by_center().
REFINE_CHANNELS = False

# --- tuning ------------------------------------------------------------
SDR_OFFSET_MIN_HZ = 250e3          # channel sits at least this far from the SDR centre
DC_GUARD_HZ = 10e3                 # keep the DC spike out of the channel (scanner dc_spike_cut)
OUTER_CUT_HZ = 700e3               # unusable band edges (scanner outer_cut)
MIN_HINT_BANDWIDTH_HZ = 1e3        # guard against a zero-width channel; stored bandwidths above this are used as they are

# --- activity detection ------------------------------------------------
ACTIVITY_FFT = 2048
ACTIVITY_AVERAGES = 8
HANG_TIME_S = 0.6                  # quiet this long = the burst has ended

# --- centre / bandwidth measurement -----------------------------------
MEASURE_FFT = 8192                 # 293 Hz bins at 2.4 MS/s
MEASURE_AVERAGES = 16
MEASURE_SPAN_FACTOR = 2.0          # analysed span = hint centre +/- this x hint bandwidth
MEASURE_MIN_SPAN_HZ = 30e3
MEASURE_MIN_SEARCH_HZ = 15e3       # the peak must lie this close to the hint
MEASURE_LEVEL_FRACTION = 0.5       # edge level = floor + this x (peak - floor), in dB
MEASURE_GAP_BINS = 3               # dips this short do not end the band
MEASURE_MIN_PROMINENCE_DB = 6.0    # peak must rise this far above the floor
MIN_CHANNEL_BANDWIDTH_HZ = 1e3

# --- recording ---------------------------------------------------------
OUTPUT_RATE_FACTOR = 1.5           # capture rate >= this x channel bandwidth
MIN_BURST_SAMPLES = 1024           # shorter bursts are discarded
MAX_BURST_SAMPLES = 5_000_000      # longer bursts continue in a new file (RAM limit)

# --- display -----------------------------------------------------------
FEATURE_INTERVAL_S = 0.1
WIDEBAND_INTERVAL_S = 0.2
WIDEBAND_SAMPLES = 16384


@dataclass(frozen=True)
class ObserverConfig:
    sample_rate: float = 2.4e6
    gain: float = 60
    threshold_db: float = 6.0
    mode: str = "manual"
    target_samples: int = 16384
    channel_id: int | None = None
    record_ids: frozenset[int] = frozenset()
    demod_ids: frozenset[int] = frozenset()
    refine_channels: bool = REFINE_CHANNELS

    @classmethod
    def from_mapping(cls, values: dict) -> ObserverConfig:
        return cls(
            sample_rate=float(values["sample_rate"]),
            gain=float(values.get("gain", 60)),
            threshold_db=float(values.get("threshold_db", 6.0)),
            mode=values.get("mode", "manual"),
            target_samples=int(values.get("target_samples", 16384)),
            channel_id=values.get("channel_id"),
            record_ids=frozenset(values.get("record_ids", ())),
            demod_ids=frozenset(values.get("demod_ids", ())),
            refine_channels=bool(values.get("refine_channels", REFINE_CHANNELS)),
        ).validated()

    def validated(self) -> ObserverConfig:
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if not 0 <= self.gain <= 100:
            raise ValueError("gain must be between 0 and 100")
        if self.mode not in {"manual", "auto"}:
            raise ValueError("mode must be 'manual' or 'auto'")
        if self.target_samples < 0:
            raise ValueError("target_samples must not be negative")
        return self


# ======================================================================
# Pure helpers (no Qt, no hardware)
# ======================================================================

def _nice_decimation(d: int) -> bool:
    """True if d only has the prime factors 2, 3, 5, 7 (cheap filter cascade)."""
    for p in (2, 3, 5, 7):
        while d % p == 0:
            d //= p
    return d == 1


def choose_output_rate(sample_rate: float, bandwidth: float) -> float:
    """Largest integer decimation that keeps output rate >= OUTPUT_RATE_FACTOR x bandwidth."""
    d = max(1, int(sample_rate // (bandwidth * OUTPUT_RATE_FACTOR)))
    while d > 1 and not _nice_decimation(d):
        d -= 1
    return sample_rate / d


def band_levels_db(iq, sample_rate, offset_hz, bandwidth_hz):
    """
    (in-band power, noise next to the channel) in dB, or None.
    offset_hz is the channel centre relative to the SDR centre.
    """

    if iq.size < ACTIVITY_FFT:
        return None

    # Average blocks spread over the WHOLE chunk, so a short burst
    # anywhere in the chunk is seen.
    starts = np.linspace(0, iq.size - ACTIVITY_FFT, ACTIVITY_AVERAGES).astype(int)
    blocks = np.concatenate([iq[i:i + ACTIVITY_FFT] for i in starts])
    power = feat.power_rows(blocks, ACTIVITY_FFT).mean(axis=0)

    freqs = np.fft.fftshift(np.fft.fftfreq(ACTIVITY_FFT, 1.0 / sample_rate))
    distance = np.abs(freqs - offset_hz)

    inband = distance <= bandwidth_hz / 2.0
    if not inband.any():
        inband = distance == distance.min()

    ring = (
        (distance > bandwidth_hz * 0.75)
        & (distance <= bandwidth_hz * 2.5)
        & (np.abs(freqs) > DC_GUARD_HZ)
    )
    if not ring.any():
        ring = ~inband

    signal = float(np.mean(power[inband]))
    noise = float(np.median(power[ring]))

    return (
        float(10.0 * np.log10(signal + feat.EPS)),
        float(10.0 * np.log10(noise + feat.EPS)),
    )


def band_snr_db(iq, sample_rate, offset_hz, bandwidth_hz):
    """In-band power minus the noise next to the channel, in dB."""

    levels = band_levels_db(iq, sample_rate, offset_hz, bandwidth_hz)
    return None if levels is None else levels[0] - levels[1]


def measure_channel(iq, sample_rate, offset_hint, bandwidth_hint):
    """
    Find where the transmission really is, near the hint.

    Returns (offset_hz, bandwidth_hz) relative to the SDR centre, or None
    if nothing clearly stands out. The band edges are where the averaged
    spectrum falls below (floor + MEASURE_LEVEL_FRACTION x (peak - floor)) in dB.
    """

    rows = feat.power_rows(iq[: MEASURE_FFT * MEASURE_AVERAGES], MEASURE_FFT)

    if rows.shape[0] < 2:
        return None

    spectrum_db = feat.to_db(rows.mean(axis=0)).astype(np.float64)
    smooth = np.convolve(spectrum_db, np.ones(3) / 3.0, mode="same")
    freqs = np.fft.fftshift(np.fft.fftfreq(MEASURE_FFT, 1.0 / sample_rate))
    bin_hz = sample_rate / MEASURE_FFT

    half_span = max(MEASURE_SPAN_FACTOR * bandwidth_hint, MEASURE_MIN_SPAN_HZ)
    span = np.flatnonzero(np.abs(freqs - offset_hint) <= half_span)

    if span.size < 16:
        return None

    search = span[
        np.abs(freqs[span] - offset_hint) <= max(bandwidth_hint, MEASURE_MIN_SEARCH_HZ)
    ]
    if search.size == 0:
        return None

    peak_i = int(search[np.argmax(smooth[search])])
    noise_db = float(np.percentile(smooth[span], 20))
    peak_db = float(smooth[peak_i])

    if peak_db - noise_db < MEASURE_MIN_PROMINENCE_DB:
        return None

    level = noise_db + MEASURE_LEVEL_FRACTION * (peak_db - noise_db)

    def grow(step, limit):
        best, i, misses = peak_i, peak_i, 0
        while i != limit:
            i += step
            if smooth[i] >= level:
                best, misses = i, 0
            else:
                misses += 1
                if misses > MEASURE_GAP_BINS:
                    break
        return best

    left = grow(-1, int(span[0]))
    right = grow(+1, int(span[-1]))

    bandwidth = (right - left + 1) * bin_hz
    offset = (freqs[left] + freqs[right]) / 2.0

    return float(offset), float(max(bandwidth, MIN_CHANNEL_BANDWIDTH_HZ))


# ======================================================================
# Reader thread
# ======================================================================

class _Reader(threading.Thread):
    """
    Reads the SDR continuously into a queue, so processing time never
    makes the radio miss samples. If the queue ever overflows, the lost
    chunks are counted in `overflows` (the worker closes the burst).
    """

    def __init__(self, sdr, chunk_size, skip_samples, max_chunks):
        super().__init__(daemon=True)
        self.sdr = sdr
        self.chunk_size = chunk_size
        self.skip_samples = skip_samples
        self.queue = queue.Queue(maxsize=max_chunks)
        self.overflows = 0
        self.error = None
        self._halt = threading.Event()

    def run(self):
        try:
            if self.skip_samples:
                self.sdr.read_samples(self.skip_samples)     # stale data after retune

            while not self._halt.is_set():
                data = np.asarray(
                    self.sdr.read_samples(self.chunk_size), dtype=np.complex64
                )
                try:
                    self.queue.put_nowait(data)
                except queue.Full:
                    self.overflows += 1

        except Exception as exc:
            self.error = exc

    def stop(self):
        self._halt.set()
        self.join(timeout=5.0)


# ======================================================================
# Worker
# ======================================================================

class ObserverWorker:
    def __init__(
        self,
        manager,
        config,
        sdr_factory=None,
        demod_sink=None,
        *,
        device_manager=None,
        events=None,
    ):
        """
        manager      ChannelManager
        config       dict: sample_rate, gain (percent), threshold_db,
                     mode ("auto" / "manual"), target_samples (auto),
                     channel_id (manual), record_ids, demod_ids
        sdr_factory  callable returning an SDR wrapper (default: RTL_sdr_device)
        demod_sink   optional object with process(iq, sample_rate, channel), called
                     with the isolated channel while it transmits
        """
        self.manager = manager
        self.config = (
            config if isinstance(config, ObserverConfig)
            else ObserverConfig.from_mapping(config)
        ).validated()
        self.sample_rate = self.config.sample_rate
        self.mode = self.config.mode
        self.target_samples = self.config.target_samples
        self.threshold_db = self.config.threshold_db
        self.refine_channels = self.config.refine_channels

        self._gain_percent = self.config.gain
        self._pending_gain = None
        self._gain_db = None

        self._manual_id = self.config.channel_id
        self._record_ids = self.config.record_ids
        self._demod_ids = self.config.demod_ids

        if device_manager is not None and sdr_factory is not None:
            raise ValueError("pass either device_manager or sdr_factory, not both")
        self.device_manager = device_manager or DeviceManager(sdr_factory)
        self.events = events or EventBus()
        self._lease = None
        self.demod_sink = demod_sink
        self.sdr = None

        self.stop_requested = False
        self._collected = {}
        self._capture_counts = {}
        for channel_id in self.manager.channels:
            count, samples = self.manager.get_capture_summary(channel_id)
            self._capture_counts[channel_id] = count
            self._collected[channel_id] = samples

        self._last_channel = None
        self._t_wide = 0.0
        self._thread = None

    # ==================================================================
    # Control from the UI (plain method calls, safe while running)
    # ==================================================================

    def set_manual_channel(self, channel_id):
        self._manual_id = channel_id

    def set_channel(self, channel_id):
        self.set_manual_channel(channel_id)

    def set_record_ids(self, ids):
        self._record_ids = frozenset(ids)

    def set_demod_ids(self, ids):
        self._demod_ids = frozenset(ids)

    def set_threshold(self, threshold_db):
        self.threshold_db = float(threshold_db)

    def set_gain(self, percent):
        self._pending_gain = percent

    def update_config(self, **changes):
        supported = {
            "sample_rate",
            "gain",
            "threshold_db",
            "mode",
            "target_samples",
            "channel_id",
            "record_ids",
            "demod_ids",
            "refine_channels",
        }
        unknown = set(changes) - supported
        if unknown:
            raise ValueError(f"unsupported observer settings: {sorted(unknown)}")
        normalized = dict(changes)
        if "record_ids" in normalized:
            normalized["record_ids"] = frozenset(normalized["record_ids"])
        if "demod_ids" in normalized:
            normalized["demod_ids"] = frozenset(normalized["demod_ids"])
        config = replace(self.config, **normalized).validated()
        if (
            "sample_rate" in changes
            and self.sdr is not None
            and config.sample_rate != self.sample_rate
        ):
            raise ValueError("observer sample rate can only change while idle")
        self.config = config
        if "sample_rate" in changes:
            self.sample_rate = config.sample_rate
        self.mode = config.mode
        self.target_samples = config.target_samples
        if "channel_id" in changes:
            self.set_manual_channel(config.channel_id)
        if "record_ids" in changes:
            self.set_record_ids(config.record_ids)
        if "demod_ids" in changes:
            self.set_demod_ids(config.demod_ids)
        if "refine_channels" in changes:
            self.refine_channels = config.refine_channels
        if "threshold_db" in changes:
            self.set_threshold(config.threshold_db)
        if "gain" in changes:
            self._gain_percent = config.gain
            self.set_gain(config.gain)

    def request_stop(self):
        self.stop_requested = True

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("observer is already running")
        self.stop_requested = False
        self._thread = threading.Thread(
            target=self.run,
            name="spectral-sense-observer",
            daemon=True,
        )
        self._thread.start()

    def wait(self, timeout: float | None = None) -> bool:
        if self._thread is None:
            return True
        self._thread.join(timeout)
        return not self._thread.is_alive()

    # ==================================================================
    # Thread entry
    # ==================================================================

    def run(self):
        failure = None
        try:
            self.events.publish("observer.state_changed", {"state": "running"})
            self._lease = self.device_manager.acquire("observer")
            self.sdr = self._lease.device
            self.sdr.set_sample_rate(self.sample_rate)
            self._apply_gain(self._gain_percent)

            if self.mode == "auto":
                self._run_auto()
            else:
                self._run_manual()

        except Exception as exc:
            failure = exc

        finally:
            self.sdr = None
            if self._lease is not None:
                try:
                    self._lease.close()
                except Exception as exc:
                    if failure is None:
                        failure = exc
                self._lease = None

        if failure is not None:
            self.events.publish("observer.error", {"message": str(failure)})
        self.events.publish(
            "observer.state_changed",
            {"state": "idle" if self.stop_requested or failure else "finished"},
        )

    def _apply_gain(self, percent):
        self.sdr.set_gain_percent(percent)
        try:
            self._gain_db = self.sdr.info().get("gain")
        except Exception:
            self._gain_db = None

    # ==================================================================
    # Modes
    # ==================================================================

    def _run_manual(self):
        while not self.stop_requested:
            channel = self.manager.channels.get(self._manual_id)

            if channel is None:
                time.sleep(0.1)
                continue

            self._stay(channel, hop=False)

    def _run_auto(self):
        while not self.stop_requested:
            order = self._auto_order()

            if not order:
                if self._auto_finished():
                    return
                time.sleep(0.1)
                continue

            for channel in order:
                if self.stop_requested:
                    return

                was_active = self._stay(channel, hop=True)

                # A recorded channel just finished: go back to the top of the
                # list so demod channels get checked first again.
                if was_active and channel.id not in self._demod_ids:
                    break

            if self._auto_finished():
                return

    def _is_done(self, channel_id):
        return (
            self.target_samples > 0
            and channel_id in self._record_ids
            and self._collected.get(channel_id, 0) >= self.target_samples
        )

    def _auto_order(self):
        channels = self.manager.channels
        demod = sorted(self._demod_ids)
        record = [
            i for i in sorted(self._record_ids)
            if i not in self._demod_ids and not self._is_done(i)
        ]
        return [channels[i] for i in demod + record if i in channels]

    def _auto_finished(self):
        record = [i for i in self._record_ids if i in self.manager.channels]
        return bool(record) and not self._demod_ids and all(
            self._is_done(i) for i in record
        )

    # ==================================================================
    # One visit to one channel
    # ==================================================================

    @staticmethod
    def _geometry(channel):
        center = (channel.start_freq + channel.end_freq) / 2.0
        bandwidth = max(channel.end_freq - channel.start_freq, MIN_HINT_BANDWIDTH_HZ)
        return center, bandwidth

    def _plan(self, center, bandwidth):
        """SDR centre and channel offset that keep the channel off the DC spike and the edges."""

        usable = self.sample_rate / 2.0 - OUTER_CUT_HZ
        offset = max(SDR_OFFSET_MIN_HZ, bandwidth / 2.0 + 2.0 * DC_GUARD_HZ)
        offset = min(offset, usable - bandwidth / 2.0)

        if offset < bandwidth / 2.0 + DC_GUARD_HZ:
            return None                                   # channel too wide for this setup

        return center - offset, offset

    def _start_reader(self):
        reader = _Reader(self.sdr, STREAM_CHUNK, SETTLE_SAMPLES, QUEUE_CHUNKS)
        reader.start()
        return reader

    def _stay(self, channel, hop):
        """
        Observe one channel.

        hop=True   (auto)   leave as soon as the channel is quiet
        hop=False  (manual) stay until stopped or told to switch

        Returns True if the channel was seen transmitting.
        """

        center, bandwidth = self._geometry(channel)
        plan = self._plan(center, bandwidth)

        if plan is None:
            if not hop:
                time.sleep(0.1)
            return False

        sdr_center, offset = plan
        self.sdr.set_center_freq(sdr_center)

        if channel.id != self._last_channel:
            self._last_channel = channel.id
            self.events.publish("observer.channel_changed", {"channel_id": channel.id})
            self.events.publish(
                "observer.channel_geometry",
                {
                    "channel_id": channel.id,
                    "start_frequency": channel.start_freq,
                    "stop_frequency": channel.end_freq,
                },
            )

        v = SimpleNamespace(
            ch=channel, sdr_center=sdr_center, offset=offset, bw=bandwidth,
            iso=None, window=None, measured=False,
            burst=[], burst_len=0, active_len=0, inactive_s=0.0, burst_start=None,
            t_feat=0.0, overflows=0, was_active=False, noise_db=None,
            chunk_process_ms=0.0, queue_depth_before=0, queue_depth_after=0,
            last_active=False, last_snr_db=None, chunk_started=None,
            stage_ms={},
        )

        reader = self._start_reader()

        try:
            while not self.stop_requested:
                if not hop and self._manual_id != v.ch.id:
                    break

                if self._pending_gain is not None:
                    v.chunk_started = None
                    v.chunk_process_ms = 0.0
                    self._end_burst(v, "gain_change")
                    reader.stop()
                    self._apply_gain(self._pending_gain)
                    self._pending_gain = None
                    reader = self._start_reader()
                    v.overflows = 0
                    continue

                try:
                    queue_depth_before = reader.queue.qsize()
                    chunk = reader.queue.get(timeout=0.5)
                except queue.Empty:
                    if reader.error is not None:
                        raise reader.error
                    continue

                v.queue_depth_before = queue_depth_before
                v.queue_depth_after = reader.queue.qsize()

                if reader.overflows != v.overflows:       # samples were lost: close the burst
                    dropped = reader.overflows - v.overflows
                    v.overflows = reader.overflows
                    v.chunk_started = None
                    v.chunk_process_ms = 0.0
                    v.stage_ms = {"queue_overflow_check": 0.0}
                    self._end_burst(
                        v,
                        "queue_overflow",
                        detail=f"dropped_chunks={dropped}",
                    )

                v.chunk_started = time.perf_counter()
                v.stage_ms = {
                    "activity": 0.0,
                    "noise_update": 0.0,
                    "wideband_publish": 0.0,
                    "begin_burst": 0.0,
                    "isolator_build": 0.0,
                    "isolation": 0.0,
                    "window_push": 0.0,
                    "features": 0.0,
                    "burst_append": 0.0,
                    "demod": 0.0,
                    "demodulator_create": 0.0,
                    "demodulator_process": 0.0,
                    "audio_player_push": 0.0,
                }
                should_end = self._process_chunk(chunk, v, hop)
                v.chunk_process_ms = (time.perf_counter() - v.chunk_started) * 1000.0
                self.events.publish("observer.stats", {
                    "type": "chunk",
                    "timestamp": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                    "channel_id": v.ch.id,
                    "chunk_samples": int(chunk.size),
                    "sample_rate_hz": self.sample_rate,
                    "realtime_budget_ms": chunk.size / self.sample_rate * 1000.0,
                    "process_ms": v.chunk_process_ms,
                    "queue_before": v.queue_depth_before,
                    "queue_after": v.queue_depth_after,
                    "queue_capacity": QUEUE_CHUNKS,
                    "active": v.last_active,
                    "snr_db": v.last_snr_db,
                    "measured": v.measured,
                    "stages_ms": dict(v.stage_ms),
                })
                v.chunk_started = None
                if should_end:
                    break

            if reader.error is not None:
                raise reader.error

        finally:
            reader.stop()
            if not hop and self._manual_id != v.ch.id:
                end_reason = "manual_channel_switch"
            elif self.stop_requested:
                end_reason = "stop_requested"
            elif reader.error is not None:
                end_reason = "reader_error"
            else:
                end_reason = "visit_end"
            self._end_burst(v, end_reason)

        return v.was_active

    def _process_chunk(self, chunk, v, hop):
        """Handle one wideband chunk. Returns True when the visit should end."""

        started = time.perf_counter()
        levels = band_levels_db(chunk, self.sample_rate, v.offset, v.bw)
        snr = None if levels is None else levels[0] - levels[1]
        active = snr is not None and snr >= self.threshold_db
        v.last_active = active
        v.last_snr_db = snr
        v.stage_ms["activity"] = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        if levels is not None:                            # smoothed noise floor (for the threshold line)
            v.noise_db = (
                levels[1] if v.noise_db is None else 0.9 * v.noise_db + 0.1 * levels[1]
            )
        v.stage_ms["noise_update"] = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        self._publish_wideband(chunk, v)
        v.stage_ms["wideband_publish"] = (time.perf_counter() - started) * 1000.0

        # --- transmission just started: measure once, refine, build the filter
        started = time.perf_counter()
        if active and not v.measured:
            active = self._begin_burst(chunk, v)
        v.stage_ms["begin_burst"] = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        if not v.measured:
            if hop:
                v.stage_ms["isolation"] = 0.0
                v.stage_ms["window_push"] = 0.0
                v.stage_ms["features"] = 0.0
                v.stage_ms["burst_append"] = 0.0
                v.stage_ms["demod"] = 0.0
                v.stage_ms["demodulator_create"] = 0.0
                v.stage_ms["demodulator_process"] = 0.0
                v.stage_ms["audio_player_push"] = 0.0
                return True                               # quiet channel: next one
            if v.iso is None:
                self._build_isolator(v)                   # preview so the plots still show the channel
        v.stage_ms["isolator_build"] = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        channel_iq = v.iso.process(chunk)
        v.stage_ms["isolation"] = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        v.window.push(channel_iq)
        v.stage_ms["window_push"] = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        self._publish_features(v)
        v.stage_ms["features"] = (time.perf_counter() - started) * 1000.0

        if not v.measured:
            return False

        # --- a transmission is being followed ---------------------------
        duration = chunk.size / self.sample_rate
        v.inactive_s = 0.0 if active else v.inactive_s + duration

        finished_target = False

        started = time.perf_counter()
        if v.ch.id in self._record_ids and not self._is_done(v.ch.id):
            finished_target = self._add_to_burst(v, channel_iq, active)
        v.stage_ms["burst_append"] = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        if active and self.demod_sink is not None and v.ch.id in self._demod_ids:
            audio = self.demod_sink.process(channel_iq, v.iso.output_sample_rate, v.ch)
            if audio is not None and len(audio):
                self.events.publish("observer.audio", audio)
            demod_timings = getattr(self.demod_sink, "last_timing_ms", {})
            v.stage_ms["demodulator_create"] = demod_timings.get("create", 0.0)
            v.stage_ms["demodulator_process"] = demod_timings.get("process", 0.0)
            v.stage_ms["audio_player_push"] = demod_timings.get("push", 0.0)
        v.stage_ms["demod"] = (time.perf_counter() - started) * 1000.0

        if finished_target:
            self._end_burst(v, "target_reached")
            return True

        if v.inactive_s >= HANG_TIME_S:
            self._end_burst(
                v,
                "hang_time",
                detail=f"inactive_s={v.inactive_s:.3f}",
            )
            return hop

        return False

    # ------------------------------------------------------------------
    # Burst start / end
    # ------------------------------------------------------------------

    def _begin_burst(self, chunk, v):
        if self.refine_channels:
            measurement = measure_channel(chunk, self.sample_rate, v.offset, v.bw)

            if measurement is None:
                return False

            offset, bandwidth = measurement

            if abs(offset) + bandwidth / 2.0 > self.sample_rate / 2.0 - DC_GUARD_HZ:
                return False

            center = v.sdr_center + offset
            v.ch = self._refine(v.ch, center, bandwidth)
            v.offset = center - v.sdr_center
            v.bw = bandwidth

        # else: keep the stored centre and bandwidth untouched (v.offset / v.bw
        # already hold them) and do not write anything to the manager.

        try:
            if v.iso is None or self.refine_channels:
                self._build_isolator(v)      # a preview filter with the same settings is simply kept
        except ValueError:
            return False

        v.measured = True
        v.was_active = True
        v.burst_start = datetime.now(timezone.utc)

        self.events.publish(
            "observer.activity_changed",
            {"channel_id": v.ch.id, "active": True},
        )
        self.events.publish(
            "observer.channel_geometry",
            {
                "channel_id": v.ch.id,
                "start_frequency": v.ch.start_freq,
                "stop_frequency": v.ch.end_freq,
            },
        )
        return True

    def _end_burst(self, v, reason, detail=""):
        if v.chunk_started is not None:
            v.chunk_process_ms = (time.perf_counter() - v.chunk_started) * 1000.0

        measured_before = v.measured
        burst_len_before = v.burst_len
        inactive_s_before = v.inactive_s

        started = time.perf_counter()
        if v.burst_len:
            self._save_burst(v)
        v.stage_ms["burst_save"] = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        v.burst, v.burst_len, v.active_len, v.inactive_s = [], 0, 0, 0.0

        if v.measured:
            v.measured = False
            v.iso = None                       # measured again next time it turns active
            v.window = None

            center, bandwidth = self._geometry(v.ch)
            v.offset = center - v.sdr_center
            v.bw = bandwidth

            self.events.publish(
                "observer.activity_changed",
                {"channel_id": v.ch.id, "active": False},
            )
        v.stage_ms["burst_state_reset"] = (time.perf_counter() - started) * 1000.0

        self.events.publish("observer.stats", {
            "type": "burst_reset",
            "timestamp": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "reason": reason,
            "channel_id": v.ch.id,
            "measured": measured_before,
            "active": v.last_active,
            "snr_db": v.last_snr_db,
            "burst_samples": burst_len_before,
            "inactive_s": inactive_s_before,
            "process_ms": v.chunk_process_ms,
            "queue_after": v.queue_depth_after,
            "queue_capacity": QUEUE_CHUNKS,
            "detail": detail,
            "stages_ms": dict(v.stage_ms),
        })

    def _add_to_burst(self, v, channel_iq, active):
        """Append to the burst. Returns True when this channel reached its target."""

        v.burst.append(channel_iq)
        v.burst_len += channel_iq.size

        if active:
            v.active_len = v.burst_len

        if self.mode == "auto" and self.target_samples > 0:
            have = self._collected.get(v.ch.id, 0) + v.burst_len

            if have >= self.target_samples:
                v.active_len = v.burst_len
                return True

        if v.burst_len >= MAX_BURST_SAMPLES:                # RAM guard: continue in a new file
            v.active_len = v.burst_len
            self._save_burst(v)
            v.burst, v.burst_len, v.active_len = [], 0, 0

        return False

    def _save_burst(self, v):
        if not v.burst or v.iso is None:
            return

        samples = np.concatenate(v.burst)[: v.active_len]
        start = v.burst_start
        v.burst_start = datetime.now(timezone.utc)

        if samples.size < MIN_BURST_SAMPLES:
            return

        path = self.manager.append_capture(
            v.ch.id,
            samples,
            v.iso.output_sample_rate,          # capture sample rate, NOT the channel bandwidth
            gain=self._gain_db,
            timestamp=start,
        )

        self._collected[v.ch.id] = self._collected.get(v.ch.id, 0) + samples.size
        self._capture_counts[v.ch.id] = self._capture_counts.get(v.ch.id, 0) + 1

        self.events.publish(
            "observer.capture_saved",
            {"channel_id": v.ch.id, "path": str(path)},
        )
        self.events.publish(
            "observer.progress",
            {
                "collected": dict(self._collected),
                "capture_counts": dict(self._capture_counts),
            },
        )

    def _refine(self, channel, center, bandwidth):
        """Store the measured values. A merge can change the channel's id."""

        ids_before = set(self.manager.channels)
        survivor = self.manager.refine_channel_by_center(channel.id, center, bandwidth)
        new_id = survivor.id

        for removed_id in sorted(ids_before - set(self.manager.channels)):
            if removed_id in self._record_ids:
                self._record_ids = (self._record_ids - {removed_id}) | {new_id}
            if removed_id in self._demod_ids:
                self._demod_ids = (self._demod_ids - {removed_id}) | {new_id}
            if self._manual_id == removed_id:
                self._manual_id = new_id
            if removed_id in self._collected:
                self._collected[new_id] = (
                    self._collected.get(new_id, 0) + self._collected.pop(removed_id)
                )
            if removed_id in self._capture_counts:
                self._capture_counts[new_id] = (
                    self._capture_counts.get(new_id, 0)
                    + self._capture_counts.pop(removed_id)
                )

            self.events.publish(
                "observer.channel_merged",
                {"removed_id": removed_id, "surviving_id": new_id},
            )

        self.events.publish("observer.channels_changed")
        return survivor

    # ------------------------------------------------------------------
    # Isolator and display
    # ------------------------------------------------------------------

    def _build_isolator(self, v):
        center = v.sdr_center + v.offset

        v.iso = ChannelIsolator(ChannelConfig(
            input_sample_rate=self.sample_rate,
            capture_center_freq=v.sdr_center,
            channel_center_freq=center,
            channel_bandwidth=v.bw,
            output_sample_rate=choose_output_rate(self.sample_rate, v.bw),
        ))
        # Centre 0: the channel view shows the offset from the channel centre.
        v.window = feat.ChannelWindow(v.iso.output_sample_rate, 0.0)

    def _publish_wideband(self, chunk, v):
        now = time.monotonic()

        if now - self._t_wide < WIDEBAND_INTERVAL_S:
            return

        self._t_wide = now
        freqs, power = feat.wideband_spectrum(
            chunk[:WIDEBAND_SAMPLES], self.sample_rate, v.sdr_center
        )

        if freqs.size:
            self.events.publish(
                "observer.wideband",
                {"frequencies": freqs, "power": power},
            )

    def _publish_features(self, v):
        now = time.monotonic()

        if now - v.t_feat < FEATURE_INTERVAL_S:
            return

        v.t_feat = now
        data = v.window.compute()

        if data is None:
            return

        data["gain_db"] = self._gain_db
        data["bandwidth"] = v.bw
        data["center"] = v.sdr_center + v.offset
        data["active"] = v.measured

        if v.noise_db is not None:
            # Noise floor measured next to the channel, moved onto the channel
            # spectrum's scale (its sample rate is lower, so each bin holds less
            # noise power), plus the user's threshold.
            data["threshold_level_db"] = (
                v.noise_db
                + 10.0 * np.log10(v.window.sample_rate / self.sample_rate)
                + self.threshold_db
            )

        self.events.publish("observer.features", data)