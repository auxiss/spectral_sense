"""Scanner commands and events, independent of any front end."""

from __future__ import annotations

import threading
from dataclasses import dataclass, replace
from typing import Callable

from .scanner_engine import scanner as SpectrumScanner

from .device import DeviceManager
from .events import EventBus


@dataclass(frozen=True)
class ScannerConfig:
    start_frequency: float = 140e6
    stop_frequency: float = 165e6
    gain: float = 20
    sample_rate: float = 2.4e6
    smoothing: int = 100
    threshold_offset: float = 6.0
    dynamic_threshold: bool = True
    beacon_bandwidth: float = 100e3
    outer_cut: float = 700e3
    dc_spike_cut: float = 10e3
    neighbors: int = 100

    @classmethod
    def from_mapping(cls, values: dict) -> ScannerConfig:
        aliases = {
            "start_frequency": ("start_frequency", "min_freq"),
            "stop_frequency": ("stop_frequency", "max_freq"),
            "gain": ("gain",),
            "sample_rate": ("sample_rate",),
            "smoothing": ("smoothing", "smothnes"),
            "threshold_offset": ("threshold_offset", "threshold"),
            "dynamic_threshold": ("dynamic_threshold", "dynamic_thershold"),
        }
        result = {}
        for field, names in aliases.items():
            for name in names:
                if name in values:
                    result[field] = values[name]
                    break
        for field in ("beacon_bandwidth", "outer_cut", "dc_spike_cut", "neighbors"):
            if field in values:
                result[field] = values[field]
        return cls(**result).validated()

    def validated(self) -> ScannerConfig:
        if self.start_frequency >= self.stop_frequency:
            raise ValueError("start_frequency must be below stop_frequency")
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if not 0 <= self.gain <= 100:
            raise ValueError("gain must be between 0 and 100")
        if self.smoothing < 1:
            raise ValueError("smoothing must be at least one")
        if self.beacon_bandwidth <= 0 or self.neighbors < 1:
            raise ValueError("beacon bandwidth and neighbors must be positive")
        if self.sample_rate / 2 <= self.outer_cut + self.dc_spike_cut:
            raise ValueError("sample rate is too low for the configured filter cuts")
        return self

    def engine_settings(self) -> dict:
        return {
            "sample_rate": self.sample_rate,
            "min_freq": self.start_frequency,
            "max_freq": self.stop_frequency,
            "smothnes": self.smoothing,
            "gain": self.gain,
            "threshold": self.threshold_offset,
            "dynamic_thershold": self.dynamic_threshold,
        }


class Scanner:
    """Owns the scanner thread and publishes its state and data as events."""

    def __init__(
        self,
        config: ScannerConfig | None = None,
        *,
        device_manager: DeviceManager | None = None,
        events: EventBus | None = None,
        scanner_factory: Callable[..., object] = SpectrumScanner,
    ):
        self.config = (config or ScannerConfig()).validated()
        self.device_manager = device_manager or DeviceManager()
        self.events = events or EventBus()
        self._scanner_factory = scanner_factory
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._engine = None
        self._continuous = False
        self._state = "idle"

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    def start(self):
        self._start(continuous=True)

    def single_shot(self):
        self._start(continuous=False)

    def _start(self, continuous: bool):
        with self._lock:
            if self._state == "running":
                raise RuntimeError("scanner is already running")
            self._stop.clear()
            self._continuous = continuous
            self._state = "running"
            self._thread = threading.Thread(
                target=self._run,
                name="spectral-sense-scanner",
                daemon=True,
            )
            thread = self._thread
        self.events.publish("scanner.state_changed", {"state": "running"})
        thread.start()

    def stop(self):
        self._stop.set()
        with self._lock:
            engine = self._engine
        if engine is not None:
            engine.running = False

    def update_config(self, **changes):
        with self._lock:
            config = replace(self.config, **changes).validated()
            engine_settings = config.engine_settings()
            engine = self._engine
            self.config = config
        if engine is not None:
            engine.update_config(**engine_settings)

    def wait(self, timeout: float | None = None) -> bool:
        with self._lock:
            thread = self._thread
        if thread is None:
            return True
        thread.join(timeout)
        return not thread.is_alive()

    def close(self, timeout: float = 5.0):
        self.stop()
        if not self.wait(timeout):
            raise TimeoutError("scanner thread did not stop cleanly")

    def _run(self):
        lease = None
        engine = None
        failure = None
        completed = False
        try:
            lease = self.device_manager.acquire("scanner")
            engine = self._scanner_factory(
                **self.config.engine_settings(),
                beacon_bandwidth=self.config.beacon_bandwidth,
                outer_cut=self.config.outer_cut,
                dc_spike_cut=self.config.dc_spike_cut,
                neighbors=self.config.neighbors,
                sdr_device=lease.device,
            )
            with self._lock:
                self._engine = engine

            while not self._stop.is_set():
                engine.scan(center_frequency_callback=self._frequency_changed)
                if self._stop.is_set():
                    break
                self._publish_scan(engine)
                if not self._continuous:
                    completed = True
                    break
        except Exception as exc:
            failure = exc
        finally:
            with self._lock:
                self._engine = None
            if engine is not None:
                try:
                    engine.close()
                except Exception as exc:
                    if failure is None:
                        failure = exc
            if lease is not None:
                try:
                    lease.close()
                except Exception as exc:
                    if failure is None:
                        failure = exc

        state = "finished" if completed and failure is None else "idle"
        with self._lock:
            self._state = state
        if failure is not None:
            self.events.publish("scanner.error", {"message": str(failure)})
        self.events.publish("scanner.state_changed", {"state": state})

    def _frequency_changed(self, frequency: float):
        self.events.publish(
            "scanner.frequency_changed",
            {"frequency": float(frequency)},
        )

    def _publish_scan(self, engine):
        frame = engine.get_frame()
        if frame is not None:
            powers = frame.get("power")
            frequencies = frame.get("freqs")
            max_hold = frame.get("max")
            if powers is not None and frequencies is not None and max_hold is not None:
                self.events.publish(
                    "scanner.spectrum_frame",
                    {
                        "power": powers,
                        "frequencies": frequencies,
                        "max_hold": max_hold,
                        "threshold": frame.get("threshold"),
                        "threshold_level": engine.get_threshold(),
                    },
                )

        signals = list(engine.get_beacons())
        for signal in signals:
            self.events.publish("scanner.signal_detected", dict(signal))
        self.events.publish("scanner.scan_completed", signals)
