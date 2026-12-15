"""HTTP and streaming API for the web front end."""

from __future__ import annotations

import asyncio
import struct
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from spectral_sense.core import (
    ChannelManager,
    DemodRouter,
    DeviceManager,
    Event,
    EventBus,
    ModulationRegistry,
    ObserverConfig,
    ObserverWorker,
    Scanner,
    ScannerConfig,
    known_ranges,
)


class WebState:
    def __init__(self):
        self.devices = DeviceManager()
        self.channels = ChannelManager("channels")
        self.ranges = known_ranges.ranges_manager("known_ranges.csv")
        self.registry = ModulationRegistry("modulations")
        self.scanner_events = EventBus()
        self.observer_events = EventBus()
        self.scanner = Scanner(device_manager=self.devices, events=self.scanner_events)
        self.observer_config = ObserverConfig()
        self.observer: ObserverWorker | None = None
        self.observer_demod: DemodRouter | None = None
        self.observer_state = "idle"
        self.active_channels: set[int] = set()
        self._observer_lock = threading.RLock()
        self._subscriptions = [
            self.scanner_events.subscribe(
                "scanner.scan_completed",
                self._scanner_scan_completed,
            ),
        ]
        self.observer_events.subscribe(
            "observer.state_changed",
            self._observer_state_changed,
        )
        self.observer_events.subscribe(
            "observer.activity_changed",
            self._observer_activity_changed,
        )

    def _scanner_scan_completed(self, event: Event):
        self.channels.report_beacons(event.data)

    def _observer_state_changed(self, event: Event):
        state = event.data["state"]
        with self._observer_lock:
            self.observer_state = state
            if state != "running":
                self.observer = None

    def _observer_activity_changed(self, event: Event):
        data = event.data
        if data["active"]:
            self.active_channels.add(data["channel_id"])
        else:
            self.active_channels.discard(data["channel_id"])

    def close(self):
        self.scanner.close()
        with self._observer_lock:
            observer = self.observer
        if observer is not None:
            observer.request_stop()
            if not observer.wait(5.0):
                raise TimeoutError("observer thread did not stop cleanly")
        for subscription in self._subscriptions:
            subscription.close()


def _scanner_config_data(config: ScannerConfig):
    return asdict(config)


def _observer_config_data(config: ObserverConfig):
    data = asdict(config)
    data["record_ids"] = sorted(data["record_ids"])
    data["demod_ids"] = sorted(data["demod_ids"])
    return data


def _binary_frame(magic: bytes, *values) -> bytes:
    arrays = [
        np.asarray(value, dtype="<f4").reshape(-1)
        if value is not None
        else np.empty(0, dtype="<f4")
        for value in values
    ]
    header = struct.pack("<4s" + "I" * len(arrays), magic, *(a.size for a in arrays))
    return header + b"".join(array.tobytes() for array in arrays)


def _channel_data(manager: ChannelManager, active_channels: set[int]):
    channels = []
    for channel in manager.get_channels():
        capture_count, sample_count = manager.get_capture_summary(channel.id)
        channels.append({
            "id": channel.id,
            "name": channel.name,
            "start_frequency": channel.start_freq,
            "stop_frequency": channel.end_freq,
            "modulation": channel.modulation,
            "protocol": channel.protocol,
            "info": channel.info,
            "capture_count": capture_count,
            "sample_count": sample_count,
            "active": channel.id in active_channels,
        })
    return channels


def create_app(state: WebState | None = None) -> FastAPI:
    web_state = state or WebState()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        web_state.close()

    app = FastAPI(title="Spectral Sense", lifespan=lifespan)
    static_dir = Path(__file__).with_name("static")
    app.mount("/static", StaticFiles(directory=static_dir), name="static")
    app.state.spectral_sense = web_state

    @app.get("/")
    def home():
        return FileResponse(
            static_dir / "index.html",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/state")
    def state_snapshot():
        with web_state._observer_lock:
            observer_state = web_state.observer_state
        return {
            "scanner": web_state.scanner.state,
            "observer": observer_state,
        }

    @app.get("/api/channels")
    def channels():
        return _channel_data(web_state.channels, web_state.active_channels)

    @app.get("/api/presets")
    def presets():
        return known_ranges.frequency_presets(web_state.ranges)

    @app.get("/api/scanner/config")
    def scanner_config():
        return _scanner_config_data(web_state.scanner.config)

    @app.put("/api/scanner/config")
    def update_scanner_config(data: dict):
        allowed = set(ScannerConfig.__dataclass_fields__)
        unknown = set(data) - allowed
        if unknown:
            raise HTTPException(422, f"unsupported scanner settings: {sorted(unknown)}")
        try:
            web_state.scanner.update_config(**data)
        except (TypeError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc
        return _scanner_config_data(web_state.scanner.config)

    @app.get("/api/scanner/state")
    def scanner_state():
        return {"state": web_state.scanner.state}

    @app.post("/api/scanner/start")
    def scanner_start():
        try:
            web_state.scanner.start()
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"state": web_state.scanner.state}

    @app.post("/api/scanner/stop")
    def scanner_stop():
        web_state.scanner.stop()
        return {"state": web_state.scanner.state}

    @app.post("/api/scanner/single-shot")
    def scanner_single_shot():
        try:
            web_state.scanner.single_shot()
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"state": web_state.scanner.state}

    @app.get("/api/observer/config")
    def observer_config():
        return _observer_config_data(web_state.observer_config)

    @app.put("/api/observer/config")
    def update_observer_config(data: dict):
        allowed = set(ObserverConfig.__dataclass_fields__)
        unknown = set(data) - allowed
        if unknown:
            raise HTTPException(422, f"unsupported observer settings: {sorted(unknown)}")
        try:
            config = ObserverConfig.from_mapping(
                {**_observer_config_data(web_state.observer_config), **data}
            )
            with web_state._observer_lock:
                observer = web_state.observer
                if observer is not None and "sample_rate" in data:
                    raise ValueError("observer sample rate can only change while idle")
                if observer is not None:
                    observer.update_config(**data)
                web_state.observer_config = config
        except (TypeError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc
        return _observer_config_data(web_state.observer_config)

    @app.get("/api/observer/state")
    def observer_state():
        with web_state._observer_lock:
            return {"state": web_state.observer_state}

    @app.post("/api/observer/start")
    def observer_start():
        with web_state._observer_lock:
            if web_state.observer is not None:
                raise HTTPException(409, "observer is already running")
            config = web_state.observer_config
            if config.mode == "manual" and config.channel_id not in web_state.channels.channels:
                raise HTTPException(422, "select a valid channel for manual observation")
            if config.mode == "auto" and not (config.record_ids or config.demod_ids):
                raise HTTPException(422, "auto mode needs recorded or demodulated channels")
            if (config.record_ids | config.demod_ids) - set(web_state.channels.channels):
                raise HTTPException(422, "observer config contains an unknown channel id")
            demod = DemodRouter(web_state.registry)
            observer = ObserverWorker(
                web_state.channels,
                config,
                demod_sink=demod,
                device_manager=web_state.devices,
                events=web_state.observer_events,
            )
            web_state.observer = observer
            web_state.observer_demod = demod
            web_state.observer_state = "running"
        try:
            observer.start()
        except RuntimeError as exc:
            with web_state._observer_lock:
                web_state.observer = None
            raise HTTPException(409, str(exc)) from exc
        return {"state": "running"}

    @app.post("/api/observer/stop")
    def observer_stop():
        with web_state._observer_lock:
            observer = web_state.observer
        if observer is not None:
            observer.request_stop()
        return {"state": web_state.observer_state}

    @app.post("/api/classifier/sort")
    async def classify_channels():
        from spectral_sense.core.observer_reclassification import (
            classify_unknown_channels,
        )

        results, skipped, issues = await asyncio.to_thread(
            classify_unknown_channels,
            web_state.channels,
        )
        updated = 0
        for channel_id, modulation in results.items():
            channel = web_state.channels.channels.get(channel_id)
            if channel is None or channel.modulation.strip().lower() != "unknown":
                continue
            web_state.channels.edit_channel(channel_id, modulation=modulation)
            web_state.registry.add_modulation(modulation)
            updated += 1
        return {"updated": updated, "skipped": skipped, "issues": issues}

    @app.get("/api/channels/{channel_id}/captures")
    def captures(channel_id: int):
        if channel_id not in web_state.channels.channels:
            raise HTTPException(404, "channel not found")
        return [
            {
                "capture_file": row["capture_file"],
                "time": row["time"],
                "num_samples": int(float(row["num_samples"])),
                "bandwidth": float(row["bandwidth"]),
            }
            for row in web_state.channels.get_captures(channel_id)
        ]

    @app.post("/api/channels/{channel_id}/captures/{capture_file}/play")
    async def play_capture(channel_id: int, capture_file: str):
        channel = web_state.channels.channels.get(channel_id)
        if channel is None:
            raise HTTPException(404, "channel not found")
        capture = next(
            (
                row for row in web_state.channels.get_captures(channel_id)
                if row["capture_file"] == capture_file
            ),
            None,
        )
        if capture is None:
            raise HTTPException(404, "capture not found")
        demod = DemodRouter(web_state.registry)
        if not web_state.registry.can_decode(channel.modulation, channel.protocol):
            raise HTTPException(422, "channel modulation has no audio demodulator")

        def publish_playback():
            from scipy.io import wavfile
            from spectral_sense.core.observer_reclassification import _wav_to_iq

            rate, wav_data = wavfile.read(str(capture["path"]))
            iq = _wav_to_iq(wav_data)
            for start in range(0, iq.size, 8192):
                audio = demod.process(iq[start:start + 8192], float(rate), channel)
                if audio is not None and len(audio):
                    web_state.observer_events.publish("observer.audio", audio)
            demod.close()

        await asyncio.to_thread(publish_playback)
        return {"played": capture_file}

    async def stream_events(websocket: WebSocket, bus: EventBus, event_name: str, encode):
        await websocket.accept()
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=4)

        def enqueue(event: Event):
            payload = encode(event)

            def put():
                if queue.full():
                    queue.get_nowait()
                queue.put_nowait(payload)

            loop.call_soon_threadsafe(put)

        subscription = bus.subscribe(event_name, enqueue)
        try:
            while True:
                await websocket.send_bytes(await queue.get())
        except WebSocketDisconnect:
            pass
        finally:
            subscription.close()

    @app.websocket("/ws/scanner-events")
    async def scanner_events_socket(websocket: WebSocket):
        await websocket.accept()
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict] = asyncio.Queue(maxsize=8)

        def enqueue(event: Event):
            payload = {"event": event.name}
            if isinstance(event.data, dict):
                payload.update(event.data)
            else:
                payload["data"] = event.data

            def put():
                if queue.full():
                    queue.get_nowait()
                queue.put_nowait(payload)

            loop.call_soon_threadsafe(put)

        subscriptions = [
            web_state.scanner_events.subscribe(name, enqueue)
            for name in (
                "scanner.frequency_changed",
                "scanner.scan_completed",
                "scanner.state_changed",
            )
        ]
        try:
            while True:
                await websocket.send_json(await queue.get())
        except WebSocketDisconnect:
            pass
        finally:
            for subscription in subscriptions:
                subscription.close()

    @app.websocket("/ws/spectrum")
    async def spectrum_socket(websocket: WebSocket):
        await stream_events(
            websocket,
            web_state.scanner_events,
            "scanner.spectrum_frame",
            lambda event: _binary_frame(
                b"SSSP",
                event.data["frequencies"],
                event.data["power"],
                event.data["max_hold"],
                event.data["threshold"],
            ),
        )

    @app.websocket("/ws/observer")
    async def observer_socket(websocket: WebSocket):
        await stream_events(
            websocket,
            web_state.observer_events,
            "observer.wideband",
            lambda event: _binary_frame(
                b"SSWB",
                event.data["frequencies"],
                event.data["power"],
            ),
        )

    @app.websocket("/ws/audio")
    async def audio_socket(websocket: WebSocket):
        await stream_events(
            websocket,
            web_state.observer_events,
            "observer.audio",
            lambda event: _binary_frame(b"SSAU", event.data),
        )

    from .extra import install
    install(app, web_state, _binary_frame)


    return app


app = create_app()
