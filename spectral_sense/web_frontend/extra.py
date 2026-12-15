"""Extra web routes: observer features, live tuning, channel editing, recording playback.

Wire it in app.py, just before `return app` in create_app():

    from .extra import install
    install(app, web_state, _binary_frame)
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict

import numpy as np
from fastapi import HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import Response

from spectral_sense.core import ObserverConfig
from spectral_sense.core import features as feat


def install(app, ws, binary_frame):
    cur = {"id": None}
    cache: dict = {}

    def on_channel(event):
        cur["id"] = event.data["channel_id"]

    def on_state(event):
        if event.data["state"] != "running":
            cur["id"] = None

    ws._subscriptions.append(ws.observer_events.subscribe("observer.channel_changed", on_channel))
    ws._subscriptions.append(ws.observer_events.subscribe("observer.state_changed", on_state))

    def pack(d, total=0):
        freqs = np.asarray(d["frequencies"], dtype=np.float64)
        center = float(freqs.mean())

        def n(key):
            value = d.get(key)
            return float("nan") if value is None else float(value)

        low, high = d["levels"]
        meta = [n("snr_db"), low, high, n("sample_rate"), float(np.asarray(d["waterfall_db"]).shape[0]),
                n("gain_db"), n("bandwidth"), n("threshold_level_db"), center, float(total)]
        return binary_frame(b"SSFT", meta, freqs - center, d["spectrum_db"],
                            d["waterfall_db"])

    async def pump(sock: WebSocket, names, encode, as_json):
        await sock.accept()
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue(maxsize=8)

        def enqueue(event):
            payload = encode(event)

            def put():
                if queue.full():
                    queue.get_nowait()
                queue.put_nowait(payload)

            loop.call_soon_threadsafe(put)

        subs = [ws.observer_events.subscribe(name, enqueue) for name in names]
        try:
            while True:
                payload = await queue.get()
                await (sock.send_json(payload) if as_json else sock.send_bytes(payload))
        except WebSocketDisconnect:
            pass
        finally:
            for sub in subs:
                sub.close()

    @app.websocket("/ws/features")
    async def features_socket(sock: WebSocket):
        await pump(sock, ["observer.features"], lambda e: pack(e.data), False)

    @app.websocket("/ws/observer-events")
    async def observer_events_socket(sock: WebSocket):
        names = ["observer.channel_changed", "observer.channel_geometry", "observer.channel_merged",
                 "observer.channels_changed", "observer.activity_changed", "observer.progress",
                 "observer.state_changed", "observer.error"]
        await pump(sock, names, lambda e: {"event": e.name, **(e.data if isinstance(e.data, dict) else {})}, True)

    def merge(**changes):
        data = asdict(ws.observer_config)
        data["record_ids"] = sorted(data["record_ids"])
        data["demod_ids"] = sorted(data["demod_ids"])
        ws.observer_config = ObserverConfig.from_mapping({**data, **changes})

    @app.get("/api/observer/current")
    def current():
        return {"channel_id": cur["id"]}

    @app.get("/api/registry")
    def registry():
        channels = ws.channels.get_channels()
        names = ws.registry.names()
        return {
            "modulations": names,
            "protocols": {name: ws.registry.protocols(name) for name in names},
            "decodable": [c.id for c in channels if ws.registry.can_decode(c.modulation, c.protocol)],
        }

    @app.post("/api/observer/live")
    def live(data: dict):
        if set(data) - {"gain", "threshold_db"}:
            raise HTTPException(422, "only gain and threshold_db can change live")
        with ws._observer_lock:
            observer = ws.observer
            try:
                merge(**data)
            except (TypeError, ValueError) as exc:
                raise HTTPException(422, str(exc)) from exc
        if observer is not None:
            if "gain" in data:
                observer.set_gain(int(data["gain"]))
            if "threshold_db" in data:
                observer.set_threshold(float(data["threshold_db"]))
        return {"ok": True}

    @app.post("/api/observer/tune")
    def tune(data: dict):
        channel_id = int(data["channel_id"])
        if channel_id not in ws.channels.channels:
            raise HTTPException(404, "channel not found")
        with ws._observer_lock:
            observer = ws.observer
            merge(channel_id=channel_id)
        if observer is not None and ws.observer_config.mode == "manual":
            observer.set_manual_channel(channel_id)
        return {"ok": True}

    @app.post("/api/observer/targets")
    def targets(data: dict):
        record = {int(i) for i in data.get("record_ids", [])}
        demod = {int(i) for i in data.get("demod_ids", [])}
        with ws._observer_lock:
            observer = ws.observer
            merge(record_ids=sorted(record), demod_ids=sorted(demod))
        if observer is not None:
            observer.set_record_ids(record)
            observer.set_demod_ids(demod)
        return {"ok": True}

    def require_idle():
        if ws.observer is not None:
            raise HTTPException(409, "stop the observer before changing channels or recordings")

    @app.put("/api/channels/{cid}")
    def save_channel(cid: int, data: dict):
        require_idle()
        manager = ws.channels
        if cid not in manager.channels:
            raise HTTPException(404, "channel not found")
        try:
            channel = manager.channels[cid]
            if data.get("start") is not None:
                channel = manager.refine_channel(cid, float(data["start"]), float(data["end"]))
            modulation = (data.get("modulation") or "").strip() or "unknown"
            protocol = (data.get("protocol") or "").strip() or "unknown"
            manager.edit_channel(channel.id, name=(data.get("name") or "").strip() or None,
                                 modulation=modulation, protocol=protocol, info=data.get("info", ""))
            ws.registry.add_modulation(modulation)
            ws.registry.add_protocol(modulation, protocol)
            if not ws.registry.can_decode(modulation, protocol):
                with ws._observer_lock:
                    demod_ids = set(ws.observer_config.demod_ids)
                    if cid in demod_ids:
                        merge(demod_ids=sorted(demod_ids - {cid}))
        except (KeyError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"id": channel.id}

    @app.post("/api/channels/delete")
    def delete_channels(data: dict):
        require_idle()
        return {"deleted": sum(ws.channels.delete_channel(int(i)) for i in data.get("ids", []))}

    @app.delete("/api/channels/{cid}/captures/{capture_file}")
    def delete_capture(cid: int, capture_file: str):
        require_idle()
        try:
            ws.channels.delete_capture(cid, capture_file)
        except (KeyError, ValueError) as exc:
            raise HTTPException(404, str(exc)) from exc
        cache.clear()
        return {"deleted": capture_file}

    @app.get("/api/channels/{cid}/captures/{capture_file}/features")
    def capture_features(cid: int, capture_file: str, start: int = 0):
        key = (cid, capture_file)
        if cache.get("key") != key:
            channel = ws.channels.channels.get(cid)
            row = next((r for r in ws.channels.get_captures(cid)
                        if r["capture_file"] == capture_file), None) if channel else None
            if row is None:
                raise HTTPException(404, "recording not found")
            from scipy.io import wavfile

            rate, raw = wavfile.read(str(row["path"]))
            raw = np.asarray(raw, dtype=np.float32)
            iq = (raw[:, 0] + 1j * raw[:, 1]) if raw.ndim == 2 else raw.astype(np.complex64)
            try:
                gain = float(row.get("gain"))
            except (TypeError, ValueError):
                gain = None
            cache.update(key=key, iq=iq.astype(np.complex64), rate=float(rate), gain=gain,
                         bw=channel.end_freq - channel.start_freq)
        data = feat.features_from_samples(cache["iq"], start, cache["rate"], 0.0)
        if data is None:
            raise HTTPException(404, "recording too short at this position")
        data["gain_db"], data["bandwidth"] = cache["gain"], cache["bw"]
        return Response(pack(data, cache["iq"].size), media_type="application/octet-stream")
