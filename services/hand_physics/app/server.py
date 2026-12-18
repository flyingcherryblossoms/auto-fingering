"""FastAPI server exposing HTTP and WebSocket MuJoCo hand-physics simulation endpoints."""

from __future__ import annotations

import asyncio
from functools import lru_cache
import os
from pathlib import Path
from typing import Any

import mujoco
from fastapi import FastAPI, HTTPException, Query, Response, WebSocket, WebSocketDisconnect
from pydantic import ValidationError
from starlette.middleware.gzip import GZipMiddleware

from .protocol import (
    HAND_SIM_PROTOCOL_VERSION,
    HandSimCacheStats,
    HandSimRequest,
    HandSimResponse,
    HealthResponse,
)
from .scheduler import WindowedSimulationScheduler
from .simulator import DEFAULT_MJCF_PATH, ModelNotReadyError, MuJoCoHandSimulator

app = FastAPI(
    title="Auto-Fingering MuJoCo Hand Physics Service",
    version="0.1.0",
)
app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=1)


@lru_cache(maxsize=1)
def get_simulator() -> MuJoCoHandSimulator:
    mjcf_env = os.environ.get("HAND_PHYSICS_MJCF_PATH")
    mjcf_path = Path(mjcf_env) if mjcf_env else DEFAULT_MJCF_PATH
    return MuJoCoHandSimulator(mjcf_path=mjcf_path)


@lru_cache(maxsize=1)
def get_scheduler() -> WindowedSimulationScheduler:
    return WindowedSimulationScheduler(get_simulator())


def reset_simulator_cache() -> None:
    if get_scheduler.cache_info().currsize > 0:
        get_scheduler().close()
    get_scheduler.cache_clear()
    get_simulator.cache_clear()


@app.get("/api/physics/health", response_model=HealthResponse)
def health() -> HealthResponse:
    sim = get_simulator()
    return HealthResponse(
        status="ok",
        protocolVersion=HAND_SIM_PROTOCOL_VERSION,
        handModel="M",
        mujocoVersion=str(mujoco.__version__),
        modelLoaded=sim.model_loaded,
    )


@app.post(
    "/api/physics/simulate",
    response_model=HandSimResponse,
    response_model_exclude_none=True,
)
def simulate(request: HandSimRequest) -> HandSimResponse:
    scheduler = get_scheduler()
    try:
        return scheduler.simulate_full(request)
    except ModelNotReadyError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc


@app.post(
    "/api/physics/simulate-window",
    response_model=HandSimResponse,
    response_model_exclude_none=True,
)
def simulate_window(request: HandSimRequest) -> HandSimResponse:
    scheduler = get_scheduler()
    try:
        return scheduler.simulate_priority_window(request)
    except ModelNotReadyError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc


def _parse_exclude_indices(raw: str | None) -> list[int]:
    if not raw:
        return []
    out: list[int] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        try:
            idx = int(token)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"Invalid window index: {token}") from exc
        if idx < 0:
            raise HTTPException(status_code=422, detail=f"Negative window index: {idx}")
        out.append(idx)
    return out


@app.get(
    "/api/physics/windows/{contacts_hash}",
    response_model=HandSimResponse,
    response_model_exclude_none=True,
)
def get_windows(
    contacts_hash: str,
    exclude: str | None = Query(default=None),
    sampleRateHz: float | None = Query(default=None, gt=0.0, le=500.0),
    waitMs: int = Query(default=0, ge=0, le=5000),
) -> Response:
    scheduler = get_scheduler()
    exclude_indices = _parse_exclude_indices(exclude)
    res = scheduler.get_ready_windows_json(
        contacts_hash,
        exclude_indices=exclude_indices,
        sample_rate_hz=sampleRateHz,
        wait_ms=waitMs,
    )
    if res is None:
        raise HTTPException(status_code=404, detail=f"Unknown contactsHash: {contacts_hash}")
    payload_bytes, _ready, _complete = res
    return Response(content=payload_bytes, media_type="application/json")


@app.get(
    "/api/physics/cache-stats",
    response_model=HandSimCacheStats,
    response_model_exclude_none=True,
)
def cache_stats() -> HandSimCacheStats:
    return get_scheduler().get_cache_stats()


@app.post("/api/physics/cancel/{session_id}")
def cancel_session(session_id: str) -> dict[str, Any]:
    cancelled = get_scheduler().cancel_session(session_id)
    return {"sessionId": session_id, "cancelled": cancelled}


@app.websocket("/api/physics/ws")
async def physics_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    scheduler = get_scheduler()
    send_lock = asyncio.Lock()
    stream_task: asyncio.Task[None] | None = None

    async def stop_stream_task() -> None:
        nonlocal stream_task
        if stream_task is not None and not stream_task.done():
            stream_task.cancel()
            try:
                await stream_task
            except asyncio.CancelledError:
                pass
        stream_task = None

    async def safe_send(payload_obj: dict[str, Any]) -> None:
        async with send_lock:
            await websocket.send_json(payload_obj)

    async def safe_send_text(payload_text: str) -> None:
        async with send_lock:
            await websocket.send_text(payload_text)

    async def stream_remaining(
        contacts_hash: str,
        sample_rate_hz: float,
        initial_ready: list[int],
        focus_epoch: int | None,
    ) -> None:
        seen = set(initial_ready)
        batch_windows = max(3, min(12, int(240 / max(1.0, float(sample_rate_hz)))))
        try:
            while True:
                batch = await asyncio.to_thread(
                    scheduler.get_ready_windows_json,
                    contacts_hash,
                    exclude_indices=seen,
                    sample_rate_hz=sample_rate_hz,
                    wait_ms=250,
                    max_windows=batch_windows,
                    focus_epoch=focus_epoch,
                )
                if batch is None:
                    return
                payload_bytes, ready_indices, is_complete = batch
                newly_received = set(ready_indices) - seen
                if newly_received or is_complete:
                    seen.update(newly_received)
                    await safe_send_text(payload_bytes.decode("utf-8"))
                if is_complete:
                    return
        except asyncio.CancelledError:
            return
        except Exception:
            return

    try:
        while True:
            payload = await websocket.receive_json()
            msg_type = payload.get("type") if isinstance(payload, dict) else None
            if msg_type in ("health", "ping"):
                await safe_send(
                    {
                        "type": "health",
                        **health().model_dump(exclude_none=True),
                    }
                )
                continue

            if msg_type == "cancel" and isinstance(payload, dict):
                await stop_stream_task()
                session_id = payload.get("sessionId")
                if isinstance(session_id, str) and session_id:
                    scheduler.cancel_session(session_id)
                continue

            if msg_type == "focus" and isinstance(payload, dict):
                contacts_hash = payload.get("contactsHash")
                focus_sec = payload.get("focusSec")
                if isinstance(contacts_hash, str) and isinstance(focus_sec, (int, float)):
                    scheduler.reprioritize_focus(
                        contacts_hash,
                        float(focus_sec),
                        sample_rate_hz=payload.get("sampleRateHz"),
                        session_id=payload.get("sessionId"),
                        focus_epoch=int(payload.get("focusEpoch") or 0),
                    )
                continue

            if (
                msg_type in ("stream", "stream-cached")
                and isinstance(payload, dict)
                and (
                    msg_type == "stream-cached"
                    or payload.get("cachedOnly") is True
                    or (
                        isinstance(payload.get("request"), dict)
                        and "contacts" not in payload["request"]
                    )
                )
            ):
                await stop_stream_task()
                raw_meta = payload.get("request") if isinstance(payload.get("request"), dict) else payload
                contacts_hash = raw_meta.get("contactsHash")
                req_sr = raw_meta.get("sampleRateHz")
                raw_exclude = payload.get("excludeIndices")
                client_exclude = (
                    [int(i) for i in raw_exclude if isinstance(i, int) and i >= 0]
                    if isinstance(raw_exclude, list)
                    else []
                )
                raw_epoch = raw_meta.get("focusEpoch", payload.get("focusEpoch"))
                focus_epoch = int(raw_epoch) if isinstance(raw_epoch, int) else None
                entry_info = (
                    scheduler.has_entry(
                        contacts_hash,
                        float(req_sr) if isinstance(req_sr, (int, float)) else None,
                    )
                    if isinstance(contacts_hash, str) and contacts_hash
                    else None
                )
                if entry_info is None:
                    await safe_send({"status": "cache_miss"})
                    continue
                entry_sr, _total_windows, _complete = entry_info
                stream_task = asyncio.create_task(
                    stream_remaining(
                        contacts_hash,
                        entry_sr,
                        client_exclude,
                        focus_epoch,
                    )
                )
                continue

            raw_req = payload.get("request", payload) if isinstance(payload, dict) else payload
            try:
                req = HandSimRequest.model_validate(raw_req)
                if msg_type in ("simulate-window", "stream"):
                    await stop_stream_task()
                    raw_exclude = payload.get("excludeIndices") if isinstance(payload, dict) else None
                    client_exclude = (
                        [int(i) for i in raw_exclude if isinstance(i, int) and i >= 0]
                        if isinstance(raw_exclude, list)
                        else []
                    )
                    if msg_type == "stream" and client_exclude:
                        # Client already holds priority windows (e.g. from HTTP /simulate-window);
                        # ensure cache entry exists and stream only remaining windows immediately.
                        first_res = await asyncio.to_thread(scheduler.simulate_priority_window, req)
                        total_windows = int(first_res.totalWindows or 1)
                        if not first_res.complete or len(set(client_exclude)) < total_windows:
                            stream_task = asyncio.create_task(
                                stream_remaining(
                                    first_res.contactsHash,
                                    first_res.sampleRateHz,
                                    client_exclude,
                                    req.focusEpoch,
                                )
                            )
                        else:
                            await safe_send(first_res.model_dump(exclude_none=True))
                    else:
                        first_res = await asyncio.to_thread(scheduler.simulate_priority_window, req)
                        await safe_send(first_res.model_dump(exclude_none=True))
                        step = max(1e-6, float(first_res.windowSizeSec or 1.0))
                        score_start = float(first_res.scoreStartSec or 0.0)
                        total_windows = int(first_res.totalWindows or 1)
                        sent_indices = [
                            idx
                            for idx in (first_res.readyWindowIndices or [])
                            if (score_start + (idx + 1) * step) > first_res.windowStartSec + 1e-6
                            and (score_start + idx * step) < first_res.windowEndSec - 1e-6
                        ]
                        if not sent_indices and first_res.frames and first_res.readyWindowIndices:
                            sent_indices = [first_res.readyWindowIndices[0]]
                        if not first_res.complete or len(sent_indices) < total_windows:
                            stream_task = asyncio.create_task(
                                stream_remaining(
                                    first_res.contactsHash,
                                    first_res.sampleRateHz,
                                    sent_indices,
                                    req.focusEpoch,
                                )
                            )
                else:
                    res = await asyncio.to_thread(scheduler.simulate_full, req)
                    await safe_send(res.model_dump(exclude_none=True))
            except ValidationError as exc:
                await safe_send({"status": "error", "detail": exc.errors()})
            except ModelNotReadyError as exc:
                await safe_send({"status": "unavailable", "detail": str(exc)})
    except WebSocketDisconnect:
        await stop_stream_task()
        return


def main() -> None:
    import uvicorn

    host = os.environ.get("HAND_PHYSICS_HOST", "127.0.0.1")
    port = int(os.environ.get("HAND_PHYSICS_PORT", "8766"))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
