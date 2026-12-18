"""Tests for sliding-window priority scheduler, hash LRU cache, and selective invalidation."""

from __future__ import annotations

import json
import math
import time
from typing import Iterator

from fastapi.testclient import TestClient
import pytest

from app.protocol import (
    HAND_SIM_PROTOCOL_VERSION,
    KeyContactInput,
    compute_key_contacts_hash,
)
from app.scheduler import (
    WindowedSimulationScheduler,
    merge_window_frames,
    partition_score_windows,
)
from app.server import app, get_scheduler, reset_simulator_cache
from app.simulator import MuJoCoHandSimulator


@pytest.fixture(autouse=True)
def _fresh_scheduler() -> Iterator[None]:
    reset_simulator_cache()
    yield
    reset_simulator_cache()


def _make_payload(
    contacts: list[dict],
    *,
    sample_rate_hz: float = 30.0,
    focus_sec: float | None = None,
    previous_contacts_hash: str | None = None,
    invalidated_phrase_ids: list[int] | None = None,
    session_id: str | None = None,
    focus_epoch: int | None = None,
    window_start_sec: float | None = None,
    window_end_sec: float | None = None,
) -> dict:
    parsed = [KeyContactInput.model_validate(item) for item in contacts]
    payload: dict = {
        "protocolVersion": HAND_SIM_PROTOCOL_VERSION,
        "contactsHash": compute_key_contacts_hash(parsed),
        "contacts": contacts,
        "sampleRateHz": sample_rate_hz,
    }
    if focus_sec is not None:
        payload["focusSec"] = focus_sec
    if previous_contacts_hash is not None:
        payload["previousContactsHash"] = previous_contacts_hash
    if invalidated_phrase_ids is not None:
        payload["invalidatedPhraseIds"] = invalidated_phrase_ids
    if session_id is not None:
        payload["sessionId"] = session_id
    if focus_epoch is not None:
        payload["focusEpoch"] = focus_epoch
    if window_start_sec is not None:
        payload["windowStartSec"] = window_start_sec
    if window_end_sec is not None:
        payload["windowEndSec"] = window_end_sec
    return payload


def _multi_phrase_long_contacts(lh_finger_p1: int = 3, rh_finger_p1: int = 3) -> list[dict]:
    """Build a 12-second 3-phrase dual-hand contact stream with clean phrase & hand separation."""
    return [
        # Phrase 0: [0.25, 2.0]
        {"hand": "LH", "finger": 5, "midi": 48, "startSec": 0.25, "endSec": 1.10, "phraseId": 0},
        {"hand": "LH", "finger": 1, "midi": 55, "startSec": 1.10, "endSec": 1.95, "phraseId": 0},
        {"hand": "RH", "finger": 1, "midi": 60, "startSec": 0.25, "endSec": 1.10, "phraseId": 0},
        {"hand": "RH", "finger": 5, "midi": 67, "startSec": 1.10, "endSec": 1.95, "phraseId": 0},
        # Phrase 1: [4.20, 6.20]
        {"hand": "LH", "finger": lh_finger_p1, "midi": 50, "startSec": 4.20, "endSec": 5.20, "phraseId": 1},
        {"hand": "LH", "finger": 2, "midi": 53, "startSec": 5.20, "endSec": 6.10, "phraseId": 1},
        {"hand": "RH", "finger": rh_finger_p1, "midi": 64, "startSec": 4.20, "endSec": 5.20, "phraseId": 1},
        {"hand": "RH", "finger": 4, "midi": 65, "startSec": 5.20, "endSec": 6.10, "phraseId": 1},
        # Phrase 2: [8.40, 11.40]
        {"hand": "LH", "finger": 4, "midi": 48, "startSec": 8.40, "endSec": 9.80, "phraseId": 2},
        {"hand": "LH", "finger": 1, "midi": 55, "startSec": 9.80, "endSec": 11.20, "phraseId": 2},
        {"hand": "RH", "finger": 2, "midi": 62, "startSec": 8.40, "endSec": 9.80, "phraseId": 2},
        {"hand": "RH", "finger": 5, "midi": 67, "startSec": 9.80, "endSec": 11.20, "phraseId": 2},
    ]


def test_priority_window_returns_fast_with_clean_preroll_and_completes_background() -> None:
    contacts = _multi_phrase_long_contacts()
    payload = _make_payload(contacts, sample_rate_hz=30.0, focus_sec=9.2, session_id="long-session")

    with TestClient(app) as client:
        t0 = time.perf_counter()
        res = client.post("/api/physics/simulate-window", json=payload)
        priority_elapsed = time.perf_counter() - t0
        assert res.status_code == 200
        body = res.json()

        assert body["contactsHash"] == payload["contactsHash"]
        assert body["totalWindows"] >= 11
        assert body["complete"] is False
        assert 9 in body["readyWindowIndices"]
        assert body["windowStartSec"] == pytest.approx(9.0, abs=1e-6)
        assert body["windowEndSec"] == pytest.approx(10.0, abs=1e-6)
        assert body["cacheStats"]["recomputedWindows"] == 1
        assert body["cacheStats"]["cacheHits"] == 0

        # Cold-started window near focusSec initializes cleanly above keys before next onset
        frames = body["frames"]
        assert len(frames) >= 20
        entry_frame = frames[0]
        assert entry_frame["timeSec"] == pytest.approx(9.0, abs=1e-4)
        for hand_key in ("LH", "RH"):
            for tip in entry_frame["hands"][hand_key]["tipPositionsMm"]:
                assert math.isfinite(tip[2])
                assert tip[2] >= -15.0

        # Pull incremental windows until all background windows are complete
        seen: set[int] = set(body["readyWindowIndices"])
        merged_count = len(frames)
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            pull = client.get(
                f"/api/physics/windows/{payload['contactsHash']}",
                params={"exclude": ",".join(str(i) for i in sorted(seen)), "waitMs": 200},
            )
            assert pull.status_code == 200
            pbody = pull.json()
            new_indices = set(pbody["readyWindowIndices"]) - seen
            seen.update(new_indices)
            merged_count += len(pbody["frames"])
            if pbody["complete"]:
                assert len(pbody["readyWindowIndices"]) == pbody["totalWindows"]
                break
        else:
            pytest.fail("Background streaming did not complete within deadline")

        assert len(seen) == body["totalWindows"]
        assert merged_count > len(frames)
        assert priority_elapsed < 2.0


def test_identical_hash_repeat_hits_cache_100_percent() -> None:
    contacts = _multi_phrase_long_contacts()[:4]
    payload = _make_payload(contacts, sample_rate_hz=30.0, focus_sec=0.5, session_id="repeat-session")

    with TestClient(app) as client:
        first = client.post("/api/physics/simulate-window", json=payload)
        assert first.status_code == 200
        scheduler = get_scheduler()
        assert scheduler.wait_for_complete(payload["contactsHash"], timeout_sec=10.0)

        second = client.post("/api/physics/simulate-window", json=payload)
        assert second.status_code == 200
        body2 = second.json()
        assert body2["complete"] is True
        assert body2["cacheStats"]["recomputedWindows"] == 0
        assert body2["cacheStats"]["cacheHits"] >= 1
        assert body2["frames"] == first.json()["frames"]

        stats = client.get("/api/physics/cache-stats").json()
        assert stats["cacheHits"] >= 1
        assert stats["cachedScores"] >= 1


def test_phrase_scoped_and_unaffected_hand_selective_invalidation() -> None:
    base_contacts = _multi_phrase_long_contacts(lh_finger_p1=3, rh_finger_p1=3)
    # Edit only RH finger inside Phrase 1 (window ~4..6s), keeping LH separated & Phrases 0/2 intact
    edited_contacts = _multi_phrase_long_contacts(lh_finger_p1=3, rh_finger_p1=2)

    base_payload = _make_payload(base_contacts, sample_rate_hz=30.0, focus_sec=0.5, session_id="anchor-s")
    edited_payload = _make_payload(
        edited_contacts,
        sample_rate_hz=30.0,
        focus_sec=4.5,
        previous_contacts_hash=base_payload["contactsHash"],
        invalidated_phrase_ids=[1],
        session_id="anchor-s",
    )

    with TestClient(app) as client:
        res_a = client.post("/api/physics/simulate-window", json=base_payload)
        assert res_a.status_code == 200
        scheduler = get_scheduler()
        assert scheduler.wait_for_complete(base_payload["contactsHash"], timeout_sec=20.0)

        full_a = client.get(f"/api/physics/windows/{base_payload['contactsHash']}").json()
        assert full_a["complete"] is True

        res_b = client.post("/api/physics/simulate-window", json=edited_payload)
        assert res_b.status_code == 200
        body_b = res_b.json()

        # Outside Phrase 1 + margin, Phrase 0 & Phrase 2 windows were reused cleanly from hashA
        assert body_b["cacheStats"]["cacheHits"] >= 4
        assert body_b["cacheStats"]["recomputedWindows"] == 1
        assert body_b["cacheStats"]["preservedHands"] >= 1

        assert scheduler.wait_for_complete(edited_payload["contactsHash"], timeout_sec=20.0)
        full_b = client.get(f"/api/physics/windows/{edited_payload['contactsHash']}").json()
        assert full_b["complete"] is True
        assert full_b["cacheStats"]["recomputedWindows"] < full_b["totalWindows"]
        assert full_b["cacheStats"]["preservedHands"] >= 1

        # Inside edited Phrase 1 window [4.0, 5.0], LH state matches hashA identically
        a_p1 = {
            round(fr["timeSec"], 4): fr
            for fr in full_a["frames"]
            if 4.0 <= fr["timeSec"] <= 5.0
        }
        b_p1 = {
            round(fr["timeSec"], 4): fr
            for fr in full_b["frames"]
            if 4.0 <= fr["timeSec"] <= 5.0
        }
        assert set(a_p1.keys()) == set(b_p1.keys())
        for t_key in a_p1:
            assert b_p1[t_key]["hands"]["LH"] == a_p1[t_key]["hands"]["LH"]


def test_close_coupled_hands_recompute_both_hands_without_unsafe_preservation() -> None:
    close_a = [
        {"hand": "LH", "finger": 1, "midi": 64, "startSec": 0.25, "endSec": 0.85, "phraseId": 0},
        {"hand": "RH", "finger": 2, "midi": 65, "startSec": 0.25, "endSec": 0.85, "phraseId": 0},
    ]
    close_b = [
        {"hand": "LH", "finger": 1, "midi": 64, "startSec": 0.25, "endSec": 0.85, "phraseId": 0},
        {"hand": "RH", "finger": 3, "midi": 65, "startSec": 0.25, "endSec": 0.85, "phraseId": 0},
    ]
    payload_a = _make_payload(close_a, sample_rate_hz=30.0, focus_sec=0.5, session_id="close")
    payload_b = _make_payload(
        close_b,
        sample_rate_hz=30.0,
        focus_sec=0.5,
        previous_contacts_hash=payload_a["contactsHash"],
        invalidated_phrase_ids=[0],
        session_id="close",
    )

    with TestClient(app) as client:
        assert client.post("/api/physics/simulate-window", json=payload_a).status_code == 200
        assert get_scheduler().wait_for_complete(payload_a["contactsHash"], timeout_sec=10.0)
        res_b = client.post("/api/physics/simulate-window", json=payload_b)
        assert res_b.status_code == 200
        assert res_b.json()["cacheStats"]["preservedHands"] == 0


def test_sequential_window_boundary_continuity_and_monotonic_timestamps() -> None:
    contacts = [
        KeyContactInput(hand="RH", finger=1, midi=60, startSec=0.40, endSec=0.95),
        KeyContactInput(hand="RH", finger=3, midi=64, startSec=0.95, endSec=1.50),
    ]
    sim = MuJoCoHandSimulator()
    scheduler = WindowedSimulationScheduler(sim, window_size_sec=1.0)
    try:
        req = {
            "protocolVersion": HAND_SIM_PROTOCOL_VERSION,
            "contactsHash": compute_key_contacts_hash(contacts),
            "contacts": [c.model_dump(exclude_none=True) for c in contacts],
            "sampleRateHz": 60.0,
            "windowStartSec": 0.0,
            "windowEndSec": 1.75,
        }
        from app.protocol import HandSimRequest

        parsed = HandSimRequest.model_validate(req)
        entry, _ = scheduler._get_or_create_entry(parsed)
        w0 = scheduler._compute_single_window(entry, 0)
        w1 = scheduler._compute_single_window(entry, 1)

        # Window 1 hot-chained off window 0 terminal qpos/qvel -> continuous boundary at t=1.0
        assert w1.was_cold is False
        end_0 = w0.frames[-1]
        start_1 = w1.frames[0]
        assert end_0.timeSec == pytest.approx(start_1.timeSec, abs=1e-6)
        max_angle_jump = max(
            abs(a - b) for a, b in zip(end_0.hands.RH.jointAngles, start_1.hands.RH.jointAngles)
        )
        assert max_angle_jump < 1e-4

        merged = merge_window_frames([w0, w1])
        for prev, nxt in zip(merged, merged[1:]):
            assert nxt.timeSec > prev.timeSec
    finally:
        scheduler.close()


def test_websocket_streaming_and_superseded_epoch_cancellation() -> None:
    contacts_1 = _multi_phrase_long_contacts()[:8]
    contacts_2 = _multi_phrase_long_contacts(rh_finger_p1=5)[:8]
    p1 = _make_payload(contacts_1, sample_rate_hz=20.0, focus_sec=0.5, session_id="ws-s", focus_epoch=1)
    p2 = _make_payload(
        contacts_2,
        sample_rate_hz=20.0,
        focus_sec=4.5,
        previous_contacts_hash=p1["contactsHash"],
        invalidated_phrase_ids=[1],
        session_id="ws-s",
        focus_epoch=2,
    )

    with TestClient(app) as client:
        with client.websocket_connect("/api/physics/ws") as ws:
            ws.send_text(json.dumps({"type": "stream", "request": p1}))
            first_msg = json.loads(ws.receive_text())
            assert first_msg["contactsHash"] == p1["contactsHash"]
            assert first_msg["focusEpoch"] == 1
            assert first_msg["complete"] is False

            # Supersede stream with newer anchor edit epoch 2
            ws.send_text(json.dumps({"type": "stream", "request": p2}))
            final_msg = None
            for _ in range(30):
                msg = json.loads(ws.receive_text())
                if msg["contactsHash"] == p2["contactsHash"] and msg.get("focusEpoch") == 2:
                    final_msg = msg
                    if msg["complete"]:
                        break
            assert final_msg is not None
            assert final_msg["complete"] is True
            assert len(final_msg["readyWindowIndices"]) == final_msg["totalWindows"]


def test_reused_windows_share_compressed_buffers_and_release_preserve_candidates() -> None:
    base_contacts = _multi_phrase_long_contacts(lh_finger_p1=3, rh_finger_p1=3)
    edited_contacts = _multi_phrase_long_contacts(lh_finger_p1=3, rh_finger_p1=2)

    base_payload = _make_payload(base_contacts, sample_rate_hz=20.0, focus_sec=0.5, session_id="mem-s")
    edited_payload = _make_payload(
        edited_contacts,
        sample_rate_hz=20.0,
        focus_sec=4.5,
        previous_contacts_hash=base_payload["contactsHash"],
        invalidated_phrase_ids=[1],
        session_id="mem-s",
    )

    from app.protocol import HandSimRequest

    sim = MuJoCoHandSimulator()
    scheduler = WindowedSimulationScheduler(sim)
    try:
        req1 = HandSimRequest.model_validate(base_payload)
        scheduler.simulate_priority_window(req1, schedule_background=True)
        assert scheduler.wait_for_complete(req1.contactsHash, timeout_sec=15.0)
        entry1 = scheduler._cache[(req1.contactsHash, 20.0)]

        req2 = HandSimRequest.model_validate(edited_payload)
        scheduler.simulate_priority_window(req2, schedule_background=True)
        assert scheduler.wait_for_complete(req2.contactsHash, timeout_sec=15.0)
        entry2 = scheduler._cache[(req2.contactsHash, 20.0)]

        assert len(entry2.reused_window_indices) >= 1
        for idx in entry2.reused_window_indices:
            assert entry2.windows[idx]._packed_frames is entry1.windows[idx]._packed_frames
        # Once all windows finish, preserve_candidates must not retain old CachedWindow objects.
        assert len(entry2.preserve_candidates) == 0
    finally:
        scheduler.close()


def test_websocket_stream_delivers_remaining_cached_windows_when_server_already_complete() -> None:
    contacts = _multi_phrase_long_contacts()
    payload = _make_payload(contacts, sample_rate_hz=20.0, focus_sec=0.2, session_id="ws-cached")

    with TestClient(app) as client:
        # Warm full cache first
        res = client.post("/api/physics/simulate-window", json=payload)
        assert res.status_code == 200
        assert get_scheduler().wait_for_complete(payload["contactsHash"], timeout_sec=20.0)

        # Now stream via WS starting from Window 0 only; WS must still push remaining cached windows
        ws_req = {**payload, "windowStartSec": 0.0, "windowEndSec": 1.0}
        with client.websocket_connect("/api/physics/ws") as ws:
            ws.send_json({"type": "stream", "request": ws_req})
            first = ws.receive_json()
            assert first["complete"] is True
            assert first["totalWindows"] > 1
            max_time = max(f["timeSec"] for f in first["frames"])
            assert max_time <= 1.05

            follow_up = ws.receive_json()
            assert len(follow_up["frames"]) > 0
            all_times = [f["timeSec"] for f in first["frames"]] + [f["timeSec"] for f in follow_up["frames"]]
            assert max(all_times) >= float(first["scoreEndSec"]) - 0.1
