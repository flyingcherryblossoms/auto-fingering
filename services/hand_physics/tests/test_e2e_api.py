"""End-to-end API, MuJoCo physics simulation, and Vite HTTPS proxy tests."""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import socket
import ssl
import subprocess
import sys
import tempfile
import textwrap
import time
from typing import Iterator

from fastapi.testclient import TestClient
import httpx
import mujoco
import pytest
from websockets.sync.client import connect as ws_connect

from app.protocol import (
    HAND_SIM_KEY_COUNT,
    HAND_SIM_MIN_MIDI,
    HAND_SIM_PROTOCOL_VERSION,
    M_HAND_JOINT_NAMES,
    KeyContactInput,
    compute_key_contacts_hash,
    is_black_key,
)
from app.server import app, reset_simulator_cache

REPO_ROOT = Path(__file__).resolve().parents[3]
_VENV_PYTHON = REPO_ROOT / ".venv-physics" / "bin" / "python"
PYTHON_BIN = _VENV_PYTHON if _VENV_PYTHON.exists() else Path(sys.executable)
MJCF_PATH = REPO_ROOT / "services" / "hand_physics" / "assets" / "piano_hands_m.xml"
CERTS_DIR = REPO_ROOT / ".certs"


def _free_ports(count: int) -> tuple[int, ...]:
    sockets: list[socket.socket] = []
    try:
        for _ in range(count):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind(("127.0.0.1", 0))
            sockets.append(sock)
        return tuple(int(sock.getsockname()[1]) for sock in sockets)
    finally:
        for sock in sockets:
            sock.close()


def _make_payload(
    contacts: list[dict],
    *,
    sample_rate_hz: float = 60.0,
    window_start_sec: float | None = None,
    window_end_sec: float | None = None,
    hand_span_profile: str | None = None,
) -> dict:
    parsed = [KeyContactInput.model_validate(item) for item in contacts]
    payload: dict = {
        "protocolVersion": HAND_SIM_PROTOCOL_VERSION,
        "contactsHash": compute_key_contacts_hash(parsed),
        "contacts": contacts,
        "sampleRateHz": sample_rate_hz,
    }
    if window_start_sec is not None:
        payload["windowStartSec"] = window_start_sec
    if window_end_sec is not None:
        payload["windowEndSec"] = window_end_sec
    if hand_span_profile is not None:
        payload["handSpanProfile"] = hand_span_profile
    return payload


def _assert_finite_tree(value: object, context: str = "root") -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        assert math.isfinite(float(value)), f"Non-finite number at {context}: {value}"
        return
    if isinstance(value, list):
        for idx, item in enumerate(value):
            _assert_finite_tree(item, f"{context}[{idx}]")
        return
    if isinstance(value, dict):
        for k, v in value.items():
            assert v is not None, f"Unexpected null optional field at {context}.{k}"
            _assert_finite_tree(v, f"{context}.{k}")


def _assert_response_schema(body: dict, expected_hash: str) -> None:
    assert body["protocolVersion"] == HAND_SIM_PROTOCOL_VERSION
    assert body["contactsHash"] == expected_hash
    assert body["handModel"] == "M"
    assert body["complete"] is True
    assert body["windowEndSec"] >= body["windowStartSec"]
    assert body["sampleRateHz"] > 0
    frames = body["frames"]
    assert len(frames) >= 2

    prev_t = -math.inf
    for idx, frame in enumerate(frames):
        _assert_finite_tree(frame, f"frames[{idx}]")
        assert frame["timeSec"] > prev_t
        prev_t = frame["timeSec"]
        depths = frame["keyDepthsMm"]
        assert len(depths) == HAND_SIM_KEY_COUNT
        for hand_key in ("LH", "RH"):
            hand = frame["hands"][hand_key]
            assert len(hand["jointAngles"]) == len(M_HAND_JOINT_NAMES) == 28
            assert len(hand["tipPositionsMm"]) == 5
            assert len(hand["distalJointPositionsMm"]) == 5
            assert len(hand["wristMm"]) == 3
            assert isinstance(hand["hidden"], bool)
            assert isinstance(hand["timingDeviation"], bool)
            assert isinstance(hand["unorderedArpeggio"], bool)
            assert isinstance(hand["reasons"], list)
            assert hand["maxOverlapMm"] >= 0.0


def _assert_physical_key_behavior(
    body: dict,
    contacts: list[dict],
    *,
    attack_margin_sec: float = 0.04,
    release_margin_sec: float = 0.12,
    allowed_non_target_max_mm: float = 1.0,
) -> None:
    frames = body["frames"]
    target_midis = {int(c["midi"]) for c in contacts}

    for contact in contacts:
        midi = int(contact["midi"])
        hand = str(contact["hand"])
        start_sec = float(contact["startSec"])
        end_sec = float(contact["endSec"])
        threshold_mm = 4.8 if is_black_key(midi) else 6.0

        hold_frames = [
            fr for fr in frames if start_sec + attack_margin_sec <= fr["timeSec"] < end_sec
        ]
        assert hold_frames, f"Expected sampled hold frames for midi={midi}"
        hold_depths = [fr["keyDepthsMm"][midi - HAND_SIM_MIN_MIDI] for fr in hold_frames]
        assert min(hold_depths) >= threshold_mm, (
            f"{hand} f{contact['finger']} midi={midi} hold depth dropped to {min(hold_depths):.2f}mm "
            f"(< {threshold_mm}mm)"
        )
        for fr in hold_frames:
            hs = fr["hands"][hand]
            assert not hs["hidden"], (
                f"{hand} unexpectedly hidden at t={fr['timeSec']:.3f}s: reasons={hs['reasons']}"
            )
            assert not hs["timingDeviation"], (
                f"{hand} timingDeviation at t={fr['timeSec']:.3f}s"
            )

        release_frames = [fr for fr in frames if fr["timeSec"] >= end_sec + release_margin_sec]
        assert release_frames, f"Expected sampled post-release frames for midi={midi}"
        max_after_mm = max(fr["keyDepthsMm"][midi - HAND_SIM_MIN_MIDI] for fr in release_frames)
        assert max_after_mm < 1.0, (
            f"{hand} midi={midi} failed to release cleanly after {end_sec}s: {max_after_mm:.2f}mm"
        )

    for fr in frames:
        for idx, depth in enumerate(fr["keyDepthsMm"]):
            midi = HAND_SIM_MIN_MIDI + idx
            if midi not in target_midis:
                assert depth < allowed_non_target_max_mm, (
                    f"Non-target midi={midi} disturbed to {depth:.2f}mm at t={fr['timeSec']:.3f}s"
                )


def _wait_http_status(url: str, timeout_sec: float = 15.0) -> httpx.Response:
    deadline = time.monotonic() + timeout_sec
    last_exc: Exception | None = None
    while time.monotonic() < deadline:
        try:
            resp = httpx.get(url, verify=False, timeout=2.0)
            return resp
        except Exception as exc:
            last_exc = exc
            time.sleep(0.1)
    raise AssertionError(f"Timed out waiting for {url}: {last_exc}")


@contextmanager
def _running_uvicorn(port: int) -> Iterator[subprocess.Popen[str]]:
    env = {
        **os.environ,
        "HAND_PHYSICS_HOST": "127.0.0.1",
        "HAND_PHYSICS_PORT": str(port),
    }
    proc = subprocess.Popen(
        [
            str(PYTHON_BIN),
            "-m",
            "uvicorn",
            "app.server:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(REPO_ROOT / "services" / "hand_physics"),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                output = proc.stdout.read() if proc.stdout else ""
                raise AssertionError(f"uvicorn exited prematurely ({proc.returncode}): {output}")
            try:
                res = httpx.get(f"http://127.0.0.1:{port}/api/physics/health", timeout=1.0)
                if res.status_code == 200:
                    break
            except Exception:
                time.sleep(0.1)
        else:
            raise AssertionError(f"Timed out waiting for uvicorn on 127.0.0.1:{port}")
        yield proc
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


@contextmanager
def _running_vite_proxy(
    mode: str, backend_port: int, vite_port: int
) -> Iterator[subprocess.Popen[str]]:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        dist_dir = tmp_path / "dist"
        dist_dir.mkdir()
        (dist_dir / "index.html").write_text("<!doctype html><html><body>proxy-test</body></html>")

        if mode == "dev":
            script = textwrap.dedent(
                f"""
                import {{ createServer }} from "vite";
                const server = await createServer({{
                  configFile: {json.dumps(str(REPO_ROOT / "vite.config.ts"))},
                  server: {{ host: "127.0.0.1", port: {vite_port}, strictPort: true, open: false }},
                }});
                await server.listen();
                console.log("VITE_READY");
                for (const sig of ["SIGTERM", "SIGINT"]) {{
                  process.on(sig, async () => {{
                    await server.close();
                    process.exit(0);
                  }});
                }}
                """
            ).strip()
        elif mode == "preview":
            script = textwrap.dedent(
                f"""
                import {{ preview }} from "vite";
                const server = await preview({{
                  configFile: {json.dumps(str(REPO_ROOT / "vite.config.ts"))},
                  build: {{ outDir: {json.dumps(str(dist_dir))} }},
                  preview: {{ host: "127.0.0.1", port: {vite_port}, strictPort: true, open: false }},
                }});
                console.log("VITE_READY");
                for (const sig of ["SIGTERM", "SIGINT"]) {{
                  process.on(sig, () => {{
                    server.httpServer.close(() => process.exit(0));
                  }});
                }}
                """
            ).strip()
        else:
            raise ValueError(f"Unsupported Vite mode: {mode}")

        env = {
            **os.environ,
            "PHYSICS_BACKEND_URL": f"http://127.0.0.1:{backend_port}",
        }
        proc = subprocess.Popen(
            ["node", "--input-type=module", "-e", script],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        logs: list[str] = []
        try:
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline:
                if proc.stdout is not None:
                    line = proc.stdout.readline()
                    if line:
                        logs.append(line)
                        if "VITE_READY" in line:
                            break
                if proc.poll() is not None:
                    rest = proc.stdout.read() if proc.stdout else ""
                    raise AssertionError(
                        f"Vite {mode} exited early ({proc.returncode}): {''.join(logs)}{rest}"
                    )
                time.sleep(0.05)
            else:
                raise AssertionError(f"Timed out waiting for Vite {mode} readiness: {''.join(logs)}")
            yield proc
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    reset_simulator_cache()
    with TestClient(app) as test_client:
        yield test_client


def test_health_and_schema_compliance(client: TestClient) -> None:
    health_res = client.get("/api/physics/health")
    assert health_res.status_code == 200
    assert health_res.json() == {
        "status": "ok",
        "protocolVersion": HAND_SIM_PROTOCOL_VERSION,
        "handModel": "M",
        "mujocoVersion": str(mujoco.__version__),
        "modelLoaded": True,
    }

    contacts = [
        {"hand": "RH", "finger": 1, "midi": 60, "startSec": 0.25, "endSec": 0.65},
    ]
    payload = _make_payload(contacts, sample_rate_hz=60.0)
    sim_res = client.post("/api/physics/simulate", json=payload)
    assert sim_res.status_code == 200
    body = sim_res.json()
    _assert_response_schema(body, payload["contactsHash"])

    # Empty contacts remain finite and non-hidden at resting posture
    empty_payload = _make_payload([], window_start_sec=0.0, window_end_sec=0.2)
    empty_res = client.post("/api/physics/simulate", json=empty_payload)
    assert empty_res.status_code == 200
    empty_body = empty_res.json()
    _assert_response_schema(empty_body, empty_payload["contactsHash"])
    for fr in empty_body["frames"]:
        assert all(d < 0.5 for d in fr["keyDepthsMm"])
        assert not fr["hands"]["LH"]["hidden"]
        assert not fr["hands"]["RH"]["hidden"]

    # Preset S/L handSpanProfile requests map cleanly to the canonical M simulation model
    for preset in ("S", "L"):
        preset_payload = _make_payload(contacts, hand_span_profile=preset)
        preset_res = client.post("/api/physics/simulate", json=preset_payload)
        assert preset_res.status_code == 200
        _assert_response_schema(preset_res.json(), preset_payload["contactsHash"])

    # Invalid protocolVersion and invalid time range fail validation with 422
    bad_ver = {**payload, "protocolVersion": 2}
    assert client.post("/api/physics/simulate", json=bad_ver).status_code == 422
    bad_time = {
        **payload,
        "contacts": [{"hand": "RH", "finger": 1, "midi": 60, "startSec": 0.8, "endSec": 0.4}],
    }
    assert client.post("/api/physics/simulate", json=bad_time).status_code == 422

    # Unordered ambiguous arpeggio flags are preserved honestly
    ambig_contacts = [
        {
            "hand": "RH",
            "finger": 3,
            "midi": 64,
            "startSec": 0.2,
            "endSec": 0.6,
            "ambiguousArpeggio": True,
        }
    ]
    ambig_payload = _make_payload(ambig_contacts)
    ambig_body = client.post("/api/physics/simulate", json=ambig_payload).json()
    mid_frame = next(fr for fr in ambig_body["frames"] if 0.3 <= fr["timeSec"] <= 0.5)
    assert mid_frame["hands"]["RH"]["unorderedArpeggio"] is True
    assert mid_frame["hands"]["RH"]["hidden"] is True
    assert "unordered-arpeggio" in mid_frame["hands"]["RH"]["reasons"]


@pytest.mark.parametrize(
    ("label", "contacts"),
    [
        ("lh_white_c3", [{"hand": "LH", "finger": 3, "midi": 48, "startSec": 0.25, "endSec": 0.65}]),
        ("rh_white_c4", [{"hand": "RH", "finger": 1, "midi": 60, "startSec": 0.25, "endSec": 0.65}]),
        ("rh_white_e4", [{"hand": "RH", "finger": 3, "midi": 64, "startSec": 0.25, "endSec": 0.65}]),
        ("rh_black_fs4", [{"hand": "RH", "finger": 3, "midi": 66, "startSec": 0.25, "endSec": 0.65}]),
        ("rh_black_bb4", [{"hand": "RH", "finger": 4, "midi": 70, "startSec": 0.25, "endSec": 0.65}]),
        ("lh_black_bb3", [{"hand": "LH", "finger": 2, "midi": 58, "startSec": 0.25, "endSec": 0.65}]),
    ],
)
def test_single_note_white_and_black_key_press_and_release(
    client: TestClient, label: str, contacts: list[dict]
) -> None:
    _ = label
    payload = _make_payload(contacts)
    res = client.post("/api/physics/simulate", json=payload)
    assert res.status_code == 200
    body = res.json()
    _assert_response_schema(body, payload["contactsHash"])
    _assert_physical_key_behavior(body, contacts)


@pytest.mark.parametrize(
    ("label", "contacts"),
    [
        (
            "rh_c4_e4_g4_135",
            [
                {"hand": "RH", "finger": 1, "midi": 60, "startSec": 0.25, "endSec": 0.75},
                {"hand": "RH", "finger": 3, "midi": 64, "startSec": 0.25, "endSec": 0.75},
                {"hand": "RH", "finger": 5, "midi": 67, "startSec": 0.25, "endSec": 0.75},
            ],
        ),
        (
            "rh_c4_e4_g4_124",
            [
                {"hand": "RH", "finger": 1, "midi": 60, "startSec": 0.25, "endSec": 0.75},
                {"hand": "RH", "finger": 2, "midi": 64, "startSec": 0.25, "endSec": 0.75},
                {"hand": "RH", "finger": 4, "midi": 67, "startSec": 0.25, "endSec": 0.75},
            ],
        ),
        (
            "rh_d4_fs4_a4_135",
            [
                {"hand": "RH", "finger": 1, "midi": 62, "startSec": 0.25, "endSec": 0.75},
                {"hand": "RH", "finger": 3, "midi": 66, "startSec": 0.25, "endSec": 0.75},
                {"hand": "RH", "finger": 5, "midi": 69, "startSec": 0.25, "endSec": 0.75},
            ],
        ),
        (
            "lh_bb3_d4_f4_421",
            [
                {"hand": "LH", "finger": 4, "midi": 58, "startSec": 0.25, "endSec": 0.75},
                {"hand": "LH", "finger": 2, "midi": 62, "startSec": 0.25, "endSec": 0.75},
                {"hand": "LH", "finger": 1, "midi": 65, "startSec": 0.25, "endSec": 0.75},
            ],
        ),
        (
            "dual_lh_c3_rh_c4_e4_g4",
            [
                {"hand": "LH", "finger": 3, "midi": 48, "startSec": 0.25, "endSec": 0.75},
                {"hand": "RH", "finger": 1, "midi": 60, "startSec": 0.25, "endSec": 0.75},
                {"hand": "RH", "finger": 3, "midi": 64, "startSec": 0.25, "endSec": 0.75},
                {"hand": "RH", "finger": 5, "midi": 67, "startSec": 0.25, "endSec": 0.75},
            ],
        ),
    ],
)
def test_three_note_chords_and_dual_hand_depression(
    client: TestClient, label: str, contacts: list[dict]
) -> None:
    _ = label
    payload = _make_payload(contacts)
    res = client.post("/api/physics/simulate", json=payload)
    assert res.status_code == 200
    body = res.json()
    _assert_response_schema(body, payload["contactsHash"])
    _assert_physical_key_behavior(body, contacts)


def test_sequential_legato_and_octave_jump(client: TestClient) -> None:
    legato_contacts = [
        {"hand": "RH", "finger": 1, "midi": 60, "startSec": 0.25, "endSec": 0.50},
        {"hand": "RH", "finger": 2, "midi": 62, "startSec": 0.50, "endSec": 0.75},
        {"hand": "RH", "finger": 3, "midi": 64, "startSec": 0.75, "endSec": 1.00},
        {"hand": "RH", "finger": 4, "midi": 65, "startSec": 1.00, "endSec": 1.25},
        {"hand": "RH", "finger": 5, "midi": 67, "startSec": 1.25, "endSec": 1.50},
    ]
    legato_payload = _make_payload(legato_contacts)
    legato_body = client.post("/api/physics/simulate", json=legato_payload).json()
    _assert_response_schema(legato_body, legato_payload["contactsHash"])
    _assert_physical_key_behavior(
        legato_body,
        legato_contacts,
        # Black key strike threshold is 4.8 mm; ensure neighboring keys stay well below strike trigger.
        allowed_non_target_max_mm=4.8,
    )

    jump_contacts = [
        {"hand": "RH", "finger": 1, "midi": 60, "startSec": 0.25, "endSec": 0.55},
        {"hand": "RH", "finger": 1, "midi": 72, "startSec": 0.65, "endSec": 0.95},
    ]
    jump_payload = _make_payload(jump_contacts)
    jump_body = client.post("/api/physics/simulate", json=jump_payload).json()
    _assert_response_schema(jump_body, jump_payload["contactsHash"])
    _assert_physical_key_behavior(jump_body, jump_contacts)


@pytest.mark.parametrize("vite_mode", ["dev", "preview"])
def test_vite_https_proxy_http_websocket_and_offline_503(vite_mode: str) -> None:
    assert MJCF_PATH.exists(), f"Missing MJCF at {MJCF_PATH}"
    backend_port, vite_port = _free_ports(2)
    base_url = f"https://127.0.0.1:{vite_port}"
    ws_url = f"wss://127.0.0.1:{vite_port}/api/physics/ws"
    expected_503 = {"status": "unavailable", "detail": "Physics backend unreachable"}

    contacts = [
        {"hand": "RH", "finger": 1, "midi": 60, "startSec": 0.25, "endSec": 0.70},
        {"hand": "RH", "finger": 3, "midi": 64, "startSec": 0.25, "endSec": 0.70},
        {"hand": "RH", "finger": 5, "midi": 67, "startSec": 0.25, "endSec": 0.70},
    ]
    sim_payload = _make_payload(contacts)

    tls_ctx = ssl._create_unverified_context()

    with _running_vite_proxy(vite_mode, backend_port, vite_port):
        # 1. Backend offline -> clean 503 JSON without crashing Vite
        offline_health = _wait_http_status(f"{base_url}/api/physics/health")
        assert offline_health.status_code == 503
        assert offline_health.json() == expected_503

        offline_sim = httpx.post(
            f"{base_url}/api/physics/simulate", json=sim_payload, verify=False, timeout=5.0
        )
        assert offline_sim.status_code == 503
        assert offline_sim.json() == expected_503

        # Static/root HTTP serving must still work after upstream failures
        root_res = httpx.get(f"{base_url}/", verify=False, timeout=5.0)
        assert root_res.status_code == 200

        # 2. Start real uvicorn MuJoCo backend -> HTTP/1.1, HTTP/2, and WS proxy forward cleanly
        with _running_uvicorn(backend_port):
            online_health = httpx.get(
                f"{base_url}/api/physics/health", verify=False, timeout=5.0
            )
            assert online_health.status_code == 200
            assert online_health.json()["status"] == "ok"
            assert online_health.json()["handModel"] == "M"

            online_sim = httpx.post(
                f"{base_url}/api/physics/simulate", json=sim_payload, verify=False, timeout=30.0
            )
            assert online_sim.status_code == 200
            sim_body = online_sim.json()
            _assert_response_schema(sim_body, sim_payload["contactsHash"])
            _assert_physical_key_behavior(sim_body, contacts)

            # Verify HTTP/2 over HTTPS (Vite's createSecureServer mode) via built-in Node http2
            h2_script = textwrap.dedent(
                f"""
                import http2 from "node:http2";
                const c = http2.connect({json.dumps(base_url)}, {{ rejectUnauthorized: false }});
                const req = c.request({{ ":path": "/api/physics/health", ":method": "GET" }});
                let data = "";
                req.on("response", (headers) => {{
                  if (headers[":status"] !== 200) process.exit(2);
                }});
                req.setEncoding("utf8");
                req.on("data", (chunk) => {{ data += chunk; }});
                req.on("end", () => {{ console.log(data); c.close(); }});
                req.end();
                """
            ).strip()
            h2_proc = subprocess.run(
                ["node", "--input-type=module", "-e", h2_script],
                cwd=str(REPO_ROOT),
                check=True,
                capture_output=True,
                text=True,
                timeout=10.0,
            )
            h2_body = json.loads(h2_proc.stdout)
            assert h2_body["status"] == "ok"
            assert h2_body["handModel"] == "M"

            # Verify WebSocket upgrade forwarding
            with ws_connect(ws_url, ssl=tls_ctx) as ws:
                ws.send(json.dumps({"type": "health"}))
                ws_health = json.loads(ws.recv(timeout=5.0))
                assert ws_health["type"] == "health"
                assert ws_health["status"] == "ok"
                assert ws_health["protocolVersion"] == HAND_SIM_PROTOCOL_VERSION

                ws.send(json.dumps({"request": sim_payload}))
                ws_sim = json.loads(ws.recv(timeout=30.0))
                _assert_response_schema(ws_sim, sim_payload["contactsHash"])

        # 3. Backend stopped again -> clean 503 recovery
        post_stop_health = httpx.get(f"{base_url}/api/physics/health", verify=False, timeout=5.0)
        assert post_stop_health.status_code == 503
        assert post_stop_health.json() == expected_503
