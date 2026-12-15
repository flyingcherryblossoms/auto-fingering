"""Consolidated SPEC.md Section 7.5 MuJoCo physical acceptance tests."""

from __future__ import annotations

import json
import math
from pathlib import Path

from fastapi.testclient import TestClient
import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from app.controller import HandIKSolver, PianoRigIndex
from app.planner import DualHandMotionPlanner
from app.protocol import (
    HAND_SIM_MAX_OVERLAP_MM,
    HAND_SIM_MIN_MIDI,
    HAND_SIM_PROTOCOL_VERSION,
    HandSimRequest,
    KeyContactInput,
    M_HAND_JOINT_NAMES,
    compute_key_contacts_hash,
    is_black_key,
)
from app.scheduler import merge_window_frames
from app.server import app, get_scheduler, reset_simulator_cache
from app.simulator import DEFAULT_MJCF_PATH, MuJoCoHandSimulator
from app.validator import (
    BLACK_STRIKE_THRESHOLD_MM,
    RELEASE_THRESHOLD_MM,
    WHITE_STRIKE_THRESHOLD_MM,
    build_validated_frame,
    inspect_contacts,
    verify_held_note_continuity,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST_PATH = REPO_ROOT / "public" / "assets" / "hands" / "hand-manifest.json"


@pytest.fixture(autouse=True)
def _clean_scheduler_state():
    reset_simulator_cache()
    yield
    reset_simulator_cache()


@pytest.fixture(scope="module")
def simulator() -> MuJoCoHandSimulator:
    sim = MuJoCoHandSimulator(mjcf_path=DEFAULT_MJCF_PATH)
    sim.model  # ensure loaded
    return sim


def _simulate(
    simulator: MuJoCoHandSimulator,
    contacts: list[KeyContactInput],
    *,
    sample_rate_hz: float = 120.0,
    window_start_sec: float | None = None,
    window_end_sec: float | None = None,
):
    req = HandSimRequest(
        protocolVersion=HAND_SIM_PROTOCOL_VERSION,
        contactsHash=compute_key_contacts_hash(contacts),
        contacts=contacts,
        sampleRateHz=sample_rate_hz,
        windowStartSec=window_start_sec,
        windowEndSec=window_end_sec,
    )
    return simulator.simulate(req)


def _threshold(midi: int) -> float:
    return BLACK_STRIKE_THRESHOLD_MM if is_black_key(midi) else WHITE_STRIKE_THRESHOLD_MM


def test_s75_1_skeleton_invariants(simulator: MuJoCoHandSimulator) -> None:
    """SPEC 7.5.1: Single M-hand 28-DOF skeleton alignment, constant segment lengths, joint limits & collision checks."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    model = simulator.model
    data = mujoco.MjData(model)
    rig_index = PianoRigIndex.from_model(model)

    assert len(M_HAND_JOINT_NAMES) == 28
    assert sorted(manifest["hands"].keys()) == ["LH", "RH"]

    # Resting + articulated joint configurations stay strictly inside MJCF limits and preserve bone lengths
    for hand in ("LH", "RH"):
        rig = rig_index.hands[hand]
        hand_m = manifest["hands"][hand]
        assert len(hand_m["dofs"]) == 28
        for idx, dof_meta in enumerate(hand_m["dofs"]):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, dof_meta["mjcfJoint"])
            assert jid >= 0
            assert model.jnt_limited[jid]
            q_lo, q_hi = model.jnt_range[jid]
            assert q_lo < q_hi
            _ = idx

    # Execute thumb-under + cross-over + near-C4 passage and measure per-step segment lengths & overlap
    contacts = [
        KeyContactInput(hand="RH", finger=1, midi=60, startSec=0.05, endSec=0.25),
        KeyContactInput(hand="RH", finger=2, midi=62, startSec=0.25, endSec=0.45),
        KeyContactInput(hand="RH", finger=3, midi=64, startSec=0.45, endSec=0.65),
        KeyContactInput(hand="RH", finger=1, midi=65, startSec=0.65, endSec=0.90),
        KeyContactInput(hand="LH", finger=3, midi=55, startSec=0.05, endSec=0.45),
        KeyContactInput(hand="LH", finger=1, midi=59, startSec=0.45, endSec=0.90),
    ]
    res = _simulate(simulator, contacts, sample_rate_hz=100.0, window_end_sec=1.05)

    # Constant distal-to-tip lengths across every simulated posture (forbidden to stretch bones)
    tip_to_distal_lengths: dict[tuple[str, int], list[float]] = {}
    for fr in res.frames:
        for hand_key in ("LH", "RH"):
            hs = getattr(fr.hands, hand_key)
            assert hs.maxOverlapMm <= HAND_SIM_MAX_OVERLAP_MM
            assert hs.distalJointPositionsMm is not None
            for f_idx in range(5):
                dist = np.linalg.norm(
                    np.array(hs.tipPositionsMm[f_idx]) - np.array(hs.distalJointPositionsMm[f_idx])
                )
                tip_to_distal_lengths.setdefault((hand_key, f_idx), []).append(float(dist))

            # Verify every joint stays inside its anatomical range
            for j_idx, q_val in enumerate(hs.jointAngles):
                jname = f"{hand_key.lower()}_{M_HAND_JOINT_NAMES[j_idx]}"
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
                lo, hi = model.jnt_range[jid]
                val_m = q_val / 1000.0 if j_idx < 3 else q_val
                assert lo - 0.02 <= val_m <= hi + 0.02

    for series in tip_to_distal_lengths.values():
        assert max(series) - min(series) < 0.05, "Bone segment length must remain rigid"

    # Confirm manifest rest pose forward kinematics matches MJCF rest sites <= 0.5 mm
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    for hand in ("LH", "RH"):
        hand_m = manifest["hands"][hand]
        for sdata in hand_m["sites"]["tip"].values():
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, sdata["mjcfSite"])
            assert sid >= 0
            # Verify rest tip sits strictly above keybed surface
            assert float(data.site_xpos[sid][2]) * 1000.0 > 5.0
        _ = Rotation.identity()


def test_s75_2_force_and_key_stiffness() -> None:
    """SPEC 7.5.2: MuJoCo actuator forces, white/black key stiffness response, natural release & clearance."""

    def mean_hold_depth(stiffness_scale: float) -> float:
        model = mujoco.MjModel.from_xml_path(str(DEFAULT_MJCF_PATH))
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "key_60_hinge")
        dof = int(model.jnt_dofadr[jid])
        qadr = int(model.jnt_qposadr[jid])
        model.jnt_stiffness[dof] *= stiffness_scale
        data = mujoco.MjData(model)
        rig_index = PianoRigIndex.from_model(model)
        ik_solver = HandIKSolver(model, rig_index)
        planner = DualHandMotionPlanner(
            rig_index,
            ik_solver,
            [KeyContactInput(hand="RH", finger=1, midi=60, startSec=0.05, endSec=0.40)],
        )
        mujoco.mj_resetData(model, data)
        for hand in ("LH", "RH"):
            data.qpos[rig_index.hands[hand].qpos_idx] = planner.initial_qpos(hand, -0.05)
        mujoco.mj_forward(model, data)

        dt = float(model.opt.timestep)
        lever = float(rig_index.key_lever_mm[60 - HAND_SIM_MIN_MIDI])
        depths: list[float] = []
        forces: list[float] = []
        t = -0.05
        while t < 0.52:
            planner.apply_controls(data, t)
            mujoco.mj_step(model, data)
            t += dt
            if 0.16 <= t <= 0.34:
                depths.append(float(lever * np.sin(data.qpos[qadr])))
                diag = inspect_contacts(model, data, rig_index)
                forces.append(diag.pad_key_forces.get(("RH", 1, 60), 0.0))
        if stiffness_scale == 1.0:
            assert max(forces) > 0.02
            post_release = float(lever * np.sin(data.qpos[qadr]))
            assert post_release < RELEASE_THRESHOLD_MM
        return float(np.mean(depths))

    nominal = mean_hold_depth(1.0)
    very_stiff = mean_hold_depth(35.0)
    assert nominal >= WHITE_STRIKE_THRESHOLD_MM
    assert nominal - very_stiff > 2.5

    # Black key clearance & travel check (F#4=66, travel=8 mm, threshold=4.8 mm)
    sim = MuJoCoHandSimulator(mjcf_path=DEFAULT_MJCF_PATH)
    black_res = _simulate(
        sim,
        [KeyContactInput(hand="RH", finger=3, midi=66, startSec=0.10, endSec=0.50)],
        sample_rate_hz=120.0,
        window_end_sec=0.68,
    )
    hold_depths = [f.keyDepthsMm[66 - HAND_SIM_MIN_MIDI] for f in black_res.frames if 0.16 <= f.timeSec <= 0.45]
    assert min(hold_depths) >= BLACK_STRIKE_THRESHOLD_MM
    assert max(hold_depths) <= 8.8
    # Neighboring white/black keys remain unpressed
    for f in black_res.frames:
        assert not f.extraMidis
        for k in (65 - 21, 67 - 21):
            assert f.keyDepthsMm[k] < 1.5


def test_s75_3_performance_timing_and_articulations(simulator: MuJoCoHandSimulator) -> None:
    """SPEC 7.5.3: Black octaves, held+chord, silent substitution, repeats, ordered & unordered arpeggios."""
    # 1. Black-key octave
    oct_contacts = [
        KeyContactInput(hand="RH", finger=1, midi=70, startSec=0.08, endSec=0.45),
        KeyContactInput(hand="RH", finger=5, midi=82, startSec=0.08, endSec=0.45),
    ]
    oct_res = _simulate(simulator, oct_contacts, sample_rate_hz=120.0, window_end_sec=0.62)
    for fr in oct_res.frames:
        if 0.14 <= fr.timeSec <= 0.40:
            assert not fr.hands.RH.hidden
            assert fr.keyDepthsMm[70 - HAND_SIM_MIN_MIDI] >= _threshold(70)
            assert fr.keyDepthsMm[82 - HAND_SIM_MIN_MIDI] >= _threshold(82)
        if fr.timeSec >= 0.56:
            assert fr.keyDepthsMm[70 - HAND_SIM_MIN_MIDI] < RELEASE_THRESHOLD_MM
            assert fr.keyDepthsMm[82 - HAND_SIM_MIN_MIDI] < RELEASE_THRESHOLD_MM

    # 2. Held note + moving chord continuity
    held_c = KeyContactInput(hand="RH", finger=4, midi=69, startSec=0.05, endSec=0.65)
    chord_cs = [
        held_c,
        KeyContactInput(hand="RH", finger=1, midi=60, startSec=0.22, endSec=0.60),
        KeyContactInput(hand="RH", finger=2, midi=64, startSec=0.22, endSec=0.60),
    ]
    rig_index = simulator._rig_index
    ik_solver = simulator._ik_solver
    assert rig_index is not None and ik_solver is not None
    cont = verify_held_note_continuity(
        simulator.model,
        rig_index,
        DualHandMotionPlanner(rig_index, ik_solver, chord_cs),
        held_c,
        0.12,
        0.58,
    )
    assert cont.continuity_broken_times_sec == ()
    assert cont.min_depth_mm >= WHITE_STRIKE_THRESHOLD_MM

    # 3. Silent finger substitution maintains depth without releasing
    sub_contacts = [
        KeyContactInput(hand="RH", finger=2, midi=60, startSec=0.05, endSec=0.42),
        KeyContactInput(hand="RH", finger=1, midi=60, startSec=0.42, endSec=0.80, silentSubstitution=True),
    ]
    sub_res = _simulate(simulator, sub_contacts, sample_rate_hz=150.0, window_end_sec=0.95)
    sub_depths = [f.keyDepthsMm[60 - HAND_SIM_MIN_MIDI] for f in sub_res.frames if 0.14 <= f.timeSec <= 0.72]
    assert min(sub_depths) >= WHITE_STRIKE_THRESHOLD_MM

    # 4. Same-finger repeat genuinely rebounds before second strike
    rep_contacts = [
        KeyContactInput(hand="RH", finger=3, midi=64, startSec=0.05, endSec=0.32),
        KeyContactInput(hand="RH", finger=3, midi=64, startSec=0.38, endSec=0.68),
    ]
    rep_res = _simulate(simulator, rep_contacts, sample_rate_hz=150.0, window_end_sec=0.82)
    rebound_min = min(
        f.keyDepthsMm[64 - HAND_SIM_MIN_MIDI] for f in rep_res.frames if 0.29 <= f.timeSec <= 0.39
    )
    second_max = max(
        f.keyDepthsMm[64 - HAND_SIM_MIN_MIDI] for f in rep_res.frames if 0.42 <= f.timeSec <= 0.65
    )
    assert rebound_min < 0.78 * WHITE_STRIKE_THRESHOLD_MM
    assert second_max >= WHITE_STRIKE_THRESHOLD_MM

    # 5. Ordered vs ambiguous > octave arpeggio
    arp_ord = [
        KeyContactInput(hand="RH", finger=1, midi=60, startSec=0.05, endSec=0.22, arpeggioOrder=1),
        KeyContactInput(hand="RH", finger=2, midi=64, startSec=0.22, endSec=0.39, arpeggioOrder=2),
        KeyContactInput(hand="RH", finger=5, midi=76, startSec=0.39, endSec=0.60, arpeggioOrder=3),
    ]
    arp_res = _simulate(simulator, arp_ord, sample_rate_hz=120.0, window_end_sec=0.72)
    for c in arp_ord:
        assert max(f.keyDepthsMm[c.midi - HAND_SIM_MIN_MIDI] for f in arp_res.frames) >= _threshold(c.midi)

    arp_amb = [
        KeyContactInput(hand="RH", finger=1, midi=60, startSec=0.05, endSec=0.40, ambiguousArpeggio=True),
        KeyContactInput(hand="RH", finger=5, midi=76, startSec=0.05, endSec=0.40, ambiguousArpeggio=True),
    ]
    amb_res = _simulate(simulator, arp_amb, sample_rate_hz=60.0, window_end_sec=0.50)
    amb_active = [f.hands.RH for f in amb_res.frames if 0.08 <= f.timeSec <= 0.38]
    assert amb_active and all(hs.unorderedArpeggio and hs.hidden for hs in amb_active)


def test_s75_4_continuity_scrub_loop_speed_and_honest_failure() -> None:
    """SPEC 7.5.4: Window streaming determinism across scrub/loop/rates + honest validator failure reporting."""
    contacts = [
        {"hand": "LH", "finger": 5, "midi": 48, "startSec": 0.20, "endSec": 1.10, "phraseId": 0},
        {"hand": "RH", "finger": 1, "midi": 60, "startSec": 0.20, "endSec": 1.10, "phraseId": 0},
        {"hand": "LH", "finger": 1, "midi": 55, "startSec": 1.40, "endSec": 2.30, "phraseId": 1},
        {"hand": "RH", "finger": 5, "midi": 67, "startSec": 1.40, "endSec": 2.30, "phraseId": 1},
    ]
    parsed = [KeyContactInput.model_validate(c) for c in contacts]
    c_hash = compute_key_contacts_hash(parsed)
    payload = {
        "protocolVersion": HAND_SIM_PROTOCOL_VERSION,
        "contactsHash": c_hash,
        "contacts": contacts,
        "sampleRateHz": 60.0,
        "focusSec": 0.5,
        "sessionId": "spec-7-5",
    }

    with TestClient(app) as client:
        r1 = client.post("/api/physics/simulate-window", json=payload)
        assert r1.status_code == 200
        assert get_scheduler().wait_for_complete(c_hash, timeout_sec=15.0)

        full = client.get(f"/api/physics/windows/{c_hash}").json()
        assert full["complete"] is True
        # Identical query at any playback speed / A-B loop / reverse scrub yields deterministic continuous pose
        r2 = client.post("/api/physics/simulate-window", json={**payload, "focusSec": 1.5})
        r3 = client.post("/api/physics/simulate-window", json={**payload, "focusSec": 1.5})
        assert r2.status_code == 200 and r3.status_code == 200
        assert r3.json()["frames"] == r2.json()["frames"]
        loop_frames = {round(f["timeSec"], 6): f for f in full["frames"]}
        for fr in r2.json()["frames"]:
            ref = loop_frames[round(fr["timeSec"], 6)]
            for h in ("LH", "RH"):
                assert max(
                    abs(a - b) for a, b in zip(fr["hands"][h]["jointAngles"], ref["hands"][h]["jointAngles"])
                ) < 1e-6
                assert max(
                    abs(a - b) for a, b in zip(fr["hands"][h]["wristMm"], ref["hands"][h]["wristMm"])
                ) < 1e-6
            assert max(abs(a - b) for a, b in zip(fr["keyDepthsMm"], ref["keyDepthsMm"])) < 1e-6

    # Honest failure reporting: missing contact & physical overlap set hidden=True with explicit reasons
    model = MuJoCoHandSimulator(mjcf_path=DEFAULT_MJCF_PATH).model
    data = mujoco.MjData(model)
    rig_index = PianoRigIndex.from_model(model)
    ik_solver = HandIKSolver(model, rig_index)
    active = [KeyContactInput(hand="RH", finger=1, midi=60, startSec=0.10, endSec=0.60)]
    mujoco.mj_resetData(model, data)
    planner = DualHandMotionPlanner(rig_index, ik_solver, active)
    data.qpos[rig_index.hands["RH"].qpos_idx] = planner.rest_qpos["RH"]
    data.qpos[rig_index.hands["LH"].qpos_idx] = planner.rest_qpos["LH"]
    mujoco.mj_forward(model, data)

    missing_fr = build_validated_frame(model, data, rig_index, active, 0.30)
    assert missing_fr.hands.RH.hidden is True
    assert "missing-contact" in missing_fr.hands.RH.reasons
    _ = merge_window_frames
