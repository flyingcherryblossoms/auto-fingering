"""Ticket 04 verification tests for piano biomechanics, held continuity, and honest MuJoCo validation."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from app.controller import HandIKSolver, PianoRigIndex
from app.planner import DualHandMotionPlanner
from app.protocol import (
    HAND_SIM_MAX_OVERLAP_MM,
    HAND_SIM_MIN_MIDI,
    HAND_SIM_PROTOCOL_VERSION,
    HandSimRequest,
    KeyContactInput,
    M_HAND_JOINT_NAMES,
)
from app.simulator import DEFAULT_MJCF_PATH, MuJoCoHandSimulator
from app.validator import (
    ATTACK_TRANSIENT_SEC,
    BLACK_STRIKE_THRESHOLD_MM,
    MIN_CONTACT_FORCE_N,
    WHITE_STRIKE_THRESHOLD_MM,
    build_validated_frame,
    inspect_contacts,
    verify_held_note_continuity,
)


@pytest.fixture(scope="module")
def simulator() -> MuJoCoHandSimulator:
    return MuJoCoHandSimulator(mjcf_path=DEFAULT_MJCF_PATH)


def _run_stiffness_probe(stiffness_scale: float) -> float:
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_MJCF_PATH))
    c4_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "key_60_hinge")
    c4_dof = int(model.jnt_dofadr[c4_jid])
    model.jnt_stiffness[c4_dof] *= stiffness_scale
    data = mujoco.MjData(model)
    rig_index = PianoRigIndex.from_model(model)
    ik_solver = HandIKSolver(model, rig_index)
    contacts = [KeyContactInput(hand="RH", midi=60, finger=1, startSec=0.05, endSec=0.35)]
    planner = DualHandMotionPlanner(rig_index, ik_solver, contacts)

    mujoco.mj_resetData(model, data)
    for hand in ("LH", "RH"):
        data.qpos[rig_index.hands[hand].qpos_idx] = planner.initial_qpos(hand, -0.05)
    mujoco.mj_forward(model, data)

    dt = float(model.opt.timestep)
    t = -0.05
    depths: list[float] = []
    c4_qadr = int(model.jnt_qposadr[c4_jid])
    lever = float(rig_index.key_lever_mm[60 - HAND_SIM_MIN_MIDI])
    while t < 0.25:
        planner.apply_controls(data, t)
        mujoco.mj_step(model, data)
        t += dt
        if 0.14 <= t <= 0.24:
            depths.append(float(lever * np.sin(data.qpos[c4_qadr])))
    return float(np.mean(depths))


def test_stiffness_sensitivity_proves_real_physics_contact() -> None:
    soft_depth = _run_stiffness_probe(0.4)
    nominal_depth = _run_stiffness_probe(1.0)
    very_stiff_depth = _run_stiffness_probe(35.0)
    assert soft_depth >= 6.0
    assert nominal_depth >= 6.0
    assert nominal_depth - very_stiff_depth > 2.5, (
        f"Expected stiff key spring to resist real finger force (nom={nominal_depth:.2f}, stiff={very_stiff_depth:.2f})"
    )


@pytest.mark.parametrize(
    ("label", "hand", "specs", "chk_start", "chk_end"),
    [
        ("rh-white-octave", "RH", [(60, 1), (72, 5)], 0.16, 0.50),
        ("lh-white-octave", "LH", [(48, 5), (60, 1)], 0.16, 0.50),
        ("lh-black-octave", "LH", [(54, 5), (66, 1)], 0.16, 0.50),
        ("rh-black-octave", "RH", [(70, 1), (82, 5)], 0.16, 0.50),
        ("rh-3note-mixed", "RH", [(62, 1), (66, 3), (69, 5)], 0.16, 0.50),
        ("lh-3note-mixed", "LH", [(52, 5), (56, 3), (59, 1)], 0.16, 0.50),
        ("rh-4note-white", "RH", [(60, 1), (64, 2), (67, 3), (72, 5)], 0.16, 0.50),
        ("rh-4note-mixed", "RH", [(62, 1), (66, 2), (69, 3), (74, 5)], 0.16, 0.50),
        ("lh-4note-mixed", "LH", [(58, 5), (62, 4), (65, 2), (70, 1)], 0.16, 0.50),
    ],
)
def test_octaves_and_chords_biomechanics_and_clearance(
    simulator: MuJoCoHandSimulator,
    label: str,
    hand: str,
    specs: list[tuple[int, int]],
    chk_start: float,
    chk_end: float,
) -> None:
    contacts = [
        KeyContactInput(hand=hand, midi=midi, finger=finger, startSec=0.10, endSec=0.55)
        for midi, finger in specs
    ]
    resp = simulator.simulate(
        HandSimRequest(
            protocolVersion=HAND_SIM_PROTOCOL_VERSION,
            contactsHash=f"bio-{label}",
            contacts=contacts,
            windowStartSec=0.0,
            windowEndSec=0.70,
            sampleRateHz=60.0,
        )
    )
    hold_frames = [f for f in resp.frames if chk_start <= f.timeSec <= chk_end]
    assert hold_frames

    target_midis = {midi for midi, _ in specs}
    for frame in hold_frames:
        hstate = frame.hands.LH if hand == "LH" else frame.hands.RH
        assert hstate.hidden is False, f"{label} t={frame.timeSec:.3f} hidden: {hstate.reasons}"
        assert hstate.maxOverlapMm <= HAND_SIM_MAX_OVERLAP_MM
        assert frame.extraMidis is None, f"{label} t={frame.timeSec:.3f} extra={frame.extraMidis}"
        for midi in target_midis:
            thresh = BLACK_STRIKE_THRESHOLD_MM if (midi % 12) in {1, 3, 6, 8, 10} else WHITE_STRIKE_THRESHOLD_MM
            assert frame.keyDepthsMm[midi - HAND_SIM_MIN_MIDI] >= thresh

    # Suspended inactive fingers stay safely clear above black-key plane (+12 mm top)
    active_fingers = {finger for _, finger in specs}
    mid_hold = hold_frames[len(hold_frames) // 2]
    mid_state = mid_hold.hands.LH if hand == "LH" else mid_hold.hands.RH
    for f in range(1, 6):
        if f not in active_fingers:
            assert mid_state.tipPositionsMm[f - 1][2] >= 25.0

    # Verify biomechanical DOFs (roll, pitch, CMC arch/opposition) actively recruit on wide chords/octaves
    idx_roll = M_HAND_JOINT_NAMES.index("forearm_roll")
    idx_pitch = M_HAND_JOINT_NAMES.index("wrist_pitch")
    idx_cmc5 = M_HAND_JOINT_NAMES.index("cmc5_flex")
    idx_thumb_abd = M_HAND_JOINT_NAMES.index("f1_cmc_abd")
    angles = mid_state.jointAngles
    assert (
        abs(angles[idx_roll]) > 0.015
        or abs(angles[idx_pitch]) > 0.015
        or abs(angles[idx_cmc5]) > 0.015
        or abs(angles[idx_thumb_abd]) > 0.08
    )


def test_dual_hand_near_middle_c_maintains_clearance(simulator: MuJoCoHandSimulator) -> None:
    contacts = [
        KeyContactInput(hand="LH", midi=55, finger=5, startSec=0.10, endSec=0.55),
        KeyContactInput(hand="LH", midi=60, finger=1, startSec=0.10, endSec=0.55),
        KeyContactInput(hand="RH", midi=62, finger=1, startSec=0.10, endSec=0.55),
        KeyContactInput(hand="RH", midi=67, finger=5, startSec=0.10, endSec=0.55),
    ]
    resp = simulator.simulate(
        HandSimRequest(
            protocolVersion=HAND_SIM_PROTOCOL_VERSION,
            contactsHash="dual-near-c4",
            contacts=contacts,
            windowStartSec=0.0,
            windowEndSec=0.70,
            sampleRateHz=60.0,
        )
    )
    hold = [f for f in resp.frames if 0.16 <= f.timeSec <= 0.50]
    assert hold
    for frame in hold:
        assert not frame.hands.LH.hidden and not frame.hands.RH.hidden
        assert frame.hands.LH.maxOverlapMm <= HAND_SIM_MAX_OVERLAP_MM
        assert frame.hands.RH.maxOverlapMm <= HAND_SIM_MAX_OVERLAP_MM
        assert frame.extraMidis is None
        for midi in (55, 60, 62, 67):
            assert frame.keyDepthsMm[midi - HAND_SIM_MIN_MIDI] >= WHITE_STRIKE_THRESHOLD_MM


def test_held_finger_continuity_without_lift_or_extra_keys(simulator: MuJoCoHandSimulator) -> None:
    model, _, rig_index, ik_solver = simulator._ensure_loaded()
    rh_contacts = [
        KeyContactInput(hand="RH", midi=69, finger=4, startSec=0.05, endSec=0.55),
        KeyContactInput(hand="RH", midi=60, finger=1, startSec=0.30, endSec=0.55),
        KeyContactInput(hand="RH", midi=64, finger=2, startSec=0.30, endSec=0.55),
        KeyContactInput(hand="RH", midi=67, finger=3, startSec=0.30, endSec=0.55),
    ]
    planner_rh = DualHandMotionPlanner(rig_index, ik_solver, rh_contacts)
    report_rh = verify_held_note_continuity(model, rig_index, planner_rh, rh_contacts[0], 0.095, 0.545)
    assert report_rh.is_continuous, f"RH held breaks={report_rh.continuity_broken_times_sec}"
    assert report_rh.min_depth_mm >= 8.5

    lh_contacts = [
        KeyContactInput(hand="LH", midi=48, finger=5, startSec=0.05, endSec=0.55),
        KeyContactInput(hand="LH", midi=52, finger=3, startSec=0.30, endSec=0.55),
        KeyContactInput(hand="LH", midi=55, finger=2, startSec=0.30, endSec=0.55),
        KeyContactInput(hand="LH", midi=59, finger=1, startSec=0.30, endSec=0.55),
    ]
    planner_lh = DualHandMotionPlanner(rig_index, ik_solver, lh_contacts)
    report_lh = verify_held_note_continuity(model, rig_index, planner_lh, lh_contacts[0], 0.095, 0.545)
    assert report_lh.is_continuous, f"LH held breaks={report_lh.continuity_broken_times_sec}"
    assert report_lh.min_depth_mm >= 8.5

    resp = simulator.simulate(
        HandSimRequest(
            protocolVersion=HAND_SIM_PROTOCOL_VERSION,
            contactsHash="held-rh-chord",
            contacts=rh_contacts,
            windowStartSec=0.0,
            windowEndSec=0.65,
            sampleRateHz=60.0,
        )
    )
    for frame in resp.frames:
        assert frame.extraMidis is None
        if frame.timeSec < 0.299:
            for entering_midi in (60, 64, 67):
                assert frame.keyDepthsMm[entering_midi - HAND_SIM_MIN_MIDI] < 0.5
        if 0.35 <= frame.timeSec <= 0.50:
            assert not frame.hands.RH.hidden, f"t={frame.timeSec:.3f} reasons={frame.hands.RH.reasons}"
            for midi in (60, 64, 67, 69):
                assert frame.keyDepthsMm[midi - HAND_SIM_MIN_MIDI] >= WHITE_STRIKE_THRESHOLD_MM


def test_simulate_window_cold_preroll_and_hot_chaining(simulator: MuJoCoHandSimulator) -> None:
    contacts = [
        KeyContactInput(hand="RH", midi=60, finger=1, startSec=0.25, endSec=0.90),
        KeyContactInput(hand="RH", midi=64, finger=3, startSec=0.25, endSec=0.90),
    ]
    # Cold start mid-note must pre-roll above keys and arrive validly pressed at t_start=0.50
    cold = simulator.simulate_window(contacts, 0.50, 0.70, sample_rate_hz=60.0)
    assert cold.response.frames[0].timeSec == pytest.approx(0.50, abs=1e-6)
    first_frame = cold.response.frames[0]
    assert not first_frame.hands.RH.hidden
    assert first_frame.keyDepthsMm[60 - HAND_SIM_MIN_MIDI] >= WHITE_STRIKE_THRESHOLD_MM
    assert first_frame.keyDepthsMm[64 - HAND_SIM_MIN_MIDI] >= WHITE_STRIKE_THRESHOLD_MM

    # Confirm initial_qpos at cold sim_start sits above all keys (never spawning penetrating a key)
    model, _, rig_index, ik_solver = simulator._ensure_loaded()
    planner = DualHandMotionPlanner(rig_index, ik_solver, contacts, cold_start_sec=0.20)
    d_check = mujoco.MjData(model)
    d_check.qpos[rig_index.hands["RH"].qpos_idx] = planner.initial_qpos("RH", 0.20)
    mujoco.mj_forward(model, d_check)
    for f in range(1, 6):
        assert float(d_check.site_xpos[rig_index.hands["RH"].tip_site_ids[f - 1]][2]) * 1000.0 >= 15.0

    # Hot continuation should preserve boundary continuity
    hot = simulator.simulate_window(
        contacts,
        0.70,
        1.00,
        sample_rate_hz=60.0,
        initial_qpos=cold.final_qpos,
        initial_qvel=cold.final_qvel,
        last_pad_contact_sec=cold.last_pad_contact_sec,
    )
    assert hot.response.frames[0].timeSec == pytest.approx(0.70, abs=1e-6)
    max_diff = max(
        abs(a - b)
        for a, b in zip(cold.response.frames[-1].keyDepthsMm, hot.response.frames[0].keyDepthsMm)
    )
    assert max_diff < 1e-5
    assert hot.response.frames[-1].keyDepthsMm[60 - HAND_SIM_MIN_MIDI] < 1.0


def test_validator_honesty_light_touch_missing_transient_extra_and_overlap() -> None:
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_MJCF_PATH))
    data = mujoco.MjData(model)
    rig_index = PianoRigIndex.from_model(model)
    ik_solver = HandIKSolver(model, rig_index)
    rh = rig_index.hands["RH"]

    active_c4 = [KeyContactInput(hand="RH", midi=60, finger=1, startSec=0.10, endSec=0.60)]

    # 1. Missing contact (0 depth, 0 force) past attack transient -> hidden=True, "missing-contact"
    mujoco.mj_resetData(model, data)
    planner = DualHandMotionPlanner(rig_index, ik_solver, active_c4)
    data.qpos[rh.qpos_idx] = planner.rest_qpos["RH"]
    data.qpos[rig_index.hands["LH"].qpos_idx] = planner.rest_qpos["LH"]
    mujoco.mj_forward(model, data)
    missing_frame = build_validated_frame(model, data, rig_index, active_c4, 0.25)
    assert missing_frame.hands.RH.hidden is True
    assert "missing-contact" in missing_frame.hands.RH.reasons
    assert "light-touch-only" not in missing_frame.hands.RH.reasons

    # 2. Attack transient (< ATTACK_TRANSIENT_SEC) -> timingDeviation=True, hidden=False
    transient_frame = build_validated_frame(
        model, data, rig_index, active_c4, 0.10 + 0.5 * ATTACK_TRANSIENT_SEC
    )
    assert transient_frame.hands.RH.timingDeviation is True
    assert "timing-deviation" in transient_frame.hands.RH.reasons
    assert transient_frame.hands.RH.hidden is False

    # 3. Real MuJoCo light touch: small tip force depressing key only ~2-3 mm (< 6.0 mm) past transient
    _, _, _, press_tgts, _ = ik_solver.build_targets("RH", [(1, 60)])
    shallow_tgts = {1: np.array([press_tgts[1][0], press_tgts[1][1], 0.0046], dtype=float)}
    q_light = ik_solver.solve_ik("RH", [(1, 60)], shallow_tgts)
    mujoco.mj_resetData(model, data)
    data.qpos[rh.qpos_idx] = q_light
    data.qpos[rig_index.hands["LH"].qpos_idx] = planner.rest_qpos["LH"]
    mujoco.mj_forward(model, data)
    dt = float(model.opt.timestep)
    for _ in range(35):
        data.ctrl[rh.act_idx] = data.qfrc_bias[rh.dof_idx] + rh.kp * (q_light - data.qpos[rh.qpos_idx]) - rh.kd * data.qvel[rh.dof_idx]
        mujoco.mj_step(model, data)
    diag_light = inspect_contacts(model, data, rig_index)
    c4_depth = float(rig_index.key_lever_mm[60 - HAND_SIM_MIN_MIDI] * np.sin(data.qpos[rig_index.key_qpos_adr[60 - HAND_SIM_MIN_MIDI]]))
    if c4_depth >= WHITE_STRIKE_THRESHOLD_MM or diag_light.pad_key_forces.get(("RH", 1, 60), 0.0) <= MIN_CONTACT_FORCE_N:
        # Step gently downward until real contact force registers with sub-threshold key travel (~2.5 mm)
        shallow_tgts[1][2] = 0.0038
        q_light = ik_solver.solve_ik("RH", [(1, 60)], shallow_tgts)
        for _ in range(35):
            data.ctrl[rh.act_idx] = data.qfrc_bias[rh.dof_idx] + rh.kp * (q_light - data.qpos[rh.qpos_idx]) - rh.kd * data.qvel[rh.dof_idx]
            mujoco.mj_step(model, data)
        diag_light = inspect_contacts(model, data, rig_index)
        c4_depth = float(rig_index.key_lever_mm[60 - HAND_SIM_MIN_MIDI] * np.sin(data.qpos[rig_index.key_qpos_adr[60 - HAND_SIM_MIN_MIDI]]))
    assert 0.5 < c4_depth < WHITE_STRIKE_THRESHOLD_MM
    assert diag_light.pad_key_forces.get(("RH", 1, 60), 0.0) > MIN_CONTACT_FORCE_N
    light_frame = build_validated_frame(model, data, rig_index, active_c4, 0.30)
    assert light_frame.hands.RH.hidden is True
    assert "light-touch-only" in light_frame.hands.RH.reasons
    assert "missing-contact" not in light_frame.hands.RH.reasons

    # 4. Extra key depressed past threshold (simulate RH pressing D4 while score asks only for C4)
    wrong_key_contacts = [KeyContactInput(hand="RH", midi=62, finger=1, startSec=0.0, endSec=0.40)]
    planner_d4 = DualHandMotionPlanner(rig_index, ik_solver, wrong_key_contacts)
    mujoco.mj_resetData(model, data)
    data.qpos[rh.qpos_idx] = planner_d4.initial_qpos("RH", 0.0)
    data.qpos[rig_index.hands["LH"].qpos_idx] = planner_d4.initial_qpos("LH", 0.0)
    mujoco.mj_forward(model, data)
    t_s = 0.0
    while t_s < 0.25:
        planner_d4.apply_controls(data, t_s)
        mujoco.mj_step(model, data)
        t_s += dt
    extra_frame = build_validated_frame(model, data, rig_index, active_c4, 0.25)
    assert extra_frame.extraMidis is not None and 62 in extra_frame.extraMidis
    assert extra_frame.hands.RH.hidden is True
    assert "extra-key" in extra_frame.hands.RH.reasons

    # 5. Excessive finger/hand geometric collision overlap (> 5.0 mm) -> hidden=True, "collision-overlap"
    mujoco.mj_resetData(model, data)
    q_lh_c4 = ik_solver.get_posture_pack("LH", [(1, 60)])[3]
    q_rh_c4 = ik_solver.get_posture_pack("RH", [(1, 60)])[3]
    data.qpos[rig_index.hands["LH"].qpos_idx] = q_lh_c4
    data.qpos[rh.qpos_idx] = q_rh_c4
    mujoco.mj_forward(model, data)
    overlap_frame = build_validated_frame(model, data, rig_index, active_c4, 0.25)
    assert overlap_frame.hands.RH.maxOverlapMm > HAND_SIM_MAX_OVERLAP_MM
    assert overlap_frame.hands.RH.hidden is True
    assert "collision-overlap" in overlap_frame.hands.RH.reasons


def test_cross_hand_role_flip_avoids_same_plane_collision() -> None:
    """When LH holds G4 before crossing over RH to Bb5, LH must layer above overlapping RH Bb4."""
    contacts = [
        KeyContactInput(hand="LH", finger=5, midi=67, startSec=0.000, endSec=0.283, phraseId=0),
        KeyContactInput(hand="RH", finger=4, midi=74, startSec=0.000, endSec=0.142, phraseId=0),
        KeyContactInput(hand="RH", finger=2, midi=70, startSec=0.142, endSec=0.283, phraseId=0),
        KeyContactInput(hand="RH", finger=1, midi=67, startSec=0.283, endSec=0.425, phraseId=0),
        KeyContactInput(hand="RH", finger=5, midi=79, startSec=0.425, endSec=0.566, phraseId=0),
        KeyContactInput(hand="LH", finger=1, midi=82, startSec=0.566, endSec=1.132, phraseId=0),
        KeyContactInput(hand="RH", finger=3, midi=74, startSec=0.566, endSec=0.708, phraseId=0),
    ]
    sim = MuJoCoHandSimulator()
    req = HandSimRequest(
        protocolVersion=HAND_SIM_PROTOCOL_VERSION,
        contactsHash="cross-role-flip-regression",
        contacts=contacts,
        sampleRateHz=60.0,
    )
    res = sim.simulate(req)
    for c in contacts:
        mid = (c.startSec + min(c.endSec, c.startSec + 0.14)) / 2.0
        fr = min(res.frames, key=lambda f: abs(f.timeSec - mid))
        hs = fr.hands.LH if c.hand == "LH" else fr.hands.RH
        assert fr.keyDepthsMm[c.midi - HAND_SIM_MIN_MIDI] >= 7.0, (
            f"{c.hand} f{c.finger} midi={c.midi} at t={mid:.3f}s missed key: depth={fr.keyDepthsMm[c.midi - HAND_SIM_MIN_MIDI]:.1f}mm reasons={hs.reasons}"
        )
        assert not hs.hidden, f"{c.hand} hidden at t={mid:.3f}s: reasons={hs.reasons}"
