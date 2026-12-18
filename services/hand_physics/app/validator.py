"""Independent MuJoCo physical contact, key-travel, and collision validator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from .controller import PianoRigIndex
from .protocol import (
    HAND_SIM_KEY_COUNT,
    HAND_SIM_MAX_OVERLAP_MM,
    HAND_SIM_MIN_MIDI,
    Hand,
    HandSimFrame,
    HandSimHandState,
    HandSimHands,
    KeyContactInput,
    Vec3Mm,
    is_black_key,
)

if TYPE_CHECKING:
    from .planner import DualHandMotionPlanner

WHITE_STRIKE_THRESHOLD_MM: float = 6.0
BLACK_STRIKE_THRESHOLD_MM: float = 4.8
RELEASE_THRESHOLD_MM: float = 1.0
ATTACK_TRANSIENT_SEC: float = 0.040
RELEASE_TRANSIENT_SEC: float = 0.085
MIN_CONTACT_FORCE_N: float = 0.02
BOTTOM_STOP_HOLD_RATIO: float = 0.85
BOTTOM_STOP_HOLD_GRACE_SEC: float = 0.022


@dataclass(frozen=True)
class ContactDiagnostics:
    pad_key_forces: dict[tuple[Hand, int, int], float]
    key_hit_hands: dict[int, set[Hand]]
    max_overlap_mm: dict[Hand, float]


@dataclass(frozen=True)
class HandStepValidation:
    hidden: bool
    timing_deviation: bool
    unordered_arpeggio: bool
    reasons: tuple[str, ...]
    max_overlap_mm: float


@dataclass(frozen=True)
class StepValidationResult:
    time_sec: float
    key_depths_mm: list[float]
    diag: ContactDiagnostics
    hands: dict[Hand, HandStepValidation]
    extra_midis: list[int]


@dataclass(frozen=True)
class HeldKeyContinuityReport:
    """Per-substep MuJoCo verification summary for a continuously held finger."""

    midi: int
    hand: Hand
    finger: int
    min_depth_mm: float
    max_depth_mm: float
    min_force_n: float
    substeps_checked: int
    continuity_broken_times_sec: tuple[float, ...]

    @property
    def is_continuous(self) -> bool:
        return self.substeps_checked > 0 and len(self.continuity_broken_times_sec) == 0


def _mj_pos_to_protocol_mm(pos_m: np.ndarray) -> Vec3Mm:
    """Convert MuJoCo Z-up world coordinates (m) to protocol [x_mm, y_svg_mm, z_mm]."""
    return (
        round(float(pos_m[0]) * 1000.0, 2),
        round(-float(pos_m[1]) * 1000.0, 2),
        round(float(pos_m[2]) * 1000.0, 2),
    )


def read_key_depths_mm(data: mujoco.MjData, rig_index: PianoRigIndex) -> list[float]:
    """Read 88-key linear vertical travel (mm) directly from simulated key hinge angles."""
    qpos_keys = data.qpos[rig_index.key_qpos_adr]
    depths = rig_index.key_lever_mm * np.sin(qpos_keys)
    return [0.0 if abs(float(d)) < 1e-3 else round(float(d), 3) for d in depths]


def inspect_contacts(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    rig_index: PianoRigIndex,
) -> ContactDiagnostics:
    pad_key_forces: dict[tuple[Hand, int, int], float] = {}
    key_hit_hands: dict[int, set[Hand]] = {}
    max_overlap: dict[Hand, float] = {"LH": 0.0, "RH": 0.0}
    f6 = np.zeros(6, dtype=float)

    for i in range(int(data.ncon)):
        c = data.contact[i]
        g1 = int(c.geom1)
        g2 = int(c.geom2)
        h1 = rig_index.geom_to_hand.get(g1)
        h2 = rig_index.geom_to_hand.get(g2)

        # Inter-finger or inter-hand collision overlap
        if h1 is not None and h2 is not None:
            overlap_mm = max(0.0, -float(c.dist) * 1000.0)
            max_overlap[h1] = max(max_overlap[h1], overlap_mm)
            max_overlap[h2] = max(max_overlap[h2], overlap_mm)
            continue

        # Finger-vs-key contact
        m1 = rig_index.key_geom_to_midi.get(g1)
        m2 = rig_index.key_geom_to_midi.get(g2)
        if m1 is not None and h2 is not None:
            key_geom, hand_geom, midi, hand = g1, g2, m1, h2
        elif m2 is not None and h1 is not None:
            key_geom, hand_geom, midi, hand = g2, g1, m2, h1
        else:
            continue

        _ = key_geom
        mujoco.mj_contactForce(model, data, i, f6)
        fn = float(f6[0])
        if fn > MIN_CONTACT_FORCE_N:
            key_hit_hands.setdefault(midi, set()).add(hand)
            hf = rig_index.dp_geom_to_hand_finger.get(hand_geom)
            if hf is not None:
                pad_hand, finger = hf
                key = (pad_hand, finger, midi)
                pad_key_forces[key] = max(pad_key_forces.get(key, 0.0), fn)

    return ContactDiagnostics(
        pad_key_forces=pad_key_forces,
        key_hit_hands=key_hit_hands,
        max_overlap_mm=max_overlap,
    )


def evaluate_step_validation(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    rig_index: PianoRigIndex,
    contacts: list[KeyContactInput],
    time_sec: float,
    last_pad_contact_sec: dict[tuple[Hand, int, int], float] | None = None,
) -> StepValidationResult:
    """Evaluate honest key travel, pad forces, and collision overlap directly from MuJoCo `MjData`."""
    key_depths_mm = read_key_depths_mm(data, rig_index)
    diag = inspect_contacts(model, data, rig_index)

    expected_by_hand: dict[Hand, list[KeyContactInput]] = {"LH": [], "RH": []}
    expected_midis: set[int] = set()
    recently_released_midis: set[int] = set()

    for c in contacts:
        if c.startSec <= time_sec < c.endSec:
            expected_by_hand[c.hand].append(c)
            expected_midis.add(c.midi)
        elif 0.0 <= time_sec - c.endSec <= RELEASE_TRANSIENT_SEC:
            recently_released_midis.add(c.midi)

    extra_midis: list[int] = []
    extra_hands: set[Hand] = set()
    for idx in range(HAND_SIM_KEY_COUNT):
        midi = HAND_SIM_MIN_MIDI + idx
        if midi in expected_midis or midi in recently_released_midis:
            continue
        threshold = BLACK_STRIKE_THRESHOLD_MM if is_black_key(midi) else WHITE_STRIKE_THRESHOLD_MM
        if key_depths_mm[idx] >= threshold:
            extra_midis.append(midi)
            extra_hands.update(diag.key_hit_hands.get(midi, ()))

    hand_evals: dict[Hand, HandStepValidation] = {}
    for hand in ("LH", "RH"):
        reasons: list[str] = []
        hidden = False
        timing_deviation = False
        unordered_arpeggio = False
        overlap_mm = diag.max_overlap_mm[hand]

        if overlap_mm > HAND_SIM_MAX_OVERLAP_MM:
            reasons.append("collision-overlap")
            hidden = True

        for c in expected_by_hand[hand]:
            if c.ambiguousArpeggio:
                unordered_arpeggio = True
                hidden = True
                if "unordered-arpeggio" not in reasons:
                    reasons.append("unordered-arpeggio")
                continue

            black = is_black_key(c.midi)
            threshold = BLACK_STRIKE_THRESHOLD_MM if black else WHITE_STRIKE_THRESHOLD_MM
            full_travel = 8.0 if black else 10.0
            depth = key_depths_mm[c.midi - HAND_SIM_MIN_MIDI]
            fn = diag.pad_key_forces.get((hand, int(c.finger), c.midi), 0.0)
            last_hit = (
                last_pad_contact_sec.get((hand, int(c.finger), c.midi))
                if last_pad_contact_sec is not None
                else None
            )
            bottom_stop_hold = (
                depth >= BOTTOM_STOP_HOLD_RATIO * full_travel
                and last_hit is not None
                and 0.0 <= time_sec - last_hit <= BOTTOM_STOP_HOLD_GRACE_SEC
            )
            if depth < threshold:
                if 0.0 <= time_sec - c.startSec < ATTACK_TRANSIENT_SEC:
                    timing_deviation = True
                    if "timing-deviation" not in reasons:
                        reasons.append("timing-deviation")
                elif fn > MIN_CONTACT_FORCE_N:
                    hidden = True
                    if "light-touch-only" not in reasons:
                        reasons.append("light-touch-only")
                else:
                    hidden = True
                    if "missing-contact" not in reasons:
                        reasons.append("missing-contact")
            elif fn <= MIN_CONTACT_FORCE_N and not bottom_stop_hold:
                if 0.0 <= time_sec - c.startSec < ATTACK_TRANSIENT_SEC:
                    timing_deviation = True
                    if "timing-deviation" not in reasons:
                        reasons.append("timing-deviation")
                else:
                    hidden = True
                    if "missing-contact" not in reasons:
                        reasons.append("missing-contact")

        if hand in extra_hands:
            hidden = True
            if "extra-key" not in reasons:
                reasons.append("extra-key")

        hand_evals[hand] = HandStepValidation(
            hidden=hidden,
            timing_deviation=timing_deviation,
            unordered_arpeggio=unordered_arpeggio,
            reasons=tuple(reasons),
            max_overlap_mm=float(overlap_mm),
        )

    return StepValidationResult(
        time_sec=float(time_sec),
        key_depths_mm=key_depths_mm,
        diag=diag,
        hands=hand_evals,
        extra_midis=extra_midis,
    )


def build_validated_frame(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    rig_index: PianoRigIndex,
    contacts: list[KeyContactInput],
    time_sec: float,
    last_pad_contact_sec: dict[tuple[Hand, int, int], float] | None = None,
) -> HandSimFrame:
    """Construct a complete `HandSimFrame` exclusively from MuJoCo `MjData` + contact diagnostics."""
    step = evaluate_step_validation(
        model,
        data,
        rig_index,
        contacts,
        time_sec,
        last_pad_contact_sec=last_pad_contact_sec,
    )
    hand_states: dict[Hand, HandSimHandState] = {}
    for hand in ("LH", "RH"):
        rig = rig_index.hands[hand]
        q_hand = data.qpos[rig.qpos_idx]
        joint_angles = [
            round(float(q_hand[0]) * 1000.0, 4),
            round(float(q_hand[1]) * 1000.0, 4),
            round(float(q_hand[2]) * 1000.0, 4),
            *[round(float(q_hand[i]), 5) for i in range(3, 28)],
        ]
        tip_positions = [
            _mj_pos_to_protocol_mm(data.site_xpos[sid]) for sid in rig.tip_site_ids
        ]
        distal_positions = [
            _mj_pos_to_protocol_mm(data.site_xpos[sid]) for sid in rig.distal_site_ids
        ]
        wrist_mm = _mj_pos_to_protocol_mm(data.site_xpos[rig.wrist_site_id])
        hv = step.hands[hand]
        hand_states[hand] = HandSimHandState(
            jointAngles=joint_angles,
            tipPositionsMm=tip_positions,
            wristMm=wrist_mm,
            hidden=hv.hidden,
            timingDeviation=hv.timing_deviation,
            unorderedArpeggio=hv.unordered_arpeggio,
            reasons=list(hv.reasons),
            maxOverlapMm=0.0 if hv.max_overlap_mm < 1e-3 else round(hv.max_overlap_mm, 3),
            distalJointPositionsMm=distal_positions,
        )

    return HandSimFrame(
        timeSec=round(step.time_sec, 6),
        hands=HandSimHands(LH=hand_states["LH"], RH=hand_states["RH"]),
        keyDepthsMm=step.key_depths_mm,
        extraMidis=step.extra_midis if step.extra_midis else None,
    )


def verify_held_note_continuity(
    model: mujoco.MjModel,
    rig_index: PianoRigIndex,
    planner: DualHandMotionPlanner,
    hold_contact: KeyContactInput,
    t_check_start: float,
    t_check_end: float,
    *,
    t_sim_start: float = -0.080,
) -> HeldKeyContinuityReport:
    """Step MuJoCo physics at full `model.opt.timestep` and verify a held note stays continuously pressed."""
    data = mujoco.MjData(model)
    dt = float(model.opt.timestep)
    mujoco.mj_resetData(model, data)
    for hand in ("LH", "RH"):
        data.qpos[rig_index.hands[hand].qpos_idx] = planner.initial_qpos(hand, t_sim_start)
    mujoco.mj_forward(model, data)

    threshold = BLACK_STRIKE_THRESHOLD_MM if is_black_key(hold_contact.midi) else WHITE_STRIKE_THRESHOLD_MM
    full_travel = 8.0 if is_black_key(hold_contact.midi) else 10.0
    key_idx = hold_contact.midi - HAND_SIM_MIN_MIDI
    pair = (hold_contact.hand, int(hold_contact.finger), int(hold_contact.midi))

    t_sim = float(t_sim_start)
    last_hit_sec: float | None = None
    min_depth = float("inf")
    max_depth = float("-inf")
    min_force = float("inf")
    checked = 0
    broken_times: list[float] = []

    total_steps = max(1, int(round((t_check_end - t_sim_start) / dt)) + 2)
    for _ in range(total_steps):
        if int(data.ncon) > 0:
            diag = inspect_contacts(model, data, rig_index)
            fn = diag.pad_key_forces.get(pair, 0.0)
        else:
            fn = 0.0
        if fn > MIN_CONTACT_FORCE_N:
            last_hit_sec = t_sim

        if t_check_start <= t_sim <= t_check_end:
            depth = float(rig_index.key_lever_mm[key_idx] * np.sin(data.qpos[rig_index.key_qpos_adr[key_idx]]))
            bottom_hold = (
                depth >= BOTTOM_STOP_HOLD_RATIO * full_travel
                and last_hit_sec is not None
                and 0.0 <= t_sim - last_hit_sec <= BOTTOM_STOP_HOLD_GRACE_SEC
            )
            checked += 1
            min_depth = min(min_depth, depth)
            max_depth = max(max_depth, depth)
            min_force = min(min_force, fn)
            if depth < threshold or (fn <= MIN_CONTACT_FORCE_N and not bottom_hold):
                broken_times.append(round(t_sim, 4))

        if t_sim >= t_check_end:
            break
        planner.apply_controls(data, t_sim)
        mujoco.mj_step(model, data)
        t_sim += dt

    if checked == 0:
        min_depth = 0.0
        max_depth = 0.0
        min_force = 0.0

    return HeldKeyContinuityReport(
        midi=int(hold_contact.midi),
        hand=hold_contact.hand,
        finger=int(hold_contact.finger),
        min_depth_mm=float(min_depth),
        max_depth_mm=float(max_depth),
        min_force_n=float(min_force),
        substeps_checked=checked,
        continuity_broken_times_sec=tuple(broken_times),
    )
