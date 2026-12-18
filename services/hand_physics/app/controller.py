"""Biomechanical OSQP inverse kinematics and MuJoCo impedance/PD actuator controller."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import inspect
import mujoco
import numpy as np
import osqp
from scipy import sparse

try:
    osqp.OSQP(algebra="builtin")
    _OSQP_KWARGS: dict[str, object] = {"algebra": "builtin"}
except TypeError:
    _OSQP_KWARGS = {}

_OSQP_SOLVE_KWARGS: dict[str, object] = (
    {"raise_error": False}
    if "raise_error" in inspect.signature(osqp.OSQP.solve).parameters
    else {}
)

from .protocol import (
    HAND_SIM_KEY_COUNT,
    HAND_SIM_MAX_MIDI,
    HAND_SIM_MIN_MIDI,
    M_HAND_JOINT_NAMES,
    M_HAND_PAD_RADIUS_MM,
    Hand,
    is_black_key,
    key_x_mm,
)

# Canonical anatomical X offsets of fingertips from wrist_tx at neutral rest (LH positive sign, RH mirrored).
_FINGER_REST_X_OFFSET_M: dict[int, float] = {
    1: 0.068,
    2: 0.022,
    3: 0.001,
    4: -0.019,
    5: -0.038,
}

# Target SVG Y (m from fallboard rear): keep inner white fingers forward of black-key fronts (117.5 mm).
_WHITE_TARGET_Y_SVG_M: dict[int, float] = {
    1: 0.151,
    2: 0.143,
    3: 0.141,
    4: 0.143,
    5: 0.146,
}
_BLACK_TARGET_Y_SVG_M: dict[int, float] = {
    1: 0.108,
    2: 0.097,
    3: 0.093,
    4: 0.096,
    5: 0.094,
}

# Inactive finger abduction fan (radians) keeping raised fingers separated and clear of active neighbors.
_INACTIVE_ABD_RAD: dict[int, float] = {
    2: 0.0,
    3: 0.0,
    4: 0.0,
    5: 0.14,
}

# Default PD gains matching public/assets/hands/hand-manifest.json
_BASE_KP_28 = np.array(
    [
        260.0, 260.0, 280.0, 28.0, 24.0, 24.0, 10.0, 10.0,
        11.0, 11.0, 8.0, 6.0,
        8.5, 9.0, 7.0, 5.0,
        8.5, 9.0, 7.0, 5.0,
        8.5, 9.0, 7.0, 5.0,
        8.5, 9.0, 7.0, 5.0,
    ],
    dtype=float,
)
_BASE_KD_28 = np.array(
    [
        32.0, 32.0, 34.0, 2.4, 2.0, 2.0, 0.8, 0.8,
        0.9, 0.9, 0.6, 0.45,
        0.65, 0.7, 0.5, 0.35,
        0.65, 0.7, 0.5, 0.35,
        0.65, 0.7, 0.5, 0.35,
        0.65, 0.7, 0.5, 0.35,
    ],
    dtype=float,
)


def _critically_damped_gains() -> tuple[np.ndarray, np.ndarray]:
    kp = _BASE_KP_28.copy()
    kd = _BASE_KD_28.copy()
    kp[0:3] = [18000.0, 18000.0, 8200.0]
    kd[0:3] = [258.0, 258.0, 172.0]
    kp[3:6] = [52.0, 48.0, 72.0]
    kd[3:6] = [1.9, 1.7, 2.1]
    kp[6:8] = [20.0, 20.0]
    kd[6:8] = [0.42, 0.42]
    kp[8:28] = _BASE_KP_28[8:28] * 2.5
    kd[8:28] = _BASE_KD_28[8:28] * 0.64
    # Slightly firmer pinky drive helps short 5th finger reach full travel without bounce.
    kp[24:28] *= 1.20
    kd[24:28] = _BASE_KD_28[24:28] * 0.68
    return kp, kd


_CRIT_KP, _CRIT_KD = _critically_damped_gains()


@dataclass(frozen=True)
class HandRigIndices:
    """Resolved MuJoCo joint, DOF, actuator, limit, and site indices for one hand."""

    hand: Hand
    qpos_idx: np.ndarray
    dof_idx: np.ndarray
    act_idx: np.ndarray
    q_lo: np.ndarray
    q_hi: np.ndarray
    ref_qpos: np.ndarray
    tip_site_ids: tuple[int, ...]
    distal_site_ids: tuple[int, ...]
    wrist_site_id: int
    kp: np.ndarray
    kd: np.ndarray


@dataclass(frozen=True)
class PianoRigIndex:
    """Index of both M-hand rigs and all 88 hinged piano keys in the MuJoCo model."""

    hands: Mapping[Hand, HandRigIndices]
    key_qpos_adr: np.ndarray
    key_lever_mm: np.ndarray
    key_geom_to_midi: dict[int, int]
    dp_geom_to_hand_finger: dict[int, tuple[Hand, int]]
    geom_to_hand: dict[int, Hand]

    @classmethod
    def from_model(cls, model: mujoco.MjModel) -> PianoRigIndex:
        hands: dict[Hand, HandRigIndices] = {}
        dp_geom_to_hand_finger: dict[int, tuple[Hand, int]] = {}
        geom_to_hand: dict[int, Hand] = {}

        for hand in ("LH", "RH"):
            prefix = hand.lower()
            qpos_list: list[int] = []
            dof_list: list[int] = []
            act_list: list[int] = []
            lo_list: list[float] = []
            hi_list: list[float] = []
            ref_list: list[float] = []

            for jname in M_HAND_JOINT_NAMES:
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}_{jname}")
                aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{prefix}_{jname}")
                if jid < 0 or aid < 0:
                    raise RuntimeError(f"Missing MJCF joint/actuator for {prefix}_{jname}")
                qpos_list.append(int(model.jnt_qposadr[jid]))
                dof_list.append(int(model.jnt_dofadr[jid]))
                act_list.append(int(aid))
                lo_list.append(float(model.jnt_range[jid, 0]))
                hi_list.append(float(model.jnt_range[jid, 1]))
                ref_list.append(float(model.qpos0[model.jnt_qposadr[jid]]))

            tip_sites = tuple(
                int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}_f{f}_tip"))
                for f in range(1, 6)
            )
            distal_sites = tuple(
                int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}_f{f}_distal"))
                for f in range(1, 6)
            )
            wrist_sid = int(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}_wrist_site")
            )

            hands[hand] = HandRigIndices(
                hand=hand,
                qpos_idx=np.array(qpos_list, dtype=np.intp),
                dof_idx=np.array(dof_list, dtype=np.intp),
                act_idx=np.array(act_list, dtype=np.intp),
                q_lo=np.array(lo_list, dtype=float),
                q_hi=np.array(hi_list, dtype=float),
                ref_qpos=np.array(ref_list, dtype=float),
                tip_site_ids=tip_sites,
                distal_site_ids=distal_sites,
                wrist_site_id=wrist_sid,
                kp=_CRIT_KP.copy(),
                kd=_CRIT_KD.copy(),
            )

            for f in range(1, 6):
                gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}_f{f}_dp_col")
                if gid >= 0:
                    dp_geom_to_hand_finger[int(gid)] = (hand, f)

            for gid in range(model.ngeom):
                gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
                if gname and gname.startswith(f"{prefix}_"):
                    geom_to_hand[gid] = hand

        key_qpos = np.zeros(HAND_SIM_KEY_COUNT, dtype=np.intp)
        key_lever = np.zeros(HAND_SIM_KEY_COUNT, dtype=float)
        key_geom_to_midi: dict[int, int] = {}
        for midi in range(HAND_SIM_MIN_MIDI, HAND_SIM_MAX_MIDI + 1):
            idx = midi - HAND_SIM_MIN_MIDI
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"key_{midi}_hinge")
            if jid < 0:
                raise RuntimeError(f"Missing MJCF key joint key_{midi}_hinge")
            key_qpos[idx] = int(model.jnt_qposadr[jid])
            key_lever[idx] = 135.0 if is_black_key(midi) else 175.0
            for suffix in ("geom", "front_geom", "rear_geom"):
                gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"key_{midi}_{suffix}")
                if gid >= 0:
                    key_geom_to_midi[int(gid)] = midi

        return cls(
            hands=hands,
            key_qpos_adr=key_qpos,
            key_lever_mm=key_lever,
            key_geom_to_midi=key_geom_to_midi,
            dp_geom_to_hand_finger=dp_geom_to_hand_finger,
            geom_to_hand=geom_to_hand,
        )


def make_resting_qpos(rig: HandRigIndices, wrist_tx_override: float | None = None) -> np.ndarray:
    """High, collision-free resting hover posture above all white and black keys."""
    q = rig.ref_qpos.copy()
    if wrist_tx_override is not None:
        q[0] = wrist_tx_override
    q[1] = 0.240
    q[2] = 0.095
    q[3:6] = [0.0, 0.0, 0.0]
    q[6:12] = [0.08, 0.12, -0.10, 0.10, 0.15, 0.15]
    for f_i, base in enumerate((12, 16, 20, 24), start=2):
        q[base : base + 4] = [_INACTIVE_ABD_RAD[f_i], -0.14, 0.72, 0.38]
    return np.clip(q, rig.q_lo, rig.q_hi)


def _target_xy_m(
    hand: Hand,
    finger: int,
    midi: int,
    notes: list[tuple[int, int]],
    finger_x_offsets: Mapping[int, float] | None = None,
    finger_y_offsets: Mapping[int, float] | None = None,
) -> tuple[float, float, bool]:
    """Compute anatomical key strike target (x_m, y_mj_m, is_black) preventing neighbor cross-talk."""
    black = is_black_key(midi)
    x_m = key_x_mm(midi) / 1000.0
    span_semitones = (max(m for _, m in notes) - min(m for _, m in notes)) if len(notes) > 1 else 0
    has_inner_white = any((not is_black_key(m)) and f in (2, 3, 4) for f, m in notes)

    if not black and finger == 1 and span_semitones >= 7:
        outer_neighbor_black = (
            (hand == "LH" and is_black_key(midi + 1))
            or (hand == "RH" and is_black_key(midi - 1))
        )
        x_bias = (
            0.0056
            if (span_semitones >= 13 and any(is_black_key(m) for _, m in notes) and outer_neighbor_black)
            else 0.0030
        )
        x_m += -x_bias if hand == "RH" else x_bias
    elif not black and finger == 5 and span_semitones >= 11:
        x_bias = 0.0026
        x_m += x_bias if hand == "RH" else -x_bias
    elif any(is_black_key(m) for _, m in notes) and not black and finger == 2 and span_semitones <= 6 and any(f == 1 and is_black_key(m) for f, m in notes):
        # Bias index pad away from neighboring black key edge when thumb plays an upper/lower black key.
        x_m += -0.0038 if hand == "LH" else 0.0038
    elif any(is_black_key(m) for _, m in notes) and not black and finger in (2, 3) and any(f == 1 and is_black_key(m) and abs(midi - m) <= 3 for f, m in notes) and any(f in (4, 5) and is_black_key(m) for f, m in notes):
        # Keep inner white finger centered away from close thumb-side black key in mixed outer-black chords.
        x_m += -0.0030 if hand == "LH" else 0.0030
    elif any(is_black_key(m) for _, m in notes) and not black and finger >= 2 and is_black_key(midi - 1) and not is_black_key(midi + 1) and not (any(f == 1 and is_black_key(m) for f, m in notes) and any(f in (4, 5) and is_black_key(m) for f, m in notes)):
        # Nudge white fingers on B/E slightly toward open white-key gap away from adjacent black key edge.
        x_m += 0.0028
    elif hand == "LH" and any(is_black_key(m) for _, m in notes) and not black and finger >= 2 and not is_black_key(midi - 1) and is_black_key(midi + 1):
        # Nudge LH C/F white fingers slightly left away from right-neighbor C#/F# black key when thumb pulls right.
        x_m -= 0.0026
    elif hand == "RH" and any(f == 1 and is_black_key(m) for f, m in notes) and not black and finger >= 4 and not is_black_key(midi - 1) and is_black_key(midi + 1):
        # Nudge RH C/F pinky/ring slightly left away from right-neighbor C#/F# black key wall on black-thumb chords.
        x_m -= 0.0042
    elif black and finger == 5 and any(f == 1 and is_black_key(m) for f, m in notes) and has_inner_white:
        # Bias outer black-key pinky slightly outward away from adjacent white key edge in outer-black chords.
        x_m += 0.0026 if hand == "RH" else -0.0026
    elif black and finger == 1 and span_semitones >= 10 and any(f_o in (4, 5) and not is_black_key(m_o) for f_o, m_o in notes):
        # Step black-key thumb slightly outward away from adjacent black key edge (e.g. Bb4 over Ab4).
        x_m += 0.0020 if hand == "LH" else -0.0020
    if finger_x_offsets and finger in finger_x_offsets:
        x_m += float(finger_x_offsets[finger])

    has_black_thumb_only = (
        any(f == 1 and is_black_key(m) for f, m in notes)
        and any(not is_black_key(m) for _, m in notes)
        and not any(f in (4, 5) and is_black_key(m) for f, m in notes)
    )
    if black:
        y_svg_m = _BLACK_TARGET_Y_SVG_M[finger]
        if finger == 1 and has_black_thumb_only:
            y_svg_m = 0.109 if (span_semitones >= 7 and any(f == 3 for f, _ in notes)) else 0.107
        elif finger == 1 and span_semitones >= 7:
            y_svg_m = 0.104
        elif finger in (1, 4, 5) and any(not is_black_key(m) for _, m in notes):
            # Place outer black-key pads close to black-key front so inner fingers comfortably reach white keys.
            y_svg_m = 0.107 if has_inner_white else 0.101
    else:
        y_svg_m = _WHITE_TARGET_Y_SVG_M[finger]
        # Keep white-key pads cleanly forward on wide front pad when paired with outer black keys.
        if has_black_thumb_only and finger >= 2:
            y_svg_m = 0.151 if (span_semitones >= 7 and any(f == 3 for f, _ in notes)) else 0.153
        elif finger in (2, 3, 4, 5) and any(is_black_key(m) for _, m in notes):
            y_svg_m = max(y_svg_m, 0.151 if finger == 5 else 0.148)
        elif finger == 1 and span_semitones >= 7:
            y_svg_m = 0.154 if (any(is_black_key(m) for _, m in notes) and span_semitones >= 13) else 0.152
    if hand == "RH" and any(f == 1 and is_black_key(m) for f, m in notes) and not black and finger >= 4 and not is_black_key(midi - 1) and is_black_key(midi + 1):
        # Step pad forward on F/C so pinky proximal phalanx clears F#/C# black key wall cleanly.
        y_svg_m = max(y_svg_m, 0.159)
        y_svg_m = min(0.159, y_svg_m)
    if finger_y_offsets and finger in finger_y_offsets:
        y_svg_m = max(0.060, min(0.156, y_svg_m + float(finger_y_offsets[finger])))
    return x_m, -y_svg_m, black


def _make_nominal_playing_qpos(
    rig: HandRigIndices,
    notes: list[tuple[int, int]],
    has_black: bool,
) -> np.ndarray:
    """Biomechanical nominal posture recruiting forearm roll, CMC4/5 arch, and thumb opposition."""
    q = rig.ref_qpos.copy()
    sign = 1.0 if rig.hand == "LH" else -1.0
    span_semitones = (max(m for _, m in notes) - min(m for _, m in notes)) if len(notes) > 1 else 0
    wide_span = span_semitones >= 7
    has_white = any(not is_black_key(m) for _, m in notes)
    mixed_outer_black = (
        has_black
        and has_white
        and any(is_black_key(m) and f in (1, 5) for f, m in notes)
    )

    if notes:
        est_tx = [key_x_mm(midi) / 1000.0 - sign * _FINGER_REST_X_OFFSET_M[f] for f, midi in notes]
        q[0] = float(np.mean(est_tx))
        active_fs = {f for f, _ in notes}
        if wide_span and 1 in active_fs and 5 in active_fs:
            # Thumb has greater abduction span than pinky; shift palm slightly toward pinky on 1-5 spans.
            q[0] += 0.012 if rig.hand == "RH" else -0.012

    black_thumb_with_white = (
        has_black
        and has_white
        and any(f == 1 and is_black_key(m) for f, m in notes)
        and not any(f in (4, 5) and is_black_key(m) for f, m in notes)
    )
    if span_semitones >= 13 and has_black and any(not is_black_key(m) and f == 1 for f, m in notes):
        q[1] = 0.238
        q[2] = 0.060
    elif black_thumb_with_white:
        q[1] = 0.244
        q[2] = 0.058
    elif mixed_outer_black:
        q[1] = 0.242
        q[2] = 0.068
    elif has_black:
        q[1] = 0.224
        q[2] = 0.062
    elif wide_span:
        q[1] = 0.252
        q[2] = 0.060 if len(notes) <= 2 else 0.056
    else:
        q[1] = 0.265
        q[2] = 0.058

    # Forearm roll (symmetric across LH/RH): +roll lowers f1 / raises f4-f5; -roll raises f1 / lowers f4-f5.
    black_fingers = [f for f, m in notes if is_black_key(m)]
    roll_nom = 0.0
    if span_semitones >= 13 and has_black and any(not is_black_key(m) and f == 1 for f, m in notes):
        q[1] = 0.238
        q[2] = 0.060
    elif black_thumb_with_white:
        roll_nom = -0.10
    elif any(f in (4, 5) for f in black_fingers) and not any(f == 1 for f in black_fingers):
        roll_nom = -0.02 if (span_semitones >= 13 and any(f == 1 for f, _ in notes)) else 0.09
    elif any(f == 1 for f in black_fingers) and not any(f == 5 for f in black_fingers):
        roll_nom = -0.08
    elif wide_span and len(notes) >= 3:
        # Pronate slightly toward f4/f5 (-roll lowers outer fingers) on wide multi-note shapes.
        roll_nom = -0.06

    pitch_nom = 0.12 if black_thumb_with_white else (0.14 if mixed_outer_black else (0.11 if has_black else (0.04 if (wide_span and len(notes) <= 2) else 0.10)))
    need_yaw = black_thumb_with_white and wide_span and span_semitones >= 7 and any(f == 3 for f, _ in notes)
    yaw_nom = -0.06 if (span_semitones >= 13 and has_black and any(not is_black_key(m) and f == 1 for f, m in notes)) else (0.12 if need_yaw else 0.0)
    q[3:6] = [roll_nom, pitch_nom, yaw_nom]

    # Palm arch (cmc4_flex, cmc5_flex): flatten on wide octaves/4-note spans, cup slightly on compact shapes
    cmc_arch = 0.00 if wide_span else (0.04 if len(notes) >= 3 else 0.10)
    thumb_abd_nom = 0.35 if wide_span else 0.08
    q[6:12] = [cmc_arch, cmc_arch + 0.02, thumb_abd_nom, 0.22, 0.22, 0.22]

    for f_i, base in enumerate((12, 16, 20, 24), start=2):
        q[base : base + 4] = [_INACTIVE_ABD_RAD[f_i], 0.32, 0.72, 0.42]
    return np.clip(q, rig.q_lo, rig.q_hi)


class HandIKSolver:
    """OSQP damped quadratic-program IK solver on MuJoCo kinematics."""

    def __init__(self, model: mujoco.MjModel, rig_index: PianoRigIndex) -> None:
        self.model = model
        self.rig_index = rig_index
        self.d_ik = mujoco.MjData(model)
        self._jacp = np.zeros((3, model.nv), dtype=float)
        self._A = sparse.eye(28, format="csc")
        self._cache: dict[
            tuple[
                Hand,
                tuple[tuple[int, int], ...],
                tuple[float, float, float] | None,
                float,
                tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]],
            ],
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        ] = {}
        self._layered_cache: dict[
            tuple[object, ...],
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        ] = {}

    def solve_ik(
        self,
        hand: Hand,
        notes: list[tuple[int, int]],
        finger_targets: Mapping[int, np.ndarray],
        *,
        q_init: np.ndarray | None = None,
        has_black: bool = False,
        lock_wrist: np.ndarray | None = None,
        lock_wrist_xy_weight: float = 80.0,
        lock_wrist_z_weight: float = 22.0,
        wrist_prior: np.ndarray | None = None,
        max_iters: int = 24,
        tip_weights: Mapping[int, float] | None = None,
        wrist_prior_xy_weight: float = 10.0,
        q_anchor: np.ndarray | None = None,
        q_anchor_weights: np.ndarray | None = None,
    ) -> np.ndarray:
        rig = self.rig_index.hands[hand]
        q_nom = _make_nominal_playing_qpos(rig, notes, has_black)
        q_cur = np.clip(q_init.copy() if q_init is not None else q_nom.copy(), rig.q_lo, rig.q_hi)

        span_semitones = (max(m for _, m in notes) - min(m for _, m in notes)) if len(notes) > 1 else 0
        wide_span = span_semitones >= 7

        wide_white_thumb_black = (
            span_semitones >= 13
            and has_black
            and any(not is_black_key(m) and f == 1 for f, m in notes)
        )
        both_outer_black_mixed = (
            len(notes) >= 3
            and has_black
            and any(not is_black_key(m) for _, m in notes)
            and any(f == 1 and is_black_key(m) for f, m in notes)
            and any(f in (4, 5) and is_black_key(m) for f, m in notes)
        )
        w_z_reg = 110.0 if len(notes) <= 1 else (120.0 if (wide_span and not has_black and len(notes) <= 2) else (45.0 if both_outer_black_mixed else (24.0 if (has_black and any(not is_black_key(m) for _, m in notes)) else 45.0)))
        w_reg = np.full(28, 0.008, dtype=float)
        wide_black_thumb_f3 = (
            span_semitones >= 7
            and has_black
            and any(not is_black_key(m) for _, m in notes)
            and any(f == 1 and is_black_key(m) for f, m in notes)
            and any(f == 3 for f, _ in notes)
            and not any(f in (4, 5) and is_black_key(m) for f, m in notes)
        )
        short_black_thumb_f2 = (
            span_semitones <= 6
            and has_black
            and any(f in (2, 3) and not is_black_key(m) for f, m in notes)
            and any(f == 1 and is_black_key(m) for f, m in notes)
        )
        w_reg[0:3] = [0.005, 0.35 if wide_black_thumb_f3 else 0.06, w_z_reg]
        w_reg[3:6] = [
            0.85 if wide_white_thumb_black else (0.55 if (wide_black_thumb_f3 or short_black_thumb_f2) else (0.65 if both_outer_black_mixed else (0.42 if (len(notes) >= 4 and has_black) else 0.18))),
            0.70 if (both_outer_black_mixed and len(notes) >= 3) else (0.85 if short_black_thumb_f2 else (0.95 if (wide_span and not has_black and len(notes) <= 2) else 0.08)),
            0.65 if (wide_white_thumb_black or (both_outer_black_mixed and len(notes) >= 3)) else (0.25 if wide_span else 0.18),
        ]
        # Free palm arch cupping (cmc4/5) and thumb CMC1 saddle opposition to optimize hand span
        w_reg[6:8] = [0.015, 0.015]
        w_reg[8:10] = [0.006, 0.012]
        for base in (12, 16, 20, 24):
            w_reg[base] = 0.025

        if q_anchor is not None:
            q_nom = np.clip(q_anchor.copy(), rig.q_lo, rig.q_hi)
            if q_anchor_weights is not None:
                w_reg = q_anchor_weights.copy()
        elif lock_wrist is not None:
            q_nom[0:3] = lock_wrist
            w_reg[0:3] = [lock_wrist_xy_weight, lock_wrist_xy_weight, lock_wrist_z_weight]
        elif wrist_prior is not None:
            q_nom[0:2] = wrist_prior[0:2]
            w_reg[0:3] = [wrist_prior_xy_weight, wrist_prior_xy_weight, w_z_reg]

        for f in range(1, 6):
            if q_anchor is None and f not in finger_targets:
                if f == 1:
                    if 2 in finger_targets and has_black:
                        q_nom[8], q_nom[9], q_nom[10], q_nom[11] = 0.05, -0.32, -0.05, 0.05
                    else:
                        q_nom[8], q_nom[9], q_nom[10] = -0.24, -0.28, 0.15
                else:
                    base = 12 + (f - 2) * 4
                    w_reg[base + 1] = 0.80
                    tight_curl = has_black and not any(not is_black_key(m) for _, m in notes)
                    compact_white = (not has_black) and (not wide_span) and len(notes) <= 2
                    wide_white_pair = (not has_black) and wide_span and len(notes) <= 2
                    pip_rest = 1.22 if tight_curl else (0.62 if compact_white else (0.86 if wide_white_pair else 0.52))
                    dip_rest = 0.62 if tight_curl else (0.34 if compact_white else (0.46 if wide_white_pair else 0.28))
                    mcp_nom = -0.50 if compact_white else (-0.44 if wide_white_pair else -0.53)
                    if f == 5:
                        abd_f5 = 0.52 if (4 in finger_targets and wide_span) else (0.35 if 4 in finger_targets else _INACTIVE_ABD_RAD[f])
                        q_nom[base : base + 4] = [abd_f5, mcp_nom, pip_rest, dip_rest]
                        if 4 in finger_targets:
                            w_reg[base] = 1.5
                    elif f == 4:
                        abd_f4 = 0.36 if (3 in finger_targets and wide_span) else (0.22 if 3 in finger_targets else (0.05 if wide_white_pair else (0.02 if wide_span else _INACTIVE_ABD_RAD[f])))
                        q_nom[base : base + 4] = [abd_f4, mcp_nom, pip_rest, dip_rest]
                        if 3 in finger_targets:
                            w_reg[base] = 1.5
                    else:
                        abd_f23 = (-0.04 if (wide_white_pair and f == 2) else _INACTIVE_ABD_RAD[f])
                        q_nom[base : base + 4] = [abd_f23, mcp_nom, 1.24 if tight_curl else (0.64 if compact_white else (0.88 if wide_white_pair else 0.54)), dip_rest]

        mujoco.mj_resetData(self.model, self.d_ik)
        base_w_tip = np.array([4200.0, 3200.0, 5200.0], dtype=float)
        white_note_set = {f for f, m in notes if not is_black_key(m)}
        white_outer_with_black_thumb = (
            rig.hand == "LH"
            and span_semitones >= 7
            and has_black
            and any(f == 1 and is_black_key(m) for f, m in notes)
            and any(f >= 4 and not is_black_key(m) for f, m in notes)
        )
        dist_y_limit = (
            -0.146
            if both_outer_black_mixed
            else (-0.142 if wide_black_thumb_f3 else (-0.136 if (short_black_thumb_f2 or white_outer_with_black_thumb) else -0.132))
        )

        for it in range(max_iters):
            self.d_ik.qpos[rig.qpos_idx] = q_cur
            mujoco.mj_kinematics(self.model, self.d_ik)
            mujoco.mj_comPos(self.model, self.d_ik)

            H = np.diag(w_reg)
            g = w_reg * (q_cur - q_nom)
            # Keep wrist elevated comfortably above keybed edge (>= 42 mm) so chords/jumps never drop the palm.
            if q_cur[2] < 0.042:
                w_zf = 16000.0 if q_cur[2] < 0.036 else 8000.0
                H[2, 2] += w_zf
                g[2] += w_zf * (q_cur[2] - 0.044)
            # Keep wrist pitch within natural biomechanical limits so inactive fingers never dip into keys.
            min_pitch = 0.02 if short_black_thumb_f2 else -0.12
            if q_cur[4] > 0.45 or q_cur[4] < min_pitch:
                pitch_clamped = min(0.45, max(min_pitch, float(q_cur[4])))
                w_pf = 12000.0 if short_black_thumb_f2 else 2400.0
                H[4, 4] += w_pf
                g[4] += w_pf * (q_cur[4] - pitch_clamped)
            max_err = 0.0
            clear_err = 0.0

            tip_pts: list[np.ndarray] = []
            for f in range(1, 6):
                sid = rig.tip_site_ids[f - 1]
                p_cur = self.d_ik.site_xpos[sid].copy()
                tip_pts.append(p_cur)
                mujoco.mj_jacSite(self.model, self.d_ik, self._jacp, None, sid)
                J = self._jacp[:, rig.dof_idx].copy()

                if f in finger_targets:
                    scale = tip_weights.get(f, 1.0) if tip_weights is not None else 1.0
                    W_tip = np.diag(base_w_tip * scale)
                    err = p_cur - finger_targets[f]
                    max_err = max(max_err, float(np.linalg.norm(err)))
                    H += J.T @ W_tip @ J
                    g += J.T @ (W_tip @ err)

                    # Keep white-key distal joint lifted clear of neighboring black keys (+12 mm height) when near black Y zone
                    if f in white_note_set and f >= 2 and (has_black or len(notes) >= 3):
                        dsid = rig.distal_site_ids[f - 1]
                        d_cur = self.d_ik.site_xpos[dsid].copy()
                        if d_cur[1] > dist_y_limit:
                            min_distal_z = (
                                0.0175
                                if both_outer_black_mixed
                                else (0.013 if (short_black_thumb_f2 or white_outer_with_black_thumb) else 0.016)
                            ) if finger_targets[f][2] < 0.010 else 0.026
                            if d_cur[2] < min_distal_z:
                                mujoco.mj_jacSite(self.model, self.d_ik, self._jacp, None, dsid)
                                Jdz = self._jacp[2:3, rig.dof_idx]
                                H += 3600.0 * (Jdz.T @ Jdz)
                                g += 3600.0 * Jdz.T @ np.array([d_cur[2] - (min_distal_z + 0.002)])
                    elif f == 1 and has_black:
                        dsid = rig.distal_site_ids[0]
                        d_cur = self.d_ik.site_xpos[dsid].copy()
                        if (
                            f not in white_note_set
                            and span_semitones >= 10
                            and any(ff in (4, 5) and ff in white_note_set for ff in finger_targets)
                            and d_cur[1] > -0.132
                            and finger_targets[1][2] < 0.010
                        ):
                            min_t_dz = 0.0155
                            if d_cur[2] < min_t_dz:
                                mujoco.mj_jacSite(self.model, self.d_ik, self._jacp, None, dsid)
                                Jdz = self._jacp[2:3, rig.dof_idx]
                                H += 3600.0 * (Jdz.T @ Jdz)
                                g += 3600.0 * Jdz.T @ np.array([d_cur[2] - (min_t_dz + 0.002)])
                        elif f in white_note_set and span_semitones >= 12 and finger_targets[1][2] < 0.010:
                            min_tw_dz = 0.0085
                            if d_cur[2] < min_tw_dz:
                                mujoco.mj_jacSite(self.model, self.d_ik, self._jacp, None, dsid)
                                Jdz = self._jacp[2:3, rig.dof_idx]
                                H += 3600.0 * (Jdz.T @ Jdz)
                                g += 3600.0 * Jdz.T @ np.array([d_cur[2] - (min_tw_dz + 0.002)])
                else:
                    # Suspended inactive finger: raise BOTH tip and distal joint safely clear above +12 mm black keys
                    min_tip_z = 0.032
                    if p_cur[2] < min_tip_z:
                        clear_err = max(clear_err, float(min_tip_z - p_cur[2]))
                        Jz = J[2:3, :]
                        H += 3200.0 * (Jz.T @ Jz)
                        g += 3200.0 * Jz.T @ np.array([p_cur[2] - (min_tip_z + 0.003)])
                    dsid = rig.distal_site_ids[f - 1]
                    d_cur = self.d_ik.site_xpos[dsid].copy()
                    min_dist_z = 0.030
                    if d_cur[2] < min_dist_z:
                        clear_err = max(clear_err, float(min_dist_z - d_cur[2]))
                        mujoco.mj_jacSite(self.model, self.d_ik, self._jacp, None, dsid)
                        Jdz = self._jacp[2:3, rig.dof_idx]
                        H += 3200.0 * (Jdz.T @ Jdz)
                        g += 3200.0 * Jdz.T @ np.array([d_cur[2] - (min_dist_z + 0.003)])

            # Inter-finger proximity repulsion preventing adjacent phalanx collisions (< 18 mm center distance)
            for fa in range(1, 5):
                fb = fa + 1
                diff = tip_pts[fa - 1] - tip_pts[fb - 1]
                dist = float(np.linalg.norm(diff))
                if dist < 0.018 and dist > 1e-6:
                    nvec = diff / dist
                    pen = 0.018 - dist
                    mujoco.mj_jacSite(self.model, self.d_ik, self._jacp, None, rig.tip_site_ids[fa - 1])
                    Ja = self._jacp[:, rig.dof_idx].copy()
                    mujoco.mj_jacSite(self.model, self.d_ik, self._jacp, None, rig.tip_site_ids[fb - 1])
                    Jb = self._jacp[:, rig.dof_idx].copy()
                    Jn = nvec @ (Ja - Jb)
                    H += 1800.0 * np.outer(Jn, Jn)
                    g += -1800.0 * pen * Jn

            if max_err < 0.00025 and clear_err < 0.002 and it >= 5:
                break

            H += 1e-4 * np.eye(28)
            P = sparse.csc_matrix(np.triu(H))
            l_bound = np.maximum(-0.25, rig.q_lo - q_cur)
            u_bound = np.minimum(0.25, rig.q_hi - q_cur)

            prob = osqp.OSQP(**_OSQP_KWARGS)
            prob.setup(
                P=P,
                q=g,
                A=self._A,
                l=l_bound,
                u=u_bound,
                verbose=False,
                eps_abs=1e-5,
                eps_rel=1e-5,
                max_iter=150,
            )
            res = prob.solve(**_OSQP_SOLVE_KWARGS)
            if res.x is None or not np.all(np.isfinite(res.x)):
                break
            dq = res.x
            q_cur = np.clip(q_cur + dq, rig.q_lo, rig.q_hi)
            if float(np.linalg.norm(dq)) < 2e-4 and clear_err < 0.002:
                break

        return q_cur

    def build_targets(
        self,
        hand: Hand,
        notes: list[tuple[int, int]],
        *,
        finger_x_offsets: Mapping[int, float] | None = None,
        finger_y_offsets: Mapping[int, float] | None = None,
    ) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray], bool]:
        """Build (hover, ready, contact, press, has_black) 3D fingertip targets for active notes."""
        has_black = any(is_black_key(midi) for _, midi in notes)
        hover_tgts: dict[int, np.ndarray] = {}
        ready_tgts: dict[int, np.ndarray] = {}
        contact_tgts: dict[int, np.ndarray] = {}
        press_tgts: dict[int, np.ndarray] = {}

        span_semitones = (max(m for _, m in notes) - min(m for _, m in notes)) if len(notes) > 1 else 0
        for f, midi in notes:
            x_m, y_m, black = _target_xy_m(
                hand,
                f,
                midi,
                notes,
                finger_x_offsets=finger_x_offsets,
                finger_y_offsets=finger_y_offsets,
            )
            r_m = M_HAND_PAD_RADIUS_MM[f] / 1000.0
            z_top = 0.012 if black else 0.0
            travel = 0.008 if black else 0.010
            has_white = any(not is_black_key(m) for _, m in notes)
            overdrive = 0.0048 if black else (0.0052 if len(notes) >= 4 else (0.0044 if len(notes) >= 3 else 0.0041))
            if len(notes) == 2 and has_black:
                wide_b_f3 = (
                    span_semitones >= 7
                    and any(ff == 1 and is_black_key(mm) for ff, mm in notes)
                    and any(ff == 3 and not is_black_key(mm) for ff, mm in notes)
                )
                if black:
                    overdrive = 0.0052 if wide_b_f3 else 0.0064
                elif any(ff < f and is_black_key(mm) for ff, mm in notes):
                    overdrive = 0.0092 if wide_b_f3 else 0.0068
                else:
                    overdrive = 0.0046 if f <= 3 else 0.0028
            elif f in (4, 5) and span_semitones >= 7 and len(notes) >= 3:
                has_inner_b = any(ff in (2, 3) and is_black_key(mm) for ff, mm in notes)
                overdrive = (
                    0.0074 if (black and len(notes) >= 4)
                    else (0.0080 if (black and not has_white) else (0.0064 if black else (0.0075 if (f == 5 and len(notes) >= 4) else (0.0074 if has_inner_b else 0.0066))))
                )
            elif black and f == 1 and len(notes) == 3 and has_white and any(ff in (4, 5) and is_black_key(m) for ff, m in notes):
                overdrive = 0.0060
            elif black and len(notes) >= 4:
                overdrive = 0.0068 if (f in (2, 3) and not any(is_black_key(m) and ff == 1 for ff, m in notes)) else 0.0048
            elif len(notes) == 3 and has_black and has_white and any(ff in (2, 3) and is_black_key(mm) for ff, mm in notes) and not any(ff in (1, 4, 5) and is_black_key(mm) for ff, mm in notes):
                overdrive = 0.0048 if black else 0.0072
            elif not black and f >= 2 and has_black and span_semitones >= 7:
                overdrive = 0.0072 if f != 3 else 0.0078
            hover_z = max(z_top + r_m + 0.010, 0.020 + r_m)
            hover_tgts[f] = np.array([x_m, y_m, hover_z], dtype=float)
            ready_tgts[f] = np.array([x_m, y_m, z_top + r_m + 0.0008], dtype=float)
            contact_tgts[f] = np.array([x_m, y_m, z_top - travel + r_m], dtype=float)
            press_tgts[f] = np.array([x_m, y_m, z_top - travel + r_m - overdrive], dtype=float)

        return hover_tgts, ready_tgts, contact_tgts, press_tgts, has_black

    def get_posture_pack(
        self,
        hand: Hand,
        notes: list[tuple[int, int]],
        *,
        wrist_prior: np.ndarray | None = None,
        wrist_prior_xy_weight: float = 10.0,
        finger_x_offsets: Mapping[int, float] | None = None,
        finger_y_offsets: Mapping[int, float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (q_hover, q_ready, q_contact, q_press) for a set of (finger, midi) notes."""
        prior_bucket = (
            tuple(round(float(v), 2) for v in wrist_prior) if wrist_prior is not None else None
        )
        offset_key = (
            tuple(sorted((int(k), round(float(v) * 10000)) for k, v in finger_x_offsets.items()))
            if finger_x_offsets
            else (),
            tuple(sorted((int(k), round(float(v) * 10000)) for k, v in finger_y_offsets.items()))
            if finger_y_offsets
            else (),
        )
        key = (hand, tuple(sorted(notes)), prior_bucket, round(wrist_prior_xy_weight, 1), offset_key)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        hover_tgts, ready_tgts, contact_tgts, press_tgts, has_black = self.build_targets(
            hand,
            notes,
            finger_x_offsets=finger_x_offsets,
            finger_y_offsets=finger_y_offsets,
        )
        span_semitones = (max(m for _, m in notes) - min(m for _, m in notes)) if len(notes) > 1 else 0
        tw: dict[int, float] | None = None
        if span_semitones >= 7:
            outer_fs = [f for f, _ in notes if f in (4, 5)]
            if outer_fs:
                tw = {max(outer_fs): 1.6}
                if span_semitones >= 12 and has_black and any(f == 1 and not is_black_key(m) for f, m in notes):
                    tw[1] = 2.0
            elif has_black and any(not is_black_key(m) and f >= 2 for f, m in notes):
                tw = {f: (1.7 if f == 3 else 1.5) for f, m in notes if f >= 2 and not is_black_key(m)}

        q_seed = None
        if has_black and len(notes) == 2 and any(f == 3 for f, _ in notes) and any(f == 1 and is_black_key(m) for f, m in notes):
            q_seed = self.solve_ik(
                hand,
                notes,
                hover_tgts,
                has_black=has_black,
                wrist_prior=wrist_prior,
                wrist_prior_xy_weight=wrist_prior_xy_weight,
            )
        q_contact = self.solve_ik(
            hand,
            notes,
            contact_tgts,
            q_init=q_seed,
            has_black=has_black,
            wrist_prior=wrist_prior,
            wrist_prior_xy_weight=wrist_prior_xy_weight,
            tip_weights=tw,
        )
        wrist_contact = q_contact[0:3].copy()
        lh_white_outer_black_thumb = (
            hand == "LH"
            and len(notes) == 2
            and has_black
            and (max(m for _, m in notes) - min(m for _, m in notes)) >= 7
            and any(f == 1 and is_black_key(m) for f, m in notes)
            and any(f >= 4 and not is_black_key(m) for f, m in notes)
        )
        q_press = self.solve_ik(
            hand,
            notes,
            press_tgts,
            q_init=q_contact,
            has_black=has_black,
            lock_wrist=wrist_contact,
            lock_wrist_xy_weight=800.0 if lh_white_outer_black_thumb else 80.0,
            lock_wrist_z_weight=2.5 if (has_black and len(notes) == 2) else 22.0,
            tip_weights=tw,
        )
        if wrist_prior is not None:
            rig = self.rig_index.hands[hand]
            self.d_ik.qpos[rig.qpos_idx] = q_press
            mujoco.mj_kinematics(self.model, self.d_ik)
            max_z_short = max(
                (
                    float(self.d_ik.site_xpos[rig.tip_site_ids[f - 1]][2] - press_tgts[f][2])
                    for f in press_tgts
                ),
                default=0.0,
            )
            max_3d_err = max(
                (
                    float(np.linalg.norm(self.d_ik.site_xpos[rig.tip_site_ids[f - 1]] - press_tgts[f]))
                    for f in press_tgts
                ),
                default=0.0,
            )
            if max_z_short > 0.004 or max_3d_err > 0.008:
                fb_pack = self.get_posture_pack(
                    hand,
                    notes,
                    wrist_prior=None,
                    wrist_prior_xy_weight=0.0,
                    finger_x_offsets=finger_x_offsets,
                    finger_y_offsets=finger_y_offsets,
                )
                self.d_ik.qpos[rig.qpos_idx] = fb_pack[3]
                mujoco.mj_kinematics(self.model, self.d_ik)
                fb_3d_err = max(
                    (
                        float(np.linalg.norm(self.d_ik.site_xpos[rig.tip_site_ids[f - 1]] - press_tgts[f]))
                        for f in press_tgts
                    ),
                    default=0.0,
                )
                if fb_3d_err + 0.001 < max_3d_err:
                    self._cache[key] = fb_pack
                    return fb_pack
        wrist_shifted = float(np.linalg.norm(q_press[0:2] - wrist_contact[0:2])) > 0.005
        wrist_anchor = wrist_contact.copy()
        if wrist_shifted:
            wrist_anchor[0:2] = q_press[0:2]
        q_ready = self.solve_ik(
            hand,
            notes,
            ready_tgts,
            q_init=q_press if wrist_shifted else q_contact,
            has_black=has_black,
            lock_wrist=wrist_anchor + np.array([0.0, 0.0, 0.002]),
            lock_wrist_xy_weight=800.0,
        )
        if has_black and (abs(float(q_press[5])) > 0.25 or abs(float(q_press[3])) > 0.22 or wrist_shifted):
            # Align hover roll & yaw with q_press on steeply angled black-key reaches so drops stay centered over targets.
            q_hover_prior = q_ready.copy()
            q_hover_prior[0:3] = wrist_anchor + np.array([0.0, 0.0, 0.008])
            q_hover_prior[3] = q_press[3]
            q_hover_prior[5] = q_press[5]
            w_hover_anchor = np.full(28, 0.008, dtype=float)
            w_hover_anchor[0:3] = [800.0, 800.0, 22.0]
            w_hover_anchor[3:10] = [4.0, 0.08, 16.0, 0.015, 0.015, 0.006, 0.012]
            for base in (12, 16, 20, 24):
                w_hover_anchor[base] = 0.025
            q_hover = self.solve_ik(
                hand,
                notes,
                hover_tgts,
                q_init=q_ready,
                has_black=has_black,
                q_anchor=q_hover_prior,
                q_anchor_weights=w_hover_anchor,
            )
        elif has_black and (abs(float(q_press[5])) > 0.13 or abs(float(q_press[3])) > 0.14):
            # Preserve free wrist roll on medium-angled 4-note chords while aligning hover yaw.
            q_hover_prior = q_ready.copy()
            q_hover_prior[0:3] = wrist_anchor + np.array([0.0, 0.0, 0.008])
            q_hover_prior[5] = q_press[5]
            w_hover_anchor = np.full(28, 0.008, dtype=float)
            w_hover_anchor[0:3] = [800.0, 800.0, 22.0]
            w_hover_anchor[3:10] = [0.25, 0.08, 14.0, 0.015, 0.015, 0.006, 0.012]
            for base in (12, 16, 20, 24):
                w_hover_anchor[base] = 0.025
            q_hover = self.solve_ik(
                hand,
                notes,
                hover_tgts,
                q_init=q_ready,
                has_black=has_black,
                q_anchor=q_hover_prior,
                q_anchor_weights=w_hover_anchor,
            )
        else:
            q_hover = self.solve_ik(
                hand,
                notes,
                hover_tgts,
                q_init=q_ready,
                has_black=has_black,
                lock_wrist=wrist_anchor + np.array([0.0, 0.0, 0.008]),
                lock_wrist_xy_weight=800.0,
            )
        result = (q_hover, q_ready, q_contact, q_press)
        self._cache[key] = result
        return result

    def get_postures(
        self,
        hand: Hand,
        notes: list[tuple[int, int]],
        *,
        wrist_prior: np.ndarray | None = None,
        wrist_prior_xy_weight: float = 10.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (q_hover, q_ready, q_press) for a set of (finger, midi) notes."""
        q_hover, q_ready, _, q_press = self.get_posture_pack(
            hand,
            notes,
            wrist_prior=wrist_prior,
            wrist_prior_xy_weight=wrist_prior_xy_weight,
        )
        return q_hover, q_ready, q_press

    def solve_held_transition(
        self,
        hand: Hand,
        held_notes: list[tuple[int, int]],
        all_target_notes: list[tuple[int, int]],
        q_from: np.ndarray,
        q_to: np.ndarray,
        alpha: float = 0.5,
    ) -> np.ndarray:
        """Compute intermediate posture pinning held fingertip(s) while entering fingers align high over target keys."""
        hover_tgts, ready_tgts, _, press_tgts, has_black = self.build_targets(hand, all_target_notes)
        held_fingers = {f for f, _ in held_notes}
        mid_tgts: dict[int, np.ndarray] = {}
        tip_weights: dict[int, float] = {}
        for f, _ in held_notes:
            mid_tgts[f] = press_tgts[f] + np.array([0.0, 0.0, -0.0006])
            tip_weights[f] = 3.2
        for f, _ in all_target_notes:
            if f not in held_fingers:
                mid_tgts[f] = np.array([hover_tgts[f][0], hover_tgts[f][1], max(float(hover_tgts[f][2]) - 0.002, 0.024)], dtype=float)
                tip_weights[f] = 2.4

        w_anchor = np.full(28, 0.008, dtype=float)
        w_anchor[0:8] = 1200.0
        for f in range(1, 6):
            sl = slice(8, 12) if f == 1 else slice(12 + (f - 2) * 4, 16 + (f - 2) * 4)
            if f in held_fingers:
                w_anchor[sl] = 0.40
            else:
                # Lift entering fingers cleanly at the knuckle while keeping distal curl aligned with destination.
                w_anchor[sl.start] = 0.08
                w_anchor[sl.start + 1] = 0.005
                w_anchor[sl.start + 2 : sl.stop] = 0.20

        q_mid = self.solve_ik(
            hand,
            all_target_notes,
            mid_tgts,
            q_init=q_to.copy(),
            has_black=has_black,
            max_iters=20,
            tip_weights=tip_weights,
            q_anchor=q_to,
            q_anchor_weights=w_anchor,
        )
        return q_mid

    def solve_substitution_bridge(
        self,
        hand: Hand,
        notes_during_bridge: list[tuple[int, int]],
        sub_midi: int,
        f_out: int,
        f_in: int,
        q_from: np.ndarray,
        q_to: np.ndarray,
        finger_x_offsets: Mapping[int, float] | None = None,
        finger_y_offsets: Mapping[int, float] | None = None,
    ) -> np.ndarray:
        """Solve simultaneous dual-pad bridge posture for silent finger substitution on the same key."""
        _, _, _, press_tgts, has_black = self.build_targets(
            hand,
            notes_during_bridge,
            finger_x_offsets=finger_x_offsets,
            finger_y_offsets=finger_y_offsets,
        )
        bridge_tgts = dict(press_tgts)
        bridge_tgts[f_out] = press_tgts[f_out] + np.array([0.0, 0.0, -0.0014], dtype=float)
        bridge_tgts[f_in] = press_tgts[f_in] + np.array([0.0, 0.0, -0.0012], dtype=float)
        q_seed = 0.5 * (q_from + q_to)
        tip_weights = {f: (2.4 if f in (f_out, f_in) else 1.5) for f, _ in notes_during_bridge}
        return self.solve_ik(
            hand,
            notes_during_bridge,
            bridge_tgts,
            q_init=q_seed,
            has_black=has_black,
            wrist_prior=q_seed[0:3].copy(),
            wrist_prior_xy_weight=14.0,
            max_iters=22,
            tip_weights=tip_weights,
        )


def apply_hand_impedance_control(
    data: mujoco.MjData,
    rig: HandRigIndices,
    q_des: np.ndarray,
    qd_des: np.ndarray,
) -> None:
    """Drive MuJoCo actuators with gravity/Coriolis compensation plus critically damped PD impedance."""
    q_cur = data.qpos[rig.qpos_idx]
    qd_cur = data.qvel[rig.dof_idx]
    data.ctrl[rig.act_idx] = (
        data.qfrc_bias[rig.dof_idx]
        + rig.kp * (q_des - q_cur)
        + rig.kd * (qd_des - qd_cur)
    )
