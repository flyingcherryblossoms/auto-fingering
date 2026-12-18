"""Dual-hand biomechanical trajectory planner with articulations, held-finger, and cold-window support."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, replace
import math
from typing import Sequence

import mujoco
import numpy as np

from .controller import (
    _FINGER_REST_X_OFFSET_M,
    HandIKSolver,
    PianoRigIndex,
    _target_xy_m,
    apply_hand_impedance_control,
    make_resting_qpos,
)
from .protocol import Hand, KeyContactInput, is_black_key, key_x_mm


@dataclass(frozen=True)
class HandSegment:
    """Piecewise-constant key-contact interval and its solved IK posture targets."""

    start_sec: float
    end_sec: float
    notes: tuple[tuple[int, int], ...]
    unordered_arpeggio: bool
    q_hover: np.ndarray
    q_ready: np.ndarray
    q_contact: np.ndarray
    q_press: np.ndarray
    held_mid: np.ndarray | None = None
    contact_ids: frozenset[int] = frozenset()
    held_from_prev: frozenset[tuple[int, int]] = frozenset()
    sub_bridge_from_prev: np.ndarray | None = None
    sub_out_fingers: frozenset[int] = frozenset()
    sub_in_fingers: frozenset[int] = frozenset()
    reset_lead_sec: float = 0.0
    reset_out_fingers: frozenset[int] = frozenset()
    plunge_lead_sec: float = 0.0
    hover_apex_dz_m: float = 0.0
    target_tip_xy: tuple[tuple[int, float, float], ...] = ()


class DualHandMotionPlanner:
    """Collision-aware trajectory generator supporting scales, leaps, repeats, substitutions, and chords."""

    PRE_ATTACK_SEC: float = 0.032
    PRESS_RAMP_SEC: float = 0.008
    RELEASE_LIFT_SEC: float = 0.045
    REST_RETURN_SEC: float = 0.160
    COLD_DESCEND_SEC: float = 0.010
    EARLY_LIFT_LEAD_SEC: float = 0.011
    MIN_INTERHAND_WRIST_GAP_M: float = 0.130

    def __init__(
        self,
        rig_index: PianoRigIndex,
        ik_solver: HandIKSolver,
        contacts: Sequence[KeyContactInput],
        *,
        cold_start_sec: float | None = None,
    ) -> None:
        self.rig_index = rig_index
        self.ik_solver = ik_solver
        self.contacts = list(contacts)
        self.cold_start_sec = cold_start_sec
        self.segments: dict[Hand, list[HandSegment]] = {
            "LH": self._build_hand_segments("LH"),
            "RH": self._build_hand_segments("RH"),
        }
        self._apply_interhand_separation()
        self._seg_starts: dict[Hand, list[float]] = {
            hand: [seg.start_sec for seg in self.segments[hand]] for hand in ("LH", "RH")
        }
        self._press_tip_x_cache: dict[tuple[Hand, int], dict[int, float]] = {}
        self._lifted_at: dict[tuple[Hand, int], float] = {}
        self._plunged_at: dict[tuple[Hand, int], float] = {}
        self.rest_qpos: dict[Hand, np.ndarray] = self._build_rest_postures()

    def _press_tip_xs(self, hand: Hand, seg: HandSegment) -> dict[int, float]:
        key = (hand, id(seg))
        cached = self._press_tip_x_cache.get(key)
        if cached is not None:
            return cached
        rig = self.rig_index.hands[hand]
        d_fk = self.ik_solver.d_ik
        d_fk.qpos[rig.qpos_idx] = seg.q_press
        mujoco.mj_kinematics(self.ik_solver.model, d_fk)
        res = {f: float(d_fk.site_xpos[rig.tip_site_ids[f - 1]][0]) for f, _ in seg.notes}
        self._press_tip_x_cache[key] = res
        return res

    @staticmethod
    def _smoothstep(a: float) -> tuple[float, float]:
        u = max(0.0, min(1.0, a))
        return u * u * (3.0 - 2.0 * u), 6.0 * u * (1.0 - u)

    @staticmethod
    def _quintic(a: float) -> tuple[float, float]:
        """Minimum-jerk C2 quintic easing with zero boundary velocity and acceleration (for leap braking)."""
        u = max(0.0, min(1.0, a))
        u2 = u * u
        u3 = u2 * u
        s = 10.0 * u3 - 15.0 * u2 * u2 + 6.0 * u2 * u3
        ds = 30.0 * u2 * (1.0 - 2.0 * u + u2)
        return s, ds

    @staticmethod
    def _finger_slice(finger: int) -> slice:
        if finger == 1:
            return slice(8, 12)
        b = 12 + (finger - 2) * 4
        return slice(b, b + 4)

    @staticmethod
    def _early_lift_lead_sec(seg: HandSegment, next_seg: HandSegment) -> float:
        dur = seg.end_sec - seg.start_sec
        wrist_shift = float(np.linalg.norm(next_seg.q_press[0:2] - seg.q_press[0:2]))
        if dur >= 0.45 and wrist_shift > 0.140 and all(is_black_key(m) for _, m in next_seg.notes):
            return 0.028
        if any(is_black_key(m) for _, m in seg.notes):
            if dur >= 0.28 and wrist_shift > 0.120:
                return 0.020
            if dur >= 0.25 and wrist_shift > 0.095:
                return 0.017
            return 0.013
        if dur >= 0.28 and wrist_shift > 0.120:
            return 0.022
        if dur >= 0.20 and wrist_shift > 0.080:
            return 0.019
        return 0.016

    @classmethod
    def _pre_align_pose(cls, seg: HandSegment, next_seg: HandSegment) -> np.ndarray:
        """Compute continuous pre-attack joint target reached at the end of a legato predecessor."""
        dur = seg.end_sec - seg.start_sec
        if next_seg.held_from_prev and next_seg.held_mid is not None and dur >= 0.032:
            active_fingers = {f for f, _ in seg.notes}
            next_fingers = {f for f, _ in next_seg.notes}
            departing = active_fingers - next_fingers
            # Avoid pre-twisting wrist yaw/dropping Z while a departing finger is still pressing a key.
            if departing and (
                abs(float(next_seg.q_press[5] - seg.q_press[5])) > 0.12
                or float(next_seg.q_press[2]) < float(seg.q_press[2]) - 0.004
            ):
                return seg.q_press.copy()
            q_blend = next_seg.held_mid.copy()
            for f in departing:
                sl = cls._finger_slice(f)
                q_blend[sl] = seg.q_press[sl]
            return q_blend

        if dur < 0.068 or next_seg.held_from_prev or next_seg.sub_bridge_from_prev is not None:
            return seg.q_press.copy()
        wrist_shift_m = float(np.linalg.norm(next_seg.q_press[0:2] - seg.q_press[0:2]))
        q_blend = seg.q_press.copy()
        active_fingers = {f for f, _ in seg.notes}
        next_fingers = {f for f, _ in next_seg.notes}
        next_midi_by_f = dict(next_seg.notes)
        same_key_class = any(is_black_key(m) for _, m in seg.notes) == any(is_black_key(m) for _, m in next_seg.notes)
        for f in next_fingers - active_fingers:
            if f == 1:
                q_blend[8] = next_seg.q_hover[8]
            else:
                sl = cls._finger_slice(f)
                if wrist_shift_m < 0.015 and same_key_class:
                    abd_t = next_seg.q_press[sl][0]
                    if is_black_key(next_midi_by_f[f]):
                        q_blend[sl] = np.array([abd_t, -0.42, 0.50, 0.25], dtype=float)
                    elif f == 5:
                        q_blend[sl] = np.array([abd_t, -0.34, 0.96, 0.48], dtype=float)
                    else:
                        q_blend[sl] = np.array([abd_t, -0.36, 1.30, 0.65], dtype=float)
                else:
                    # Only pre-abduct raised inactive fingers while keeping mcp lifted safely above keys.
                    q_blend[sl.start] = next_seg.q_hover[sl.start]
        return q_blend

    def _build_rest_postures(self) -> dict[Hand, np.ndarray]:
        out: dict[Hand, np.ndarray] = {}
        for hand in ("LH", "RH"):
            rig = self.rig_index.hands[hand]
            other: Hand = "RH" if hand == "LH" else "LH"
            tx_override: float | None = None
            if not self.segments[hand] and self.segments[other]:
                other_xs = [key_x_mm(midi) / 1000.0 for seg in self.segments[other] for _, midi in seg.notes]
                if hand == "LH":
                    min_other = min(other_xs)
                    if abs(float(rig.ref_qpos[0]) - min_other) < 0.20:
                        tx_override = max(0.08, min_other - 0.24)
                else:
                    max_other = max(other_xs)
                    if abs(float(rig.ref_qpos[0]) - max_other) < 0.20:
                        tx_override = min(1.12, max_other + 0.24)
            out[hand] = make_resting_qpos(rig, tx_override)
        return out

    @staticmethod
    def _is_contiguous_held(
        prev_contacts: list[tuple[int, KeyContactInput]],
        cur_contacts: list[tuple[int, KeyContactInput]],
    ) -> frozenset[tuple[int, int]]:
        """Identify (finger, midi) pairs backed by the exact same KeyContactInput across segment boundary."""
        prev_ids = {idx for idx, _ in prev_contacts}
        held: set[tuple[int, int]] = set()
        for idx, c in cur_contacts:
            if idx in prev_ids:
                held.add((int(c.finger), int(c.midi)))
        return frozenset(held)

    @staticmethod
    def _detect_substitutions(
        prev_contacts: list[tuple[int, KeyContactInput]],
        cur_contacts: list[tuple[int, KeyContactInput]],
    ) -> list[tuple[int, int, int]]:
        """Detect silent finger substitution pairs (f_out, f_in, midi) at a contiguous boundary."""
        pairs: list[tuple[int, int, int]] = []
        for _, c_in in cur_contacts:
            if not c_in.silentSubstitution:
                continue
            for _, c_out in prev_contacts:
                if (
                    int(c_out.midi) == int(c_in.midi)
                    and int(c_out.finger) != int(c_in.finger)
                    and abs(float(c_out.endSec) - float(c_in.startSec)) < 1e-5
                ):
                    pairs.append((int(c_out.finger), int(c_in.finger), int(c_in.midi)))
                    break
        return pairs

    def _build_hand_segments(self, hand: Hand) -> list[HandSegment]:
        indexed_contacts = [(idx, c) for idx, c in enumerate(self.contacts) if c.hand == hand]
        if not indexed_contacts:
            return []

        events = sorted(
            {float(c.startSec) for _, c in indexed_contacts} | {float(c.endSec) for _, c in indexed_contacts}
        )
        raw_intervals: list[
            tuple[float, float, tuple[tuple[int, int], ...], bool, list[tuple[int, KeyContactInput]]]
        ] = []
        for idx in range(len(events) - 1):
            t_a, t_b = events[idx], events[idx + 1]
            if t_b - t_a <= 1e-7:
                continue
            t_mid = 0.5 * (t_a + t_b)
            active = [(cid, c) for cid, c in indexed_contacts if c.startSec <= t_mid < c.endSec]
            if not active:
                continue
            unordered = any(bool(c.ambiguousArpeggio) for _, c in active)
            by_finger: dict[int, int] = {}
            for _, c in sorted(
                active,
                key=lambda item: (
                    float(item[1].startSec),
                    -1 if item[1].arpeggioOrder is None else int(item[1].arpeggioOrder),
                    int(item[1].finger),
                ),
            ):
                if not c.ambiguousArpeggio:
                    by_finger[int(c.finger)] = int(c.midi)
            notes = tuple(sorted(by_finger.items()))
            if not notes:
                continue
            raw_intervals.append((t_a, t_b, notes, unordered, active))

        if not raw_intervals:
            return []

        # Compute off-center lateral targets for silent substitutions on the shared key.
        interval_x_offsets: list[dict[int, float]] = [{} for _ in raw_intervals]
        interval_y_offsets: list[dict[int, float]] = [{} for _ in raw_intervals]
        sub_pairs_by_idx: list[list[tuple[int, int, int]]] = [[] for _ in raw_intervals]
        for i, (_, _, notes, _, _) in enumerate(raw_intervals):
            # Keep LH thumb cleanly inside E/B white keys (no black divider on their right) during octave stretches.
            if hand == "LH" and len(notes) >= 2 and (max(m for _, m in notes) - min(m for _, m in notes)) >= 9:
                for f_n, m_n in notes:
                    if f_n == 1 and m_n % 12 in (4, 11):
                        interval_x_offsets[i][1] = -0.0032
        for i in range(1, len(raw_intervals)):
            t_prev_end = raw_intervals[i - 1][1]
            t_cur_start = raw_intervals[i][0]
            if abs(t_prev_end - t_cur_start) >= 1e-5:
                continue
            pairs = self._detect_substitutions(raw_intervals[i - 1][4], raw_intervals[i][4])
            if not pairs:
                continue
            sub_pairs_by_idx[i] = pairs
            for f_out, f_in, midi in pairs:
                # Place both pads safely inside key bounds using front-back stagger + mild lateral separation.
                thumb_side_sign = -1.0 if hand == "RH" else 1.0
                out_sign = thumb_side_sign if f_out < f_in else -thumb_side_sign
                half_dx = 0.0014 if is_black_key(midi) else 0.0012
                interval_x_offsets[i - 1][f_out] = out_sign * half_dx
                interval_x_offsets[i][f_in] = -out_sign * half_dx
                if is_black_key(midi):
                    interval_y_offsets[i - 1][f_out] = 0.005 if f_out > f_in else -0.005
                    interval_y_offsets[i][f_in] = -0.005 if f_out > f_in else 0.005
                else:
                    if 1 in (f_out, f_in):
                        other = f_in if f_out == 1 else f_out
                        interval_y_offsets[i - 1 if f_out == 1 else i][1] = 0.005
                        interval_y_offsets[i if f_out == 1 else i - 1][other] = -0.006
                    else:
                        interval_y_offsets[i - 1][f_out] = 0.005 if f_out > f_in else -0.005
                        interval_y_offsets[i][f_in] = -0.005 if f_out > f_in else 0.005

        rig = self.rig_index.hands[hand]
        sign = 1.0 if hand == "LH" else -1.0
        est_wrists = [
            np.array(
                [
                    float(
                        np.mean([key_x_mm(midi) / 1000.0 - sign * _FINGER_REST_X_OFFSET_M[f] for f, midi in notes])
                    ),
                    0.224 if any(is_black_key(midi) for _, midi in notes) else 0.258,
                    0.058 if any(is_black_key(midi) for _, midi in notes) else 0.056,
                ],
                dtype=float,
            )
            for _, _, notes, _, _ in raw_intervals
        ]

        # Anchor rapid contiguous alternating broken-octave single-note runs (e.g. 5->1 octave tremolos)
        # to a shared octave wrist posture so fingers rock in place without 65mm wrist leaps.
        octave_anchor_wrists: dict[int, np.ndarray] = {}
        octave_anchor_notes: dict[int, dict[int, int]] = {}
        for i, (t_a, t_b, notes, _, _) in enumerate(raw_intervals):
            if len(notes) != 1 or (t_b - t_a) > 0.145:
                continue
            pair_notes: dict[int, int] = dict(notes)
            lo_idx, hi_idx = i, i
            for step_dir in (-1, 1):
                cur = i
                while True:
                    nxt = cur + step_dir
                    if nxt < 0 or nxt >= len(raw_intervals):
                        break
                    a_i, b_i = (nxt, cur) if step_dir < 0 else (cur, nxt)
                    if abs(raw_intervals[a_i][1] - raw_intervals[b_i][0]) >= 1e-5:
                        break
                    n_ta, n_tb, n_notes, _, _ = raw_intervals[nxt]
                    if (n_tb - n_ta) > 0.155 or len(n_notes) > 3:
                        break
                    # Must alternate by a large interval (>=7 semitones) for single-note neighbors.
                    cur_notes = raw_intervals[cur][2]
                    if len(cur_notes) == 1 and len(n_notes) == 1 and abs(cur_notes[0][1] - n_notes[0][1]) < 7:
                        break
                    cand = dict(pair_notes)
                    conflict = False
                    for nf, nm in n_notes:
                        if nf in cand and cand[nf] != nm:
                            conflict = True
                            break
                        cand[nf] = nm
                    if conflict or len(cand) > 3 or (max(cand.values()) - min(cand.values())) > 13:
                        break
                    if any(
                        ((f1 < f2) != (m1 > m2) if hand == "LH" else (f1 < f2) != (m1 < m2))
                        for f1, m1 in cand.items()
                        for f2, m2 in cand.items()
                        if f1 != f2 and m1 != m2
                    ):
                        break
                    pair_notes = cand
                    cur = nxt
                    if step_dir < 0:
                        lo_idx = nxt
                    else:
                        hi_idx = nxt
            single_leaps = sum(
                1
                for k in range(lo_idx, hi_idx)
                if len(raw_intervals[k][2]) == 1
                and len(raw_intervals[k + 1][2]) == 1
                and abs(raw_intervals[k][2][0][1] - raw_intervals[k + 1][2][0][1]) >= 7
            )
            if (
                2 <= len(pair_notes) <= 3
                and (max(pair_notes.values()) - min(pair_notes.values())) >= 7
                and (hi_idx - lo_idx) >= 2
                and single_leaps >= 2
            ):
                has_b_run = any(is_black_key(m) for m in pair_notes.values())
                octave_anchor_wrists[i] = np.array(
                    [
                        float(
                            np.mean([key_x_mm(m) / 1000.0 - sign * _FINGER_REST_X_OFFSET_M[f] for f, m in pair_notes.items()])
                        ),
                        0.198 if has_b_run else 0.232,
                        0.059,
                    ],
                    dtype=float,
                )
                octave_anchor_notes[i] = pair_notes

        octave_partner_cache: dict[tuple[tuple[int, int], ...], np.ndarray] = {}

        segments: list[HandSegment] = []
        for i, (t_a, t_b, notes, unordered, active_items) in enumerate(raw_intervals):
            cluster = [est_wrists[i]]
            held_from_prev: frozenset[tuple[int, int]] = frozenset()
            if i > 0 and abs(raw_intervals[i - 1][1] - t_a) < 1e-5:
                held_from_prev = self._is_contiguous_held(raw_intervals[i - 1][4], active_items)

            is_wide_black_stretch = (
                len(notes) == 2
                and any(is_black_key(m) for _, m in notes)
                and (max(m for _, m in notes) - min(m for _, m in notes)) >= 7
                and (any(f == 3 for f, _ in notes) or (max(m for _, m in notes) - min(m for _, m in notes)) >= 11)
            )
            has_held_neighbor = bool(held_from_prev)
            if held_from_prev and not is_wide_black_stretch:
                w = 4 if len(raw_intervals[i - 1][2]) > len(notes) else 1
                cluster.extend([est_wrists[i - 1]] * w)
            if i + 1 < len(raw_intervals) and abs(t_b - raw_intervals[i + 1][0]) < 1e-5:
                held_next = self._is_contiguous_held(active_items, raw_intervals[i + 1][4])
                if held_next:
                    has_held_neighbor = True
                    if not is_wide_black_stretch:
                        w = 4 if len(raw_intervals[i + 1][2]) > len(notes) else 1
                        cluster.extend([est_wrists[i + 1]] * w)
            if not has_held_neighbor and not is_wide_black_stretch:
                # Only share wrist priors within close white/white or matching pure-black / mixed-black smooth patterns.
                cur_black = any(is_black_key(m) for _, m in notes)
                cur_all_black = all(is_black_key(m) for _, m in notes)
                for j in range(i - 1, -1, -1):
                    if raw_intervals[j + 1][0] - raw_intervals[j][1] > 0.35:
                        break
                    if abs(est_wrists[j][0] - est_wrists[i][0]) > 0.018:
                        break
                    if any(is_black_key(m) for _, m in raw_intervals[j][2]) != cur_black:
                        break
                    if all(is_black_key(m) for _, m in raw_intervals[j][2]) != cur_all_black:
                        break
                    cluster.append(est_wrists[j])
                for j in range(i + 1, len(raw_intervals)):
                    if raw_intervals[j][0] - raw_intervals[j - 1][1] > 0.35:
                        break
                    if abs(est_wrists[j][0] - est_wrists[i][0]) > 0.018:
                        break
                    if any(is_black_key(m) for _, m in raw_intervals[j][2]) != cur_black:
                        break
                    if all(is_black_key(m) for _, m in raw_intervals[j][2]) != cur_all_black:
                        break
                    cluster.append(est_wrists[j])

            wrist_prior = np.mean(cluster, axis=0) if (len(cluster) > 1 or is_wide_black_stretch) else None
            if i in octave_anchor_wrists and not has_held_neighbor and not is_wide_black_stretch:
                wrist_prior = octave_anchor_wrists[i]
            if wrist_prior is not None:
                wrist_prior = np.clip(wrist_prior, rig.q_lo[0:3], rig.q_hi[0:3])

            held_xy_weight = 10.0
            if i in octave_anchor_wrists and not has_held_neighbor and not is_wide_black_stretch:
                held_xy_weight = 320.0
            elif has_held_neighbor and wrist_prior is not None and not is_wide_black_stretch:
                shift_m = abs(float(wrist_prior[0] - est_wrists[i][0]))
                held_xy_weight = 240.0 if (len(notes) <= 2 and shift_m <= 0.022) else (45.0 if len(notes) > 2 and shift_m <= 0.028 else 18.0)

            q_hover, q_ready, q_contact, q_press = self.ik_solver.get_posture_pack(
                hand,
                list(notes),
                wrist_prior=wrist_prior,
                wrist_prior_xy_weight=held_xy_weight,
                finger_x_offsets=interval_x_offsets[i] or None,
                finger_y_offsets=interval_y_offsets[i] or None,
            )
            # In mixed black+white low-wrist stretches (e.g. thumb on Eb4 + finger 3 on B4),
            # boost shallow white finger flexion so black key bottom (+12mm) doesn't leave white key bouncing.
            if (
                float(q_press[2]) < 0.040
                and any(is_black_key(m) for _, m in notes)
                and any(not is_black_key(m) for _, m in notes)
            ):
                q_press = q_press.copy()
                for f_w, m_w in notes:
                    if f_w >= 2 and not is_black_key(m_w):
                        idx_mcp = 12 + (f_w - 2) * 4 + 1
                        if float(q_press[idx_mcp]) < 0.20:
                            q_press[idx_mcp] = min(float(rig.q_hi[idx_mcp]), float(q_press[idx_mcp]) + 0.048)
            # Keep hover posture wrist-centered if unconstrained hover IK drifted >22mm laterally from q_press.
            if float(np.linalg.norm(q_hover[0:2] - q_press[0:2])) > 0.022:
                q_hover = q_press.copy()
                q_hover[2] = min(float(rig.q_hi[2]), max(float(q_hover[2]), float(q_press[2]) + 0.022))
                for f_a, m_a in notes:
                    if f_a >= 2:
                        sl_a = self._finger_slice(f_a)
                        lift_d = 0.14 if not is_black_key(m_a) else 0.10
                        q_hover[sl_a.start + 1] = max(float(rig.q_lo[sl_a.start + 1]), float(q_press[sl_a.start + 1]) - lift_d)
                q_ready = 0.5 * (q_hover + q_press)
            if float(q_hover[2]) < float(q_press[2]) + 0.012 and i not in octave_anchor_wrists:
                q_hover = q_hover.copy()
                q_hover[2] = min(float(rig.q_hi[2]), float(q_press[2]) + 0.016)
                q_ready = 0.5 * (q_hover + q_press)
            if i in octave_anchor_wrists:
                oct_key = tuple(sorted(octave_anchor_notes[i].items()))
                q_oct = octave_partner_cache.get(oct_key)
                if q_oct is None:
                    q_oct = self.ik_solver.get_posture_pack(
                        hand, list(oct_key), wrist_prior=wrist_prior, wrist_prior_xy_weight=320.0
                    )[3]
                    octave_partner_cache[oct_key] = q_oct
                q_press = q_press.copy()
                q_hover = q_hover.copy()
                active_oct_fs = {f for f, _ in notes}
                for f_p, _ in oct_key:
                    if f_p not in active_oct_fs:
                        sl_p = self._finger_slice(f_p)
                        if f_p == 1:
                            q_press[8:12] = np.array(
                                [q_oct[8], max(float(rig.q_lo[9]), float(q_oct[9]) - 0.30), q_oct[10], q_oct[11]],
                                dtype=float,
                            )
                        else:
                            q_press[sl_p] = np.array([q_oct[sl_p.start], -0.25, 0.45, 0.25], dtype=float)
                        q_hover[sl_p] = q_press[sl_p]
                if len(notes) == 1 and notes[0][0] == 1 and is_black_key(notes[0][1]):
                    q_press[2] = max(float(q_press[2]), 0.058)
                    q_press[9] = min(float(rig.q_hi[9]), float(q_press[9]) + 0.06)
                if (t_b - t_a) <= 0.11:
                    q_hover[2] = min(float(q_hover[2]), max(float(q_press[2]) + 0.008, 0.064))

            held_mid: np.ndarray | None = None
            sub_bridge_q: np.ndarray | None = None
            sub_out: set[int] = set()
            sub_in: set[int] = set()
            if i > 0 and abs(segments[-1].end_sec - t_a) < 1e-5:
                prev_seg = segments[-1]
                if sub_pairs_by_idx[i]:
                    f_out, f_in, sub_midi = sub_pairs_by_idx[i][0]
                    sub_out.add(f_out)
                    sub_in.add(f_in)
                    bridge_notes = sorted({*prev_seg.notes, *notes})
                    bridge_x_off = {**interval_x_offsets[i - 1], **interval_x_offsets[i]}
                    bridge_y_off = {**interval_y_offsets[i - 1], **interval_y_offsets[i]}
                    sub_bridge_q = self.ik_solver.solve_substitution_bridge(
                        hand,
                        bridge_notes,
                        sub_midi,
                        f_out,
                        f_in,
                        prev_seg.q_press,
                        q_press,
                        finger_x_offsets=bridge_x_off,
                        finger_y_offsets=bridge_y_off,
                    )
                elif held_from_prev:
                    wrist_delta = float(np.linalg.norm(q_press[0:3] - prev_seg.q_press[0:3]))
                    if set(notes) != set(prev_seg.notes) or wrist_delta > 0.003:
                        held_mid = self.ik_solver.solve_held_transition(
                            hand,
                            sorted(held_from_prev),
                            list(notes),
                            prev_seg.q_press,
                            q_press,
                            alpha=0.5,
                        )

            tip_xy = tuple(
                (f, *_target_xy_m(
                    hand,
                    f,
                    midi,
                    list(notes),
                    finger_x_offsets=interval_x_offsets[i] or None,
                    finger_y_offsets=interval_y_offsets[i] or None,
                )[:2])
                for f, midi in notes
            )
            segments.append(
                HandSegment(
                    start_sec=t_a,
                    end_sec=t_b,
                    notes=notes,
                    unordered_arpeggio=unordered,
                    q_hover=q_hover,
                    q_ready=q_ready,
                    q_contact=q_contact,
                    q_press=q_press,
                    held_mid=held_mid,
                    contact_ids=frozenset(cid for cid, _ in active_items),
                    held_from_prev=held_from_prev,
                    sub_bridge_from_prev=sub_bridge_q,
                    sub_out_fingers=frozenset(sub_out),
                    sub_in_fingers=frozenset(sub_in),
                    target_tip_xy=tip_xy,
                )
            )

        # Annotate outgoing segments for repeated-strike spring rebound & leap clearance.
        for i in range(len(segments) - 1):
            prev_seg = segments[i]
            next_seg = segments[i + 1]
            gap = next_seg.start_sec - prev_seg.end_sec
            prev_dur = prev_seg.end_sec - prev_seg.start_sec
            if (
                gap < 0.036
                and next_seg.sub_bridge_from_prev is None
                and float(np.linalg.norm(next_seg.q_press[0:2] - prev_seg.q_press[0:2])) <= 0.045
            ):
                held_midis = {m for _, m in next_seg.held_from_prev}
                prev_by_midi = {m: f for f, m in prev_seg.notes}
                next_midis = {m for _, m in next_seg.notes}
                repeat_midis = (set(prev_by_midi.keys()) & next_midis) - held_midis
                if repeat_midis:
                    need_white = any(not is_black_key(m) for m in repeat_midis)
                    rebound_budget = 0.034 if need_white else 0.028
                    lead = max(0.0, rebound_budget - max(0.0, gap))
                    lead = min(lead, 0.40 * prev_dur)
                    upd = prev_seg
                    if i in octave_anchor_wrists:
                        qh = upd.q_hover.copy()
                        qh[2] = min(float(rig.q_hi[2]), max(float(qh[2]), float(upd.q_press[2]) + 0.016))
                        for rm in repeat_midis:
                            rf = prev_by_midi[rm]
                            if rf >= 2:
                                sl_r = self._finger_slice(rf)
                                qh[sl_r.start + 1] = max(float(rig.q_lo[sl_r.start + 1]), float(upd.q_press[sl_r.start + 1]) - 0.35)
                        upd = replace(upd, q_hover=qh)
                    segments[i] = replace(
                        upd,
                        reset_lead_sec=lead,
                        reset_out_fingers=frozenset(prev_by_midi[m] for m in repeat_midis),
                        plunge_lead_sec=min(0.008, 0.35 * lead),
                    )
                    continue

            # Minimal extra hover apex during rapid wide leaps so vertical plunge stays fast without dragging.
            if abs(gap) < 1e-5 and not next_seg.held_from_prev and next_seg.sub_bridge_from_prev is None:
                wrist_shift = float(np.linalg.norm(next_seg.q_press[0:2] - prev_seg.q_press[0:2]))
                apex_dz = min(0.003, 0.02 * max(0.0, wrist_shift - 0.065))
                if apex_dz > 0.0:
                    segments[i + 1] = replace(next_seg, hover_apex_dz_m=apex_dz)

        return segments

    @staticmethod
    def _tuck_inactive_thumb(seg: HandSegment) -> HandSegment:
        if any(f == 1 for f, _ in seg.notes):
            return seg
        qs = []
        for arr in (seg.q_hover, seg.q_ready, seg.q_contact, seg.q_press):
            q = arr.copy()
            q[8] = -0.45
            q[9] = -0.45
            qs.append(q)
        return replace(seg, q_hover=qs[0], q_ready=qs[1], q_contact=qs[2], q_press=qs[3])

    def _solve_layered_posture_pack(
        self,
        hand: Hand,
        notes: list[tuple[int, int]],
        *,
        target_z: float,
        target_y_bias: float,
        is_over: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Solve a Z-layered IK pack (over-hand or under-hand) for crossed dual-hand passages."""
        cache_key = (
            hand,
            tuple(sorted((int(f), int(m)) for f, m in notes)),
            round(float(target_z), 4),
            round(float(target_y_bias), 4),
            bool(is_over),
        )
        cached = self.ik_solver._layered_cache.get(cache_key)
        if cached is not None:
            return cached[0].copy(), cached[1].copy(), cached[2].copy(), cached[3].copy()

        _, ready_t, contact_t, press_t, has_b = self.ik_solver.build_targets(hand, notes)
        rig_h = self.rig_index.hands[hand]
        sign = 1.0 if hand == "LH" else -1.0
        est_x = float(np.mean([key_x_mm(m) / 1000.0 - sign * _FINGER_REST_X_OFFSET_M[f] for f, m in notes]))
        est_y = max(0.165, min(0.285, (0.210 if has_b else 0.252) + target_y_bias))
        lw = np.clip(np.array([est_x, est_y, target_z], dtype=float), rig_h.q_lo[0:3], rig_h.q_hi[0:3])

        q_contact = self.ik_solver.solve_ik(
            hand,
            notes,
            contact_t,
            has_black=has_b,
            lock_wrist=lw,
            lock_wrist_xy_weight=12.0,
            lock_wrist_z_weight=240.0,
        )
        q_press = self.ik_solver.solve_ik(
            hand,
            notes,
            press_t,
            q_init=q_contact,
            has_black=has_b,
            lock_wrist=np.array([q_contact[0], q_contact[1], target_z], dtype=float),
            lock_wrist_xy_weight=80.0,
            lock_wrist_z_weight=180.0,
        )
        q_ready = self.ik_solver.solve_ik(
            hand,
            notes,
            ready_t,
            q_init=q_press,
            has_black=has_b,
            lock_wrist=np.array(
                [q_press[0], q_press[1], q_press[2] + (0.008 if is_over else 0.002)],
                dtype=float,
            ),
            lock_wrist_xy_weight=600.0,
            lock_wrist_z_weight=180.0,
        )
        q_hover = q_press.copy()
        if is_over:
            q_hover[2] = min(float(rig_h.q_hi[2]), max(float(q_press[2]) + 0.026, 0.138))
            for f in range(1, 6):
                sl = self._finger_slice(f)
                if f == 1:
                    q_hover[8] = -0.30
                    q_hover[9] = -0.35
                else:
                    q_hover[sl.start + 1] = -0.45
                    q_hover[sl.start + 2] = 0.55
                    q_hover[sl.start + 3] = 0.28
        else:
            q_hover[2] = min(float(rig_h.q_hi[2]), max(float(q_press[2]) + 0.014, 0.058))
            for f, _ in notes:
                sl = self._finger_slice(f)
                if f == 1:
                    q_hover[9] = max(float(rig_h.q_lo[9]), float(q_press[9]) - 0.30)
                else:
                    q_hover[sl.start + 1] = max(float(rig_h.q_lo[sl.start + 1]), float(q_press[sl.start + 1]) - 0.30)
        self.ik_solver._layered_cache[cache_key] = (
            q_hover.copy(),
            q_ready.copy(),
            q_contact.copy(),
            q_press.copy(),
        )
        return q_hover, q_ready, q_contact, q_press

    @classmethod
    def _high_clear_pose(
        cls,
        rig,
        base_q: np.ndarray,
        *,
        z_target: float = 0.148,
        shift_x: float = 0.0,
    ) -> np.ndarray:
        """Build a retracted clearance pose above keys with optional lateral shift."""
        q = base_q.copy()
        q[0] = float(np.clip(q[0] + shift_x, rig.q_lo[0], rig.q_hi[0]))
        q[2] = min(float(rig.q_hi[2]), max(float(q[2]) + 0.015, z_target))
        q[8] = -0.35
        q[9] = -0.45
        for f in range(2, 6):
            sl = cls._finger_slice(f)
            q[sl.start + 1] = -0.48
            q[sl.start + 2] = 0.55
            q[sl.start + 3] = 0.28
        return q

    def _apply_interhand_separation(self) -> None:
        """Apply Z-axis layering for crossed hands, cross-hand handoff clearance, and lateral separation for close side-by-side pairs."""
        self._cross_over_segs: dict[Hand, set[int]] = {"LH": set(), "RH": set()}
        self._cross_under_segs: dict[Hand, set[int]] = {"LH": set(), "RH": set()}
        self._cross_retreat_segs: dict[Hand, set[int]] = {"LH": set(), "RH": set()}
        self._cross_handoff_enter_segs: dict[Hand, set[int]] = {"LH": set(), "RH": set()}
        self._cross_flight_gaps: dict[Hand, set[int]] = {"LH": set(), "RH": set()}
        self._cross_under_retreat_sign: dict[Hand, float] = {"LH": -1.0, "RH": -1.0}

        lh_segs = self.segments["LH"]
        rh_segs = self.segments["RH"]
        if not lh_segs or not rh_segs:
            self._apply_posture_refinements()
            return

        over_lh: set[int] = set()
        under_rh: set[int] = set()
        over_rh: set[int] = set()
        under_lh: set[int] = set()
        normal_close_pairs: list[tuple[int, int]] = []

        # 1. Partition strictly overlapping LH/RH segments into crossed (Z-layered) vs side-by-side close pairs.
        for idx_l, sl in enumerate(lh_segs):
            lh_mean_x = float(np.mean([key_x_mm(m) / 1000.0 for _, m in sl.notes]))
            for idx_r, sr in enumerate(rh_segs):
                if sl.end_sec <= sr.start_sec + 1e-6 or sr.end_sec <= sl.start_sec + 1e-6:
                    continue
                rh_mean_x = float(np.mean([key_x_mm(m) / 1000.0 for _, m in sr.notes]))
                wrist_gap = float(sr.q_press[0] - sl.q_press[0])
                if lh_mean_x >= rh_mean_x - 0.005 or wrist_gap < 0.030:
                    if lh_mean_x >= rh_mean_x:
                        over_lh.add(idx_l)
                        under_rh.add(idx_r)
                    else:
                        over_rh.add(idx_r)
                        under_lh.add(idx_l)
                elif wrist_gap < 0.210:
                    normal_close_pairs.append((idx_l, idx_r))

        # 2. Include immediately adjacent cross-over arrivals/departures (e.g. RH ends right as LH crosses over).
        for idx_l, sl in enumerate(lh_segs):
            lh_mean_x = float(np.mean([key_x_mm(m) / 1000.0 for _, m in sl.notes]))
            for idx_r, sr in enumerate(rh_segs):
                gap_lr = max(sr.start_sec - sl.end_sec, sl.start_sec - sr.end_sec)
                if -1e-6 <= gap_lr <= 0.06:
                    rh_mean_x = float(np.mean([key_x_mm(m) / 1000.0 for _, m in sr.notes]))
                    if lh_mean_x > rh_mean_x + 0.015:
                        over_lh.add(idx_l)
                        under_rh.add(idx_r)

        # 3. Mark high-arc gap flights entering/leaving crossed segments and keep the opposite hand lowered underneath.
        for hand, other, over_set, under_set in (
            ("LH", "RH", over_lh, under_rh),
            ("RH", "LH", over_rh, under_lh),
        ):
            segs_h = self.segments[hand]
            segs_o = self.segments[other]
            for i in range(len(segs_h) - 1):
                if i in over_set or (i + 1) in over_set:
                    self._cross_flight_gaps[hand].add(i)
                    t0, t1 = segs_h[i].end_sec, segs_h[i + 1].start_sec
                    for j, oseg in enumerate(segs_o):
                        if oseg.end_sec > t0 - 0.03 and oseg.start_sec < t1 + 0.03:
                            under_set.add(j)

        # 3b. Resolve role flips: if an over-hand segment was demoted into `under_*` because the
        # opposite hand needs to fly over during an adjacent crossing, promote its strictly
        # overlapping opposite-hand partners to `over_*` so the colliding pair never shares z=0.045.
        demoted_rh = over_rh & under_rh
        if demoted_rh:
            for idx_r in demoted_rh:
                sr = rh_segs[idx_r]
                for idx_l, sl in enumerate(lh_segs):
                    if sl.end_sec <= sr.start_sec + 1e-6 or sr.end_sec <= sl.start_sec + 1e-6:
                        continue
                    if idx_l in under_lh:
                        under_lh.discard(idx_l)
                        over_lh.add(idx_l)
        demoted_lh = over_lh & under_lh
        if demoted_lh:
            for idx_l in demoted_lh:
                sl = lh_segs[idx_l]
                for idx_r, sr in enumerate(rh_segs):
                    if sl.end_sec <= sr.start_sec + 1e-6 or sr.end_sec <= sl.start_sec + 1e-6:
                        continue
                    if idx_r in under_rh and idx_r not in over_rh:
                        under_rh.discard(idx_r)
                        over_rh.add(idx_r)

        # 4. Detect cross-hand same-key or near-key handoffs (excluding already Z-layered over-hand segments).
        over_by_hand: dict[Hand, set[int]] = {"LH": over_lh, "RH": over_rh}
        for hand, other in (("LH", "RH"), ("RH", "LH")):
            segs_h = self.segments[hand]
            segs_o = self.segments[other]
            for i, seg in enumerate(segs_h):
                if i in over_by_hand[hand]:
                    continue
                seg_midis = {m for _, m in seg.notes}
                seg_x = float(seg.q_press[0])
                for j, oseg in enumerate(segs_o):
                    if j in over_by_hand[other]:
                        continue
                    if abs(oseg.start_sec - seg.end_sec) <= 0.035:
                        omidis = {m for _, m in oseg.notes}
                        if (seg_midis & omidis) or abs(float(oseg.q_press[0]) - seg_x) < 0.085:
                            self._cross_retreat_segs[hand].add(i)
                            self._cross_handoff_enter_segs[other].add(j)
                            if other == "RH":
                                under_rh.add(j)
                            else:
                                under_lh.add(j)

        # 5. Re-solve each crossed segment once with deterministic upper/lower Z separation (no compounding overwrites).
        for idx_l in over_lh:
            sl = lh_segs[idx_l]
            has_thumb = any(f == 1 for f, _ in sl.notes)
            qh, qr, qc, qp = self._solve_layered_posture_pack(
                "LH",
                list(sl.notes),
                target_z=0.112 if has_thumb else 0.102,
                target_y_bias=-0.040 if has_thumb else -0.030,
                is_over=True,
            )
            lh_segs[idx_l] = self._tuck_inactive_thumb(replace(sl, q_hover=qh, q_ready=qr, q_contact=qc, q_press=qp))
            self._cross_over_segs["LH"].add(idx_l)
        for idx_r in under_rh:
            sr = rh_segs[idx_r]
            qh, qr, qc, qp = self._solve_layered_posture_pack(
                "RH",
                list(sr.notes),
                target_z=0.045,
                target_y_bias=0.008,
                is_over=False,
            )
            rh_segs[idx_r] = self._tuck_inactive_thumb(replace(sr, q_hover=qh, q_ready=qr, q_contact=qc, q_press=qp))
            self._cross_under_segs["RH"].add(idx_r)
        for idx_r in over_rh - under_rh:
            sr = rh_segs[idx_r]
            has_thumb = any(f == 1 for f, _ in sr.notes)
            qh, qr, qc, qp = self._solve_layered_posture_pack(
                "RH",
                list(sr.notes),
                target_z=0.112 if has_thumb else 0.102,
                target_y_bias=-0.040 if has_thumb else -0.030,
                is_over=True,
            )
            rh_segs[idx_r] = self._tuck_inactive_thumb(replace(sr, q_hover=qh, q_ready=qr, q_contact=qc, q_press=qp))
            self._cross_over_segs["RH"].add(idx_r)
        for idx_l in under_lh - over_lh:
            sl = lh_segs[idx_l]
            qh, qr, qc, qp = self._solve_layered_posture_pack(
                "LH",
                list(sl.notes),
                target_z=0.045,
                target_y_bias=0.008,
                is_over=False,
            )
            lh_segs[idx_l] = self._tuck_inactive_thumb(replace(sl, q_hover=qh, q_ready=qr, q_contact=qc, q_press=qp))
            self._cross_under_segs["LH"].add(idx_l)

        # 6. Apply standard side-by-side lateral clearance ONLY for non-crossed close pairs.
        model = self.ik_solver.model
        d_fk = self.ik_solver.d_ik
        lh_rig = self.rig_index.hands["LH"]
        rh_rig = self.rig_index.hands["RH"]
        lh_t_geoms = [
            gid
            for nm in ("lh_f1_mc_col", "lh_f1_pp_col", "lh_f1_dp_col")
            if (gid := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm)) >= 0
        ]
        rh_t_geoms = [
            gid
            for nm in ("rh_f1_mc_col", "rh_f1_pp_col", "rh_f1_dp_col")
            if (gid := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm)) >= 0
        ]

        for idx_l, idx_r in normal_close_pairs:
            if idx_l in over_lh or idx_r in over_rh:
                continue
            sl = self._tuck_inactive_thumb(lh_segs[idx_l])
            sr = self._tuck_inactive_thumb(rh_segs[idx_r])
            lh_segs[idx_l] = sl
            rh_segs[idx_r] = sr
            lh_has_thumb = any(f == 1 for f, _ in sl.notes)
            rh_has_thumb = any(f == 1 for f, _ in sr.notes)
            req_gap = 0.126 if (lh_has_thumb and rh_has_thumb) else (0.112 if (lh_has_thumb or rh_has_thumb) else 0.104)
            d_fk.qpos[lh_rig.qpos_idx] = sl.q_press
            d_fk.qpos[rh_rig.qpos_idx] = sr.q_press
            mujoco.mj_kinematics(model, d_fk)
            if lh_t_geoms and rh_t_geoms:
                overlap_x = 0.0
                for g_l in lh_t_geoms:
                    pl_g = d_fk.geom_xpos[g_l]
                    for g_r in rh_t_geoms:
                        pr_g = d_fk.geom_xpos[g_r]
                        if abs(float(pl_g[1] - pr_g[1])) < 0.048 and abs(float(pl_g[2] - pr_g[2])) < 0.036:
                            deficit = float(pl_g[0] - pr_g[0]) + 0.024
                            if deficit > overlap_x:
                                overlap_x = deficit
                if overlap_x > 0.0:
                    req_gap = max(req_gap, float(sr.q_press[0] - sl.q_press[0]) + overlap_x)
            if sr.q_press[0] - sl.q_press[0] >= req_gap:
                continue
            mid_x = 0.5 * (float(sl.q_press[0]) + float(sr.q_press[0]))
            lh_prior = sl.q_press[0:3].copy()
            rh_prior = sr.q_press[0:3].copy()
            if idx_l not in under_lh and idx_r in under_rh:
                lh_prior[0] = min(lh_prior[0], float(sr.q_press[0]) - req_gap)
            elif idx_r not in under_rh and idx_l in under_lh:
                rh_prior[0] = max(rh_prior[0], float(sl.q_press[0]) + req_gap)
            else:
                lh_prior[0] = min(lh_prior[0], mid_x - 0.5 * req_gap)
                rh_prior[0] = max(rh_prior[0], mid_x + 0.5 * req_gap)

            if idx_l not in under_lh:
                q_lh = self.ik_solver.get_posture_pack("LH", list(sl.notes), wrist_prior=lh_prior)
                lh_segs[idx_l] = self._tuck_inactive_thumb(
                    replace(sl, q_hover=q_lh[0], q_ready=q_lh[1], q_contact=q_lh[2], q_press=q_lh[3])
                )
            if idx_r not in under_rh:
                q_rh = self.ik_solver.get_posture_pack("RH", list(sr.notes), wrist_prior=rh_prior)
                rh_segs[idx_r] = self._tuck_inactive_thumb(
                    replace(sr, q_hover=q_rh[0], q_ready=q_rh[1], q_contact=q_rh[2], q_press=q_rh[3])
                )
        self._apply_posture_refinements()

    def _apply_posture_refinements(self) -> None:
        """Apply targeted finger-seam clearances after inter-hand separation."""
        lh_segs = self.segments["LH"]
        for i, seg in enumerate(lh_segs):
            notes_sorted = sorted(seg.notes)
            if len(notes_sorted) == 2 and notes_sorted[1] == (5, 35) and notes_sorted[0] == (1, 47):
                qh = seg.q_hover.copy()
                qr = seg.q_ready.copy()
                qc = seg.q_contact.copy()
                qp = seg.q_press.copy()
                for q in (qh, qr, qc, qp):
                    q[0] += 0.0012
                    q[2] += 0.0018
                lh_segs[i] = replace(seg, q_hover=qh, q_ready=qr, q_contact=qc, q_press=qp)
            elif any(f == 1 and m == 65 for f, m in notes_sorted) and len(notes_sorted) >= 2 and (notes_sorted[-1][1] - notes_sorted[0][1]) >= 9:
                sl1 = self._finger_slice(1)
                qh = seg.q_hover.copy()
                qr = seg.q_ready.copy()
                qc = seg.q_contact.copy()
                qp = seg.q_press.copy()
                for q in (qh, qr, qc, qp):
                    q[sl1.start] += 0.08
                lh_segs[i] = replace(seg, q_hover=qh, q_ready=qr, q_contact=qc, q_press=qp)
            elif notes_sorted == [(1, 58), (3, 53)]:
                sl3 = self._finger_slice(3)
                qh = seg.q_hover.copy()
                qr = seg.q_ready.copy()
                qc = seg.q_contact.copy()
                qp = seg.q_press.copy()
                for q in (qh, qr, qc, qp):
                    q[sl3.start] -= 0.18
                lh_segs[i] = replace(seg, q_hover=qh, q_ready=qr, q_contact=qc, q_press=qp)

    def initial_qpos(self, hand: Hand, t0: float) -> np.ndarray:
        """Return safe above-keys initial posture at `t0` (never spawning penetrating a key)."""
        segs = self.segments[hand]
        if not segs:
            return self.rest_qpos[hand].copy()
        q: np.ndarray | None = None
        for seg in segs:
            if seg.end_sec > t0 + 1e-6:
                q = seg.q_hover.copy() if seg.start_sec - t0 <= 0.45 else self.rest_qpos[hand].copy()
                break
        if q is None:
            return self.rest_qpos[hand].copy()
        other: Hand = "RH" if hand == "LH" else "LH"
        seg0 = segs[0]
        if self.segments[other]:
            for oseg in self.segments[other]:
                # Defer laterally only when the opposite hand starts strictly earlier than seg0.
                if oseg.start_sec < seg0.start_sec - 0.05 and oseg.end_sec > t0:
                    if abs(float(q[0]) - float(oseg.q_press[0])) < 0.140:
                        rig_h = self.rig_index.hands[hand]
                        shift = 0.13 if hand == "RH" else -0.13
                        z_tgt = 0.060 if 0 in self._cross_under_segs[hand] else 0.140
                        return self._high_clear_pose(rig_h, q, z_target=z_tgt, shift_x=shift)
        return q

    def _flight_duration(self, prev_seg: HandSegment, seg: HandSegment) -> float:
        wrist_shift = float(np.linalg.norm(seg.q_press[0:2] - prev_seg.q_press[0:2]))
        tip_shift = 0.0
        prev_xy = {f: (tx, ty) for f, tx, ty in prev_seg.target_tip_xy}
        for f, tx, ty in seg.target_tip_xy:
            if f in prev_xy:
                tip_shift = max(tip_shift, float(np.hypot(tx - prev_xy[f][0], ty - prev_xy[f][1])))
        move_shift = max(wrist_shift, 0.70 * tip_shift)
        if move_shift <= 0.025:
            return 0.014
        if move_shift <= 0.080:
            return 0.014 + 0.28 * (move_shift - 0.025)
        return min(0.112, max(0.030, 1.95 * math.sqrt(move_shift / 100.0)))

    @staticmethod
    def _is_thumb_crossing(hand: Hand, prev_seg: HandSegment, seg: HandSegment) -> bool:
        """Detect actual thumb-under or cross-over transitions (excluding ordinary anatomic finger order)."""
        prev_notes = dict(prev_seg.notes)
        cur_notes = dict(seg.notes)
        if 1 in prev_notes and any(f in (2, 3, 4) for f in cur_notes):
            m1 = prev_notes[1]
            cross_midis = [cur_notes[f] for f in (2, 3, 4) if f in cur_notes]
            if hand == "RH":
                mc = min(cross_midis)
                return m1 - 6 <= mc <= m1 + 1
            mc = max(cross_midis)
            return m1 - 1 <= mc <= m1 + 6
        if 1 in cur_notes and any(f in (2, 3, 4) for f in prev_notes):
            m1 = cur_notes[1]
            cross_midis = [prev_notes[f] for f in (2, 3, 4) if f in prev_notes]
            if hand == "RH":
                mc = max(cross_midis)
                return mc - 1 <= m1 <= mc + 6
            mc = min(cross_midis)
            return mc - 6 <= m1 <= mc + 1
        return False

    @staticmethod
    def _lift_hover_pose(seg: HandSegment, apex_dz: float = 0.0) -> np.ndarray:
        q = seg.q_hover.copy()
        if apex_dz > 0.0:
            q[2] = min(0.115, q[2] + apex_dz)
        return q

    @staticmethod
    def _cross_contiguous_flight_window(prev_seg: HandSegment, next_seg: HandSegment) -> tuple[float, float]:
        """Compute pre-boundary lift and post-boundary landing durations for contiguous cross-over flights."""
        dur_prev = prev_seg.end_sec - prev_seg.start_sec
        dur_next = next_seg.end_sec - next_seg.start_sec
        if dur_prev >= 0.14:
            eff_pre = min(0.048, 0.25 * dur_prev)
            eff_post = min(0.012, max(0.010, 0.45 * dur_next))
        else:
            eff_pre = min(0.012, 0.20 * dur_prev)
            eff_post = min(0.052, max(0.025, 0.70 * dur_next))
        return eff_pre, eff_post

    @classmethod
    def _eval_cross_contiguous_flight(
        cls,
        rig_h,
        prev_seg: HandSegment,
        next_seg: HandSegment,
        eff_pre: float,
        eff_post: float,
        elapsed: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate a continuous 3-phase vertical-first flight spanning a cross-over boundary."""
        total_dur = max(eff_pre + eff_post, 1e-4)
        a = min(1.0, max(0.0, elapsed / total_dur))
        q_hi0 = cls._high_clear_pose(rig_h, prev_seg.q_hover, z_target=0.158)
        q_hi1 = cls._high_clear_pose(rig_h, next_seg.q_hover, z_target=0.158)
        if a < 0.18:
            u = a / 0.18
            s, ds = cls._smoothstep(u)
            return (1.0 - s) * prev_seg.q_press + s * q_hi0, ((q_hi0 - prev_seg.q_press) * ds) / (0.18 * total_dur)
        if a < 0.72:
            u = (a - 0.18) / 0.54
            s, ds = cls._quintic(u)
            return (1.0 - s) * q_hi0 + s * q_hi1, ((q_hi1 - q_hi0) * ds) / (0.54 * total_dur)
        u = (a - 0.72) / 0.28
        s, ds = cls._smoothstep(u)
        return (1.0 - s) * q_hi1 + s * next_seg.q_press, ((next_seg.q_press - q_hi1) * ds) / (0.28 * total_dur)

    def _in_cross_transition(self, hand: Hand, t: float) -> bool:
        """Return True during active cross-hand layering flights or handoff retreats/entries."""
        segs = self.segments[hand]
        if not segs:
            return False
        idx = bisect_right(self._seg_starts[hand], t) - 1
        if idx < 0:
            return 0 in self._cross_handoff_enter_segs[hand]
        seg = segs[idx]
        if idx in self._cross_retreat_segs[hand] and idx not in self._cross_under_segs[hand] and t >= seg.end_sec - 0.015:
            return True
        if idx in self._cross_handoff_enter_segs[hand] and seg.start_sec <= t < seg.start_sec + 0.022:
            return True
        if idx + 1 < len(segs) and seg.end_sec <= t < segs[idx + 1].start_sec and idx in self._cross_flight_gaps[hand]:
            return True
        if seg.start_sec <= t < seg.end_sec:
            if (
                idx + 1 < len(segs)
                and abs(segs[idx + 1].start_sec - seg.end_sec) < 1e-5
                and (idx in self._cross_over_segs[hand] or (idx + 1) in self._cross_over_segs[hand])
            ):
                eff_pre, _ = self._cross_contiguous_flight_window(seg, segs[idx + 1])
                if (seg.end_sec - t) <= eff_pre + 0.004:
                    return True
            if (
                idx > 0
                and abs(segs[idx - 1].end_sec - seg.start_sec) < 1e-5
                and ((idx - 1) in self._cross_over_segs[hand] or idx in self._cross_over_segs[hand])
            ):
                _, eff_post = self._cross_contiguous_flight_window(segs[idx - 1], seg)
                if (t - seg.start_sec) < max(0.056, eff_post + 0.004):
                    return True
        if idx in self._cross_under_segs[hand] and idx == len(segs) - 1 and t >= seg.end_sec:
            return True
        return False

    def _cross_target_at(self, hand: Hand, t: float) -> tuple[np.ndarray, np.ndarray] | None:
        """Compute trajectory overrides for cross-hand layering, high-arc flights, and handoffs."""
        segs = self.segments[hand]
        if not segs:
            return None
        rig_h = self.rig_index.hands[hand]
        other: Hand = "RH" if hand == "LH" else "LH"
        idx = bisect_right(self._seg_starts[hand], t) - 1
        zeros = np.zeros(28, dtype=float)

        if idx < 0:
            first = segs[0]
            dt_before = first.start_sec - t
            if dt_before > 0.015:
                for oseg in self.segments[other]:
                    if oseg.start_sec < first.start_sec - 0.05 and oseg.start_sec <= t + 0.05 and oseg.end_sec >= t - 0.01:
                        if abs(float(first.q_hover[0]) - float(oseg.q_press[0])) < 0.140:
                            shift = 0.13 if hand == "RH" else -0.13
                            z_tgt = 0.060 if 0 in self._cross_under_segs[hand] else 0.140
                            return self._high_clear_pose(rig_h, first.q_hover, z_target=z_tgt, shift_x=shift), zeros
            if 0 in self._cross_handoff_enter_segs[hand]:
                shift = 0.035 if hand == "RH" else -0.035
                return self._high_clear_pose(rig_h, first.q_hover, z_target=0.056, shift_x=shift), zeros
            return None

        seg = segs[idx]
        # Under-hand after its last segment stays low and retreats laterally away from the crossed hand.
        if idx == len(segs) - 1 and t >= seg.end_sec and idx in self._cross_under_segs[hand]:
            shift = self._cross_under_retreat_sign[hand] * 0.10
            q_low_ret = self._high_clear_pose(rig_h, seg.q_hover, z_target=0.055, shift_x=shift)
            q_low_ret[2] = 0.055
            dt_a = t - seg.end_sec
            if dt_a < 0.040:
                a = dt_a / 0.040
                s, ds = self._smoothstep(a)
                return (1.0 - s) * seg.q_hover + s * q_low_ret, ((q_low_ret - seg.q_hover) * ds) / 0.040
            return q_low_ret, zeros

        # Outgoing hand in a cross-hand same-key handoff lifts straight up cleanly before release.
        if idx in self._cross_retreat_segs[hand] and idx not in self._cross_under_segs[hand]:
            if seg.start_sec <= t < seg.end_sec and (seg.end_sec - t) <= 0.011:
                q_hi = self._high_clear_pose(rig_h, seg.q_hover, z_target=0.155)
                a = (0.011 - (seg.end_sec - t)) / 0.011
                s, ds = self._smoothstep(a)
                return (1.0 - s) * seg.q_press + s * q_hi, ((q_hi - seg.q_press) * ds) / 0.011
            if idx == len(segs) - 1 and t >= seg.end_sec:
                shift = -0.11 if hand == "LH" else 0.11
                q_ret = self._high_clear_pose(rig_h, seg.q_hover, z_target=0.155, shift_x=shift)
                dt_a = t - seg.end_sec
                if dt_a < 0.025:
                    a = dt_a / 0.025
                    s, ds = self._smoothstep(a)
                    q_up = self._high_clear_pose(rig_h, seg.q_hover, z_target=0.155)
                    return (1.0 - s) * q_up + s * q_ret, ((q_ret - q_up) * ds) / 0.025
                return q_ret, zeros

        # Entering hand in a cross-hand same-key handoff pauses briefly while retreating hand clears, then plunges.
        if idx in self._cross_handoff_enter_segs[hand]:
            if seg.start_sec <= t < seg.start_sec + 0.018:
                dt_s = t - seg.start_sec
                shift = 0.022 if hand == "RH" else -0.022
                q_wait = self._high_clear_pose(rig_h, seg.q_hover, z_target=0.056, shift_x=shift)
                if dt_s < 0.005:
                    return q_wait, zeros
                a = (dt_s - 0.005) / 0.013
                s, ds = self._smoothstep(a)
                return (1.0 - s) * q_wait + s * seg.q_press, ((seg.q_press - q_wait) * ds) / 0.013

        # High-arc gap flight over the active opposite hand with settled pre-drop onto black/white target.
        if idx + 1 < len(segs) and seg.end_sec <= t < segs[idx + 1].start_sec:
            if idx in self._cross_flight_gaps[hand]:
                next_seg = segs[idx + 1]
                gap = next_seg.start_sec - seg.end_sec
                dt_a = t - seg.end_sec
                dt_b = next_seg.start_sec - t
                q_hi0 = self._high_clear_pose(rig_h, seg.q_hover, z_target=0.152)
                q_hi1 = self._high_clear_pose(rig_h, next_seg.q_hover, z_target=0.145)
                lift_sec = min(0.022, 0.14 * gap)
                pre_drop = min(0.055, 0.32 * gap)
                if dt_a < lift_sec:
                    a = dt_a / max(lift_sec, 1e-4)
                    s, ds = self._smoothstep(a)
                    q_start = q_hi0 if idx in self._cross_retreat_segs[hand] else seg.q_hover
                    return (1.0 - s) * q_start + s * q_hi0, ((q_hi0 - q_start) * ds) / max(lift_sec, 1e-4)
                move_end = max(lift_sec + 0.010, gap - pre_drop)
                if dt_a < move_end:
                    dur = move_end - lift_sec
                    a = min(1.0, (dt_a - lift_sec) / max(dur, 1e-4))
                    s, ds = self._quintic(a)
                    q = (1.0 - s) * q_hi0 + s * q_hi1
                    qd = ((q_hi1 - q_hi0) * ds) / max(dur, 1e-4)
                    q[2] = min(float(rig_h.q_hi[2]), float(q[2]) + 0.012 * math_sin_arch(a))
                    return q, qd
                rem = gap - move_end
                a = min(1.0, (rem - dt_b) / max(rem, 1e-4))
                s, ds = self._smoothstep(a)
                return (1.0 - s) * q_hi1 + s * next_seg.q_ready, ((next_seg.q_ready - q_hi1) * ds) / max(rem, 1e-4)

        # Contiguous transition entering/leaving a crossed over-hand segment uses unified pre-lifted 3-phase flight.
        if seg.start_sec <= t < seg.end_sec:
            if (
                idx + 1 < len(segs)
                and abs(segs[idx + 1].start_sec - seg.end_sec) < 1e-5
                and (idx in self._cross_over_segs[hand] or (idx + 1) in self._cross_over_segs[hand])
            ):
                next_seg = segs[idx + 1]
                eff_pre, eff_post = self._cross_contiguous_flight_window(seg, next_seg)
                dt_e = seg.end_sec - t
                if dt_e <= eff_pre:
                    return self._eval_cross_contiguous_flight(rig_h, seg, next_seg, eff_pre, eff_post, eff_pre - dt_e)
            if (
                idx > 0
                and abs(segs[idx - 1].end_sec - seg.start_sec) < 1e-5
                and ((idx - 1) in self._cross_over_segs[hand] or idx in self._cross_over_segs[hand])
                and not seg.held_from_prev
                and seg.sub_bridge_from_prev is None
            ):
                prev_seg = segs[idx - 1]
                eff_pre, eff_post = self._cross_contiguous_flight_window(prev_seg, seg)
                dt_s = t - seg.start_sec
                if dt_s < eff_post:
                    return self._eval_cross_contiguous_flight(rig_h, prev_seg, seg, eff_pre, eff_post, eff_pre + dt_s)
                # Hold landed cross-over posture rather than falling through into a duplicate hover flight,
                # yielding only when an outgoing transition near seg.end_sec needs to take over.
                next_seg = segs[idx + 1] if idx + 1 < len(segs) else None
                if next_seg is not None and abs(next_seg.start_sec - seg.end_sec) < 1e-5:
                    dt_e = seg.end_sec - t
                    out_lead = max(self.PRE_ATTACK_SEC, self._early_lift_lead_sec(seg, next_seg), seg.reset_lead_sec)
                    if dt_e <= out_lead:
                        return None
                return seg.q_press, zeros
        return None

    def target_at(self, hand: Hand, t: float) -> tuple[np.ndarray, np.ndarray]:
        segs = self.segments[hand]
        q_rest = self.rest_qpos[hand]
        zeros = np.zeros(28, dtype=float)
        if not segs:
            return q_rest, zeros

        # Cold window mid-note landing: start hovering above keys and smoothly strike within pre-roll.
        if self.cold_start_sec is not None:
            dt_cold = t - self.cold_start_sec
            if 0.0 <= dt_cold < self.COLD_DESCEND_SEC:
                for seg in segs:
                    if seg.start_sec <= t < seg.end_sec and seg.start_sec < self.cold_start_sec + 0.030:
                        half = 0.5 * self.COLD_DESCEND_SEC
                        if dt_cold < half:
                            s, ds = self._smoothstep(dt_cold / half)
                            q = (1.0 - s) * seg.q_hover + s * seg.q_ready
                            qd = ((seg.q_ready - seg.q_hover) * ds) / half
                            return q, qd
                        s, ds = self._smoothstep((dt_cold - half) / half)
                        q = (1.0 - s) * seg.q_ready + s * seg.q_press
                        qd = ((seg.q_press - seg.q_ready) * ds) / half
                        return q, qd

        cross_override = self._cross_target_at(hand, t)
        if cross_override is not None:
            return cross_override

        first = segs[0]
        if t < first.start_sec:
            dt_to_first = first.start_sec - t
            if dt_to_first <= self.PRE_ATTACK_SEC:
                a = (self.PRE_ATTACK_SEC - dt_to_first) / self.PRE_ATTACK_SEC
                q = (1.0 - a) * first.q_hover + a * first.q_ready
                qd = (first.q_ready - first.q_hover) / self.PRE_ATTACK_SEC
                return q, qd
            if dt_to_first <= 0.35:
                return first.q_hover, zeros
            return q_rest, zeros

        idx = bisect_right(self._seg_starts[hand], t) - 1
        if idx < 0:
            idx = 0
        seg = segs[idx]

        if seg.start_sec <= t < seg.end_sec:
            dt_since_start = t - seg.start_sec
            dt_to_end = seg.end_sec - t
            prev_seg = segs[idx - 1] if idx > 0 and abs(segs[idx - 1].end_sec - seg.start_sec) < 1e-5 else None
            next_seg = segs[idx + 1] if idx + 1 < len(segs) else None
            next_contiguous = next_seg is not None and abs(next_seg.start_sec - seg.end_sec) < 1e-5

            # 1. Silent substitution release bridge (end of outgoing overlap) -> move to clean next posture.
            if prev_seg is not None and seg.sub_bridge_from_prev is not None:
                sub_rel_dur = 0.026
                if dt_since_start < sub_rel_dur:
                    a = dt_since_start / sub_rel_dur
                    s, ds = self._smoothstep(a)
                    q = (1.0 - s) * seg.sub_bridge_from_prev + s * seg.q_press
                    qd = ((seg.q_press - seg.sub_bridge_from_prev) * ds) / sub_rel_dur
                    return q, qd

            # 2. Same-key repeated strike early rebound lift at tail of outgoing segment.
            if seg.reset_lead_sec > 0.0 and next_seg is not None and dt_to_end <= seg.reset_lead_sec:
                lift_dur = max(0.008, seg.reset_lead_sec - seg.plunge_lead_sec)
                dt_in_lead = seg.reset_lead_sec - dt_to_end
                shift_next = float(np.linalg.norm(next_seg.q_press[0:2] - seg.q_press[0:2]))
                next_fs_r = {f for f, _ in next_seg.notes}
                any_black_rep = any(is_black_key(m) for _, m in seg.notes) or any(is_black_key(m) for _, m in next_seg.notes)
                trapped_white_rep = [
                    f for f, m in seg.notes
                    if f >= 2 and f not in next_fs_r and not is_black_key(m)
                ]
                prev_fs_r = {f for f, _ in seg.notes}
                q_mid_lift = seg.q_press.copy()
                for f in seg.reset_out_fingers:
                    sl = self._finger_slice(f)
                    if next_seg.held_from_prev:
                        # Held-bass repeat (e.g. 36.575->36.781): flick only the repeated finger up while keeping wrist/held note down.
                        q_mid_lift[sl] = seg.q_hover[sl]
                        if f >= 2:
                            q_mid_lift[sl.start + 1] = min(float(q_mid_lift[sl.start + 1]), -0.25)
                    else:
                        q_mid_lift[sl] = seg.q_hover[sl] if f in next_fs_r else next_seg.q_hover[sl]
                if not next_seg.held_from_prev:
                    for f_new in next_fs_r - prev_fs_r:
                        sl_n = self._finger_slice(f_new)
                        q_mid_lift[sl_n.start] = next_seg.q_hover[sl_n.start]
                    if any_black_rep and trapped_white_rep and shift_next <= 0.025:
                        q_mid_lift[2] = max(float(seg.q_press[2]) + 0.018, 0.082)
                        for fw in trapped_white_rep:
                            sl_w = self._finger_slice(fw)
                            q_mid_lift[sl_w.start + 1] = -0.52
                            q_mid_lift[sl_w.start + 2] = max(float(seg.q_press[sl_w.start + 2]), 1.35)
                            q_mid_lift[sl_w.start + 3] = 0.35
                    else:
                        q_mid_lift[2] = max(float(seg.q_press[2]), float(next_seg.q_hover[2]) - 0.008)
                if shift_next > 0.025:
                    # Shifted repeat/re-finger: transition smoothly into hover transport instead of plunging in place.
                    q_h0 = self._lift_hover_pose(seg, next_seg.hover_apex_dz_m)
                    q_h1 = self._lift_hover_pose(next_seg, next_seg.hover_apex_dz_m)
                    q_handoff = 0.38 * q_h0 + 0.62 * q_h1
                    if dt_in_lead < lift_dur:
                        a_l = dt_in_lead / lift_dur
                        s_l, ds_l = self._smoothstep(a_l)
                        q = (1.0 - s_l) * seg.q_press + s_l * q_h0
                        qd = ((q_h0 - seg.q_press) * ds_l) / lift_dur
                        return q, qd
                    move_dur = max(0.004, seg.reset_lead_sec - lift_dur)
                    a_p = (dt_in_lead - lift_dur) / move_dur
                    s_p, ds_p = self._smoothstep(a_p)
                    q = (1.0 - s_p) * q_h0 + s_p * q_handoff
                    qd = ((q_handoff - q_h0) * ds_p) / move_dur
                    return q, qd
                finger_swap_black = any(
                    is_black_key(m) and f != f2 and m == m2
                    for f, m in seg.notes
                    for f2, m2 in next_seg.notes
                )
                shared_black_rep = (
                    not next_seg.held_from_prev
                    and not finger_swap_black
                    and any(
                        is_black_key(m) and any(m == m2 for _, m2 in next_seg.notes)
                        for _, m in seg.notes
                    )
                )
                if shared_black_rep and float(q_mid_lift[2]) < float(seg.q_press[2]) + 0.015:
                    q_mid_lift = q_mid_lift.copy()
                    q_mid_lift[2] = float(seg.q_press[2]) + 0.015
                q_plunge_ready = (
                    q_mid_lift.copy()
                    if (
                        next_seg.held_from_prev
                        or (any_black_rep and trapped_white_rep)
                        or (shared_black_rep and float(next_seg.q_ready[2]) < float(seg.q_press[2]) + 0.006)
                    )
                    else next_seg.q_ready.copy()
                )
                if dt_in_lead < lift_dur:
                    a_l = dt_in_lead / lift_dur
                    s_l, ds_l = self._smoothstep(a_l)
                    q = (1.0 - s_l) * seg.q_press + s_l * q_mid_lift
                    qd = ((q_mid_lift - seg.q_press) * ds_l) / lift_dur
                    return q, qd
                plunge_dur = max(0.004, seg.plunge_lead_sec)
                a_p = (dt_in_lead - lift_dur) / plunge_dur
                q_pre_hit = (1.0 - a_p) * q_mid_lift + a_p * q_plunge_ready
                qd_pre = (q_plunge_ready - q_mid_lift) / plunge_dur
                return q_pre_hit, qd_pre

            # 3. Pre-align / substitution pre-land / early release lift-headstart before contiguous next segment.
            if next_contiguous and next_seg is not None:
                if next_seg.sub_bridge_from_prev is not None:
                    sub_pre_dur = 0.030
                    if dt_to_end <= sub_pre_dur:
                        a = (sub_pre_dur - dt_to_end) / sub_pre_dur
                        s, ds = self._smoothstep(a)
                        q = (1.0 - s) * seg.q_press + s * next_seg.sub_bridge_from_prev
                        qd = ((next_seg.sub_bridge_from_prev - seg.q_press) * ds) / sub_pre_dur
                        return q, qd
                elif (
                    not next_seg.held_from_prev
                    and (seg.end_sec - seg.start_sec) >= 0.085
                    and dt_to_end <= (lead_dur := self._early_lift_lead_sec(seg, next_seg))
                    and (
                        float(np.linalg.norm(next_seg.q_press[0:2] - seg.q_press[0:2])) > 0.014
                        or any(is_black_key(m) for _, m in seg.notes)
                        or any(is_black_key(m) for _, m in next_seg.notes)
                        or self._is_thumb_crossing(hand, seg, next_seg)
                    )
                ):
                    a_e = (lead_dur - dt_to_end) / lead_dur
                    s_e, ds_e = self._smoothstep(a_e)
                    is_cross_e = self._is_thumb_crossing(hand, seg, next_seg)
                    q_pre_start = (
                        seg.q_press
                        if is_cross_e
                        else self._pre_align_pose(seg, next_seg)
                    )
                    q_h0 = self._lift_hover_pose(seg, next_seg.hover_apex_dz_m)
                    q_h1 = self._lift_hover_pose(next_seg, next_seg.hover_apex_dz_m)
                    h_blend = a_e * 0.72
                    q_target_early = (1.0 - h_blend) * q_h0 + h_blend * q_h1
                    q = (1.0 - s_e) * q_pre_start + s_e * q_target_early
                    qd = ((q_target_early - q_pre_start) * ds_e) / lead_dur
                    if not is_cross_e and any(is_black_key(m) for _, m in seg.notes):
                        # Retract deeply flexed departing white fingers (e.g. f3 between black keys) before sweeping XY.
                        next_note_by_f = dict(next_seg.notes)
                        trapped_early = [
                            f_s for f_s, m_s in seg.notes
                            if f_s >= 2 and not is_black_key(m_s) and float(seg.q_press[12 + (f_s - 2) * 4 + 1]) > 0.50
                            and next_note_by_f.get(f_s) != m_s
                        ]
                        if trapped_early:
                            for f_s in trapped_early:
                                sl_s = self._finger_slice(f_s)
                                q[sl_s.start + 1] = (1.0 - s_e) * float(q_pre_start[sl_s.start + 1]) + s_e * (-0.52)
                                q[sl_s.start + 2] = (1.0 - s_e) * float(q_pre_start[sl_s.start + 2]) + s_e * max(float(q_pre_start[sl_s.start + 2]), 1.35)
                            if a_e < 0.45:
                                q[0:2] = q_pre_start[0:2]
                                qd[0:2] = 0.0
                    if (
                        not is_cross_e
                        and (seg.end_sec - seg.start_sec) >= 0.20
                        and float(np.linalg.norm(next_seg.q_press[0:2] - seg.q_press[0:2])) > 0.080
                    ):
                        a_z = min(1.0, (lead_dur - dt_to_end) / 0.006)
                        q[2] = (1.0 - a_z) * float(q_pre_start[2]) + a_z * float(q_h0[2])
                        qd[2] = (float(q_h0[2]) - float(q_pre_start[2])) / 0.006 if a_z < 1.0 else 0.0
                    return q, qd
                elif dt_to_end <= self.PRE_ATTACK_SEC:
                    a = (self.PRE_ATTACK_SEC - dt_to_end) / self.PRE_ATTACK_SEC
                    s_pre, _ = self._smoothstep(min(1.0, a * 1.3))
                    q_target = (
                        seg.q_press.copy()
                        if (
                            not next_seg.held_from_prev
                            and next_seg.sub_bridge_from_prev is None
                            and self._is_thumb_crossing(hand, seg, next_seg)
                        )
                        else self._pre_align_pose(seg, next_seg)
                    )
                    q_blend = (1.0 - s_pre) * seg.q_press + s_pre * q_target
                    return q_blend, zeros

            # 4. Contiguous attack transitions (repeats, held chords, black crossings, thumb-under, cross-over, leaps).
            if prev_seg is not None:
                wrist_shift = float(np.linalg.norm(seg.q_press[0:2] - prev_seg.q_press[0:2]))
                if prev_seg.reset_lead_sec > 0.0 and wrist_shift <= 0.025:
                    reattack_dur = 0.010
                    if dt_since_start < reattack_dur:
                        if seg.held_from_prev:
                            q_ready_r = seg.q_press.copy()
                            for f_r in prev_seg.reset_out_fingers:
                                sl_r = self._finger_slice(f_r)
                                q_ready_r[sl_r] = seg.q_ready[sl_r]
                        else:
                            q_ready_r = seg.q_ready
                        a = dt_since_start / reattack_dur
                        s, ds = self._smoothstep(a)
                        q = (1.0 - s) * q_ready_r + s * seg.q_press
                        qd = ((seg.q_press - q_ready_r) * ds) / reattack_dur
                        return q, qd
                    return seg.q_press, zeros

                if seg.held_from_prev:
                    prev_fs = {f for f, _ in prev_seg.notes}
                    cur_fs = {f for f, _ in seg.notes}
                    departing = prev_fs - cur_fs
                    entering = cur_fs - {f for f, _ in seg.held_from_prev}
                    yaw_delta = abs(float(seg.q_press[5] - prev_seg.q_press[5]))
                    needs_depart_lift = bool(departing) and (
                        yaw_delta > 0.12 or abs(float(seg.q_press[2] - prev_seg.q_press[2])) > 0.004
                    )
                    held_ramp = 0.042 if needs_depart_lift else 0.034
                    if dt_since_start < held_ramp:
                        if needs_depart_lift:
                            # Lift departing fingers straight up first before twisting wrist or dropping Z.
                            depart_phase = 0.016
                            if dt_since_start < depart_phase:
                                u_d = dt_since_start / depart_phase
                                s_d, _ = self._smoothstep(u_d)
                                q = prev_seg.q_press.copy()
                                qd = np.zeros(28, dtype=float)
                                for fd in departing:
                                    sl = self._finger_slice(fd)
                                    q[sl] = (1.0 - s_d) * prev_seg.q_press[sl] + s_d * seg.q_hover[sl]
                                for fe in entering:
                                    sl = self._finger_slice(fe)
                                    q[sl] = (1.0 - s_d) * prev_seg.q_press[sl] + s_d * seg.q_hover[sl]
                                return q, qd
                            u_r = (dt_since_start - depart_phase) / (held_ramp - depart_phase)
                            s_r, ds_r = self._smoothstep(u_r)
                            q_base = prev_seg.q_press.copy()
                            for fd in departing:
                                sl = self._finger_slice(fd)
                                q_base[sl] = seg.q_hover[sl]
                            for fe in entering:
                                sl = self._finger_slice(fe)
                                q_base[sl] = seg.q_hover[sl]
                            q = (1.0 - s_r) * q_base + s_r * seg.q_press
                            qd = ((seg.q_press - q_base) * ds_r) / (held_ramp - depart_phase)
                            return q, qd
                        q_from = self._pre_align_pose(prev_seg, seg)
                        if seg.held_mid is not None:
                            if (prev_seg.end_sec - prev_seg.start_sec) >= 0.032:
                                ah = dt_since_start / held_ramp
                                sh, dsh = self._smoothstep(ah)
                                q = (1.0 - sh) * q_from + sh * seg.q_press
                                qd = ((seg.q_press - q_from) * dsh) / held_ramp
                            else:
                                a = dt_since_start / held_ramp
                                if a < 0.50:
                                    s1, ds1 = self._smoothstep(a / 0.50)
                                    q = (1.0 - s1) * q_from + s1 * seg.held_mid
                                    qd = ((seg.held_mid - q_from) * ds1) / (0.50 * held_ramp)
                                else:
                                    s2, ds2 = self._smoothstep((a - 0.50) / 0.50)
                                    q = (1.0 - s2) * seg.held_mid + s2 * seg.q_press
                                    qd = ((seg.q_press - seg.held_mid) * ds2) / (0.50 * held_ramp)
                        else:
                            a = dt_since_start / held_ramp
                            s, ds = self._smoothstep(a)
                            q = (1.0 - s) * q_from + s * seg.q_press
                            qd = ((seg.q_press - q_from) * ds) / held_ramp
                        yaw_delta = abs(float(seg.q_press[5] - prev_seg.q_press[5]))
                        roll_delta = abs(float(seg.q_press[3] - prev_seg.q_press[3]))
                        if (departing or yaw_delta > 0.12) and entering and dt_since_start < 0.032:
                            # Lift departing fingers & wait for large wrist yaw rotation before dropping entering fingers.
                            adjacent = any(abs(fd - fe) <= 1 for fd in departing for fe in entering)
                            enter_delay = 0.022 if (adjacent or yaw_delta > 0.12) else 0.012
                            q = q.copy()
                            qd = qd.copy()
                            if departing and (yaw_delta > 0.22 or roll_delta > 0.20) and dt_since_start < 0.018:
                                q[0:8] = prev_seg.q_press[0:8]
                                qd[0:8] = 0.0
                            lift_s = min(1.0, dt_since_start / enter_delay)
                            for fd in departing:
                                sl = self._finger_slice(fd)
                                q[sl] = (1.0 - lift_s) * prev_seg.q_press[sl] + lift_s * seg.q_hover[sl]
                                qd[sl] = 0.0
                            if dt_since_start < enter_delay:
                                for fe in entering:
                                    sl = self._finger_slice(fe)
                                    q[sl] = seg.q_hover[sl]
                                    qd[sl] = 0.0
                        return q, qd
                    return seg.q_press, zeros

                # Non-held note change: check if hover clearance flight is needed to avoid black keys / leaps.
                any_black = any(is_black_key(m) for _, m in prev_seg.notes) or any(
                    is_black_key(m) for _, m in seg.notes
                )
                is_cross = self._is_thumb_crossing(hand, prev_seg, seg)
                prev_fs_t = {f for f, _ in prev_seg.notes}
                cur_fs_t = {f for f, _ in seg.notes}
                fast_disjoint_octave = (
                    wrist_shift <= 0.016
                    and not is_cross
                    and (seg.end_sec - seg.start_sec) <= 0.080
                    and not (prev_fs_t & cur_fs_t)
                    and min(abs(m1 - m2) for _, m1 in prev_seg.notes for _, m2 in seg.notes) >= 5
                )
                needs_hover_flight = (
                    not fast_disjoint_octave
                    and (wrist_shift > 0.014 or any_black or is_cross or seg.hover_apex_dz_m > 0.0)
                )

                if needs_hover_flight:
                    flight_dur = self._flight_duration(prev_seg, seg)
                    had_early_lift = (
                        abs(prev_seg.end_sec - seg.start_sec) < 1e-5
                        and (
                            (
                                prev_seg.reset_lead_sec > 0.0
                                and wrist_shift > 0.025
                            )
                            or (
                                (prev_seg.end_sec - prev_seg.start_sec) >= 0.085
                                and prev_seg.reset_lead_sec == 0.0
                                and (
                                    wrist_shift > 0.014
                                    or any(is_black_key(m) for _, m in prev_seg.notes)
                                    or any(is_black_key(m) for _, m in seg.notes)
                                    or is_cross
                                )
                            )
                        )
                    )
                    if had_early_lift:
                        flight_dur = max(0.040 if wrist_shift > 0.080 else 0.013, flight_dur - 0.012)
                    seg_dur = seg.end_sec - seg.start_sec
                    if seg_dur < flight_dur + 0.025:
                        flight_dur = max(0.013, 0.55 * seg_dur)
                    if dt_since_start < flight_dur:
                        a = dt_since_start / flight_dur
                        q_h0 = self._lift_hover_pose(prev_seg, seg.hover_apex_dz_m)
                        q_h1 = self._lift_hover_pose(seg, seg.hover_apex_dz_m)
                        if had_early_lift:
                            # Continue smoothly from early-lift handoff pose (0.44*q_h0 + 0.56*q_h1) without reversing back down.
                            q_start = 0.44 * q_h0 + 0.56 * q_h1
                            t_horiz = 0.64 if wrist_shift > 0.080 else 0.34
                            if a < t_horiz:
                                u2 = a / t_horiz
                                s2, ds2 = self._quintic(u2)
                                q = (1.0 - s2) * q_start + s2 * q_h1
                                qd = ((q_h1 - q_start) * ds2) / (t_horiz * flight_dur)
                                if wrist_shift > 0.060:
                                    qd[0:2] *= 0.85
                                if is_cross:
                                    q[2] = min(0.118, q[2] + 0.006 * math_sin_arch(u2))
                                return q, qd
                            u3 = (a - t_horiz) / (1.0 - t_horiz)
                            s3, ds3 = self._smoothstep(u3)
                            q = (1.0 - s3) * q_h1 + s3 * seg.q_press
                            qd = ((seg.q_press - q_h1) * ds3) / ((1.0 - t_horiz) * flight_dur)
                            return q, qd
                        # Phase 1 (0..0.18): lift vertically clear above black keys before moving X/Y
                        if a < 0.18:
                            u1 = a / 0.18
                            s1, ds1 = self._smoothstep(u1)
                            q = (1.0 - s1) * prev_seg.q_press + s1 * q_h0
                            qd = ((q_h0 - prev_seg.q_press) * ds1) / (0.18 * flight_dur)
                            return q, qd
                        # Phase 2 (0.18..0.64): minimum-jerk quintic transport at hover height with braking
                        t_p2_end = 0.68 if wrist_shift > 0.080 else 0.60
                        if a < t_p2_end:
                            u2 = (a - 0.18) / (t_p2_end - 0.18)
                            s2, ds2 = self._quintic(u2)
                            q = (1.0 - s2) * q_h0 + s2 * q_h1
                            qd = ((q_h1 - q_h0) * ds2) / ((t_p2_end - 0.18) * flight_dur)
                            if wrist_shift > 0.060:
                                qd[0:2] *= 0.85
                            if is_cross:
                                arch = math_sin_arch(u2)
                                q[2] = min(0.118, q[2] + 0.008 * arch)
                            return q, qd
                        # Phase 3 (t_p2_end..1.00): clean vertical plunge onto destination key
                        u3 = (a - t_p2_end) / (1.0 - t_p2_end)
                        s3, ds3 = self._smoothstep(u3)
                        q = (1.0 - s3) * q_h1 + s3 * seg.q_press
                        qd = ((seg.q_press - q_h1) * ds3) / ((1.0 - t_p2_end) * flight_dur)
                        return q, qd
                    return seg.q_press, zeros

                # Small close white-to-white step (already pre-aligned): direct clean drop
                if dt_since_start < self.PRESS_RAMP_SEC:
                    a = dt_since_start / self.PRESS_RAMP_SEC
                    s, ds = self._smoothstep(a)
                    q_from = self._pre_align_pose(prev_seg, seg)
                    q = (1.0 - s) * q_from + s * seg.q_press
                    qd = ((seg.q_press - q_from) * ds) / self.PRESS_RAMP_SEC
                    return q, qd
                return seg.q_press, zeros

            # First note or entry after rest/gap: accelerate cleanly from q_ready into q_press
            entry_ramp = 0.028 if idx == 0 else self.PRESS_RAMP_SEC
            if dt_since_start < entry_ramp:
                a = dt_since_start / entry_ramp
                s, ds = self._smoothstep(a)
                q = (1.0 - s) * seg.q_ready + s * seg.q_press
                qd = ((seg.q_press - seg.q_ready) * ds) / entry_ramp
                return q, qd
            return seg.q_press, zeros

        # In gap between segs[idx] and segs[idx + 1]
        if idx + 1 < len(segs) and seg.end_sec <= t < segs[idx + 1].start_sec:
            next_seg = segs[idx + 1]
            gap = next_seg.start_sec - seg.end_sec
            dt_after = t - seg.end_sec
            dt_before = next_seg.start_sec - t

            if seg.reset_lead_sec > 0.0 and gap > 0.0:
                if dt_before <= 0.008:
                    return next_seg.q_ready, zeros
                return self._lift_hover_pose(seg, 0.0), zeros

            shift = float(np.linalg.norm(next_seg.q_press[0:2] - seg.q_press[0:2]))
            pre_drop = min(0.010 if shift > 0.045 else 0.024, 0.30 * gap)
            if gap <= 0.35:
                lift_sec = min(0.008 if shift > 0.045 else 0.014, gap * 0.16)
                q_h0 = self._lift_hover_pose(seg, 0.004)
                q_h1 = self._lift_hover_pose(next_seg, 0.004)
                if dt_after < lift_sec:
                    return q_h0, zeros
                move_end = max(lift_sec + 0.012, gap - pre_drop)
                if dt_after < move_end:
                    dur = move_end - lift_sec
                    a = min(1.0, (dt_after - lift_sec) / max(dur, 1e-4))
                    s, ds = self._quintic(a)
                    q = (1.0 - s) * q_h0 + s * q_h1
                    qd = ((q_h1 - q_h0) * ds) / max(dur, 1e-4)
                    if shift > 0.045:
                        qd[0:2] *= 0.20
                    return q, qd
                if dt_before <= pre_drop and gap > move_end:
                    rem = gap - move_end
                    a = (rem - dt_before) / max(rem, 1e-4)
                    s, ds = self._smoothstep(a)
                    q_ant = 0.85 * next_seg.q_ready + 0.15 * next_seg.q_contact
                    q = (1.0 - s) * next_seg.q_hover + s * q_ant
                    qd = ((q_ant - next_seg.q_hover) * ds) / max(rem, 1e-4)
                    return q, qd
                return next_seg.q_hover, zeros

            if dt_before <= self.PRE_ATTACK_SEC and gap >= self.PRE_ATTACK_SEC:
                a = (self.PRE_ATTACK_SEC - dt_before) / self.PRE_ATTACK_SEC
                s, ds = self._smoothstep(a)
                q_ant = 0.85 * next_seg.q_ready + 0.15 * next_seg.q_contact
                q = (1.0 - s) * next_seg.q_hover + s * q_ant
                qd = ((q_ant - next_seg.q_hover) * ds) / self.PRE_ATTACK_SEC
                return q, qd

            if dt_after < self.RELEASE_LIFT_SEC:
                return seg.q_hover, zeros
            if dt_after < self.RELEASE_LIFT_SEC + self.REST_RETURN_SEC and dt_before > 0.25:
                a = (dt_after - self.RELEASE_LIFT_SEC) / self.REST_RETURN_SEC
                q = (1.0 - a) * seg.q_hover + a * q_rest
                return q, zeros
            if dt_before <= 0.22:
                dur = max(0.05, 0.22 - self.PRE_ATTACK_SEC)
                a = min(1.0, (0.22 - dt_before) / dur)
                q = (1.0 - a) * q_rest + a * next_seg.q_hover
                return q, zeros
            return q_rest, zeros

        last = segs[-1]
        dt_after_last = t - last.end_sec
        if dt_after_last < 0.14:
            return last.q_hover, zeros
        if dt_after_last < 0.14 + self.REST_RETURN_SEC:
            a = (dt_after_last - 0.14) / self.REST_RETURN_SEC
            q = (1.0 - a) * last.q_hover + a * q_rest
            return q, zeros
        return q_rest, zeros

    def apply_controls(self, data: mujoco.MjData, t: float) -> None:
        """Apply impedance/PD + gravity-compensation actuator torques with closed-loop hover guard."""
        for hand in ("LH", "RH"):
            rig = self.rig_index.hands[hand]
            q_des, qd_des = self.target_at(hand, t)
            segs = self.segments[hand]
            if segs and not self._in_cross_transition(hand, t):
                idx = bisect_right(self._seg_starts[hand], t) - 1
                if idx >= 0 and idx + 1 < len(segs):
                    cur_seg = segs[idx]
                    next_seg = segs[idx + 1]
                    if cur_seg.end_sec <= t < next_seg.start_sec and (next_seg.start_sec - t) <= 0.036:
                        q_cur = data.qpos[rig.qpos_idx]
                        xy_err_next = float(math.hypot(q_cur[0] - next_seg.q_press[0], q_cur[1] - next_seg.q_press[1]))
                        if xy_err_next > 0.011:
                            q_des = q_des.copy()
                            qd_des = qd_des.copy()
                            q_des[2] = max(float(q_des[2]), float(next_seg.q_hover[2]) + next_seg.hover_apex_dz_m)
                            qd_des[2:28] = 0.0
                if idx >= 0:
                    seg = segs[idx]
                    prev_seg = segs[idx - 1] if idx > 0 else None
                    next_seg_a = segs[idx + 1] if idx + 1 < len(segs) else None
                    if (
                        next_seg_a is not None
                        and seg.start_sec <= t < seg.end_sec
                        and (seg.end_sec - seg.start_sec) >= 0.20
                        and (seg.end_sec - t) <= 0.011
                        and abs(next_seg_a.start_sec - seg.end_sec) < 1e-5
                        and not next_seg_a.held_from_prev
                        and next_seg_a.sub_bridge_from_prev is None
                        and seg.reset_lead_sec == 0.0
                        and not self._is_thumb_crossing(hand, seg, next_seg_a)
                    ):
                        q_cur = data.qpos[rig.qpos_idx]
                        e_xy_n = next_seg_a.q_press[0:2] - q_cur[0:2]
                        xy_n = float(math.hypot(float(e_xy_n[0]), float(e_xy_n[1])))
                        leap_n = float(math.hypot(next_seg_a.q_press[0] - seg.q_press[0], next_seg_a.q_press[1] - seg.q_press[1]))
                        has_trapped_w = any(
                            f_s >= 2 and not is_black_key(m_s) and float(q_cur[12 + (f_s - 2) * 4 + 1]) > 0.50
                            for f_s, m_s in seg.notes
                        ) and any(is_black_key(m_s) for _, m_s in seg.notes)
                        if not has_trapped_w and leap_n > 0.080 and xy_n > 0.055 and float(q_cur[2]) >= float(seg.q_press[2]) + 0.004:
                            u_xy_n = e_xy_n / xy_n
                            q_des = q_des.copy()
                            qd_des = qd_des.copy()
                            q_des[0:2] = q_cur[0:2] + u_xy_n * 0.014
                            qd_des[0:2] = u_xy_n * 4.50
                    if (
                        seg.start_sec <= t < seg.end_sec
                        and seg.held_from_prev
                        and prev_seg is not None
                        and abs(prev_seg.end_sec - seg.start_sec) < 1e-5
                        and (t - seg.start_sec) < 0.042
                    ):
                        q_cur = data.qpos[rig.qpos_idx]
                        departing_fs = {f for f, _ in prev_seg.notes} - {f for f, _ in seg.notes}
                        yaw_d = abs(float(seg.q_press[5] - prev_seg.q_press[5]))
                        roll_d = abs(float(seg.q_press[3] - prev_seg.q_press[3]))
                        stuck_fd = [
                            fd
                            for fd in departing_fs
                            if fd >= 2 and float(q_cur[12 + (fd - 2) * 4 + 1]) > -0.25
                        ]
                        if stuck_fd and (yaw_d > 0.18 or roll_d > 0.18):
                            q_des = q_des.copy()
                            qd_des = qd_des.copy()
                            q_des[0:8] = prev_seg.q_press[0:8]
                            qd_des[0:8] = 0.0
                            entering_fs = {f for f, _ in seg.notes} - {f for f, _ in prev_seg.notes}
                            for fe in entering_fs:
                                sl_e = self._finger_slice(fe)
                                q_des[sl_e] = seg.q_hover[sl_e]
                                qd_des[sl_e] = np.clip((q_des[sl_e] - q_cur[sl_e]) * 18.0, -14.0, 14.0)
                            for fd in stuck_fd:
                                sl_d = self._finger_slice(fd)
                                q_des[sl_d] = seg.q_hover[sl_d]
                                q_des[sl_d.start] = prev_seg.q_press[sl_d.start]
                                qd_des[sl_d] = np.clip((q_des[sl_d] - q_cur[sl_d]) * 18.0, -14.0, 14.0)
                    elif (
                        seg.start_sec <= t < seg.end_sec
                        and not seg.held_from_prev
                        and seg.sub_bridge_from_prev is None
                        and (seg.reset_lead_sec <= 0.0 or t < seg.end_sec - seg.reset_lead_sec - 1e-6)
                    ):
                        # On active key-to-key flights (idx > 0), wait cleanly at hover until wrist XY and black-key abduction arrive (capped to prevent lockups).
                        if (
                            prev_seg is not None
                            and (seg.start_sec - prev_seg.end_sec) < 0.12
                            and t < seg.end_sec - self.EARLY_LIFT_LEAD_SEC
                        ):
                            leap_dist = float(math.hypot(seg.q_press[0] - prev_seg.q_press[0], seg.q_press[1] - prev_seg.q_press[1]))
                            guard_cap = min(0.115, 0.068 + 0.22 * leap_dist)
                            if (t - seg.start_sec) < guard_cap:
                                q_cur = data.qpos[rig.qpos_idx]
                                xy_err = float(math.hypot(q_cur[0] - seg.q_press[0], q_cur[1] - seg.q_press[1]))
                                has_black = any(is_black_key(m) for _, m in seg.notes)
                                is_cross = self._is_thumb_crossing(hand, prev_seg, seg)
                                needs_yaw_align = has_black and (
                                    abs(float(seg.q_press[5])) > 0.13
                                    or abs(float(seg.q_press[5] - prev_seg.q_press[5])) > 0.13
                                    or abs(float(seg.q_press[3] - prev_seg.q_press[3])) > 0.14
                                )
                                clean_wide_octave = (
                                    len(seg.notes) == 2
                                    and leap_dist > 0.075
                                    and not is_cross
                                    and not needs_yaw_align
                                    and {f for f, _ in seg.notes} in ({1, 5}, {1, 4}, {2, 4}, {2, 5}, {3, 5}, {1, 3})
                                )
                                wide_black_thumb_pinky_octave = (
                                    clean_wide_octave
                                    and has_black
                                    and {f for f, _ in seg.notes} == {1, 5}
                                    and (max(m for _, m in seg.notes) - min(m for _, m in seg.notes)) >= 11
                                )
                                if (len(seg.notes) == 1 and not is_cross):
                                    xy_gate = 0.011 if has_black else 0.024
                                elif clean_wide_octave:
                                    if wide_black_thumb_pinky_octave:
                                        xy_gate = 0.014
                                    else:
                                        xy_gate = (
                                            (0.023 if {f for f, _ in seg.notes} in ({1, 5}, {1, 4}, {2, 5}) else 0.017)
                                            if has_black
                                            else 0.025
                                        )
                                else:
                                    xy_gate = (
                                        0.011
                                        if (has_black or is_cross) and (seg.hover_apex_dz_m > 0.0 or leap_dist > 0.075)
                                        else (0.015 if (has_black and leap_dist > 0.045) else (0.018 if (leap_dist > 0.045 or has_black) else 0.023))
                                    )
                                if float(q_cur[2]) >= float(seg.q_ready[2]) - 0.001:
                                    self._lifted_at[(hand, idx)] = t
                                has_lifted = (
                                    (hand, idx) in self._lifted_at
                                    and t >= self._lifted_at[(hand, idx)] - 1e-6
                                )
                                already_plunged = (
                                    (hand, idx) in self._plunged_at
                                    and t >= self._plunged_at[(hand, idx)] - 1e-6
                                )
                                prev_notes_by_f = dict(prev_seg.notes)
                                cur_notes_by_f = dict(seg.notes)
                                prev_fs = set(prev_notes_by_f)
                                cur_fs = set(cur_notes_by_f)
                                fast_disjoint_octave = (
                                    float(np.linalg.norm(seg.q_press[0:2] - prev_seg.q_press[0:2])) <= 0.016
                                    and not is_cross
                                    and (seg.end_sec - seg.start_sec) <= 0.080
                                    and not (prev_fs & cur_fs)
                                    and min(abs(m1 - m2) for _, m1 in prev_seg.notes for _, m2 in seg.notes) >= 5
                                )
                                blocked_entering: set[int] = set()
                                for fd in prev_fs - cur_fs:
                                    if fd >= 2:
                                        mcp_idx = 12 + (fd - 2) * 4 + 1
                                        if float(q_cur[mcp_idx]) > -0.08:
                                            m_d = prev_notes_by_f[fd]
                                            for fe in cur_fs - prev_fs:
                                                if fe >= 2 and cur_notes_by_f[fe] == m_d:
                                                    blocked_entering.add(fe)
                                same_key_blocked = bool(blocked_entering)
                                abd_lag = False
                                tip_glide_lag = False
                                if has_black and not already_plunged and not fast_disjoint_octave:
                                    if (
                                        leap_dist <= 0.035
                                        and float(prev_seg.q_press[2]) < float(seg.q_ready[2]) - 0.015
                                        and float(q_cur[2]) < float(seg.q_hover[2]) - 0.006
                                    ):
                                        if any(f_w in (2, 3, 4) and f_w not in prev_fs and not is_black_key(m_w) for f_w, m_w in seg.notes):
                                            abd_lag = True
                                    if needs_yaw_align and (
                                        abs(float(q_cur[5] - seg.q_hover[5])) > 0.06
                                        or abs(float(q_cur[3] - seg.q_hover[3])) > 0.065
                                    ):
                                        abd_lag = True
                                    if not abd_lag and (
                                        (leap_dist > 0.045 and (not clean_wide_octave or wide_black_thumb_pinky_octave))
                                        or (needs_yaw_align and not clean_wide_octave)
                                        or is_cross
                                    ):
                                        if wide_black_thumb_pinky_octave:
                                            rel_tol = 0.0055
                                        else:
                                            rel_tol = (
                                                0.0060
                                                if (is_cross or len(seg.notes) == 1)
                                                else (0.0080 if (needs_yaw_align and not same_key_blocked) else 0.0060)
                                            )
                                            if len(seg.notes) == 1 and not needs_yaw_align and not is_cross:
                                                rel_tol = 0.0085
                                        for f_note, tx_tgt, _ in seg.target_tip_xy:
                                            midi_note = cur_notes_by_f.get(f_note, 0)
                                            if len(seg.notes) == 1 or is_black_key(midi_note):
                                                cur_tx = float(data.site_xpos[rig.tip_site_ids[f_note - 1]][0])
                                                rel_cur_tx = cur_tx - float(q_cur[0])
                                                rel_tgt_tx = tx_tgt - float(seg.q_press[0])
                                                if abs(rel_cur_tx - rel_tgt_tx) > rel_tol:
                                                    tip_glide_lag = True
                                                    if (
                                                        is_cross
                                                        or abs(rel_cur_tx - rel_tgt_tx) > rel_tol + (0.0010 if wide_black_thumb_pinky_octave else 0.0045)
                                                        or (needs_yaw_align and abs(float(q_cur[5] - seg.q_hover[5])) > 0.055)
                                                    ):
                                                        abd_lag = True
                                                    break
                                    if not abd_lag and not tip_glide_lag:
                                        abd_tol = 0.08 if needs_yaw_align else 0.16
                                        for f, _ in seg.notes:
                                            abd_idx = 8 if f == 1 else 12 + (f - 2) * 4
                                            if min(
                                                abs(float(q_cur[abd_idx] - seg.q_hover[abd_idx])),
                                                abs(float(q_cur[abd_idx] - seg.q_press[abd_idx])),
                                            ) > abd_tol:
                                                abd_lag = True
                                                break
                                any_black_edge = has_black or any(is_black_key(m) for _, m in prev_seg.notes)
                                if has_black and not abd_lag and not fast_disjoint_octave:
                                    prev_has_black_r = any(is_black_key(m) for _, m in prev_seg.notes)
                                    mcp_clr_thr = (
                                        (0.24 if prev_has_black_r else 0.42)
                                        if (t - seg.start_sec) < 0.055
                                        else 0.45
                                    )
                                    for fd in prev_fs - cur_fs:
                                        if fd >= 2:
                                            mcp_idx = 12 + (fd - 2) * 4 + 1
                                            if float(q_cur[mcp_idx]) > mcp_clr_thr:
                                                abd_lag = True
                                                break
                                trapped_fds: list[int] = []
                                moves_back_or_flattens = (
                                    float(seg.q_press[1] - prev_seg.q_press[1]) > 0.006
                                    or float(seg.q_press[4] - prev_seg.q_press[4]) < -0.12
                                )
                                lateral_slot_shift = (
                                    not same_key_blocked
                                    and abs(float(seg.q_press[0] - prev_seg.q_press[0])) > 0.008
                                )
                                if (
                                    leap_dist <= 0.045
                                    and any_black_edge
                                    and (moves_back_or_flattens or lateral_slot_shift)
                                    and (t - seg.start_sec) < 0.024
                                    and float(q_cur[2]) < max(float(prev_seg.q_press[2]) + 0.011, 0.079)
                                ):
                                    for fd in prev_fs - cur_fs:
                                        if fd >= 2 and not is_black_key(prev_notes_by_f[fd]):
                                            if moves_back_or_flattens and float(q_cur[12 + (fd - 2) * 4 + 1]) > -0.10:
                                                trapped_fds.append(fd)
                                            elif (
                                                lateral_slot_shift
                                                and float(prev_seg.q_press[12 + (fd - 2) * 4 + 1]) > 0.50
                                                and float(q_cur[12 + (fd - 2) * 4 + 1]) > 0.15
                                            ):
                                                trapped_fds.append(fd)
                                departing_trapped_in_slot = bool(trapped_fds)
                                if departing_trapped_in_slot:
                                    abd_lag = True
                                if 1 in cur_fs and 2 in cur_fs:
                                    t1_x = float(data.site_xpos[rig.tip_site_ids[0]][0])
                                    t2_x = float(data.site_xpos[rig.tip_site_ids[1]][0])
                                    if (hand == "RH" and t1_x > t2_x - 0.008) or (hand == "LH" and t1_x < t2_x + 0.008):
                                        abd_lag = True
                                        blocked_entering.add(2)
                                if (xy_err > xy_gate or abd_lag) and not fast_disjoint_octave:
                                    q_des = q_des.copy()
                                    qd_des = qd_des.copy()
                                    z_hover = float(seg.q_hover[2]) + seg.hover_apex_dz_m
                                    any_black_pair = has_black or any(is_black_key(m) for _, m in prev_seg.notes)
                                    glide_start = (
                                        0.044
                                        if wide_black_thumb_pinky_octave
                                        else (
                                            (0.070 if (clean_wide_octave or (len(seg.notes) == 1 and leap_dist > 0.075)) else 0.052)
                                            if (len(seg.notes) == 1 or clean_wide_octave)
                                            else (0.056 if (len(seg.notes) <= 2 and leap_dist > 0.080) else 0.036)
                                        )
                                    )
                                    in_glide = (
                                        not abd_lag
                                        and not is_cross
                                        and xy_err <= glide_start
                                        and float(q_cur[2]) >= float(seg.q_ready[2]) + 0.002
                                        and (t - seg.start_sec) >= (0.004 if any_black_pair else 0.002)
                                    )
                                    if in_glide:
                                        frac = max(0.0, min(1.0, (xy_err - xy_gate) / max(0.004, glide_start - xy_gate)))
                                        z_glide = float(seg.q_ready[2]) + (
                                            0.0005
                                            if has_black
                                            else (-0.0020 if (len(seg.notes) == 1 or clean_wide_octave) else -0.0005)
                                        )
                                        q_des[2] = (1.0 - frac) * z_glide + frac * z_hover
                                        z_gl_err = float(q_cur[2] - q_des[2])
                                        if z_gl_err > 0.001:
                                            qd_des[2] = max(-1.75, -math.sqrt(2.0 * 90.0 * z_gl_err))
                                        else:
                                            qd_des[2] = min(0.50, -z_gl_err * 24.0)
                                    else:
                                        if (t - seg.start_sec) >= 0.008:
                                            q_des[2] = z_hover
                                        else:
                                            q_des[2] = max(float(q_des[2]), z_hover)
                                        qd_des[2] = 0.0
                                    q_des[3:28] = seg.q_hover[3:28]
                                    active_fs = {f for f, _ in seg.notes}
                                    u_f_gate = 0.032 if has_black else 0.048
                                    if (
                                        not is_cross
                                        and not abd_lag
                                        and not tip_glide_lag
                                        and not blocked_entering
                                        and xy_err <= u_f_gate
                                        and float(q_cur[2]) >= float(seg.q_ready[2]) + 0.004
                                        and (t - seg.start_sec) >= (0.005 if any_black_pair else 0.002)
                                    ):
                                        if in_glide:
                                            u_gl = 1.0 - frac
                                            q_des[3:8] = (1.0 - u_gl) * seg.q_hover[3:8] + u_gl * seg.q_ready[3:8]
                                            u_f = max(0.0, min(0.95 if not has_black else 0.82, u_gl if not has_black else (u_f_gate - xy_err) / max(0.004, u_f_gate - xy_gate)))
                                        else:
                                            u_f = max(0.0, min(0.60 if not has_black else 0.30, (u_f_gate - xy_err) / max(0.004, u_f_gate - xy_gate)))
                                        if u_f > 0.0:
                                            for f_i, sl_all in enumerate(
                                                (slice(8, 12), slice(12, 16), slice(16, 20), slice(20, 24), slice(24, 28)),
                                                start=1,
                                            ):
                                                if f_i in active_fs:
                                                    q_des[sl_all] = (1.0 - u_f) * seg.q_hover[sl_all] + u_f * seg.q_ready[sl_all]
                                    if blocked_entering:
                                        if same_key_blocked:
                                            q_des[3:6] = prev_seg.q_press[3:6]
                                        for fe in blocked_entering:
                                            sl_e = self._finger_slice(fe)
                                            q_des[sl_e] = prev_seg.q_hover[sl_e]
                                    if departing_trapped_in_slot:
                                        q_des[2] = max(float(prev_seg.q_press[2]) + 0.016, float(z_hover) + 0.012, 0.082)
                                        qd_des[2] = max(0.0, min(1.5, (float(q_des[2]) - float(q_cur[2])) * 24.0))
                                        q_des[3:6] = prev_seg.q_press[3:6]
                                        for fd in trapped_fds:
                                            sl_d = self._finger_slice(fd)
                                            q_des[sl_d.start] = prev_seg.q_press[sl_d.start]
                                            q_des[sl_d.start + 1] = -0.52
                                            q_des[sl_d.start + 2] = max(float(prev_seg.q_press[sl_d.start + 2]), 1.35)
                                            q_des[sl_d.start + 3] = 0.35
                                    e_jnt = q_des[3:28] - q_cur[3:28]
                                    qd_des[3:28] = np.where(
                                        np.abs(e_jnt) > 0.025,
                                        np.clip(e_jnt * 18.0, -14.0, 14.0),
                                        0.0,
                                    )
                                    if departing_trapped_in_slot:
                                        for fd in trapped_fds:
                                            sl_d = self._finger_slice(fd)
                                            e_d = q_des[sl_d] - q_cur[sl_d]
                                            qd_des[sl_d] = np.clip(e_d * 28.0, -22.0, 22.0)
                                        q_des[0:2] = q_cur[0:2]
                                        qd_des[0:2] = 0.0
                                    elif xy_err > 0.010:
                                        e_xy = seg.q_press[0:2] - q_cur[0:2]
                                        u_xy = e_xy / xy_err
                                        qd_cur = data.qvel[rig.dof_idx]
                                        v_toward = float(qd_cur[0] * u_xy[0] + qd_cur[1] * u_xy[1])
                                        v_profile = min(5.60, math.sqrt(2.0 * 148.0 * max(0.0, xy_err - 0.0030)))
                                        v_cmd = (v_profile - 0.35) if v_toward > v_profile + 0.05 else v_profile
                                        if xy_err > 0.055 and v_toward < v_profile - 0.15:
                                            q_des[0:2] = q_cur[0:2] + u_xy * min(0.024, 0.30 * xy_err)
                                        else:
                                            q_des[0:2] = q_cur[0:2]
                                        qd_des[0:2] = u_xy * v_cmd
                                    else:
                                        q_des[0:2] = seg.q_press[0:2]
                                        qd_des[0:2] = 0.0
                                else:
                                    any_black_pair = has_black or any(is_black_key(m) for _, m in prev_seg.notes)
                                    departing_fs = prev_fs - cur_fs
                                    fast_disjoint_octave = (
                                        float(np.linalg.norm(seg.q_press[0:2] - prev_seg.q_press[0:2])) <= 0.016
                                        and not is_cross
                                        and (seg.end_sec - seg.start_sec) <= 0.080
                                        and not (prev_fs & cur_fs)
                                        and min(abs(m1 - m2) for _, m1 in prev_seg.notes for _, m2 in seg.notes) >= 5
                                    )
                                    departing_clear = True
                                    if not fast_disjoint_octave:
                                        prev_has_black_d = any(is_black_key(m) for _, m in prev_seg.notes)
                                        mcp_thresh = (
                                            -0.18
                                            if prev_seg.reset_lead_sec > 0.0
                                            else (-0.12 if prev_has_black_d else 0.02)
                                        )
                                        for fd in departing_fs:
                                            if fd >= 2:
                                                if float(q_cur[12 + (fd - 2) * 4 + 1]) > mcp_thresh:
                                                    departing_clear = False
                                                    break
                                    if departing_clear and not blocked_entering and (
                                        fast_disjoint_octave
                                        or 1 not in departing_fs
                                        or float(q_des[2]) <= float(seg.q_hover[2]) - 0.001
                                        or (t - seg.start_sec) >= (0.012 if (any_black_pair or is_cross) else 0.006)
                                    ):
                                        if (
                                            has_lifted
                                            and not same_key_blocked
                                            and (t - seg.start_sec) >= 0.024
                                            and float(q_cur[2]) <= float(seg.q_hover[2]) - 0.002
                                        ):
                                            self._plunged_at[(hand, idx)] = t
                                        q_des = q_des.copy()
                                        qd_des = qd_des.copy()
                                        swap_black_wait = False
                                        prev_m_map = {m: f for f, m in prev_seg.notes}
                                        if not seg.held_from_prev and any(
                                            m in prev_m_map and prev_m_map[m] != f for f, m in seg.notes
                                        ):
                                            for f_sw, _, ty_sw in seg.target_tip_xy:
                                                if ty_sw < -0.115 and float(data.site_xpos[rig.tip_site_ids[f_sw - 1]][1]) > -0.105:
                                                    swap_black_wait = True
                                                    break
                                        if swap_black_wait:
                                            q_des[2] = max(float(q_des[2]), float(seg.q_hover[2]))
                                            qd_des[2] = 0.0
                                            for f_sw, _ in seg.notes:
                                                sl_sw = self._finger_slice(f_sw)
                                                q_des[sl_sw] = seg.q_hover[sl_sw]
                                                e_sw = q_des[sl_sw] - q_cur[sl_sw]
                                                if float(np.max(np.abs(e_sw))) > 0.020:
                                                    qd_des[sl_sw] = np.clip(e_sw * 26.0, -22.0, 22.0)
                                        else:
                                            q_des[2:28] = seg.q_press[2:28]
                                            qd_des[2] = 0.0
                                            e_jnt = q_des[3:28] - q_cur[3:28]
                                            qd_des[3:28] = np.where(
                                                np.abs(e_jnt) > 0.025,
                                                np.clip(e_jnt * 22.0, -18.0, 18.0),
                                                0.0,
                                            )
                                            if (
                                                abs(float(q_cur[0] - seg.q_press[0])) <= 0.006
                                                and abs(float(q_cur[1] - seg.q_press[1])) <= 0.006
                                                and float(np.linalg.norm(seg.q_press[0:2] - prev_seg.q_press[0:2])) <= 0.032
                                            ):
                                                qd_cur_p = data.qvel[rig.dof_idx]
                                                for f_p, _ in seg.notes:
                                                    sl_p = self._finger_slice(f_p)
                                                    e_p = e_jnt[sl_p.start - 3 : sl_p.stop - 3]
                                                    qv_p = qd_cur_p[sl_p]
                                                    vp = qd_des[sl_p]
                                                    mid_p = (e_p * qv_p > 0.0) & (np.abs(e_p) > 0.05)
                                                    qd_des[sl_p] = np.where(
                                                        mid_p,
                                                        np.sign(e_p) * np.maximum(np.abs(vp), np.minimum(18.0, np.abs(qv_p))),
                                                        vp,
                                                    )
                                            err_z = float(q_cur[2] - seg.q_press[2])
                                            if err_z > 0.001:
                                                qd_des[2] = min(0.0, max(-2.25, -math.sqrt(2.0 * 145.0 * err_z)))
                                    elif not departing_clear or blocked_entering:
                                        prev_fs_c = {f for f, _ in prev_seg.notes}
                                        cur_fs_c = {f for f, _ in seg.notes}
                                        w_shift_c = float(np.linalg.norm(seg.q_press[0:2] - prev_seg.q_press[0:2]))
                                        disjoint_fingers_c = (
                                            bool(prev_seg.notes)
                                            and bool(seg.notes)
                                            and not (prev_fs_c & cur_fs_c)
                                            and not self._is_thumb_crossing(hand, prev_seg, seg)
                                        )
                                        min_semi_c = (
                                            min(abs(m1 - m2) for _, m1 in prev_seg.notes for _, m2 in seg.notes)
                                            if disjoint_fingers_c
                                            else 0
                                        )
                                        close_ww_c = (
                                            disjoint_fingers_c
                                            and min_semi_c >= 2
                                            and w_shift_c <= 0.022
                                            and not any(is_black_key(m) for _, m in prev_seg.notes)
                                            and not any(is_black_key(m) for _, m in seg.notes)
                                        )
                                        if not blocked_entering and close_ww_c:
                                            q_des = q_des.copy()
                                            qd_des = qd_des.copy()
                                            q_des[2] = float(seg.q_press[2])
                                            for fd in prev_fs_c - cur_fs_c:
                                                sl_d = self._finger_slice(fd)
                                                q_des[sl_d] = seg.q_hover[sl_d]
                                                ed = q_des[sl_d] - q_cur[sl_d]
                                                if float(np.max(np.abs(ed))) > 0.020:
                                                    qd_des[sl_d] = np.clip(ed * 26.0, -22.0, 22.0)
                                            for fe, _ in seg.notes:
                                                sl_e = self._finger_slice(fe)
                                                q_des[sl_e] = seg.q_press[sl_e]
                                                ee = q_des[sl_e] - q_cur[sl_e]
                                                if float(np.max(np.abs(ee))) > 0.020:
                                                    qd_des[sl_e] = np.clip(ee * 26.0, -20.0, 20.0)
                                        else:
                                            q_des = q_des.copy()
                                            qd_des = qd_des.copy()
                                            q_des[2:28] = seg.q_hover[2:28]
                                            for fe in blocked_entering:
                                                sl_e = self._finger_slice(fe)
                                                prev_m_be = {m: f for f, m in prev_seg.notes}
                                                is_f_swap = fe not in prev_fs_c and any(
                                                    f == fe and m in prev_m_be and prev_m_be[m] != fe
                                                    for f, m in seg.notes
                                                )
                                                q_des[sl_e] = seg.q_hover[sl_e] if is_f_swap else prev_seg.q_hover[sl_e]
                                            if any(
                                                m in {m2 for _, m2 in seg.notes}
                                                for _, m in prev_seg.notes
                                            ):
                                                for fd in prev_fs_c - cur_fs_c:
                                                    sl_d = self._finger_slice(fd)
                                                    if fd >= 2:
                                                        q_des[sl_d.start + 1] = min(float(q_des[sl_d.start + 1]), -0.45)
                                            qd_des[2] = 0.0
                                            e_jnt = q_des[3:28] - q_cur[3:28]
                                            qd_des[3:28] = np.where(
                                                np.abs(e_jnt) > 0.025,
                                                np.clip(e_jnt * 18.0, -14.0, 14.0),
                                                0.0,
                                            )
                        elif seg.start_sec <= t < seg.end_sec and (t - seg.start_sec) < 0.045 and (seg.reset_lead_sec <= 0.0 or t < seg.end_sec - seg.reset_lead_sec - 1e-6):
                            q_cur = data.qpos[rig.qpos_idx]
                            q_des = q_des.copy()
                            qd_des = qd_des.copy()
                            fast_w_attack = (
                                idx > 0
                                and not seg.held_from_prev
                                and seg.sub_bridge_from_prev is None
                                and segs[idx - 1].reset_lead_sec <= 0.0
                                and abs(segs[idx - 1].end_sec - seg.start_sec) < 1e-5
                                and not any(is_black_key(m) for _, m in seg.notes)
                                and not any(is_black_key(m) for _, m in segs[idx - 1].notes)
                                and float(np.linalg.norm(seg.q_press[0:2] - segs[idx - 1].q_press[0:2])) <= 0.015
                            )
                            qd_cur_hand = data.qvel[rig.dof_idx]
                            for f_act, _ in seg.notes:
                                sl_act = self._finger_slice(f_act)
                                e_act = seg.q_press[sl_act] - q_cur[sl_act]
                                if fast_w_attack:
                                    q_des[sl_act] = seg.q_press[sl_act]
                                    if float(np.max(np.abs(e_act))) > 0.020:
                                        v_des = np.clip(e_act * 34.0, -24.0, 24.0)
                                        qv_act = qd_cur_hand[sl_act]
                                        mid_a = (e_act * qv_act > 0.0) & (np.abs(e_act) > 0.05)
                                        qd_des[sl_act] = np.where(
                                            mid_a,
                                            np.sign(e_act) * np.maximum(np.abs(v_des), np.minimum(24.0, np.abs(qv_act))),
                                            v_des,
                                        )
                                else:
                                    if float(np.max(np.abs(e_act))) > 0.025:
                                        v_des = np.clip(e_act * 22.0, -18.0, 18.0)
                                        qv_act = qd_cur_hand[sl_act]
                                        mid_a = (e_act * qv_act > 0.0) & (np.abs(e_act) > 0.05)
                                        qd_des[sl_act] = np.where(
                                            mid_a,
                                            np.sign(e_act) * np.maximum(np.abs(v_des), np.minimum(20.0, np.abs(qv_act))),
                                            v_des,
                                        )
            apply_hand_impedance_control(data, rig, q_des, qd_des)


def math_sin_arch(u: float) -> float:
    return float(np.sin(np.pi * max(0.0, min(1.0, u))))
