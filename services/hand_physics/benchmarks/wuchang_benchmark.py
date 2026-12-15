"""Continuous physics-step playback benchmark on 05-realworld-wuchang.musicxml (M preset)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import time

import mujoco

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from app.controller import HandIKSolver, PianoRigIndex  # noqa: E402
from app.planner import DualHandMotionPlanner  # noqa: E402
from app.protocol import (  # noqa: E402
    HAND_SIM_MAX_OVERLAP_MM,
    HAND_SIM_MIN_MIDI,
    Hand,
    KeyContactInput,
    is_black_key,
)
from app.simulator import DEFAULT_MJCF_PATH  # noqa: E402
from app.validator import (  # noqa: E402
    BLACK_STRIKE_THRESHOLD_MM,
    MIN_CONTACT_FORCE_N,
    RELEASE_TRANSIENT_SEC,
    WHITE_STRIKE_THRESHOLD_MM,
    evaluate_step_validation,
    inspect_contacts,
    read_key_depths_mm,
)

LEGACY_BASELINE_PASS_RATE_PCT: float = 84.67


@dataclass(frozen=True)
class WuchangBenchmarkReport:
    score_path: str
    mode: str
    hand_model: str
    timestep_sec: float
    total_steps: int
    passed_steps: int
    pass_rate_pct: float
    legacy_baseline_pct: float
    pass_rate_delta_pct: float
    visible_steps: int
    missing_contact_steps: int
    light_touch_steps: int
    timing_deviation_steps: int
    extra_key_steps: int
    collision_overlap_steps: int
    hidden_hand_steps: int
    unordered_arpeggio_steps: int
    ordered_contacts_total: int
    ordered_contacts_hit: int
    ordered_coverage_pct: float
    repeat_pairs_total: int
    repeat_pairs_reattacked: int
    warning_count: int | None
    high_risk_count: int | None
    early_release_count: int | None
    wall_time_sec: float
    top_issues: list[dict[str, object]]


def export_wuchang_payload(
    score_path: str = "test-corpus/05-realworld-wuchang.musicxml",
    *,
    mode: str = "classic",
    service_url: str = "http://127.0.0.1:8765",
) -> dict[str, object]:
    exporter = Path(__file__).resolve().parent / "export_wuchang_contacts.mjs"
    proc = subprocess.run(
        [
            "node",
            str(exporter),
            "--score",
            score_path,
            "--mode",
            mode,
            "--service-url",
            service_url,
        ],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def run_wuchang_benchmark(
    payload: dict[str, object] | None = None,
    *,
    mjcf_path: Path = DEFAULT_MJCF_PATH,
    max_time_sec: float | None = None,
) -> WuchangBenchmarkReport:
    t0_wall = time.perf_counter()
    if payload is None:
        payload = export_wuchang_payload()

    contacts_raw = payload["contacts"]
    assert isinstance(contacts_raw, list)
    contacts = [KeyContactInput.model_validate(item) for item in contacts_raw]
    last_onset_sec = float(payload["lastOnsetSec"])
    end_sec = last_onset_sec + 0.040
    if max_time_sec is not None:
        end_sec = min(end_sec, max_time_sec)
        contacts = [c for c in contacts if c.startSec <= end_sec + 0.6]

    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    data = mujoco.MjData(model)
    rig_index = PianoRigIndex.from_model(model)
    ik_solver = HandIKSolver(model, rig_index)
    planner = DualHandMotionPlanner(rig_index, ik_solver, contacts, cold_start_sec=-0.300)

    dt = float(model.opt.timestep)
    t_sim = -0.300
    mujoco.mj_resetData(model, data)
    for hand in ("LH", "RH"):
        data.qpos[rig_index.hands[hand].qpos_idx] = planner.initial_qpos(hand, t_sim)
    mujoco.mj_forward(model, data)

    pad_contact_sec: dict[tuple[Hand, int, int], float] = {}

    # Pre-roll up to t = 0.0 cleanly (matches cold window pre-roll in production)
    n_preroll = round(0.300 / dt)
    for _ in range(n_preroll):
        diag = inspect_contacts(model, data, rig_index)
        for key, fn in diag.pad_key_forces.items():
            if fn > MIN_CONTACT_FORCE_N:
                pad_contact_sec[key] = t_sim
        planner.apply_controls(data, t_sim)
        mujoco.mj_step(model, data)
        t_sim += dt

    # Track ordered contacts & back-to-back repeats
    ordered_contacts: list[tuple[int, KeyContactInput]] = [
        (idx, c)
        for idx, c in enumerate(contacts)
        if not c.ambiguousArpeggio and c.startSec <= end_sec
    ]
    ordered_hit = [False] * len(ordered_contacts)
    contacts_by_start = sorted(enumerate(contacts), key=lambda x: x[1].startSec)

    # Identify consecutive back-to-back repeats on the same (hand, midi) excluding silent substitutions
    by_hand_midi: dict[tuple[Hand, int], list[tuple[int, KeyContactInput]]] = {}
    for idx, c in ordered_contacts:
        by_hand_midi.setdefault((c.hand, c.midi), []).append((idx, c))
    repeat_pairs: list[tuple[int, int, int]] = []  # (prev_idx, next_idx, midi)
    for (_, midi), lst in by_hand_midi.items():
        lst.sort(key=lambda pair: pair[1].startSec)
        for (i_a, a), (i_b, b) in zip(lst, lst[1:]):
            if b.startSec - a.endSec <= 0.020 and not b.silentSubstitution:
                repeat_pairs.append((i_a, i_b, midi))
    last_rebound_before: dict[int, float] = {}
    hit_rebound_snapshot: dict[int, float] = {}

    total_steps = 0
    passed_steps = 0
    visible_steps = 0
    missing_contact_steps = 0
    light_touch_steps = 0
    timing_deviation_steps = 0
    extra_key_steps = 0
    collision_overlap_steps = 0
    hidden_hand_steps = 0
    unordered_arpeggio_steps = 0
    issue_windows: dict[tuple[str, str, int | None], int] = {}

    # Maintain an active+recently-released slice for O(active) validation across 118k steps
    active_cursor = 0
    window_contacts: list[KeyContactInput] = []
    ordered_cursor = 0
    active_ordered: list[tuple[int, KeyContactInput]] = []

    step_idx = 0
    while True:
        sec = step_idx * dt
        if sec > end_sec + 1e-9:
            break

        while active_cursor < len(contacts_by_start) and contacts_by_start[active_cursor][1].startSec <= sec + 1e-9:
            window_contacts.append(contacts_by_start[active_cursor][1])
            active_cursor += 1
        window_contacts = [
            c for c in window_contacts if c.endSec + RELEASE_TRANSIENT_SEC + 0.05 >= sec
        ]

        while ordered_cursor < len(contacts_by_start):
            idx_c, c_c = contacts_by_start[ordered_cursor]
            if c_c.startSec > sec + 1e-9:
                break
            if not c_c.ambiguousArpeggio and c_c.startSec <= end_sec:
                active_ordered.append((idx_c, c_c))
            ordered_cursor += 1
        active_ordered = [(i_o, c_o) for i_o, c_o in active_ordered if c_o.endSec > sec]

        step = evaluate_step_validation(
            model,
            data,
            rig_index,
            window_contacts,
            sec,
            last_pad_contact_sec=pad_contact_sec,
        )
        diag = step.diag
        depths = step.key_depths_mm
        for key, fn in diag.pad_key_forces.items():
            if fn > MIN_CONTACT_FORCE_N:
                pad_contact_sec[key] = sec

        for idx_k in range(len(depths)):
            midi_k = HAND_SIM_MIN_MIDI + idx_k
            thresh_k = BLACK_STRIKE_THRESHOLD_MM if is_black_key(midi_k) else WHITE_STRIKE_THRESHOLD_MM
            if depths[idx_k] < thresh_k:
                last_rebound_before[midi_k] = sec

        total_steps += 1
        lh = step.hands["LH"]
        rh = step.hands["RH"]
        all_reasons = set(lh.reasons) | set(rh.reasons)
        has_missing = "missing-contact" in all_reasons or "light-touch-only" in all_reasons
        has_light = "light-touch-only" in all_reasons
        has_timing = bool(lh.timing_deviation or rh.timing_deviation)
        has_extra = bool(step.extra_midis)
        has_overlap = (
            lh.max_overlap_mm > HAND_SIM_MAX_OVERLAP_MM
            or rh.max_overlap_mm > HAND_SIM_MAX_OVERLAP_MM
        )
        has_hidden = bool(lh.hidden or rh.hidden)
        has_unordered = bool(lh.unordered_arpeggio or rh.unordered_arpeggio)

        if not has_hidden and not has_timing and not has_unordered and not has_extra:
            passed_steps += 1
        if not has_hidden:
            visible_steps += 1
        if has_missing:
            missing_contact_steps += 1
        if has_light:
            light_touch_steps += 1
        if has_timing:
            timing_deviation_steps += 1
        if has_extra:
            extra_key_steps += 1
        if has_overlap:
            collision_overlap_steps += 1
        if has_hidden:
            hidden_hand_steps += 1
        if has_unordered:
            unordered_arpeggio_steps += 1

        if has_hidden or has_timing or has_extra:
            bucket_sec = int(sec * 2.0) / 2.0
            for h_name, hs in (("LH", lh), ("RH", rh)):
                if hs.hidden or hs.timing_deviation:
                    for r in hs.reasons:
                        key = (h_name, r, int(bucket_sec * 10))
                        issue_windows[key] = issue_windows.get(key, 0) + 1

        for idx_o, c_o in active_ordered:
            thresh_o = BLACK_STRIKE_THRESHOLD_MM if is_black_key(c_o.midi) else WHITE_STRIKE_THRESHOLD_MM
            if depths[c_o.midi - HAND_SIM_MIN_MIDI] >= thresh_o:
                fn = diag.pad_key_forces.get((c_o.hand, int(c_o.finger), c_o.midi), 0.0)
                if fn > MIN_CONTACT_FORCE_N:
                    hit_rebound_snapshot.setdefault(idx_o, last_rebound_before.get(c_o.midi, -1e9))

        planner.apply_controls(data, sec)
        mujoco.mj_step(model, data)
        step_idx += 1

    ordered_pos = {idx: pos for pos, (idx, _) in enumerate(ordered_contacts)}
    for idx_o, pos in ordered_pos.items():
        if idx_o in hit_rebound_snapshot:
            ordered_hit[pos] = True

    repeat_reattacked = 0
    for i_a, i_b, _ in repeat_pairs:
        ta = hit_rebound_snapshot.get(i_a)
        tb = hit_rebound_snapshot.get(i_b)
        if ta is not None and tb is not None and tb > ta:
            repeat_reattacked += 1

    ordered_total = len(ordered_contacts)
    ordered_hits = sum(1 for h in ordered_hit if h)
    pass_rate = 100.0 * passed_steps / max(1, total_steps)
    top_issues = [
        {"hand": k[0], "reason": k[1], "atSec": k[2] / 10.0, "steps": cnt}
        for k, cnt in sorted(issue_windows.items(), key=lambda item: -item[1])[:20]
    ]

    return WuchangBenchmarkReport(
        score_path=str(payload.get("scorePath", "test-corpus/05-realworld-wuchang.musicxml")),
        mode=str(payload.get("mode", "classic")),
        hand_model=str(payload.get("handModel", "M")),
        timestep_sec=dt,
        total_steps=total_steps,
        passed_steps=passed_steps,
        pass_rate_pct=round(pass_rate, 2),
        legacy_baseline_pct=LEGACY_BASELINE_PASS_RATE_PCT,
        pass_rate_delta_pct=round(pass_rate - LEGACY_BASELINE_PASS_RATE_PCT, 2),
        visible_steps=visible_steps,
        missing_contact_steps=missing_contact_steps,
        light_touch_steps=light_touch_steps,
        timing_deviation_steps=timing_deviation_steps,
        extra_key_steps=extra_key_steps,
        collision_overlap_steps=collision_overlap_steps,
        hidden_hand_steps=hidden_hand_steps,
        unordered_arpeggio_steps=unordered_arpeggio_steps,
        ordered_contacts_total=ordered_total,
        ordered_contacts_hit=ordered_hits,
        ordered_coverage_pct=round(100.0 * ordered_hits / max(1, ordered_total), 2),
        repeat_pairs_total=len(repeat_pairs),
        repeat_pairs_reattacked=repeat_reattacked,
        warning_count=int(payload["warningCount"]) if "warningCount" in payload else None,
        high_risk_count=int(payload["highRiskCount"]) if "highRiskCount" in payload else None,
        early_release_count=int(payload["earlyReleaseCount"]) if "earlyReleaseCount" in payload else None,
        wall_time_sec=round(time.perf_counter() - t0_wall, 2),
        top_issues=top_issues,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Continuous MuJoCo benchmark on 05-realworld-wuchang.")
    parser.add_argument("--contacts-json", type=Path, default=None, help="Optional pre-exported contacts JSON.")
    parser.add_argument(
        "--mode",
        choices=("classic", "sequence", "temporal", "model-assist", "local-service"),
        default="classic",
        help="Solver prior mode when exporting contacts from the MusicXML score.",
    )
    parser.add_argument(
        "--service-url",
        default="http://127.0.0.1:8765",
        help="Base URL for --mode local-service (default: http://127.0.0.1:8765).",
    )
    parser.add_argument("--max-time-sec", type=float, default=None, help="Optional cap for quick diagnostic runs.")
    parser.add_argument("--json", action="store_true", help="Emit JSON only.")
    args = parser.parse_args()

    payload = (
        json.loads(args.contacts_json.read_text("utf-8"))
        if args.contacts_json
        else export_wuchang_payload(mode=args.mode, service_url=args.service_url)
    )
    report = run_wuchang_benchmark(payload, max_time_sec=args.max_time_sec)
    data = {
        "scorePath": report.score_path,
        "mode": report.mode,
        "handModel": report.hand_model,
        "timestepSec": report.timestep_sec,
        "totalSteps": report.total_steps,
        "passedSteps": report.passed_steps,
        "passRatePct": report.pass_rate_pct,
        "legacyBaselinePct": report.legacy_baseline_pct,
        "passRateDeltaPct": report.pass_rate_delta_pct,
        "visibleSteps": report.visible_steps,
        "missingContactSteps": report.missing_contact_steps,
        "lightTouchSteps": report.light_touch_steps,
        "timingDeviationSteps": report.timing_deviation_steps,
        "extraKeySteps": report.extra_key_steps,
        "collisionOverlapSteps": report.collision_overlap_steps,
        "hiddenHandSteps": report.hidden_hand_steps,
        "unorderedArpeggioSteps": report.unordered_arpeggio_steps,
        "orderedContactsTotal": report.ordered_contacts_total,
        "orderedContactsHit": report.ordered_contacts_hit,
        "orderedCoveragePct": report.ordered_coverage_pct,
        "repeatPairsTotal": report.repeat_pairs_total,
        "repeatPairsReattacked": report.repeat_pairs_reattacked,
        "warningCount": report.warning_count,
        "highRiskCount": report.high_risk_count,
        "earlyReleaseCount": report.early_release_count,
        "wallTimeSec": report.wall_time_sec,
        "topIssues": report.top_issues,
    }
    if args.json:
        print(json.dumps(data, indent=2))
        return

    print(
        f"Wuchang Continuous MuJoCo Benchmark ({report.mode}, {report.hand_model}, "
        f"dt={report.timestep_sec*1000:.1f}ms, wall={report.wall_time_sec:.2f}s):"
    )
    print(
        f"  Passed: {report.passed_steps}/{report.total_steps} ({report.pass_rate_pct:.2f}% vs legacy "
        f"{report.legacy_baseline_pct:.2f}%, delta={report.pass_rate_delta_pct:+.2f} pp)"
    )
    print(
        f"  Missing/Light: {report.missing_contact_steps} (light={report.light_touch_steps}) | "
        f"TimingDev: {report.timing_deviation_steps} | ExtraKey: {report.extra_key_steps} | "
        f"Overlap>5mm: {report.collision_overlap_steps} | Unordered: {report.unordered_arpeggio_steps} | "
        f"HiddenHand: {report.hidden_hand_steps}"
    )
    print(
        f"  Ordered Contacts Hit: {report.ordered_contacts_hit}/{report.ordered_contacts_total} "
        f"({report.ordered_coverage_pct:.2f}%) | Re-attacked Repeats: "
        f"{report.repeat_pairs_reattacked}/{report.repeat_pairs_total}"
    )
    print("  Top issue windows:")
    for item in report.top_issues[:10]:
        print(f"    t~{item['atSec']:6.1f}s {item['hand']} {item['reason']:20s}: {item['steps']} steps")


if __name__ == "__main__":
    main()
