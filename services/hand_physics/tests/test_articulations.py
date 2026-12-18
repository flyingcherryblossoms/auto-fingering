from __future__ import annotations

import sys
from pathlib import Path

import pytest

SERVICE_ROOT = Path(__file__).resolve().parents[1]
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

from app.planner import DualHandMotionPlanner
from app.protocol import (
    HAND_SIM_MIN_MIDI,
    HAND_SIM_PROTOCOL_VERSION,
    Hand,
    HandSimFrame,
    HandSimRequest,
    KeyContactInput,
    compute_key_contacts_hash,
    is_black_key,
    key_x_mm,
)
from app.simulator import MuJoCoHandSimulator
from app.validator import (
    BLACK_STRIKE_THRESHOLD_MM,
    HAND_SIM_MAX_OVERLAP_MM,
    RELEASE_THRESHOLD_MM,
    WHITE_STRIKE_THRESHOLD_MM,
    verify_held_note_continuity,
)
from benchmarks.wuchang_benchmark import export_wuchang_payload, run_wuchang_benchmark


@pytest.fixture(scope="module")
def simulator() -> MuJoCoHandSimulator:
    sim = MuJoCoHandSimulator()
    sim._ensure_loaded()
    return sim


def _threshold_mm(midi: int) -> float:
    return BLACK_STRIKE_THRESHOLD_MM if is_black_key(midi) else WHITE_STRIKE_THRESHOLD_MM


def _contact(
    hand: Hand,
    finger: int,
    midi: int,
    start_sec: float,
    end_sec: float,
    *,
    silent_sub: bool = False,
    arpeggio_order: int | None = None,
    ambiguous_arpeggio: bool = False,
) -> KeyContactInput:
    return KeyContactInput(
        hand=hand,
        finger=finger,
        midi=midi,
        startSec=start_sec,
        endSec=end_sec,
        silentSubstitution=silent_sub,
        arpeggioOrder=arpeggio_order,
        ambiguousArpeggio=ambiguous_arpeggio,
    )


def _simulate_contacts(
    sim: MuJoCoHandSimulator,
    contacts: list[KeyContactInput],
    *,
    sample_rate_hz: int = 120,
    window_end_sec: float | None = None,
) -> list[HandSimFrame]:
    req = HandSimRequest(
        protocolVersion=HAND_SIM_PROTOCOL_VERSION,
        contacts=contacts,
        contactsHash=compute_key_contacts_hash(contacts),
        sampleRateHz=sample_rate_hz,
        windowEndSec=window_end_sec,
    )
    return sim.simulate(req).frames


def _max_depth(frames: list[HandSimFrame], midi: int, t0: float, t1: float) -> float:
    idx = midi - HAND_SIM_MIN_MIDI
    return max(
        (f.keyDepthsMm[idx] for f in frames if t0 - 1e-6 <= f.timeSec <= t1 + 1e-6),
        default=0.0,
    )


def _min_depth(frames: list[HandSimFrame], midi: int, t0: float, t1: float) -> float:
    idx = midi - HAND_SIM_MIN_MIDI
    return min(
        (f.keyDepthsMm[idx] for f in frames if t0 - 1e-6 <= f.timeSec <= t1 + 1e-6),
        default=0.0,
    )


def _assert_no_overlap_or_extra(frames: list[HandSimFrame], hand: Hand) -> None:
    for f in frames:
        hs = getattr(f.hands, hand)
        assert not hs.unorderedArpeggio, f"{hand} flagged unorderedArpeggio at t={f.timeSec:.3f}s"
        assert hs.maxOverlapMm <= HAND_SIM_MAX_OVERLAP_MM, (
            f"{hand} overlap {hs.maxOverlapMm:.2f}mm > {HAND_SIM_MAX_OVERLAP_MM}mm at t={f.timeSec:.3f}s"
        )
        assert "extra-key" not in hs.reasons, (
            f"{hand} pressed extra key {f.extraMidis} at t={f.timeSec:.3f}s"
        )


def _assert_clean_after_attack_settling(
    frames: list[HandSimFrame],
    contacts: list[KeyContactInput],
    hand: Hand,
    *,
    settle_sec: float,
    pre_release_windows: list[tuple[float, float]] = (),
) -> None:
    _assert_no_overlap_or_extra(frames, hand)
    for f in frames:
        hs = getattr(f.hands, hand)
        if any(lo <= f.timeSec <= hi for lo, hi in pre_release_windows):
            continue
        active_starts = [c.startSec for c in contacts if c.hand == hand and c.startSec <= f.timeSec <= c.endSec]
        if active_starts and (f.timeSec - max(active_starts)) <= settle_sec:
            continue
        assert not hs.hidden, f"{hand} unexpectedly hidden at t={f.timeSec:.3f}s: {hs.reasons}"


@pytest.mark.parametrize(
    ("hand", "sequence"),
    [
        (
            "RH",
            [
                # Ascending thumb-under (3 -> 1) + descending cross-over (1 -> 3)
                (1, 60), (2, 62), (3, 64), (1, 65), (2, 67), (3, 69), (4, 71), (5, 72),
                (4, 71), (3, 69), (2, 67), (1, 65), (3, 64), (2, 62), (1, 60),
            ],
        ),
        (
            "LH",
            [
                # Ascending cross-over (1 -> 3) + descending thumb-under (3 -> 1)
                (5, 48), (4, 50), (3, 52), (2, 53), (1, 55), (3, 57), (2, 59), (1, 60),
                (2, 59), (3, 57), (1, 55), (2, 53), (3, 52), (4, 50), (5, 48),
            ],
        ),
    ],
)
def test_scales_with_thumb_under_and_crossover(
    simulator: MuJoCoHandSimulator,
    hand: Hand,
    sequence: list[tuple[int, int]],
) -> None:
    dur = 0.18
    contacts = [
        _contact(hand, finger, midi, 0.05 + i * dur, 0.05 + (i + 1) * dur)
        for i, (finger, midi) in enumerate(sequence)
    ]
    end_t = contacts[-1].endSec
    frames = _simulate_contacts(simulator, contacts, sample_rate_hz=120, window_end_sec=end_t + 0.16)

    # Thumb-under / cross-over transitions complete attack settling within 55ms; 0 extra keys or overlaps allowed.
    _assert_clean_after_attack_settling(frames, contacts, hand, settle_sec=0.055)
    for c in contacts:
        peak = _max_depth(frames, c.midi, c.startSec, c.endSec)
        assert peak >= _threshold_mm(c.midi), (
            f"{hand} scale f{c.finger} m{c.midi} [{c.startSec:.2f}..{c.endSec:.2f}] "
            f"peaked at {peak:.2f}mm < {_threshold_mm(c.midi):.2f}mm"
        )
    for _, midi in sequence:
        assert _max_depth(frames, midi, end_t + 0.08, end_t + 0.16) < RELEASE_THRESHOLD_MM


@pytest.mark.parametrize(
    ("hand", "sequence"),
    [
        ("RH", [(1, 60), (5, 84), (2, 66), (4, 90)]),
        ("LH", [(5, 36), (1, 60), (3, 46), (2, 70)]),
    ],
)
def test_fast_wide_two_octave_leaps(
    simulator: MuJoCoHandSimulator,
    hand: Hand,
    sequence: list[tuple[int, int]],
) -> None:
    dur = 0.22
    contacts = [
        _contact(hand, finger, midi, 0.05 + i * dur, 0.05 + (i + 1) * dur)
        for i, (finger, midi) in enumerate(sequence)
    ]
    end_t = contacts[-1].endSec
    frames = _simulate_contacts(simulator, contacts, sample_rate_hz=120, window_end_sec=end_t + 0.16)

    # 2-octave (~330mm) leaps traverse hover flight in <=110ms with 0 extra keys or overlaps.
    _assert_clean_after_attack_settling(frames, contacts, hand, settle_sec=0.110)
    for c in contacts:
        peak = _max_depth(frames, c.midi, c.startSec, c.endSec)
        assert peak >= _threshold_mm(c.midi), (
            f"{hand} leap f{c.finger} m{c.midi} peaked at {peak:.2f}mm < {_threshold_mm(c.midi):.2f}mm"
        )
    assert _max_depth(frames, sequence[-1][1], end_t + 0.08, end_t + 0.16) < RELEASE_THRESHOLD_MM


@pytest.mark.parametrize(
    ("hand", "midi", "f_same", "f_alt1", "f_alt2"),
    [
        ("RH", 67, 3, 3, 2),   # White G4: same-finger 3->3 then alternate 3->2
        ("LH", 54, 2, 3, 2),   # Black F#3: same-finger 2->2 then alternate 3->2
    ],
)
def test_same_and_alternate_finger_repeats_white_and_black(
    simulator: MuJoCoHandSimulator,
    hand: Hand,
    midi: int,
    f_same: int,
    f_alt1: int,
    f_alt2: int,
) -> None:
    contacts = [
        _contact(hand, f_same, midi, 0.05, 0.25),
        _contact(hand, f_same, midi, 0.25, 0.45),
        _contact(hand, f_alt1, midi, 0.52, 0.72),
        _contact(hand, f_alt2, midi, 0.72, 0.92),
    ]
    frames = _simulate_contacts(simulator, contacts, sample_rate_hz=250, window_end_sec=1.08)
    _assert_clean_after_attack_settling(
        frames,
        contacts,
        hand,
        settle_sec=0.055,
        # Re-attacked repeats intentionally pre-lift ~15ms before the next attack to let the key rebound.
        pre_release_windows=[(0.230, 0.255), (0.700, 0.725)],
    )

    thresh = _threshold_mm(midi)
    for c in contacts:
        assert _max_depth(frames, midi, c.startSec, c.endSec) >= thresh
    # Key must genuinely rebound below strike threshold between consecutive attacks.
    assert _min_depth(frames, midi, 0.23, 0.30) < 0.78 * thresh
    assert _min_depth(frames, midi, 0.70, 0.77) < 0.60 * thresh
    assert _max_depth(frames, midi, 1.00, 1.08) < RELEASE_THRESHOLD_MM


@pytest.mark.parametrize(
    ("hand", "midi", "f_first", "f_second"),
    [
        ("RH", 67, 5, 3),  # White G4 silent substitution 5 -> 3
        ("LH", 54, 3, 2),  # Black F#3 silent substitution 3 -> 2
    ],
)
def test_silent_finger_substitutions_white_and_black(
    simulator: MuJoCoHandSimulator,
    hand: Hand,
    midi: int,
    f_first: int,
    f_second: int,
) -> None:
    c1 = _contact(hand, f_first, midi, 0.05, 0.42)
    c2 = _contact(hand, f_second, midi, 0.42, 0.78, silent_sub=True)
    contacts = [c1, c2]

    frames = _simulate_contacts(simulator, contacts, sample_rate_hz=180, window_end_sec=0.92)
    _assert_clean_after_attack_settling(frames, contacts, hand, settle_sec=0.045)

    thresh = _threshold_mm(midi)
    assert _min_depth(frames, midi, 0.14, 0.72) >= thresh
    assert _max_depth(frames, midi, 0.84, 0.92) < RELEASE_THRESHOLD_MM

    assert simulator._rig_index is not None and simulator._ik_solver is not None
    planner = DualHandMotionPlanner(simulator._rig_index, simulator._ik_solver, contacts)
    report_first = verify_held_note_continuity(
        simulator.model,
        simulator._rig_index,
        planner,
        c1,
        0.14,
        0.39,
    )
    assert report_first.substeps_checked > 50
    assert report_first.continuity_broken_times_sec == ()
    assert report_first.min_depth_mm >= thresh
    assert report_first.min_force_n > 0.0

    report_second = verify_held_note_continuity(
        simulator.model,
        simulator._rig_index,
        planner,
        c2,
        0.48,
        0.72,
    )
    assert report_second.substeps_checked > 50
    assert report_second.continuity_broken_times_sec == ()
    assert report_second.min_depth_mm >= thresh
    assert report_second.min_force_n > 0.0


def test_ordered_vs_unordered_wide_arpeggio(simulator: MuJoCoHandSimulator) -> None:
    # 16-semitone (> octave) ascending ordered arpeggio C4-E4-G4-E5
    ordered_contacts = [
        _contact("RH", 1, 60, 0.05, 0.23, arpeggio_order=1),
        _contact("RH", 2, 64, 0.23, 0.41, arpeggio_order=2),
        _contact("RH", 3, 67, 0.41, 0.59, arpeggio_order=3),
        _contact("RH", 5, 76, 0.59, 0.77, arpeggio_order=4),
    ]
    ord_frames = _simulate_contacts(simulator, ordered_contacts, sample_rate_hz=120, window_end_sec=0.92)
    _assert_clean_after_attack_settling(ord_frames, ordered_contacts, "RH", settle_sec=0.045)
    for c in ordered_contacts:
        assert _max_depth(ord_frames, c.midi, c.startSec, c.endSec) >= _threshold_mm(c.midi)
    assert _max_depth(ord_frames, 76, 0.84, 0.92) < RELEASE_THRESHOLD_MM

    # Ambiguous unordered > octave arpeggio must hide the ambiguous hand instead of guessing an order.
    unordered_contacts = [
        _contact("RH", 1, 60, 0.05, 0.45, ambiguous_arpeggio=True),
        _contact("RH", 2, 64, 0.05, 0.45, ambiguous_arpeggio=True),
        _contact("RH", 3, 67, 0.05, 0.45, ambiguous_arpeggio=True),
        _contact("RH", 5, 76, 0.05, 0.45, ambiguous_arpeggio=True),
    ]
    unord_frames = _simulate_contacts(simulator, unordered_contacts, sample_rate_hz=120, window_end_sec=0.55)
    active_rh = [f.hands.RH for f in unord_frames if 0.06 <= f.timeSec <= 0.44]
    assert active_rh
    assert all(hs.unorderedArpeggio and hs.hidden and "unordered-arpeggio" in hs.reasons for hs in active_rh)
    assert all(not f.hands.LH.hidden for f in unord_frames)


def test_wide_black_octave_and_mixed_leap_hit_cleanly(simulator: MuJoCoHandSimulator) -> None:
    # Regression for LH wide >14cm leap from long single black hold into black octave (2,68)->(2,58)+(5,51):
    # both target black keys must cross 4.8mm within the 40ms onset transient without losing mixed black+white clearance.
    black_octave_contacts = [
        _contact("LH", 2, 68, 0.05, 1.69),
        _contact("LH", 2, 58, 1.69, 2.50),
        _contact("LH", 5, 51, 1.69, 2.50),
    ]
    black_frames = _simulate_contacts(
        simulator,
        black_octave_contacts,
        sample_rate_hz=240,
        window_end_sec=1.69 + 0.040,
    )
    assert _max_depth(black_frames, 51, 1.69, 1.730) >= BLACK_STRIKE_THRESHOLD_MM
    assert _max_depth(black_frames, 58, 1.69, 1.730) >= BLACK_STRIKE_THRESHOLD_MM

    # Mixed black+white wide leap (3,63)->(2,54)+(5,47) must center cleanly on F#3 (54) without light-touch wedging.
    mixed_leap_contacts = [
        _contact("LH", 3, 63, 0.05, 1.69),
        _contact("LH", 2, 54, 1.69, 2.50),
        _contact("LH", 5, 47, 1.69, 2.50),
    ]
    mixed_frames = _simulate_contacts(
        simulator,
        mixed_leap_contacts,
        sample_rate_hz=120,
        window_end_sec=2.50,
    )
    _assert_clean_after_attack_settling(
        mixed_frames,
        mixed_leap_contacts,
        "LH",
        settle_sec=0.050,
        pre_release_windows=[(1.66, 1.69)],
    )
    assert _max_depth(mixed_frames, 54, 1.76, 2.45) >= BLACK_STRIKE_THRESHOLD_MM
    assert _max_depth(mixed_frames, 47, 1.76, 2.45) >= WHITE_STRIKE_THRESHOLD_MM


def test_lh_black_thumb_white_index_repeated_dyads_after_leap(simulator: MuJoCoHandSimulator) -> None:
    # Regression for LH leap [(5,34),(1,46)] -> repeated [(1,58),(2,53)] dyads (Wuchang 107s/174s/188s):
    # FK fallback + hover-press wrist alignment prevent wrist_prior stall and light-touch dyad failures.
    contacts = [
        _contact("LH", 5, 34, 0.05, 0.46),
        _contact("LH", 1, 46, 0.05, 0.46),
        _contact("LH", 1, 58, 0.46, 0.67),
        _contact("LH", 2, 53, 0.46, 0.67),
        _contact("LH", 1, 58, 0.67, 0.88),
        _contact("LH", 2, 53, 0.67, 0.88),
        _contact("LH", 1, 58, 0.88, 1.29),
        _contact("LH", 2, 53, 0.88, 1.29),
    ]
    frames = _simulate_contacts(
        simulator,
        contacts,
        sample_rate_hz=120,
        window_end_sec=1.29,
    )
    _assert_clean_after_attack_settling(
        frames,
        contacts,
        "LH",
        settle_sec=0.085,
        pre_release_windows=[(0.43, 0.46), (0.64, 0.67), (0.85, 0.88)],
    )
    for f in frames:
        if (0.67 + 0.045 <= f.timeSec <= 0.85) or (0.88 + 0.045 <= f.timeSec <= 1.29):
            assert not f.hands.LH.hidden, f"Repeat dyad hidden at t={f.timeSec:.3f}s: {f.hands.LH.reasons}"
    for lo, hi in [(0.52, 0.65), (0.72, 0.86), (0.94, 1.26)]:
        assert _max_depth(frames, 53, lo, hi) >= WHITE_STRIKE_THRESHOLD_MM
        assert _max_depth(frames, 58, lo, hi) >= BLACK_STRIKE_THRESHOLD_MM


def test_rh_single_thumb_to_wide_black_octave_sequence_clean(simulator: MuJoCoHandSimulator) -> None:
    # Regression for RH thumb leap into {1,5} black octaves (1,75)->(1,78)+(5,90)->(1,85)+(5,97) (Wuchang 103s/185s):
    # pinky must align over target black keys before plunge without wedging adjacent white keys (89/96).
    contacts = [
        _contact("RH", 1, 75, 0.05, 0.30),
        _contact("RH", 1, 78, 0.30, 0.71),
        _contact("RH", 5, 90, 0.30, 0.71),
        _contact("RH", 1, 85, 0.71, 1.53),
        _contact("RH", 5, 97, 0.71, 1.53),
    ]
    frames = _simulate_contacts(
        simulator,
        contacts,
        sample_rate_hz=120,
        window_end_sec=1.53,
    )
    _assert_clean_after_attack_settling(
        frames,
        contacts,
        "RH",
        settle_sec=0.055,
        pre_release_windows=[(0.27, 0.30), (0.68, 0.71)],
    )
    for f in frames:
        active_starts = [c.startSec for c in contacts if c.hand == "RH" and c.startSec <= f.timeSec <= c.endSec]
        if active_starts and (f.timeSec - max(active_starts)) > 0.055:
            extras = set(f.extraMidis or ())
            assert 89 not in extras and 96 not in extras, f"extra key {extras} at t={f.timeSec:.3f}s"
    assert _max_depth(frames, 78, 0.35, 0.68) >= BLACK_STRIKE_THRESHOLD_MM
    assert _max_depth(frames, 90, 0.35, 0.68) >= BLACK_STRIKE_THRESHOLD_MM
    assert _max_depth(frames, 85, 0.76, 1.50) >= BLACK_STRIKE_THRESHOLD_MM
    assert _max_depth(frames, 97, 0.76, 1.50) >= BLACK_STRIKE_THRESHOLD_MM


def test_wuchang_five_second_smoke_benchmark() -> None:
    payload = export_wuchang_payload()
    report = run_wuchang_benchmark(payload, max_time_sec=5.0)
    assert report.ordered_coverage_pct == 100.0
    assert report.repeat_pairs_reattacked == report.repeat_pairs_total
    assert report.collision_overlap_steps == 0
    assert report.pass_rate_pct >= 84.0


def test_cross_hand_lh_over_rh_stays_layered_and_collision_free(simulator: MuJoCoHandSimulator) -> None:
    # B1: LH thumb holds Bb5 (82) above RH finger 3 on D5 (74)
    b1_contacts = [
        _contact("LH", 1, 82, 0.0, 0.5660),
        _contact("RH", 3, 74, 0.0, 0.1415),
    ]
    b1_frames = _simulate_contacts(simulator, b1_contacts, sample_rate_hz=60, window_end_sec=0.5660)
    assert sum(1 for f in b1_frames if f.hands.LH.hidden) == 0
    assert sum(1 for f in b1_frames if f.hands.RH.hidden) == 0
    assert all(
        f.hands.LH.maxOverlapMm <= HAND_SIM_MAX_OVERLAP_MM and f.hands.RH.maxOverlapMm <= HAND_SIM_MAX_OVERLAP_MM
        for f in b1_frames
    )
    overlap_frames = [f for f in b1_frames if 0.06 <= f.timeSec <= 0.13]
    assert overlap_frames
    assert all(f.hands.LH.wristMm[2] > f.hands.RH.wristMm[2] + 30.0 for f in overlap_frames)

    # B2: LH thumb holds Bb5 (82) while RH runs 16th-note arpeggio D5-Bb4-G4-G5 underneath
    b2_contacts = [
        _contact("LH", 1, 82, 0.0, 0.5660),
        _contact("RH", 3, 74, 0.0, 0.1415),
        _contact("RH", 2, 70, 0.1415, 0.2830),
        _contact("RH", 1, 67, 0.2830, 0.4245),
        _contact("RH", 5, 79, 0.4245, 0.5660),
    ]
    b2_frames = _simulate_contacts(simulator, b2_contacts, sample_rate_hz=60, window_end_sec=0.5660)
    assert sum(1 for f in b2_frames if f.hands.LH.hidden) == 0
    assert sum(1 for f in b2_frames if f.hands.RH.hidden) == 0
    assert all(
        f.hands.LH.maxOverlapMm <= HAND_SIM_MAX_OVERLAP_MM and f.hands.RH.maxOverlapMm <= HAND_SIM_MAX_OVERLAP_MM
        for f in b2_frames
    )


def test_cross_hand_leap_over_active_hand_lands_cleanly(simulator: MuJoCoHandSimulator) -> None:
    # C1: LH plays G4 (67), leaps over RH on G5 (79), and lands cleanly on Bb5 (82)
    contacts = [
        _contact("LH", 3, 67, 0.0, 0.2830),
        _contact("RH", 5, 79, 0.4245, 0.5660),
        _contact("LH", 1, 82, 0.5660, 1.1321),
    ]
    frames = _simulate_contacts(simulator, contacts, sample_rate_hz=60, window_end_sec=1.1321)
    assert sum(1 for f in frames if f.hands.LH.hidden) == 0
    assert sum(1 for f in frames if f.hands.RH.hidden) == 0
    assert all(
        f.hands.LH.maxOverlapMm <= HAND_SIM_MAX_OVERLAP_MM and f.hands.RH.maxOverlapMm <= HAND_SIM_MAX_OVERLAP_MM
        for f in frames
    )


def test_cross_hand_same_key_handoff_clears_without_blocking(simulator: MuJoCoHandSimulator) -> None:
    # A1: LH finger 3 releases G4 (67) as RH thumb takes over G4 (67)
    a1_contacts = [
        _contact("LH", 3, 67, 0.0, 0.2830),
        _contact("RH", 1, 67, 0.2830, 0.4245),
    ]
    a1_frames = _simulate_contacts(simulator, a1_contacts, sample_rate_hz=60, window_end_sec=0.4245)
    assert sum(1 for f in a1_frames if f.hands.LH.hidden) == 0
    assert sum(1 for f in a1_frames if f.hands.RH.hidden) == 0
    assert all(
        f.hands.LH.maxOverlapMm <= HAND_SIM_MAX_OVERLAP_MM and f.hands.RH.maxOverlapMm <= HAND_SIM_MAX_OVERLAP_MM
        for f in a1_frames
    )

    # A2: LH holds G4 (67) while RH descends D5 -> Bb4 -> G4 handoff
    a2_contacts = [
        _contact("LH", 3, 67, 0.0, 0.2830),
        _contact("RH", 4, 74, 0.0, 0.1415),
        _contact("RH", 2, 70, 0.1415, 0.2830),
        _contact("RH", 1, 67, 0.2830, 0.4245),
    ]
    a2_frames = _simulate_contacts(simulator, a2_contacts, sample_rate_hz=60, window_end_sec=0.4245)
    assert sum(1 for f in a2_frames if f.hands.LH.hidden) == 0
    assert sum(1 for f in a2_frames if f.hands.RH.hidden) == 0
    assert all(
        f.hands.LH.maxOverlapMm <= HAND_SIM_MAX_OVERLAP_MM and f.hands.RH.maxOverlapMm <= HAND_SIM_MAX_OVERLAP_MM
        for f in a2_frames
    )


def test_zuiweida_measure1_crossing_passage_eliminates_strobe_failures(
    simulator: MuJoCoHandSimulator,
) -> None:
    # Exact 20 KeyContactInputs from zuiweida.mxl Measure 1 (default sequence mode)
    contacts = [
        _contact("LH", 3, 67, 0.0, 0.283019),
        _contact("RH", 4, 74, 0.0, 0.141509),
        _contact("RH", 2, 70, 0.141509, 0.283019),
        _contact("RH", 1, 67, 0.283019, 0.424528),
        _contact("RH", 5, 79, 0.424528, 0.566038),
        _contact("LH", 1, 82, 0.566038, 1.132075),
        _contact("RH", 3, 74, 0.566038, 0.707547),
        _contact("RH", 2, 70, 0.707547, 0.849057),
        _contact("RH", 1, 67, 0.849057, 0.990566),
        _contact("RH", 5, 79, 0.990566, 1.132075),
        _contact("LH", 5, 67, 1.132075, 1.415094),
        _contact("RH", 3, 74, 1.132075, 1.273585),
        _contact("RH", 2, 70, 1.273585, 1.415094),
        _contact("RH", 1, 67, 1.415094, 1.556604),
        _contact("RH", 5, 79, 1.556604, 1.698113),
        _contact("LH", 2, 82, 1.698113, 2.264151),
        _contact("RH", 3, 74, 1.698113, 1.839623),
        _contact("RH", 2, 70, 1.839623, 1.981132),
        _contact("RH", 1, 67, 1.981132, 2.122642),
        _contact("RH", 5, 79, 2.122642, 2.264151),
    ]
    frames = _simulate_contacts(simulator, contacts, sample_rate_hz=60, window_end_sec=2.264151)
    lh_hidden = sum(1 for f in frames if f.hands.LH.hidden)
    rh_hidden = sum(1 for f in frames if f.hands.RH.hidden)
    rh_flips = sum(1 for a, b in zip(frames, frames[1:]) if a.hands.RH.hidden != b.hands.RH.hidden)
    assert lh_hidden <= 20
    assert rh_hidden <= 16
    assert rh_flips <= 12


def test_zuiweida_m1_m2_high_precision_cross_hand_arrives_on_beat(
    simulator: MuJoCoHandSimulator,
) -> None:
    # Exact zuiweida.mxl Measure 1-2 contacts (0..4.528s) with high-precision fingerings:
    # M1 LH: 3(G4), 1(Bb5), 5(G4), 2(Bb5); M1 RH: 4(D5), 2(Bb4), 1(G4), 5(G5), then 3,2,1,5
    # M2 LH: 5(F4), 2(Bb5), 5(F4), 2(Bb5); M2 RH: 3(D5), 2(Bb4), 1(A4), 5(A5), then 1,2,1,5
    contacts = [
        _contact("LH", 3, 67, 0.0, 0.283019),
        _contact("RH", 4, 74, 0.0, 0.141509),
        _contact("RH", 2, 70, 0.141509, 0.283019),
        _contact("RH", 1, 67, 0.283019, 0.424528),
        _contact("RH", 5, 79, 0.424528, 0.566038),
        _contact("LH", 1, 82, 0.566038, 1.132075),
        _contact("RH", 3, 74, 0.566038, 0.707547),
        _contact("RH", 2, 70, 0.707547, 0.849057),
        _contact("RH", 1, 67, 0.849057, 0.990566),
        _contact("RH", 5, 79, 0.990566, 1.132075),
        _contact("LH", 5, 67, 1.132075, 1.415094),
        _contact("RH", 3, 74, 1.132075, 1.273585),
        _contact("RH", 2, 70, 1.273585, 1.415094),
        _contact("RH", 1, 67, 1.415094, 1.556604),
        _contact("RH", 5, 79, 1.556604, 1.698113),
        _contact("LH", 2, 82, 1.698113, 2.264151),
        _contact("RH", 3, 74, 1.698113, 1.839623),
        _contact("RH", 2, 70, 1.839623, 1.981132),
        _contact("RH", 1, 67, 1.981132, 2.122642),
        _contact("RH", 5, 79, 2.122642, 2.264151),
        _contact("LH", 5, 65, 2.264151, 2.830189),
        _contact("RH", 3, 74, 2.264151, 2.405660),
        _contact("RH", 2, 70, 2.405660, 2.547170),
        _contact("RH", 1, 69, 2.547170, 2.688679),
        _contact("RH", 5, 81, 2.688679, 2.830189),
        _contact("LH", 2, 82, 2.830189, 3.396226),
        _contact("RH", 1, 74, 2.830189, 2.971698),
        _contact("RH", 2, 70, 2.971698, 3.113208),
        _contact("RH", 1, 69, 3.113208, 3.254717),
        _contact("RH", 5, 81, 3.254717, 3.396226),
        _contact("LH", 5, 65, 3.396226, 3.962264),
        _contact("RH", 1, 74, 3.396226, 3.537736),
        _contact("RH", 2, 70, 3.537736, 3.679245),
        _contact("RH", 1, 69, 3.679245, 3.820755),
        _contact("RH", 5, 81, 3.820755, 3.962264),
        _contact("LH", 2, 82, 3.962264, 4.528302),
        _contact("RH", 1, 74, 3.962264, 4.103774),
        _contact("RH", 2, 70, 4.103774, 4.245283),
        _contact("RH", 1, 69, 4.245283, 4.386792),
        _contact("RH", 5, 81, 4.386792, 4.528302),
    ]
    frames = _simulate_contacts(simulator, contacts, sample_rate_hz=30, window_end_sec=4.528302)
    m1_m2 = [f for f in frames if f.timeSec <= 4.528302 + 1e-6]

    f_f4 = min(m1_m2, key=lambda f: abs(f.timeSec - 2.300))
    f_bb5 = min(m1_m2, key=lambda f: abs(f.timeSec - 2.867))
    assert abs(f_f4.hands.LH.tipPositionsMm[4][0] - key_x_mm(65)) <= 18.0
    assert abs(f_bb5.hands.LH.tipPositionsMm[1][0] - key_x_mm(82)) <= 18.0

    max_ov = max(max(f.hands.LH.maxOverlapMm, f.hands.RH.maxOverlapMm) for f in m1_m2)
    lh_hidden = sum(1 for f in m1_m2 if f.hands.LH.hidden)
    rh_hidden = sum(1 for f in m1_m2 if f.hands.RH.hidden)
    assert max_ov <= 5.5
    assert lh_hidden <= 24
    assert rh_hidden <= 14
