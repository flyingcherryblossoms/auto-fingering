"""Sliding-window MuJoCo simulation scheduler, content-hash LRU cache, and streaming state."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import json
import math
import threading
import time
from typing import Iterable, Sequence
import zlib

import numpy as np
from pydantic import TypeAdapter

from .protocol import (
    HAND_SIM_KEY_COUNT,
    HAND_SIM_PROTOCOL_VERSION,
    Hand,
    HandSimCacheStats,
    HandSimFrame,
    HandSimHandState,
    HandSimHands,
    HandSimRequest,
    HandSimResponse,
    KeyContactInput,
    key_x_mm,
)
from .simulator import (
    DEFAULT_SAMPLE_RATE_HZ,
    POST_TAIL_SEC,
    WINDOW_PREROLL_SEC,
    MuJoCoHandSimulator,
    _CONTACT_CONTEXT_MARGIN_SEC,
)

DEFAULT_WINDOW_SIZE_SEC: float = 1.0
DEFAULT_MAX_CACHED_SCORES: int = 4
_LOOKBEHIND_MARGIN_SEC: float = WINDOW_PREROLL_SEC + _CONTACT_CONTEXT_MARGIN_SEC
_LOOKAHEAD_MARGIN_SEC: float = _CONTACT_CONTEXT_MARGIN_SEC
MIN_HAND_SEPARATION_X_MM: float = 65.0
MIN_TIP_CLEARANCE_X_MM: float = 45.0
UNAFFECTED_KEY_RADIUS_MM: float = 36.0

_FRAME_ADAPTER: TypeAdapter[HandSimFrame] = TypeAdapter(HandSimFrame)
_FRAME_LIST_ADAPTER: TypeAdapter[list[HandSimFrame]] = TypeAdapter(list[HandSimFrame])


@dataclass(frozen=True)
class _HandWindowSummary:
    """Compact per-hand validity and fingertip-X summary for fast preservation checks."""

    clean: bool
    tip_xs_mm: tuple[float, ...]


def _summarize_window_hands(frames: Sequence[HandSimFrame]) -> dict[Hand, _HandWindowSummary]:
    summaries: dict[Hand, _HandWindowSummary] = {}
    for hand in ("LH", "RH"):
        clean = True
        xs: list[float] = []
        for fr in frames:
            hs = _hand_state(fr.hands, hand)
            if (
                hs.maxOverlapMm > 0.1
                or "collision-overlap" in hs.reasons
                or "extra-key" in hs.reasons
            ):
                clean = False
            for tip in hs.tipPositionsMm:
                xs.append(round(float(tip[0]), 1))
        # Deduplicate quantized fingertip X coordinates (0.1 mm resolution) to keep summary tiny.
        summaries[hand] = _HandWindowSummary(clean=clean, tip_xs_mm=tuple(sorted(set(xs))))
    return summaries


def _pack_frames(frames: Sequence[HandSimFrame]) -> tuple[bytes, float | None, float | None, int]:
    if not frames:
        return b"", None, None, -1
    raw = _FRAME_LIST_ADAPTER.dump_json(list(frames), exclude_none=True)
    first_t = float(frames[0].timeSec)
    last_t = float(frames[-1].timeSec)
    tail_offset = -1
    if len(frames) > 1:
        first_len = len(_FRAME_ADAPTER.dump_json(frames[0], exclude_none=True))
        cand = 1 + first_len + 1  # skip leading '[' + first frame + ','
        if cand < len(raw) and raw[cand - 1 : cand] == b",":
            tail_offset = cand
    return zlib.compress(raw, level=1), first_t, last_t, tail_offset


def _unpack_frames(packed: bytes) -> list[HandSimFrame]:
    if not packed:
        return []
    return _FRAME_LIST_ADAPTER.validate_json(zlib.decompress(packed))


@dataclass
class CachedWindow:
    """Single simulated or cached window with compressed frames and terminal physics state."""

    index: int
    t_start: float
    t_end: float
    _packed_frames: bytes
    frame_count: int
    hand_summaries: dict[Hand, _HandWindowSummary]
    final_qpos: np.ndarray | None
    final_qvel: np.ndarray | None
    last_pad_contact_sec: dict[tuple[Hand, int, int], float]
    was_cold: bool = True
    single_hand_simulated: Hand | None = None
    reused: bool = False
    preserved_hand: Hand | None = None
    first_time_sec: float | None = None
    last_time_sec: float | None = None
    tail_offset: int = -1

    @classmethod
    def from_frames(
        cls,
        *,
        index: int,
        t_start: float,
        t_end: float,
        frames: Sequence[HandSimFrame],
        final_qpos: np.ndarray | None,
        final_qvel: np.ndarray | None,
        last_pad_contact_sec: dict[tuple[Hand, int, int], float],
        was_cold: bool = True,
        single_hand_simulated: Hand | None = None,
        reused: bool = False,
        preserved_hand: Hand | None = None,
    ) -> "CachedWindow":
        packed, first_t, last_t, tail_offset = _pack_frames(frames)
        return cls(
            index=index,
            t_start=t_start,
            t_end=t_end,
            _packed_frames=packed,
            frame_count=len(frames),
            hand_summaries=_summarize_window_hands(frames),
            final_qpos=final_qpos,
            final_qvel=final_qvel,
            last_pad_contact_sec=last_pad_contact_sec,
            was_cold=was_cold,
            single_hand_simulated=single_hand_simulated,
            reused=reused,
            preserved_hand=preserved_hand,
            first_time_sec=first_t,
            last_time_sec=last_t,
            tail_offset=tail_offset,
        )

    @property
    def frames(self) -> list[HandSimFrame]:
        return _unpack_frames(self._packed_frames)


@dataclass
class _BackgroundTask:
    session_id: str | None
    score_key: tuple[str, float]
    focus_idx: int
    epoch: int
    generation: int
    cancelled: bool = False


@dataclass
class _ScoreCacheEntry:
    key: tuple[str, float]
    contacts: tuple[KeyContactInput, ...]
    sample_rate_hz: float
    window_size_sec: float
    score_start_sec: float
    score_end_sec: float
    window_bounds: list[tuple[float, float]]
    windows: dict[int, CachedWindow] = field(default_factory=dict)
    preserve_candidates: dict[int, tuple[Hand, CachedWindow]] = field(default_factory=dict)
    reused_window_indices: set[int] = field(default_factory=set)
    simulated_window_indices: set[int] = field(default_factory=set)
    preserved_hand_windows: set[int] = field(default_factory=set)
    lookup_hits: int = 0
    in_flight_indices: set[int] = field(default_factory=set)
    focus_idx: int = 0
    active_task: _BackgroundTask | None = None

    @property
    def is_complete(self) -> bool:
        return len(self.windows) >= len(self.window_bounds)


def partition_score_windows(
    contacts: Sequence[KeyContactInput],
    window_size_sec: float = DEFAULT_WINDOW_SIZE_SEC,
) -> tuple[float, float, list[tuple[float, float]]]:
    """Partition score timeline into contiguous fixed windows covering start to post-tail."""
    if not contacts:
        return 0.0, 0.20, [(0.0, 0.20)]

    score_start = min(0.0, min(float(c.startSec) for c in contacts))
    score_end = max(float(c.endSec) for c in contacts) + POST_TAIL_SEC
    if score_end <= score_start:
        score_end = score_start + 0.20

    step = max(0.25, float(window_size_sec))
    bounds: list[tuple[float, float]] = []
    cur = score_start
    while cur < score_end - 1e-6:
        nxt = min(score_end, cur + step)
        if score_end - nxt < 0.02 and bounds:
            nxt = score_end
            bounds.append((cur, nxt))
            break
        if score_end - nxt < 0.02 and nxt - cur > 1e-6:
            nxt = score_end
        bounds.append((cur, nxt))
        if nxt >= score_end - 1e-9:
            break
        cur = nxt

    if not bounds:
        bounds.append((score_start, score_end))
    return score_start, score_end, bounds


def _contact_canonical_key(c: KeyContactInput) -> tuple[object, ...]:
    return (
        c.hand,
        int(c.finger),
        int(c.midi),
        round(float(c.startSec), 6),
        round(float(c.endSec), 6),
        c.noteUid,
        bool(c.silentSubstitution),
        c.arpeggioOrder,
        bool(c.ambiguousArpeggio),
        c.phraseId,
    )


def _compute_dirty_intervals_by_hand(
    prev_contacts: Sequence[KeyContactInput],
    new_contacts: Sequence[KeyContactInput],
    invalidated_phrase_ids: Sequence[int] | None,
) -> dict[Hand, list[tuple[float, float]]]:
    """Identify changed contact intervals per hand via symmetric contact diff."""
    prev_map: dict[tuple[object, ...], int] = {}
    for c in prev_contacts:
        k = _contact_canonical_key(c)
        prev_map[k] = prev_map.get(k, 0) + 1

    new_map: dict[tuple[object, ...], int] = {}
    for c in new_contacts:
        k = _contact_canonical_key(c)
        new_map[k] = new_map.get(k, 0) + 1

    dirty: dict[Hand, list[tuple[float, float]]] = {"LH": [], "RH": []}
    for k in set(prev_map.keys()) | set(new_map.keys()):
        if prev_map.get(k, 0) != new_map.get(k, 0):
            hand = k[0]
            start_s = float(k[3])
            end_s = float(k[4])
            assert hand in ("LH", "RH")
            dirty[hand].append((start_s, end_s))

    # Fallback when caller explicitly flags invalidated phrases without contact key diff
    if not dirty["LH"] and not dirty["RH"] and invalidated_phrase_ids:
        flagged = set(int(p) for p in invalidated_phrase_ids)
        for c in (*prev_contacts, *new_contacts):
            if c.phraseId is not None and int(c.phraseId) in flagged:
                dirty[c.hand].append((float(c.startSec), float(c.endSec)))

    return dirty


def _window_dirty_hands(
    t_start: float,
    t_end: float,
    dirty_by_hand: dict[Hand, list[tuple[float, float]]],
) -> set[Hand]:
    dirty_hands: set[Hand] = set()
    lo = t_start - _LOOKBEHIND_MARGIN_SEC
    hi = t_end + _LOOKAHEAD_MARGIN_SEC
    for hand in ("LH", "RH"):
        for c_start, c_end in dirty_by_hand[hand]:
            if c_end >= lo and c_start <= hi:
                dirty_hands.add(hand)
                break
    return dirty_hands


def _contacts_in_context(
    contacts: Sequence[KeyContactInput],
    hand: Hand,
    t_start: float,
    t_end: float,
) -> list[KeyContactInput]:
    lo = t_start - _LOOKBEHIND_MARGIN_SEC
    hi = t_end + _LOOKAHEAD_MARGIN_SEC
    return [
        c
        for c in contacts
        if c.hand == hand and float(c.endSec) >= lo and float(c.startSec) <= hi
    ]


def _hand_state(hands: HandSimHands, hand: Hand) -> HandSimHandState:
    return hands.LH if hand == "LH" else hands.RH


def _can_preserve_unaffected_hand(
    prev_win: CachedWindow,
    unaffected_hand: Hand,
    dirty_hand: Hand,
    prev_contacts: Sequence[KeyContactInput],
    new_contacts: Sequence[KeyContactInput],
    t_start: float,
    t_end: float,
) -> bool:
    """Return True only when the unaffected hand has clean cached physics and safe X margin."""
    if prev_win.frame_count == 0:
        return False

    summary = prev_win.hand_summaries.get(unaffected_hand)
    if summary is None or not summary.clean:
        return False

    dirty_ctx = _contacts_in_context(prev_contacts, dirty_hand, t_start, t_end) + _contacts_in_context(
        new_contacts, dirty_hand, t_start, t_end
    )
    unaff_ctx = _contacts_in_context(new_contacts, unaffected_hand, t_start, t_end)

    dirty_midis = {int(c.midi) for c in dirty_ctx}
    unaff_midis = {int(c.midi) for c in unaff_ctx}
    if dirty_midis & unaff_midis:
        return False
    if not dirty_midis:
        return True

    dirty_xs = [key_x_mm(m) for m in dirty_midis]
    if unaff_midis:
        unaff_xs = [key_x_mm(m) for m in unaff_midis]
        min_key_gap = min(abs(dx - ux) for dx in dirty_xs for ux in unaff_xs)
        if min_key_gap < MIN_HAND_SEPARATION_X_MM:
            return False

    # Verify cached physical 3D fingertip X coordinates also stay safely clear
    if summary.tip_xs_mm:
        min_tip_gap = min(abs(dx - tx) for dx in dirty_xs for tx in summary.tip_xs_mm)
        if min_tip_gap < MIN_TIP_CLEARANCE_X_MM:
            return False

    return True


def _clone_hand_state(hs: HandSimHandState) -> HandSimHandState:
    return hs.model_copy(deep=True)


def _merge_single_hand_frames(
    dirty_frames: Sequence[HandSimFrame],
    prev_frames: Sequence[HandSimFrame],
    dirty_hand: Hand,
    unaffected_hand: Hand,
    unaff_contacts: Sequence[KeyContactInput],
) -> list[HandSimFrame] | None:
    """Combine newly simulated dirty-hand frames with preserved unaffected-hand cache."""
    if len(dirty_frames) != len(prev_frames) or not dirty_frames:
        return None

    unaff_xs = [key_x_mm(int(c.midi)) for c in unaff_contacts]
    unaff_key_indices: set[int] = set()
    if unaff_xs:
        for key_idx in range(HAND_SIM_KEY_COUNT):
            kx = key_x_mm(21 + key_idx)
            if min(abs(kx - ux) for ux in unaff_xs) <= UNAFFECTED_KEY_RADIUS_MM:
                unaff_key_indices.add(key_idx)

    merged: list[HandSimFrame] = []
    for d_fr, p_fr in zip(dirty_frames, prev_frames):
        if abs(float(d_fr.timeSec) - float(p_fr.timeSec)) > 1e-4:
            return None

        d_hs = _hand_state(d_fr.hands, dirty_hand)
        p_hs = _hand_state(p_fr.hands, unaffected_hand)
        # Double check runtime tip X clearance in case edited trajectory swung unexpectedly close
        min_runtime_x_gap = min(
            abs(float(dtip[0]) - float(ptip[0]))
            for dtip in d_hs.tipPositionsMm
            for ptip in p_hs.tipPositionsMm
        )
        if min_runtime_x_gap < 20.0:
            return None

        depths = [
            float(p_fr.keyDepthsMm[i]) if i in unaff_key_indices else float(d_fr.keyDepthsMm[i])
            for i in range(HAND_SIM_KEY_COUNT)
        ]
        extra = set(d_fr.extraMidis or ())
        if p_fr.extraMidis:
            for m in p_fr.extraMidis:
                if (m - 21) in unaff_key_indices:
                    extra.add(m)

        hands = (
            HandSimHands(LH=_clone_hand_state(p_hs), RH=_clone_hand_state(d_hs))
            if dirty_hand == "RH"
            else HandSimHands(LH=_clone_hand_state(d_hs), RH=_clone_hand_state(p_hs))
        )
        merged.append(
            HandSimFrame(
                timeSec=float(d_fr.timeSec),
                hands=hands,
                keyDepthsMm=depths,
                extraMidis=sorted(extra) if extra else None,
            )
        )
    return merged


def merge_window_frames(windows: Iterable[CachedWindow]) -> list[HandSimFrame]:
    """Merge frames from sorted windows while enforcing strictly monotonic timestamps."""
    ordered = sorted(windows, key=lambda w: w.index)
    out: list[HandSimFrame] = []
    for win in ordered:
        for fr in win.frames:
            if out and float(fr.timeSec) <= float(out[-1].timeSec) + 1e-6:
                continue
            out.append(fr)
    return out


def merge_window_frames_json(windows: Iterable[CachedWindow]) -> bytes:
    """Splice compressed window JSON directly without Pydantic deserialization/re-serialization."""
    ordered = sorted(windows, key=lambda w: w.index)
    parts: list[bytes] = []
    last_emitted_t: float | None = None

    for win in ordered:
        if not win._packed_frames or win.frame_count <= 0:
            continue
        raw = zlib.decompress(win._packed_frames)
        if len(raw) <= 2:
            continue

        # Fast path when window timestamps are strictly monotonic after previous window
        if (
            last_emitted_t is None
            or (win.first_time_sec is not None and win.first_time_sec > last_emitted_t + 1e-6)
        ):
            parts.append(raw[1:-1])
            last_emitted_t = win.last_time_sec
            continue

        # Common adjacent-window boundary: only frame 0 duplicates previous window's last timestamp
        if (
            win.tail_offset > 0
            and win.last_time_sec is not None
            and win.last_time_sec > last_emitted_t + 1e-6
        ):
            parts.append(raw[win.tail_offset : -1])
            last_emitted_t = win.last_time_sec
            continue

        # Fallback for overlapping multi-frame edges
        filtered = [
            fr
            for fr in _FRAME_LIST_ADAPTER.validate_json(raw)
            if last_emitted_t is None or float(fr.timeSec) > last_emitted_t + 1e-6
        ]
        if filtered:
            chunk = _FRAME_LIST_ADAPTER.dump_json(filtered, exclude_none=True)
            parts.append(chunk[1:-1])
            last_emitted_t = float(filtered[-1].timeSec)

    return b"[" + b",".join(parts) + b"]"


def _resolve_priority_indices(
    bounds: Sequence[tuple[float, float]],
    focus_sec: float | None,
    window_start_sec: float | None,
    window_end_sec: float | None,
) -> tuple[int, list[int]]:
    if not bounds:
        return 0, []

    if window_start_sec is not None or window_end_sec is not None:
        w0 = float(window_start_sec) if window_start_sec is not None else bounds[0][0]
        w1 = (
            float(window_end_sec)
            if window_end_sec is not None
            else (w0 + DEFAULT_WINDOW_SIZE_SEC)
        )
        if w1 < w0:
            w1 = w0
        hits = [
            idx
            for idx, (b0, b1) in enumerate(bounds)
            if b1 > w0 + 1e-6 and b0 < w1 - 1e-6
        ]
        if hits:
            anchor = focus_sec if focus_sec is not None else 0.5 * (w0 + w1)
            focus_idx = min(hits, key=lambda i: abs(0.5 * (bounds[i][0] + bounds[i][1]) - anchor))
            return focus_idx, hits

    target = float(focus_sec) if focus_sec is not None else bounds[0][0]
    for idx, (b0, b1) in enumerate(bounds):
        if b0 - 1e-6 <= target < b1 + 1e-6:
            return idx, [idx]
    nearest = 0 if target < bounds[0][0] else len(bounds) - 1
    return nearest, [nearest]


def _outward_order(total: int, focus_idx: int) -> list[int]:
    order: list[int] = []
    if 0 <= focus_idx < total:
        order.append(focus_idx)
    offset = 1
    while focus_idx + offset < total or focus_idx - offset >= 0:
        if focus_idx + offset < total:
            order.append(focus_idx + offset)
        if focus_idx - offset >= 0:
            order.append(focus_idx - offset)
        offset += 1
    return order


class WindowedSimulationScheduler:
    """Thread-safe priority sliding-window scheduler with LRU hash cache & selective invalidation."""

    def __init__(
        self,
        simulator: MuJoCoHandSimulator,
        *,
        window_size_sec: float = DEFAULT_WINDOW_SIZE_SEC,
        max_cached_scores: int = DEFAULT_MAX_CACHED_SCORES,
    ) -> None:
        self.simulator = simulator
        self.window_size_sec = float(window_size_sec)
        self.max_cached_scores = max(1, int(max_cached_scores))

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._cache: OrderedDict[tuple[str, float], _ScoreCacheEntry] = OrderedDict()
        self._latest_key_by_session: dict[str, tuple[str, float]] = {}
        self._latest_epoch_by_session: dict[str, tuple[str, int]] = {}
        self._active_task_by_session: dict[str, _BackgroundTask] = {}
        self._pending_tasks: list[_BackgroundTask] = []
        self._priority_inflight = 0
        self._task_gen = 0
        self._closed = False
        self._total_cache_hits = 0
        self._total_recomputed_windows = 0
        self._total_preserved_hands = 0

        self._worker = threading.Thread(
            target=self._worker_loop,
            name="hand-physics-window-worker",
            daemon=True,
        )
        self._worker.start()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for task in self._pending_tasks:
                task.cancelled = True
            self._pending_tasks.clear()
            self._cond.notify_all()
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)

    def clear_cache(self) -> None:
        with self._lock:
            for entry in self._cache.values():
                if entry.active_task is not None:
                    entry.active_task.cancelled = True
            self._cache.clear()
            self._latest_key_by_session.clear()
            self._latest_epoch_by_session.clear()
            self._active_task_by_session.clear()
            self._pending_tasks.clear()
            self._total_cache_hits = 0
            self._total_recomputed_windows = 0
            self._total_preserved_hands = 0
            self._cond.notify_all()

    def get_cache_stats(self) -> HandSimCacheStats:
        with self._lock:
            total_windows = sum(len(e.window_bounds) for e in self._cache.values())
            ready_windows = sum(len(e.windows) for e in self._cache.values())
            return HandSimCacheStats(
                cacheHits=self._total_cache_hits,
                recomputedWindows=self._total_recomputed_windows,
                preservedHands=self._total_preserved_hands,
                totalWindows=total_windows,
                readyWindows=ready_windows,
                cachedScores=len(self._cache),
            )

    def cancel_session(self, session_id: str) -> bool:
        with self._lock:
            task = self._active_task_by_session.pop(session_id, None)
            if task is not None:
                task.cancelled = True
                self._cond.notify_all()
                return True
            return False

    def _evict_lru_if_needed(self) -> None:
        while len(self._cache) > self.max_cached_scores:
            _, evicted = self._cache.popitem(last=False)
            if evicted.active_task is not None:
                evicted.active_task.cancelled = True
            evicted.windows.clear()
            evicted.preserve_candidates.clear()

    def _get_or_create_entry(self, request: HandSimRequest) -> tuple[_ScoreCacheEntry, bool]:
        sr = float(request.sampleRateHz or DEFAULT_SAMPLE_RATE_HZ)
        key = (request.contactsHash, sr)

        existing = self._cache.get(key)
        if existing is not None:
            self._cache.move_to_end(key)
            return existing, False

        prev_entry: _ScoreCacheEntry | None = None
        if request.previousContactsHash:
            prev_entry = self._cache.get((request.previousContactsHash, sr))
        if prev_entry is None and request.sessionId:
            prev_key = self._latest_key_by_session.get(request.sessionId)
            if prev_key is not None and prev_key != key and prev_key[1] == sr:
                prev_entry = self._cache.get(prev_key)

        score_start, score_end, bounds = partition_score_windows(
            request.contacts, self.window_size_sec
        )
        entry = _ScoreCacheEntry(
            key=key,
            contacts=tuple(request.contacts),
            sample_rate_hz=sr,
            window_size_sec=self.window_size_sec,
            score_start_sec=score_start,
            score_end_sec=score_end,
            window_bounds=bounds,
        )

        if prev_entry is not None:
            dirty_by_hand = _compute_dirty_intervals_by_hand(
                prev_entry.contacts,
                request.contacts,
                request.invalidatedPhraseIds,
            )
            for idx, (w_start, w_end) in enumerate(bounds):
                prev_win = prev_entry.windows.get(idx)
                if prev_win is None:
                    continue
                if (
                    idx >= len(prev_entry.window_bounds)
                    or abs(prev_win.t_start - w_start) > 1e-6
                    or abs(prev_win.t_end - w_end) > 1e-6
                ):
                    continue
                dirty_hands = _window_dirty_hands(w_start, w_end, dirty_by_hand)
                if not dirty_hands:
                    # Share immutable compressed frame bytes across revisions instead of deep-copying.
                    entry.windows[idx] = CachedWindow(
                        index=idx,
                        t_start=w_start,
                        t_end=w_end,
                        _packed_frames=prev_win._packed_frames,
                        frame_count=prev_win.frame_count,
                        hand_summaries=prev_win.hand_summaries,
                        final_qpos=prev_win.final_qpos,
                        final_qvel=prev_win.final_qvel,
                        last_pad_contact_sec=dict(prev_win.last_pad_contact_sec),
                        was_cold=prev_win.was_cold,
                        single_hand_simulated=prev_win.single_hand_simulated,
                        reused=True,
                        preserved_hand=prev_win.preserved_hand,
                        first_time_sec=prev_win.first_time_sec,
                        last_time_sec=prev_win.last_time_sec,
                        tail_offset=prev_win.tail_offset,
                    )
                    entry.reused_window_indices.add(idx)
                    self._total_cache_hits += 1
                elif len(dirty_hands) == 1:
                    dirty_hand: Hand = next(iter(dirty_hands))
                    unaff_hand: Hand = "RH" if dirty_hand == "LH" else "LH"
                    if _can_preserve_unaffected_hand(
                        prev_win,
                        unaff_hand,
                        dirty_hand,
                        prev_entry.contacts,
                        request.contacts,
                        w_start,
                        w_end,
                    ):
                        entry.preserve_candidates[idx] = (unaff_hand, prev_win)

        self._cache[key] = entry
        self._evict_lru_if_needed()
        return entry, True

    def _compute_single_window(self, entry: _ScoreCacheEntry, idx: int) -> CachedWindow:
        """Compute one window synchronously using hot chaining when safe, otherwise cold preroll."""
        with self._lock:
            existing = entry.windows.get(idx)
            if existing is not None:
                return existing
            if idx in entry.in_flight_indices:
                # Wait briefly for concurrent worker/thread computing this exact window
                deadline = time.monotonic() + 10.0
                while idx in entry.in_flight_indices and idx not in entry.windows:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    self._cond.wait(timeout=min(0.05, rem))
                if idx in entry.windows:
                    return entry.windows[idx]

            entry.in_flight_indices.add(idx)
            t_start, t_end = entry.window_bounds[idx]
            prev_win = entry.windows.get(idx - 1) if idx > 0 else None
            preserve_spec = entry.preserve_candidates.get(idx)
            contacts = entry.contacts
            contacts_hash = entry.key[0]
            sr = entry.sample_rate_hz

        try:
            if preserve_spec is not None:
                unaff_hand, prev_cached = preserve_spec
                dirty_hand: Hand = "RH" if unaff_hand == "LH" else "LH"
                dirty_contacts = [c for c in contacts if c.hand == dirty_hand]
                unaff_ctx = _contacts_in_context(contacts, unaff_hand, t_start, t_end)
                can_hot = (
                    prev_win is not None
                    and prev_win.final_qpos is not None
                    and prev_win.single_hand_simulated == dirty_hand
                )
                sim_res = self.simulator.simulate_window(
                    dirty_contacts,
                    t_start,
                    t_end,
                    contacts_hash=contacts_hash,
                    sample_rate_hz=sr,
                    initial_qpos=prev_win.final_qpos if can_hot else None,
                    initial_qvel=prev_win.final_qvel if can_hot else None,
                    last_pad_contact_sec=prev_win.last_pad_contact_sec if can_hot else None,
                    preroll_sec=0.0 if can_hot else WINDOW_PREROLL_SEC,
                )
                merged_frames = _merge_single_hand_frames(
                    sim_res.response.frames,
                    prev_cached.frames,
                    dirty_hand,
                    unaff_hand,
                    unaff_ctx,
                )
                if merged_frames is not None:
                    win_obj = CachedWindow.from_frames(
                        index=idx,
                        t_start=t_start,
                        t_end=t_end,
                        frames=merged_frames,
                        final_qpos=sim_res.final_qpos,
                        final_qvel=sim_res.final_qvel,
                        last_pad_contact_sec=dict(sim_res.last_pad_contact_sec),
                        was_cold=not can_hot,
                        single_hand_simulated=dirty_hand,
                        reused=False,
                        preserved_hand=unaff_hand,
                    )
                    with self._lock:
                        entry.windows[idx] = win_obj
                        entry.preserve_candidates.pop(idx, None)
                        entry.simulated_window_indices.add(idx)
                        entry.preserved_hand_windows.add(idx)
                        self._total_recomputed_windows += 1
                        self._total_preserved_hands += 1
                        return win_obj

            # Standard dual-hand simulation (or fallback when runtime clearance changed)
            can_hot_dual = (
                prev_win is not None
                and prev_win.final_qpos is not None
                and prev_win.single_hand_simulated is None
            )
            sim_res = self.simulator.simulate_window(
                contacts,
                t_start,
                t_end,
                contacts_hash=contacts_hash,
                sample_rate_hz=sr,
                initial_qpos=prev_win.final_qpos if can_hot_dual else None,
                initial_qvel=prev_win.final_qvel if can_hot_dual else None,
                last_pad_contact_sec=prev_win.last_pad_contact_sec if can_hot_dual else None,
                preroll_sec=0.0 if can_hot_dual else WINDOW_PREROLL_SEC,
            )
            win_obj = CachedWindow.from_frames(
                index=idx,
                t_start=t_start,
                t_end=t_end,
                frames=sim_res.response.frames,
                final_qpos=sim_res.final_qpos,
                final_qvel=sim_res.final_qvel,
                last_pad_contact_sec=dict(sim_res.last_pad_contact_sec),
                was_cold=not can_hot_dual,
                single_hand_simulated=None,
                reused=False,
                preserved_hand=None,
            )
            with self._lock:
                entry.windows[idx] = win_obj
                entry.preserve_candidates.pop(idx, None)
                entry.simulated_window_indices.add(idx)
                self._total_recomputed_windows += 1
                return win_obj
        finally:
            with self._lock:
                entry.in_flight_indices.discard(idx)
                self._cond.notify_all()

    def _enqueue_background(
        self,
        entry: _ScoreCacheEntry,
        focus_idx: int,
        *,
        session_id: str | None,
        epoch: int,
    ) -> None:
        if entry.is_complete:
            return
        self._task_gen += 1
        task = _BackgroundTask(
            session_id=session_id,
            score_key=entry.key,
            focus_idx=focus_idx,
            epoch=epoch,
            generation=self._task_gen,
        )
        if entry.active_task is not None:
            entry.active_task.cancelled = True
        entry.active_task = task
        if session_id:
            prev_task = self._active_task_by_session.get(session_id)
            if prev_task is not None and prev_task is not task:
                prev_task.cancelled = True
            self._active_task_by_session[session_id] = task
        self._pending_tasks.append(task)
        self._cond.notify_all()

    def _worker_loop(self) -> None:
        while True:
            with self._lock:
                if self._closed:
                    return
                while not self._closed and (self._priority_inflight > 0 or not self._pending_tasks):
                    if not self._pending_tasks and self._priority_inflight == 0:
                        self._cond.wait()
                    else:
                        self._cond.wait(timeout=0.05)
                if self._closed:
                    return

                # Pick newest active task cleanly, dropping cancelled tasks
                next_task: _BackgroundTask | None = None
                while self._pending_tasks:
                    candidate = self._pending_tasks.pop()
                    if not candidate.cancelled:
                        next_task = candidate
                        break
                if next_task is None:
                    continue

                entry = self._cache.get(next_task.score_key)
                if entry is None or entry.is_complete:
                    continue

                next_idx: int | None = None
                for idx in _outward_order(len(entry.window_bounds), next_task.focus_idx):
                    if idx not in entry.windows and idx not in entry.in_flight_indices:
                        next_idx = idx
                        break

                if next_idx is None:
                    continue

                # Re-queue task so worker keeps draining remaining windows unless cancelled
                self._pending_tasks.append(next_task)

            if next_task.cancelled:
                continue

            try:
                self._compute_single_window(entry, next_idx)
            except Exception:
                # Cancel broken task safely rather than crashing daemon thread
                with self._lock:
                    next_task.cancelled = True
                    self._cond.notify_all()

    def _build_entry_stats(
        self,
        entry: _ScoreCacheEntry,
        *,
        request_hits: int,
        request_recomputed: int,
    ) -> HandSimCacheStats:
        return HandSimCacheStats(
            cacheHits=len(entry.reused_window_indices) + request_hits,
            recomputedWindows=request_recomputed,
            preservedHands=len(entry.preserved_hand_windows),
            totalWindows=len(entry.window_bounds),
            readyWindows=len(entry.windows),
            cachedScores=len(self._cache),
        )

    def simulate_priority_window(
        self,
        request: HandSimRequest,
        *,
        schedule_background: bool = True,
    ) -> HandSimResponse:
        """Simulate and return the cursor/playhead priority window immediately, queueing the rest."""
        with self._lock:
            self._priority_inflight += 1
            self._cond.notify_all()

        try:
            with self._lock:
                session_id = request.sessionId
                epoch = int(request.focusEpoch or 0)
                entry, _is_new = self._get_or_create_entry(request)
                if session_id:
                    self._latest_key_by_session[session_id] = entry.key
                    self._latest_epoch_by_session[session_id] = (request.contactsHash, epoch)

                focus_idx, priority_indices = _resolve_priority_indices(
                    entry.window_bounds,
                    request.focusSec,
                    request.windowStartSec,
                    request.windowEndSec,
                )
                entry.focus_idx = focus_idx

            computed_wins: list[CachedWindow] = []
            request_hits = 0
            request_recomputed = 0

            for idx in priority_indices:
                with self._lock:
                    cached_win = entry.windows.get(idx)
                if cached_win is not None:
                    if idx not in entry.reused_window_indices:
                        with self._lock:
                            entry.lookup_hits += 1
                            self._total_cache_hits += 1
                        request_hits += 1
                    computed_wins.append(cached_win)
                else:
                    win_obj = self._compute_single_window(entry, idx)
                    request_recomputed += 1
                    computed_wins.append(win_obj)

            with self._lock:
                if schedule_background and not entry.is_complete:
                    self._enqueue_background(
                        entry,
                        focus_idx,
                        session_id=request.sessionId,
                        epoch=int(request.focusEpoch or 0),
                    )
                elif entry.is_complete and entry.active_task is not None:
                    entry.active_task.cancelled = True

                merged_frames = merge_window_frames(computed_wins)
                w0 = computed_wins[0].t_start if computed_wins else entry.score_start_sec
                w1 = computed_wins[-1].t_end if computed_wins else entry.score_end_sec
                ready_indices = sorted(entry.windows.keys())
                stats = self._build_entry_stats(
                    entry,
                    request_hits=request_hits,
                    request_recomputed=request_recomputed,
                )
                return HandSimResponse(
                    protocolVersion=HAND_SIM_PROTOCOL_VERSION,
                    contactsHash=entry.key[0],
                    handModel="M",
                    sampleRateHz=entry.sample_rate_hz,
                    windowStartSec=w0,
                    windowEndSec=w1,
                    frames=merged_frames,
                    complete=entry.is_complete,
                    readyWindowIndices=ready_indices,
                    totalWindows=len(entry.window_bounds),
                    windowSizeSec=entry.window_size_sec,
                    scoreStartSec=entry.score_start_sec,
                    scoreEndSec=entry.score_end_sec,
                    focusEpoch=request.focusEpoch,
                    cacheStats=stats,
                )
        finally:
            with self._lock:
                self._priority_inflight = max(0, self._priority_inflight - 1)
                self._cond.notify_all()

    def simulate_full(self, request: HandSimRequest) -> HandSimResponse:
        """Simulate or return cached complete simulation for the full score (compat endpoint)."""
        if request.windowStartSec is not None or request.windowEndSec is not None:
            return self.simulator.simulate(request)

        with self._lock:
            self._priority_inflight += 1
            self._cond.notify_all()
        try:
            with self._lock:
                entry, _ = self._get_or_create_entry(request)
                n_windows = len(entry.window_bounds)
                if entry.active_task is not None:
                    entry.active_task.cancelled = True

            request_hits = 0
            request_recomputed = 0
            all_wins: list[CachedWindow] = []
            for idx in range(n_windows):
                with self._lock:
                    cached = entry.windows.get(idx)
                if cached is not None:
                    if idx not in entry.reused_window_indices:
                        with self._lock:
                            entry.lookup_hits += 1
                            self._total_cache_hits += 1
                        request_hits += 1
                    all_wins.append(cached)
                else:
                    win_obj = self._compute_single_window(entry, idx)
                    request_recomputed += 1
                    all_wins.append(win_obj)

            with self._lock:
                merged = merge_window_frames(all_wins)
                stats = self._build_entry_stats(
                    entry,
                    request_hits=request_hits,
                    request_recomputed=request_recomputed,
                )
                return HandSimResponse(
                    protocolVersion=HAND_SIM_PROTOCOL_VERSION,
                    contactsHash=entry.key[0],
                    handModel="M",
                    sampleRateHz=entry.sample_rate_hz,
                    windowStartSec=entry.score_start_sec,
                    windowEndSec=entry.score_end_sec,
                    frames=merged,
                    complete=True,
                    readyWindowIndices=sorted(entry.windows.keys()),
                    totalWindows=len(entry.window_bounds),
                    windowSizeSec=entry.window_size_sec,
                    scoreStartSec=entry.score_start_sec,
                    scoreEndSec=entry.score_end_sec,
                    focusEpoch=request.focusEpoch,
                    cacheStats=stats,
                )
        finally:
            with self._lock:
                self._priority_inflight = max(0, self._priority_inflight - 1)
                self._cond.notify_all()

    def get_ready_windows(
        self,
        contacts_hash: str,
        *,
        exclude_indices: Iterable[int] = (),
        sample_rate_hz: float | None = None,
        wait_ms: int = 0,
        max_windows: int | None = None,
    ) -> HandSimResponse | None:
        """Return currently ready windows (excluding already downloaded indices), optionally waiting."""
        exclude_set = set(int(i) for i in exclude_indices)
        deadline = time.monotonic() + max(0, int(wait_ms)) / 1000.0

        with self._lock:
            entry = self._find_entry(contacts_hash, sample_rate_hz)
            if entry is None:
                return None

            while wait_ms > 0:
                new_ready = sorted(set(entry.windows.keys()) - exclude_set)
                if new_ready or entry.is_complete or self._closed:
                    break
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                self._cond.wait(timeout=min(0.05, rem))

            all_new_indices = sorted(set(entry.windows.keys()) - exclude_set)
            truncated = False
            if max_windows is not None and max_windows > 0 and len(all_new_indices) > max_windows:
                focus_idx = entry.focus_idx
                # Prioritize forward playback direction from focus_idx before wrapping to earlier windows.
                forward = [i for i in all_new_indices if i >= focus_idx]
                backward = [i for i in all_new_indices if i < focus_idx]
                prioritized = (forward + backward)[:max_windows]
                new_indices = sorted(prioritized)
                truncated = True
            else:
                new_indices = all_new_indices

            selected_windows = [entry.windows[i] for i in new_indices]
            merged = merge_window_frames(selected_windows)
            w0 = selected_windows[0].t_start if selected_windows else entry.score_start_sec
            w1 = selected_windows[-1].t_end if selected_windows else entry.score_start_sec
            ready_indices = (
                sorted(exclude_set | set(new_indices))
                if truncated
                else sorted(entry.windows.keys())
            )
            batch_complete = entry.is_complete and not truncated
            return HandSimResponse(
                protocolVersion=HAND_SIM_PROTOCOL_VERSION,
                contactsHash=entry.key[0],
                handModel="M",
                sampleRateHz=entry.sample_rate_hz,
                windowStartSec=w0,
                windowEndSec=w1,
                frames=merged,
                complete=batch_complete,
                readyWindowIndices=ready_indices,
                totalWindows=len(entry.window_bounds),
                windowSizeSec=entry.window_size_sec,
                scoreStartSec=entry.score_start_sec,
                scoreEndSec=entry.score_end_sec,
                cacheStats=HandSimCacheStats(
                    cacheHits=len(entry.reused_window_indices) + entry.lookup_hits,
                    recomputedWindows=len(entry.simulated_window_indices),
                    preservedHands=len(entry.preserved_hand_windows),
                    totalWindows=len(entry.window_bounds),
                    readyWindows=len(entry.windows),
                    cachedScores=len(self._cache),
                ),
            )

    def has_entry(
        self,
        contacts_hash: str,
        sample_rate_hz: float | None = None,
    ) -> tuple[float, int, bool] | None:
        """Check whether a cache entry exists and return `(sample_rate_hz, total_windows, complete)`."""
        with self._lock:
            entry = self._find_entry(contacts_hash, sample_rate_hz)
            if entry is None:
                return None
            return entry.sample_rate_hz, len(entry.window_bounds), entry.is_complete

    def get_ready_windows_json(
        self,
        contacts_hash: str,
        *,
        exclude_indices: Iterable[int] = (),
        sample_rate_hz: float | None = None,
        wait_ms: int = 0,
        max_windows: int | None = None,
        focus_epoch: int | None = None,
    ) -> tuple[bytes, list[int], bool] | None:
        """Return pre-serialized response JSON bytes without Pydantic frame re-validation."""
        exclude_set = set(int(i) for i in exclude_indices)
        deadline = time.monotonic() + max(0, int(wait_ms)) / 1000.0

        with self._lock:
            entry = self._find_entry(contacts_hash, sample_rate_hz)
            if entry is None:
                return None

            while wait_ms > 0:
                new_ready = sorted(set(entry.windows.keys()) - exclude_set)
                if new_ready or entry.is_complete or self._closed:
                    break
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                self._cond.wait(timeout=min(0.05, rem))

            all_new_indices = sorted(set(entry.windows.keys()) - exclude_set)
            truncated = False
            if max_windows is not None and max_windows > 0 and len(all_new_indices) > max_windows:
                focus_idx = entry.focus_idx
                forward = [i for i in all_new_indices if i >= focus_idx]
                backward = [i for i in all_new_indices if i < focus_idx]
                prioritized = (forward + backward)[:max_windows]
                new_indices = sorted(prioritized)
                truncated = True
            else:
                new_indices = all_new_indices

            selected_windows = [entry.windows[i] for i in new_indices]
            w0 = selected_windows[0].t_start if selected_windows else entry.score_start_sec
            w1 = selected_windows[-1].t_end if selected_windows else entry.score_start_sec
            ready_indices = (
                sorted(exclude_set | set(new_indices))
                if truncated
                else sorted(entry.windows.keys())
            )
            batch_complete = entry.is_complete and not truncated
            meta = {
                "protocolVersion": HAND_SIM_PROTOCOL_VERSION,
                "contactsHash": entry.key[0],
                "handModel": "M",
                "sampleRateHz": entry.sample_rate_hz,
                "windowStartSec": w0,
                "windowEndSec": w1,
                "complete": batch_complete,
                "readyWindowIndices": ready_indices,
                "totalWindows": len(entry.window_bounds),
                "windowSizeSec": entry.window_size_sec,
                "scoreStartSec": entry.score_start_sec,
                "scoreEndSec": entry.score_end_sec,
                "cacheStats": {
                    "cacheHits": len(entry.reused_window_indices) + entry.lookup_hits,
                    "recomputedWindows": len(entry.simulated_window_indices),
                    "preservedHands": len(entry.preserved_hand_windows),
                    "totalWindows": len(entry.window_bounds),
                    "readyWindows": len(entry.windows),
                    "cachedScores": len(self._cache),
                },
            }
            if focus_epoch is not None:
                meta["focusEpoch"] = focus_epoch

        # Decompress & splice frame JSON outside scheduler lock to avoid blocking physics worker
        frames_json = merge_window_frames_json(selected_windows)
        meta_json = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        # Splice `"frames":<frames_json>` right before the closing `}`
        payload_bytes = meta_json[:-1] + b',"frames":' + frames_json + b"}"
        return payload_bytes, ready_indices, batch_complete

    def reprioritize_focus(
        self,
        contacts_hash: str,
        focus_sec: float,
        *,
        sample_rate_hz: float | None = None,
        session_id: str | None = None,
        focus_epoch: int = 0,
    ) -> bool:
        with self._lock:
            entry = self._find_entry(contacts_hash, sample_rate_hz)
            if entry is None:
                return False
            focus_idx, _ = _resolve_priority_indices(entry.window_bounds, focus_sec, None, None)
            entry.focus_idx = focus_idx
            if not entry.is_complete:
                self._enqueue_background(entry, focus_idx, session_id=session_id, epoch=focus_epoch)
            return True

    def wait_for_complete(
        self,
        contacts_hash: str,
        *,
        sample_rate_hz: float | None = None,
        timeout_sec: float = 15.0,
    ) -> bool:
        """Block until all windows for `contacts_hash` complete in background or timeout expires."""
        deadline = time.monotonic() + max(0.0, timeout_sec)
        with self._lock:
            entry = self._find_entry(contacts_hash, sample_rate_hz)
            if entry is None:
                return False
            while not entry.is_complete and not self._closed:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                self._cond.wait(timeout=min(0.05, rem))
            return entry.is_complete

    def _find_entry(
        self,
        contacts_hash: str,
        sample_rate_hz: float | None,
    ) -> _ScoreCacheEntry | None:
        if sample_rate_hz is not None:
            return self._cache.get((contacts_hash, float(sample_rate_hz)))
        for (h, _), entry in reversed(list(self._cache.items())):
            if h == contacts_hash:
                return entry
        return None
