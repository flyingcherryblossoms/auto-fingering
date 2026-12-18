"""Torch-free NumPy CRF marginals/Viterbi decoders, PMI centering, and pairwise feature helpers.

Kept strictly independent of PyTorch so lightweight ONNX Runtime inference never imports `torch`.
"""

from __future__ import annotations

import numpy as np


def _logsumexp_np(a: np.ndarray, axis: int | tuple[int, ...], keepdims: bool = False) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    res = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    if not keepdims:
        if isinstance(axis, tuple):
            for ax in sorted(axis, reverse=True):
                res = np.squeeze(res, axis=ax)
        else:
            res = np.squeeze(res, axis=axis)
    return res


def to_pmi_matrix_np(mat25: np.ndarray) -> np.ndarray:
    """Doubly-center 5x5 matrix to extract pure pairwise synergy without double-counting unary."""
    m = mat25.astype(np.float32, copy=False).reshape(-1, 5, 5)
    m = m - m.mean(axis=-1, keepdims=True)
    m = m - m.mean(axis=-2, keepdims=True)
    return m.reshape(-1, 25)


def compute_pair_rel_features_np(
    pos_u: np.ndarray,
    pos_v: np.ndarray,
    midi_u: np.ndarray,
    midi_v: np.ndarray,
    t_u: np.ndarray,
    t_v: np.ndarray,
    black_u: np.ndarray,
    black_v: np.ndarray,
    dur_u: np.ndarray | None = None,
) -> np.ndarray:
    """Pure-NumPy 18-dim D4-symmetric pairwise edge features matching `models.heads.compute_pair_rel_features`."""
    pos_u_f = np.asarray(pos_u, dtype=np.float32)
    pos_v_f = np.asarray(pos_v, dtype=np.float32)
    midi_u_f = np.asarray(midi_u, dtype=np.float32)
    midi_v_f = np.asarray(midi_v, dtype=np.float32)
    t_u_f = np.asarray(t_u, dtype=np.float32)
    t_v_f = np.asarray(t_v, dtype=np.float32)
    black_u_f = np.asarray(black_u, dtype=np.float32)
    black_v_f = np.asarray(black_v, dtype=np.float32)

    dp = pos_v_f - pos_u_f
    dm_abs = np.abs(midi_v_f - midi_u_f)
    dm_hf = np.sign(dp) * dm_abs
    dt = np.abs(t_v_f - t_u_f)
    same_onset = (dt < 1e-4).astype(np.float32)
    raw_gap = (t_v_f - t_u_f - np.asarray(dur_u, dtype=np.float32)) if dur_u is not None else (t_v_f - t_u_f)
    w2b = (1.0 - black_u_f) * black_v_f
    b2w = black_u_f * (1.0 - black_v_f)
    bb = black_u_f * black_v_f
    same_pitch = (dm_abs == 0.0).astype(np.float32)
    dt_gap_clip = np.clip(raw_gap, -1.0, 2.0) / 2.0
    is_legato = ((np.abs(raw_gap) < 0.08) & (dt >= 1e-4)).astype(np.float32)
    is_overlap = ((raw_gap < -0.02) & (dt >= 1e-4)).astype(np.float32)
    is_break = (raw_gap >= 0.5).astype(np.float32)

    return np.stack(
        [
            dp / 14.0,
            np.abs(dp) / 14.0,
            dm_hf / 12.0,
            dm_abs / 12.0,
            np.minimum(dt, 2.0) / 2.0,
            np.log1p(dt),
            black_u_f,
            black_v_f,
            same_onset,
            np.sign(dp),
            w2b,
            b2w,
            bb,
            same_pitch,
            dt_gap_clip,
            is_legato,
            is_overlap,
            is_break,
        ],
        axis=-1,
    ).astype(np.float32, copy=False)


def apply_motif_pooling_np(
    lg_total: np.ndarray,
    pos: np.ndarray,
    slice_ids: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Blend CRF logits across repeated identical 4-note pitch-contour motifs within one hand."""
    if alpha <= 0.0 or len(lg_total) < 4:
        return lg_total
    n = len(lg_total)
    groups: dict[tuple[int, int, int], list[int]] = {}
    for i in range(1, n - 2):
        if not (slice_ids[i - 1] < slice_ids[i] < slice_ids[i + 1] < slice_ids[i + 2]):
            continue
        key = (
            int(round(float(pos[i] - pos[i - 1]) * 2.0)),
            int(round(float(pos[i + 1] - pos[i]) * 2.0)),
            int(round(float(pos[i + 2] - pos[i + 1]) * 2.0)),
        )
        groups.setdefault(key, []).append(i)
    out = lg_total.copy()
    for idxs in groups.values():
        if len(idxs) >= 2:
            mean_lg = lg_total[idxs].mean(axis=0)
            out[idxs] = (1.0 - alpha) * lg_total[idxs] + alpha * mean_lg[None, :]
    return out


def crf_25_marginals_np(
    logits: np.ndarray,
    anchors: np.ndarray | None = None,
    obs_noise: float = 1e-4,
) -> np.ndarray:
    """Exact forward-backward marginal log-probabilities (N, 5) in FP64 from unified (N, 25) logits."""
    n = len(logits)
    if n == 0:
        return np.zeros((0, 5), dtype=np.float32)

    scores = logits.astype(np.float64).reshape(n, 5, 5)
    matrices = np.exp(scores - scores.max(axis=(1, 2), keepdims=True))
    if anchors is not None:
        for t, a in enumerate(anchors):
            if 1 <= a <= 5:
                mask = np.arange(5) != (int(a) - 1)
                matrices[t, :, mask] *= obs_noise

    prefix = np.ones((n + 1, 5), dtype=np.float64)
    suffix = np.ones_like(prefix)
    for t in range(n):
        nxt = prefix[t] @ matrices[t]
        prefix[t + 1] = nxt / max(1e-30, float(nxt.sum()))
        prv = matrices[n - 1 - t] @ suffix[n - t]
        suffix[n - 1 - t] = prv / max(1e-30, float(prv.sum()))

    posterior = prefix[1:] * suffix[1:]
    posterior = np.maximum(1e-30, posterior / np.maximum(1e-30, posterior.sum(axis=1, keepdims=True)))
    return np.log(posterior).astype(np.float32)


def crf_25_viterbi_np(
    logits: np.ndarray,
    anchors: np.ndarray | None = None,
    obs_noise: float = 1e-4,
) -> np.ndarray:
    """Exact Viterbi MAP decoding (N,) in 1..5 from unified (N, 25) logits."""
    n = len(logits)
    if n == 0:
        return np.zeros(0, dtype=np.int64)

    scores = logits.astype(np.float64).reshape(n, 5, 5).copy()
    if anchors is not None:
        pen = float(np.log(max(1e-12, obs_noise)))
        for t, a in enumerate(anchors):
            if 1 <= a <= 5:
                mask = np.arange(5) != (int(a) - 1)
                scores[t, :, mask] += pen

    dp = scores[0].max(axis=0)
    bp = np.zeros((n, 5), dtype=np.int64)
    for t in range(1, n):
        cand = dp[:, None] + scores[t]
        bp[t] = cand.argmax(axis=0)
        dp = cand[bp[t], np.arange(5)]

    path = np.zeros(n, dtype=np.int64)
    cur = int(dp.argmax())
    path[-1] = cur + 1
    for t in range(n - 1, 0, -1):
        cur = int(bp[t, cur])
        path[t - 1] = cur + 1
    return path


def crf_25_transition_matrices_np(logits: np.ndarray) -> np.ndarray:
    """Return centered (max(0, N-1), 5, 5) transition potentials for TS solver."""
    n = len(logits)
    if n <= 1:
        return np.zeros((0, 5, 5), dtype=np.float32)
    tr = logits[1:].astype(np.float64).reshape(n - 1, 5, 5)
    tr = tr - tr.mean(axis=(-2, -1), keepdims=True)
    return tr.astype(np.float32)


def lift_25_to_125_np(logits_25: np.ndarray) -> np.ndarray:
    """Lift 1st-order (N, 25) CRF logits into 2nd-order (N, 125) trigram space invariant to f_{t-2}."""
    n = len(logits_25)
    if n == 0:
        return np.zeros((0, 125), dtype=logits_25.dtype)
    m = logits_25.reshape(n, 1, 5, 5)
    return np.broadcast_to(m, (n, 5, 5, 5)).reshape(n, 125).copy()


def _crf_125_marginals_logspace_np(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact log-space fallback for extreme dynamic range inputs."""
    n = len(scores)
    alpha = np.zeros((n, 5, 5), dtype=np.float64)
    alpha[0] = _logsumexp_np(scores[0], axis=0)
    alpha[0] -= alpha[0].max()
    for t in range(1, n):
        cand = alpha[t - 1, :, :, None] + scores[t]
        alpha[t] = _logsumexp_np(cand, axis=0)
        alpha[t] -= alpha[t].max()

    beta = np.zeros((n, 5, 5), dtype=np.float64)
    for t in range(n - 2, -1, -1):
        cand = scores[t + 1] + beta[t + 1, None, :, :]
        beta[t] = _logsumexp_np(cand, axis=2)
        beta[t] -= beta[t].max()

    log_joint = alpha + beta
    log_joint -= _logsumexp_np(log_joint, axis=(1, 2), keepdims=True)

    unary_lp = _logsumexp_np(log_joint, axis=1)
    unary_lp -= _logsumexp_np(unary_lp, axis=1, keepdims=True)
    pair_lp = log_joint[1:] if n > 1 else np.zeros((0, 5, 5), dtype=np.float64)
    return unary_lp.astype(np.float32), pair_lp.astype(np.float32)


def crf_125_marginals_np(
    logits: np.ndarray,
    anchors: np.ndarray | None = None,
    obs_noise: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact forward-backward over 25 trigram states (f_{t-1}, f_t) in FP64.
    Uses scaled probability-space batched matmul (4x faster than per-step logsumexp)
    with automatic exact fallback to log-space if underflow is detected.
    Returns (unary_log_probs [N, 5], pair_log_marginals [max(0, N-1), 5, 5]).
    """
    n = len(logits)
    if n == 0:
        return np.zeros((0, 5), dtype=np.float32), np.zeros((0, 5, 5), dtype=np.float32)

    scores = logits.astype(np.float64).reshape(n, 5, 5, 5).copy()
    scores -= scores.max(axis=(1, 2, 3), keepdims=True)
    if anchors is not None:
        pen = float(np.log(max(1e-12, obs_noise)))
        for t, a in enumerate(anchors):
            if 1 <= a <= 5:
                mask = np.arange(5) != (int(a) - 1)
                scores[t, :, :, mask] += pen

    # Fast scaled probability-space forward-backward using 5x5x5 batched matmul
    M = np.exp(scores)
    # M_fwd[t] has shape (5, 5, 5) indexed [b, a, c]
    M_fwd = np.ascontiguousarray(M.transpose(0, 2, 1, 3))

    alpha = np.empty((n, 5, 5), dtype=np.float64)
    a = M[0].sum(axis=0)
    s0 = float(a.sum())
    if s0 <= 1e-300 or not np.isfinite(s0):
        return _crf_125_marginals_logspace_np(scores)
    a = a / s0
    alpha[0] = a

    for t in range(1, n):
        # alpha[t, b, c] = sum_a alpha[t-1, a, b] * M[t, a, b, c]
        a = (a.T[:, None, :] @ M_fwd[t])[:, 0, :]
        s = float(a.sum())
        if s <= 1e-300 or not np.isfinite(s):
            return _crf_125_marginals_logspace_np(scores)
        a = a / s
        alpha[t] = a

    beta = np.empty((n, 5, 5), dtype=np.float64)
    b = np.ones((5, 5), dtype=np.float64)
    beta[n - 1] = b
    for t in range(n - 2, -1, -1):
        # beta[t, a, b] = sum_c M[t+1, a, b, c] * beta[t+1, b, c]
        b = (M_fwd[t + 1] @ b[:, :, None])[:, :, 0].T
        s = float(b.sum())
        if s <= 1e-300 or not np.isfinite(s):
            return _crf_125_marginals_logspace_np(scores)
        b = b / s
        beta[t] = b

    joint = alpha * beta
    j_sum = joint.sum(axis=(1, 2), keepdims=True)
    if (j_sum <= 1e-300).any() or not np.isfinite(j_sum).all():
        return _crf_125_marginals_logspace_np(scores)
    joint /= j_sum

    unary = joint.sum(axis=1)
    u_sum = unary.sum(axis=1, keepdims=True)
    if (u_sum <= 1e-300).any():
        return _crf_125_marginals_logspace_np(scores)
    unary = np.maximum(1e-30, unary / u_sum)
    unary_lp = np.log(unary)
    pair_lp = np.log(np.maximum(1e-30, joint[1:])) if n > 1 else np.zeros((0, 5, 5), dtype=np.float64)
    return unary_lp.astype(np.float32), pair_lp.astype(np.float32)


def crf_125_viterbi_np(
    logits: np.ndarray,
    anchors: np.ndarray | None = None,
    obs_noise: float = 1e-4,
) -> np.ndarray:
    """Exact 2nd-order Viterbi MAP decoding (N,) in 1..5 from (N, 125) logits."""
    n = len(logits)
    if n == 0:
        return np.zeros(0, dtype=np.int64)

    scores = logits.astype(np.float64).reshape(n, 5, 5, 5).copy()
    if anchors is not None:
        pen = float(np.log(max(1e-12, obs_noise)))
        for t, a in enumerate(anchors):
            if 1 <= a <= 5:
                mask = np.arange(5) != (int(a) - 1)
                scores[t, :, :, mask] += pen

    dp = scores[0].max(axis=0)
    if n == 1:
        _, c = np.unravel_index(int(dp.argmax()), (5, 5))
        return np.array([int(c) + 1], dtype=np.int64)

    bp = np.zeros((n, 5, 5), dtype=np.int64)
    b_idx, c_idx = np.ogrid[:5, :5]
    for t in range(1, n):
        cand = dp[:, :, None] + scores[t]
        bp[t] = cand.argmax(axis=0)
        dp = cand[bp[t], b_idx, c_idx]

    b, c = np.unravel_index(int(dp.argmax()), (5, 5))
    path = np.zeros(n, dtype=np.int64)
    path[n - 1] = int(c) + 1
    path[n - 2] = int(b) + 1
    for t in range(n - 1, 1, -1):
        a = int(bp[t, b, c])
        path[t - 2] = a + 1
        c = int(b)
        b = a
    return path


def crf_125_transition_matrices_np(logits: np.ndarray) -> np.ndarray:
    """Return centered (max(0, N-1), 5, 5) transition potentials marginalized over f_{t-2}."""
    n = len(logits)
    if n <= 1:
        return np.zeros((0, 5, 5), dtype=np.float32)
    tr = logits[1:].astype(np.float64).reshape(n - 1, 5, 5, 5).mean(axis=1)
    tr = tr - tr.mean(axis=(-2, -1), keepdims=True)
    return tr.astype(np.float32)


def crf_marginals_np(
    unary: np.ndarray,
    trans: np.ndarray,
    anchors: np.ndarray | None = None,
    obs_noise: float = 0.002,
) -> np.ndarray:
    n = len(unary)
    if n == 0:
        return np.zeros((0, 5), dtype=np.float32)
    u = unary.astype(np.float64)
    if anchors is not None:
        for i, a in enumerate(anchors):
            if 1 <= a <= 5:
                mask = np.arange(5) != (a - 1)
                u[i, mask] += np.log(obs_noise)
    alpha = np.zeros((n, 5), dtype=np.float64)
    alpha[0] = u[0]
    for t in range(1, n):
        scores = alpha[t - 1, :, None] + trans[t - 1].astype(np.float64) + u[t, None, :]
        m = scores.max(axis=0)
        alpha[t] = m + np.log(np.exp(scores - m).sum(axis=0))
        alpha[t] -= alpha[t].max()
    beta = np.zeros((n, 5), dtype=np.float64)
    for t in range(n - 2, -1, -1):
        scores = trans[t].astype(np.float64) + u[t + 1, None, :] + beta[t + 1, None, :]
        m = scores.max(axis=1)
        beta[t] = m + np.log(np.exp(scores - m[:, None]).sum(axis=1))
        beta[t] -= beta[t].max()
    log_post = alpha + beta
    m = log_post.max(axis=1, keepdims=True)
    log_post = log_post - (m + np.log(np.exp(log_post - m).sum(axis=1, keepdims=True)))
    return log_post.astype(np.float32)


def crf_viterbi_np(
    unary: np.ndarray,
    trans: np.ndarray,
    anchors: np.ndarray | None = None,
    obs_noise: float = 0.002,
) -> np.ndarray:
    n = len(unary)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    u = unary.astype(np.float64)
    if anchors is not None:
        for i, a in enumerate(anchors):
            if 1 <= a <= 5:
                mask = np.arange(5) != (a - 1)
                u[i, mask] += np.log(obs_noise)
    dp = u[0].copy()
    bp = np.zeros((n, 5), dtype=np.int64)
    for t in range(1, n):
        scores = dp[:, None] + trans[t - 1].astype(np.float64) + u[t, None, :]
        bp[t] = scores.argmax(axis=0)
        dp = scores[bp[t], np.arange(5)]
    path = np.zeros(n, dtype=np.int64)
    cur = int(dp.argmax())
    path[-1] = cur + 1
    for t in range(n - 1, 0, -1):
        cur = int(bp[t, cur])
        path[t - 1] = cur + 1
    return path
