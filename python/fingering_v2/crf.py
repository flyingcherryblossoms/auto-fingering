"""FP32 partial-label 25-dim & decoupled CRFs, marginals, Viterbi, and pair CE loss."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

try:
    from .crf_np import (
        _logsumexp_np,
        crf_25_marginals_np,
        crf_25_transition_matrices_np,
        crf_25_viterbi_np,
        crf_125_marginals_np,
        crf_125_transition_matrices_np,
        crf_125_viterbi_np,
        crf_marginals_np,
        crf_viterbi_np,
        lift_25_to_125_np,
    )
except ImportError:
    from crf_np import (  # type: ignore[no-redef]
        _logsumexp_np,
        crf_25_marginals_np,
        crf_25_transition_matrices_np,
        crf_25_viterbi_np,
        crf_125_marginals_np,
        crf_125_transition_matrices_np,
        crf_125_viterbi_np,
        crf_marginals_np,
        crf_viterbi_np,
        lift_25_to_125_np,
    )


def partial_crf_25_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    valid_mask: torch.Tensor,
    noise: torch.Tensor | float = 0.003,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Unified V2.3 partial-label linear-chain CRF NLL in FP32 using parallel tree-reduction.
    logits: (B, T, 25) representing 5x5 transfer factors at each step t (matching v1 sequence.py).
    y: (B, T) int64 in 0..5 (0 = unlabeled)
    valid_mask: (B, T) bool (padded steps become identity matrices)
    noise: float or (B,) tensor for label noise/smoothing on observed labels
    sample_weights: optional (B,) tensor weighting each sequence example
    """
    logits = logits.float()
    B, T, _ = logits.shape

    obs = F.one_hot(y.clamp(0, 5), num_classes=6)[:, :, 1:].float()
    if isinstance(noise, torch.Tensor):
        eps = noise.float().view(B, 1, 1)
    else:
        eps = float(noise)
    unlabeled_or_pad = ((y == 0) | (~valid_mask)).unsqueeze(-1)
    obs = torch.where(unlabeled_or_pad, 1.0, eps + (1.0 - eps) * obs)

    scores = logits - logits.detach().amax(-1, keepdim=True)
    v = scores.exp().reshape(B, T, 5, 5)
    if (~valid_mask).any():
        eye = torch.eye(5, device=v.device, dtype=v.dtype).view(1, 1, 5, 5)
        v = torch.where((~valid_mask).unsqueeze(-1).unsqueeze(-1), eye, v)

    v_obs = v * obs.unsqueeze(-2)
    factors = torch.cat([v, v_obs], dim=0)  # (2B, T, 5, 5)
    padded = 1 << max(1, (T - 1).bit_length())
    if padded > T:
        eye = torch.eye(5, device=factors.device, dtype=factors.dtype)
        factors = torch.cat([factors, eye.expand(2 * B, padded - T, 5, 5)], dim=1)

    log_scale = factors.new_zeros(2 * B)
    while factors.shape[1] > 1:
        factors = factors[:, ::2] @ factors[:, 1::2]
        scale = factors.sum((-2, -1)).clamp_min(1e-30)
        log_scale = log_scale + scale.log().sum(1)
        factors = factors / scale[..., None, None]

    total_z, obs_z = log_scale.chunk(2)
    per_ex_loss = total_z - obs_z
    per_ex_cnt = torch.count_nonzero((y > 0) & valid_mask, dim=1).float()
    if sample_weights is not None:
        w = sample_weights.float().view(B) * (per_ex_cnt > 0).float()
        return (per_ex_loss * w).sum() / (per_ex_cnt * w).sum().clamp_min(1.0)
    denom = per_ex_cnt.sum().clamp_min(1.0)
    return per_ex_loss[per_ex_cnt > 0].sum() / denom


def partial_crf_125_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    valid_mask: torch.Tensor,
    noise: torch.Tensor | float = 0.003,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Exact 2nd-order 125-dim trigram partial-label CRF NLL in FP32.
    logits: (B, T, 125) reshaped as (B, T, 5, 5, 5) indexing [f_{t-2}, f_{t-1}, f_t].
    """
    logits = logits.float()
    B, T, _ = logits.shape

    obs = F.one_hot(y.clamp(0, 5), num_classes=6)[:, :, 1:].float()
    if isinstance(noise, torch.Tensor):
        eps = noise.float().view(B, 1, 1)
    else:
        eps = float(noise)
    unlabeled_or_pad = (y == 0) | (~valid_mask)
    log_obs_obs = torch.where(
        unlabeled_or_pad.unsqueeze(-1),
        0.0,
        (eps + (1.0 - eps) * obs).clamp_min(1e-12).log(),
    )
    log_obs_tot = torch.zeros_like(log_obs_obs)

    scores = (logits - logits.detach().amax(dim=-1, keepdim=True)).reshape(B, T, 5, 5, 5)
    s2 = torch.cat([scores, scores], dim=0)
    lo2 = torch.cat([log_obs_tot, log_obs_obs], dim=0)
    val2 = torch.cat([valid_mask, valid_mask], dim=0)

    alpha = torch.logsumexp(s2[:, 0], dim=1) + lo2[:, 0].unsqueeze(1)
    for t in range(1, T):
        cand = alpha.unsqueeze(-1) + s2[:, t]
        nxt = torch.logsumexp(cand, dim=1) + lo2[:, t].unsqueeze(1)
        if not val2[:, t].all():
            alpha = torch.where(val2[:, t].view(2 * B, 1, 1), nxt, alpha)
        else:
            alpha = nxt

    log_z_both = torch.logsumexp(alpha, dim=(1, 2))
    total_z, obs_z = log_z_both.chunk(2)
    per_ex_loss = total_z - obs_z
    per_ex_cnt = torch.count_nonzero((y > 0) & valid_mask, dim=1).float()
    if sample_weights is not None:
        w = sample_weights.float().view(B) * (per_ex_cnt > 0).float()
        return (per_ex_loss * w).sum() / (per_ex_cnt * w).sum().clamp_min(1.0)
    denom = per_ex_cnt.sum().clamp_min(1.0)
    return per_ex_loss[per_ex_cnt > 0].sum() / denom


def partial_crf_loss(
    unary: torch.Tensor,
    trans: torch.Tensor,
    y: torch.Tensor,
    valid_mask: torch.Tensor,
    noise: torch.Tensor | float = 0.002,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decoupled (unary + trans) partial-label CRF loss retained for reference/tests."""
    unary = unary.float()
    trans = trans.float()
    B, T, _ = unary.shape

    obs = F.one_hot(y.clamp(0, 5), num_classes=6)[:, :, 1:].float()
    if isinstance(noise, torch.Tensor):
        eps = noise.float().view(B, 1, 1)
    else:
        eps = float(noise)
    obs = torch.where(((y == 0) | (~valid_mask)).unsqueeze(-1), 1.0, eps + (1.0 - eps) * obs)
    unary = unary * valid_mask.unsqueeze(-1).float()

    step0 = unary[:, 0, :].unsqueeze(1).expand(B, 5, 5)
    rest = trans + unary[:, 1:, None, :]
    pad_step = torch.cat(
        [torch.zeros((B, 1), dtype=torch.bool, device=unary.device), ~valid_mask[:, 1:]],
        dim=1,
    )

    log_scores_all = torch.cat([step0.unsqueeze(1), rest], dim=1)
    m_max = log_scores_all.detach().amax((-2, -1), keepdim=True)
    v = (log_scores_all - m_max).exp()
    if pad_step.any():
        eye = torch.eye(5, device=v.device, dtype=v.dtype).view(1, 1, 5, 5)
        v = torch.where(pad_step.unsqueeze(-1).unsqueeze(-1), eye, v)

    v = torch.cat([v[:, :1] * 0.2, v[:, 1:]], dim=1)
    v_obs = v * obs.unsqueeze(-2)

    factors = torch.cat([v, v_obs], dim=0)
    padded = 1 << max(1, (T - 1).bit_length())
    if padded > T:
        eye = torch.eye(5, device=factors.device, dtype=factors.dtype)
        factors = torch.cat([factors, eye.expand(2 * B, padded - T, 5, 5)], dim=1)

    log_scale = factors.new_zeros(2 * B)
    while factors.shape[1] > 1:
        factors = factors[:, ::2] @ factors[:, 1::2]
        scale = factors.sum((-2, -1)).clamp_min(1e-30)
        log_scale = log_scale + scale.log().sum(1)
        factors = factors / scale[..., None, None]

    final_sum = factors[:, 0].sum((-2, -1)).clamp_min(1e-30)
    log_z_both = log_scale + final_sum.log()
    total_z, obs_z = log_z_both.chunk(2)
    per_ex_loss = total_z - obs_z
    per_ex_cnt = torch.count_nonzero((y > 0) & valid_mask, dim=1).float()
    if sample_weights is not None:
        w = sample_weights.float().view(B) * (per_ex_cnt > 0).float()
        return (per_ex_loss * w).sum() / (per_ex_cnt * w).sum().clamp_min(1.0)
    denom = per_ex_cnt.sum().clamp_min(1.0)
    return per_ex_loss[per_ex_cnt > 0].sum() / denom


def pair_ce_loss(
    pair_logits: torch.Tensor,
    y_u: torch.Tensor,
    y_v: torch.Tensor,
    label_smoothing: float = 0.01,
) -> torch.Tensor:
    mask = (y_u > 0) & (y_v > 0)
    if not mask.any():
        return pair_logits.sum() * 0.0
    target = (y_u[mask] - 1) * 5 + (y_v[mask] - 1)
    return F.cross_entropy(pair_logits[mask], target, label_smoothing=label_smoothing)
