"""Export V2.9 PyTorch fingering ensemble checkpoints to optimized ONNX Runtime models.

Produces:
- `<output_dir>/<stem>.onnx` (or `.int8.onnx`): backbone + unified CRF logits head.
  - BiLSTM (without top attention): pure dynamic `(B, T, in_dim) -> (h, crf_logits)`.
  - Conformer (with local_window > 0): exact O(T * 3W) tiled local attention using dense
    BLAS GEMMs, shared RoPE cos/sin across layers, and B=1 relative bias broadcasting
    (mathematically identical to dense attention up to ~1e-5 FP32 precision when every
    onset chord has <= local_window + 1 notes).
- `<output_dir>/<stem>.pair.onnx`: auxiliary pairwise MLP head (`h_u, h_v, rel -> pair_logits`).
- `<output_dir>/manifest.json`: ONNX ensemble manifest with source manifest SHA-256 tracking.

Usage:
  python3 scripts/fingering/export_onnx.py --model-dir models/local-service
  python3 scripts/fingering/export_onnx.py --model-dir models/local-service --quantize int8
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tarfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
V2_PY_DIR = ROOT / "python" / "fingering_v2"
if str(V2_PY_DIR) not in sys.path:
    sys.path.insert(0, str(V2_PY_DIR))

from models.bilstm_chord_crf import BiLSTMChordCRF  # noqa: E402
from models.conformer_crf import ConformerCRF, _apply_rope  # noqa: E402
from predict_eval import load_any_checkpoint  # noqa: E402


class BiLSTMOnnxWrapper(nn.Module):
    """Export wrapper for standard BiLSTMChordCRF (use_top_attn=False)."""

    def __init__(self, model: BiLSTMChordCRF):
        super().__init__()
        self.lstm = model.lstm
        self.heads = model.heads

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, _ = self.lstm(x)
        crf_logits = self.heads.forward_crf(h)
        return h, crf_logits


class BiLSTMTopAttnOnnxWrapper(nn.Module):
    """Export wrapper for BiLSTMChordCRF with top-layer SliceAndLocalAttention."""

    def __init__(self, model: BiLSTMChordCRF):
        super().__init__()
        self.in_proj = model.in_proj
        self.blocks = model.blocks
        self.top_norm = model.top_norm
        self.top_attn = model.top_attn
        self.heads = model.heads

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        slice_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        h = self.in_proj(x)
        for blk in self.blocks:
            lstm_out, _ = blk.lstm(blk.norm(h))
            h = h + lstm_out

        attn = self.top_attn
        hx = self.top_norm(h)
        qkv = attn.qkv(hx).reshape(B, T, 3, attn.n_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        idx = torch.arange(T, device=x.device)
        same_slice = slice_ids[:, None, :] == slice_ids[:, :, None]
        local_win = (idx[None, :] - idx[:, None]).abs() <= attn.window
        allow = same_slice | local_win.unsqueeze(0)
        dp = (pos[:, None, :] - pos[:, :, None]) / 14.0
        rel = torch.stack([dp, dp.abs(), same_slice.to(h.dtype)], dim=-1)
        bias = attn.bias_mlp(rel).permute(0, 3, 1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(attn.head_dim)) + bias
        scores = torch.where(allow.unsqueeze(1), scores, torch.tensor(-1e4, dtype=h.dtype, device=x.device))
        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, v).transpose(1, 2).reshape(B, T, D)
        h = h + attn.out(out)
        crf_logits = self.heads.forward_crf(h)
        return h, crf_logits


class TiledConformerOnnxWrapper(nn.Module):
    """Exact O(T * 3W) tiled/chunked local-attention Conformer for fast CPU/CoreML ONNX inference.

    Shares RoPE cos/sin, chunk indices, and B=1 relative bias inputs across all layers,
    converting O(T^2) attention into cache-friendly batched BLAS GEMMs of tile size (W, 3W).
    Mathematically identical to dense ConformerCRF whenever every onset slice has <= W + 1 notes.
    """

    def __init__(self, model: ConformerCRF):
        super().__init__()
        self.in_proj = model.in_proj
        self.blocks = model.blocks
        self.heads = model.heads
        self.local_window = int(model.blocks[0].attn.local_window)
        self.head_dim = int(model.blocks[0].attn.head_dim)
        self.register_buffer("inv_freq", model.blocks[0].attn.inv_freq.clone())
        W = self.local_window
        qi = torch.arange(W, dtype=torch.long).unsqueeze(1)
        kj = torch.arange(3 * W, dtype=torch.long).unsqueeze(0)
        self.register_buffer("tile_band_mask", ((kj - W) - qi).abs() <= W)
        self.register_buffer("kv_offsets", torch.arange(3 * W, dtype=torch.long))
        self.register_buffer("q_offsets", torch.arange(W, dtype=torch.long))
        self.register_buffer("mask_val", torch.tensor(-1e4, dtype=torch.float32))

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        t_sec: torch.Tensor,
        slice_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        W = self.local_window
        h = self.in_proj(x)

        # Shared RoPE cos/sin across all layers
        idx = torch.arange(T, device=x.device, dtype=self.inv_freq.dtype)
        freqs = idx.unsqueeze(1) * self.inv_freq.unsqueeze(0)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos()[None, None, :, :]
        sin = emb.sin()[None, None, :, :]

        # Pad T to a multiple of W -> M chunks, T_pad = M * W
        rem = T % W
        pad_r = (W - rem) % W
        T_pad = T + pad_r
        M = T_pad // W

        chunk_starts = torch.arange(M, device=x.device, dtype=torch.long) * W
        kv_pad_idx = chunk_starts.unsqueeze(1) + self.kv_offsets.unsqueeze(0)  # (M, 3W)
        raw_j = kv_pad_idx - W
        j_valid = (raw_j >= 0) & (raw_j < T)
        j_clamped = raw_j.clamp(0, T - 1)

        raw_i = chunk_starts.unsqueeze(1) + self.q_offsets.unsqueeze(0)
        i_clamped = raw_i.clamp(0, T - 1)

        allow_tile = (self.tile_band_mask.unsqueeze(0) & j_valid.unsqueeze(1)).unsqueeze(0).unsqueeze(0)

        # Shared B=1 relative features across all layers & both TTA halves
        pos_1d = pos[0]
        t_1d = t_sec[0]
        sl_1d = slice_ids[0]
        dp = (pos_1d[j_clamped].unsqueeze(1) - pos_1d[i_clamped].unsqueeze(2)) / 14.0
        dt = t_1d[j_clamped].unsqueeze(1) - t_1d[i_clamped].unsqueeze(2)
        dt_feat = torch.sign(dt) * torch.log1p(dt.abs())
        same_sl = (sl_1d[j_clamped].unsqueeze(1) == sl_1d[i_clamped].unsqueeze(2)).to(h.dtype)
        rel_in = torch.stack([dp, dp.abs(), dt_feat, same_sl], dim=-1)  # (M, W, 3W, 4)

        mask_val = self.mask_val.to(h.dtype)

        for blk in self.blocks:
            h = h + 0.5 * blk.ffn1(blk.norm1(h))

            hx = blk.norm_attn(h)
            attn = blk.attn
            qkv = attn.qkv(hx).reshape(B, T, 3, attn.n_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            q, k = _apply_rope(q, k, cos, sin)

            q_blk = F.pad(q, (0, 0, 0, pad_r)).reshape(B, attn.n_heads, M, W, attn.head_dim)
            k_pad = F.pad(k, (0, 0, W, W + pad_r))
            v_pad = F.pad(v, (0, 0, W, W + pad_r))
            k_blk = k_pad[:, :, kv_pad_idx, :]
            v_blk = v_pad[:, :, kv_pad_idx, :]

            scores = torch.matmul(q_blk, k_blk.transpose(-2, -1)) * (1.0 / math.sqrt(attn.head_dim))
            bias = attn.rel_bias(rel_in).permute(3, 0, 1, 2).unsqueeze(0)
            scores = torch.where(allow_tile, scores + bias, mask_val)
            probs = F.softmax(scores, dim=-1)
            out_blk = torch.matmul(probs, v_blk)
            out = out_blk.reshape(B, attn.n_heads, T_pad, attn.head_dim)[:, :, :T, :]
            out = out.transpose(1, 2).reshape(B, T, -1)
            h = h + attn.out(out)

            c = blk.conv_pw1(blk.norm_conv(h))
            a, b = c.chunk(2, dim=-1)
            c = a * torch.sigmoid(b)
            c = blk.conv_dw(c.transpose(1, 2))
            c = F.silu(blk.conv_norm(c)).transpose(1, 2)
            c = blk.conv_pw2(c)
            h = h + c

            h = h + 0.5 * blk.ffn2(blk.norm2(h))
            h = blk.final_norm(h)

        crf_logits = self.heads.forward_crf(h)
        return h, crf_logits


class DenseConformerOnnxWrapper(nn.Module):
    """Optimized dense Conformer export for global-attention configs (local_window == 0)."""

    def __init__(self, model: ConformerCRF):
        super().__init__()
        self.in_proj = model.in_proj
        self.blocks = model.blocks
        self.heads = model.heads
        self.register_buffer("inv_freq", model.blocks[0].attn.inv_freq.clone())

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        t_sec: torch.Tensor,
        slice_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        h = self.in_proj(x)
        idx = torch.arange(T, device=x.device, dtype=self.inv_freq.dtype)
        freqs = idx.unsqueeze(1) * self.inv_freq.unsqueeze(0)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos()[None, None, :, :]
        sin = emb.sin()[None, None, :, :]

        dp = (pos[:, None, :] - pos[:, :, None]) / 14.0
        dt = t_sec[:, None, :] - t_sec[:, :, None]
        dt_feat = torch.sign(dt) * torch.log1p(dt.abs())
        same_sl = (slice_ids[:, None, :] == slice_ids[:, :, None]).to(h.dtype)
        rel_in = torch.stack([dp, dp.abs(), dt_feat, same_sl], dim=-1)

        for blk in self.blocks:
            h = h + 0.5 * blk.ffn1(blk.norm1(h))
            hx = blk.norm_attn(h)
            attn = blk.attn
            qkv = attn.qkv(hx).reshape(B, T, 3, attn.n_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            q, k = _apply_rope(q, k, cos, sin)
            bias = attn.rel_bias(rel_in).permute(0, 3, 1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(attn.head_dim)) + bias
            probs = F.softmax(scores, dim=-1)
            out = torch.matmul(probs, v).transpose(1, 2).reshape(B, T, -1)
            h = h + attn.out(out)

            c = blk.conv_pw1(blk.norm_conv(h))
            a, b = c.chunk(2, dim=-1)
            c = a * torch.sigmoid(b)
            c = blk.conv_dw(c.transpose(1, 2))
            c = F.silu(blk.conv_norm(c)).transpose(1, 2)
            c = blk.conv_pw2(c)
            h = h + c

            h = h + 0.5 * blk.ffn2(blk.norm2(h))
            h = blk.final_norm(h)

        crf_logits = self.heads.forward_crf(h)
        return h, crf_logits


class PairHeadOnnxWrapper(nn.Module):
    """Export wrapper for UnifiedCRFHeads.score_pairs."""

    def __init__(self, heads: nn.Module):
        super().__init__()
        self.pair = heads.pair

    def forward(self, h_u: torch.Tensor, h_v: torch.Tensor, rel: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([h_u, h_v, h_u * h_v, rel], dim=-1)
        return self.pair(feat)


def _export_single_onnx(
    module: nn.Module,
    dummy_inputs: tuple[torch.Tensor, ...],
    output_path: Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]],
    opset: int,
) -> None:
    module.eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            module,
            dummy_inputs,
            str(output_path),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )


def _quantize_onnx_int8(src_path: Path, dst_path: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        quantize_dynamic(
            model_input=str(src_path),
            model_output=str(dst_path),
            weight_type=QuantType.QUInt8,
        )


def _verify_exported_model(
    pt_model: nn.Module,
    backbone_onnx: Path,
    pair_onnx: Path,
    input_names: list[str],
    in_dim: int,
    repr_dim: int,
    tol_fp32: float,
) -> dict[str, float]:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    sess_bb = ort.InferenceSession(str(backbone_onnx), sess_options=so, providers=["CPUExecutionProvider"])
    sess_pr = ort.InferenceSession(str(pair_onnx), sess_options=so, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(2026)
    max_lg_diff = 0.0
    max_h_diff = 0.0
    max_pr_diff = 0.0

    with torch.inference_mode():
        for B in (1, 2):
            for T in (1, 17, 135):
                x_np = rng.standard_normal((B, T, in_dim)).astype(np.float32) * 0.5
                pos_1d = np.cumsum(rng.integers(-3, 4, size=T)).astype(np.float32)
                t_1d = np.cumsum(rng.uniform(0.05, 0.35, size=T)).astype(np.float32)
                sl_1d = np.arange(T, dtype=np.int64)
                if T >= 6:
                    # Include a realistic 3-note chord slice
                    sl_1d[3] = sl_1d[2]
                    sl_1d[4] = sl_1d[2]
                    t_1d[3] = t_1d[2]
                    t_1d[4] = t_1d[2]

                bx = torch.from_numpy(x_np)
                bpos = torch.from_numpy(pos_1d).unsqueeze(0).expand(B, -1)
                bmid = torch.full((B, T), 60, dtype=torch.long)
                bt = torch.from_numpy(t_1d).unsqueeze(0).expand(B, -1)
                bsl = torch.from_numpy(sl_1d).unsqueeze(0).expand(B, -1)
                bval = torch.ones((B, T), dtype=torch.bool)

                h_pt, lg_pt = pt_model(bx, bpos, bmid, bt, bsl, bval)
                h_pt_np = h_pt.numpy()
                lg_pt_np = lg_pt.numpy()

                feeds: dict[str, np.ndarray] = {"x": x_np}
                if "pos" in input_names:
                    feeds["pos"] = pos_1d[None, :]
                if "t_sec" in input_names:
                    feeds["t_sec"] = t_1d[None, :]
                if "slice_ids" in input_names:
                    feeds["slice_ids"] = sl_1d[None, :]

                h_ort, lg_ort = sess_bb.run(None, feeds)
                max_h_diff = max(max_h_diff, float(np.abs(h_ort - h_pt_np).max()))
                max_lg_diff = max(max_lg_diff, float(np.abs(lg_ort - lg_pt_np).max()))

        # Verify pair head
        E = 24
        hu_np = rng.standard_normal((E, repr_dim)).astype(np.float32)
        hv_np = rng.standard_normal((E, repr_dim)).astype(np.float32)
        rel_np = rng.standard_normal((E, 18)).astype(np.float32)
        pr_pt = pt_model.heads.score_pairs(
            torch.from_numpy(hu_np), torch.from_numpy(hv_np), torch.from_numpy(rel_np)
        ).numpy()
        pr_ort = sess_pr.run(None, {"h_u": hu_np, "h_v": hv_np, "rel": rel_np})[0]
        max_pr_diff = float(np.abs(pr_ort - pr_pt).max())

    if max_lg_diff > tol_fp32 or max_pr_diff > tol_fp32:
        raise RuntimeError(
            f"ONNX verification exceeded tolerance ({tol_fp32}): "
            f"lg_diff={max_lg_diff:.3e}, h_diff={max_h_diff:.3e}, pair_diff={max_pr_diff:.3e}"
        )
    return {"max_lg_diff": max_lg_diff, "max_h_diff": max_h_diff, "max_pair_diff": max_pr_diff}


def export_ensemble(
    model_dir: Path,
    output_dir: Path | None = None,
    quantize: str = "none",
    opset: int = 18,
    verify: bool = True,
) -> Path:
    manifest_path = model_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing model manifest: {manifest_path}")

    raw_manifest_bytes = manifest_path.read_bytes()
    source_sha = hashlib.sha256(raw_manifest_bytes).hexdigest()
    src_manifest = json.loads(raw_manifest_bytes.decode("utf-8"))

    out_dir = output_dir or (model_dir / "onnx")
    out_dir.mkdir(parents=True, exist_ok=True)

    exported_entries: list[dict[str, Any]] = []
    total_bytes = 0

    for entry in src_manifest.get("models", []):
        ckpt_file = entry["file"]
        ckpt_path = model_dir / ckpt_file
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

        model, ckpt = load_any_checkpoint(ckpt_path, torch.device("cpu"))
        model.eval()
        cfg = ckpt.get("config", {})
        arch = str(cfg.get("arch", type(model).__name__.lower()))
        in_dim = int(getattr(model, "in_dim", cfg.get("in_dim", 240)))
        repr_dim = int(getattr(model, "repr_dim", model.d_model))
        crf_order = int(getattr(model, "crf_order", cfg.get("crf_order", 1)))
        use_tta_default = bool(getattr(model, "use_tta_default", True))
        local_window = int(cfg.get("local_window", 0))
        stem = ckpt_path.stem

        bb_fp32 = out_dir / f"{stem}.onnx"
        pr_fp32 = out_dir / f"{stem}.pair.onnx"

        if isinstance(model, BiLSTMChordCRF) and not model.use_top_attn:
            wrapper: nn.Module = BiLSTMOnnxWrapper(model)
            input_names = ["x"]
            dummy_inputs: tuple[torch.Tensor, ...] = (torch.randn(2, 32, in_dim),)
            dynamic_axes: dict[str, dict[int, str]] = {
                "x": {0: "B", 1: "T"},
                "h": {0: "B", 1: "T"},
                "crf_logits": {0: "B", 1: "T"},
            }
            max_slice_exact = 0
        elif isinstance(model, BiLSTMChordCRF) and model.use_top_attn:
            wrapper = BiLSTMTopAttnOnnxWrapper(model)
            input_names = ["x", "pos", "slice_ids"]
            dummy_inputs = (
                torch.randn(2, 32, in_dim),
                torch.randn(1, 32),
                torch.arange(32, dtype=torch.long).unsqueeze(0),
            )
            dynamic_axes = {
                "x": {0: "B", 1: "T"},
                "pos": {1: "T"},
                "slice_ids": {1: "T"},
                "h": {0: "B", 1: "T"},
                "crf_logits": {0: "B", 1: "T"},
            }
            max_slice_exact = 0
        elif isinstance(model, ConformerCRF):
            if local_window > 0:
                wrapper = TiledConformerOnnxWrapper(model)
                max_slice_exact = local_window + 1
            else:
                wrapper = DenseConformerOnnxWrapper(model)
                max_slice_exact = 0
            input_names = ["x", "pos", "t_sec", "slice_ids"]
            dummy_inputs = (
                torch.randn(2, 32, in_dim),
                torch.randn(1, 32),
                torch.arange(32, dtype=torch.float32).unsqueeze(0) * 0.25,
                torch.arange(32, dtype=torch.long).unsqueeze(0),
            )
            dynamic_axes = {
                "x": {0: "B", 1: "T"},
                "pos": {1: "T"},
                "t_sec": {1: "T"},
                "slice_ids": {1: "T"},
                "h": {0: "B", 1: "T"},
                "crf_logits": {0: "B", 1: "T"},
            }
        else:
            raise NotImplementedError(
                f"ONNX export currently supports BiLSTMChordCRF and ConformerCRF; got {type(model).__name__}"
            )

        _export_single_onnx(
            wrapper,
            dummy_inputs,
            bb_fp32,
            input_names=input_names,
            output_names=["h", "crf_logits"],
            dynamic_axes=dynamic_axes,
            opset=opset,
        )

        pair_wrapper = PairHeadOnnxWrapper(model.heads)
        _export_single_onnx(
            pair_wrapper,
            (torch.randn(8, repr_dim), torch.randn(8, repr_dim), torch.randn(8, 18)),
            pr_fp32,
            input_names=["h_u", "h_v", "rel"],
            output_names=["pair_logits"],
            dynamic_axes={"h_u": {0: "E"}, "h_v": {0: "E"}, "rel": {0: "E"}, "pair_logits": {0: "E"}},
            opset=opset,
        )

        final_bb = bb_fp32
        final_pr = pr_fp32
        if quantize == "int8":
            bb_q8 = out_dir / f"{stem}.int8.onnx"
            pr_q8 = out_dir / f"{stem}.pair.int8.onnx"
            _quantize_onnx_int8(bb_fp32, bb_q8)
            _quantize_onnx_int8(pr_fp32, pr_q8)
            bb_fp32.unlink(missing_ok=True)
            pr_fp32.unlink(missing_ok=True)
            final_bb = bb_q8
            final_pr = pr_q8

        metrics_str = ""
        if verify:
            tol = 0.5 if quantize == "int8" else 1e-3
            diffs = _verify_exported_model(model, final_bb, final_pr, input_names, in_dim, repr_dim, tol)
            metrics_str = (
                f" | verified lg_diff={diffs['max_lg_diff']:.2e}, "
                f"h_diff={diffs['max_h_diff']:.2e}, pair_diff={diffs['max_pair_diff']:.2e}"
            )

        sz = final_bb.stat().st_size + final_pr.stat().st_size
        total_bytes += sz
        print(
            f"[export-onnx] {stem} ({arch}, in={in_dim}, repr={repr_dim}, o={crf_order}, "
            f"tta={use_tta_default}) -> {final_bb.name} + {final_pr.name} "
            f"({sz / (1024 * 1024):.2f} MiB){metrics_str}",
            flush=True,
        )

        exported_entries.append(
            {
                "file": final_bb.name,
                "pair_file": final_pr.name,
                "source_file": ckpt_file,
                "arch": arch,
                "in_dim": in_dim,
                "repr_dim": repr_dim,
                "crf_order": crf_order,
                "local_window": local_window,
                "max_slice_size_exact": max_slice_exact,
                "use_tta_default": use_tta_default,
                "inputs": input_names,
                "weight": float(entry.get("weight", 1.0)),
                "temperature": float(entry.get("temperature", ckpt.get("temperature", 1.0))),
            }
        )

    out_manifest = {
        "format": "onnx-v1",
        "precision": "int8" if quantize == "int8" else "fp32",
        "version": src_manifest.get("version", "v2.9"),
        "source_manifest_sha256": source_sha,
        "use_tta": bool(src_manifest.get("use_tta", True)),
        "use_marginals": bool(src_manifest.get("use_marginals", True)),
        "motif_pool": float(src_manifest.get("motif_pool", 0.0)),
        "ar_alpha": float(src_manifest.get("ar_alpha", 0.0)),
        "ar_beam": int(src_manifest.get("ar_beam", 8)),
        "structured_weights": src_manifest.get("structured_weights", {}),
        "models": exported_entries,
    }
    out_manifest_path = out_dir / "manifest.json"
    out_manifest_path.write_text(json.dumps(out_manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[export-onnx] Wrote {out_manifest_path} ({len(exported_entries)} models, "
        f"{total_bytes / (1024 * 1024):.2f} MiB total, precision={out_manifest['precision']})",
        flush=True,
    )
    return out_manifest_path


def package_onnx_bundle(onnx_dir: Path, archive_path: Path | None = None) -> tuple[Path, Path]:
    """Create a deterministic tar.gz + .sha256 release archive from an exported ONNX directory."""
    manifest_path = onnx_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing ONNX manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "onnx-v1":
        raise ValueError(f"Expected onnx-v1 manifest in {manifest_path}")

    version = str(manifest.get("version", "v2.9"))
    precision = str(manifest.get("precision", "fp32"))
    suffix = "" if precision == "fp32" else f"-{precision}"
    out_archive = archive_path or (onnx_dir.parent / f"auto-fingering-{version}-onnx{suffix}.tar.gz")
    out_archive.parent.mkdir(parents=True, exist_ok=True)

    files_to_pack: list[Path] = [manifest_path]
    for entry in manifest.get("models", []):
        for key in ("file", "pair_file"):
            rel = entry.get(key)
            if rel:
                p = onnx_dir / rel
                if not p.exists():
                    raise FileNotFoundError(f"Missing ONNX asset referenced in manifest: {p}")
                files_to_pack.append(p)

    # Sort & zero metadata for reproducible release archives
    seen: set[str] = set()
    unique_files: list[Path] = []
    for p in files_to_pack:
        if p.name not in seen:
            seen.add(p.name)
            unique_files.append(p)
    unique_files.sort(key=lambda p: p.name)

    def _normalize_tarinfo(ti: tarfile.TarInfo) -> tarfile.TarInfo:
        ti.uid = 0
        ti.gid = 0
        ti.uname = ""
        ti.gname = ""
        ti.mtime = 0
        ti.mode = 0o644
        return ti

    with tarfile.open(out_archive, "w:gz", compresslevel=6) as tf:
        for p in unique_files:
            tf.add(p, arcname=p.name, filter=_normalize_tarinfo)

    sha256 = hashlib.sha256()
    with out_archive.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(chunk)
    digest = sha256.hexdigest()
    sha_path = Path(f"{out_archive}.sha256")
    sha_path.write_text(f"{digest}  {out_archive.name}\n", encoding="utf-8")

    sz_mb = out_archive.stat().st_size / (1024 * 1024)
    print(
        f"[package-onnx] Wrote {out_archive} ({sz_mb:.2f} MiB, {len(unique_files)} files) "
        f"and {sha_path.name} (sha256={digest[:16]}...)",
        flush=True,
    )
    return out_archive, sha_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models" / "local-service")
    parser.add_argument("--output-dir", type=Path, default=None, help="Defaults to <model-dir>/onnx")
    parser.add_argument("--quantize", choices=("none", "int8"), default="none")
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--package", action="store_true", help="Also package exported ONNX files into a release .tar.gz + .sha256.")
    parser.add_argument("--package-only", action="store_true", help="Package existing <output-dir> without re-exporting from .pt checkpoints.")
    parser.add_argument("--archive-path", type=Path, default=None, help="Optional custom output path for the .tar.gz archive.")
    args = parser.parse_args(argv)

    out_dir = args.output_dir or (args.model_dir / "onnx")
    if not args.package_only:
        export_ensemble(
            model_dir=args.model_dir,
            output_dir=out_dir,
            quantize=args.quantize,
            opset=args.opset,
            verify=not args.no_verify,
        )
    if args.package or args.package_only:
        package_onnx_bundle(out_dir, archive_path=args.archive_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
