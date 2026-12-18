"""PyTorch inference engine for V2.9 structured piano fingering ensemble.

Supports both:
- On-demand one-shot CLI execution (`python3 server/fingering_service.py --oneshot ...`)
  requiring only `torch` and `numpy`, exiting immediately after inference with zero
  resident memory overhead.
- Optional FastAPI HTTP server (`uvicorn server.fingering_service:app`) when `fastapi`
  and `uvicorn` are installed.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
V2_PY_DIR = ROOT / "python" / "fingering_v2"
if str(V2_PY_DIR) not in sys.path:
    sys.path.insert(0, str(V2_PY_DIR))

from crf import (  # noqa: E402
    crf_25_marginals_np,
    crf_25_transition_matrices_np,
    crf_125_marginals_np,
    crf_125_transition_matrices_np,
    lift_25_to_125_np,
)
from features import encode_sequence  # noqa: E402
from models import ArMotorNet, IterativeMotorRefiner, compute_motor_state_features  # noqa: E402
from models.heads import compute_pair_rel_features  # noqa: E402
from predict_eval import _apply_motif_pooling, blend_ar_marginals_np, load_any_checkpoint  # noqa: E402
from train import predict_full_sequence  # noqa: E402

CACHE_CAPACITY = 6


def _to_pmi_matrix(mat25: np.ndarray) -> np.ndarray:
    m = mat25.astype(np.float32, copy=False).reshape(-1, 5, 5)
    m = m - m.mean(axis=-1, keepdims=True)
    m = m - m.mean(axis=-2, keepdims=True)
    return m.reshape(-1, 25)


def select_device() -> torch.device:
    """Default to MPS/CPU for low-memory interactive inference; opt into CUDA via FINGERING_DEVICE=cuda."""
    forced = (os.environ.get("FINGERING_DEVICE") or "").strip().lower()
    if forced:
        return torch.device(forced)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _configure_cpu_threads(device: torch.device) -> None:
    if device.type != "cpu":
        return
    if os.environ.get("TORCH_NUM_THREADS") or os.environ.get("OMP_NUM_THREADS"):
        return
    # Avoid spawning dozens of OpenMP thread arenas on high-core hosts for tiny 9 MB sequence models.
    target = min(4, max(1, os.cpu_count() or 4))
    try:
        torch.set_num_threads(target)
    except RuntimeError:
        pass


@dataclass
class HandRequestData:
    hand: str
    sec: float
    notes: list[list[float]]
    anchors: list[int] | None = None
    other_hand_notes: list[list[float]] | None = None


def parse_hand_request(raw: Any) -> HandRequestData:
    if isinstance(raw, HandRequestData):
        return raw
    if hasattr(raw, "hand") and hasattr(raw, "sec") and hasattr(raw, "notes"):
        return HandRequestData(
            hand=str(raw.hand),
            sec=float(raw.sec),
            notes=list(raw.notes),
            anchors=list(raw.anchors) if raw.anchors is not None else None,
            other_hand_notes=list(raw.other_hand_notes) if raw.other_hand_notes is not None else None,
        )
    if not isinstance(raw, dict):
        raise ValueError("Each hand entry must be a JSON object")
    hand = str(raw.get("hand") or "")
    if hand not in ("RH", "LH"):
        raise ValueError(f"Invalid hand value: {hand!r} (expected 'RH' or 'LH')")
    sec = float(raw.get("sec", 0))
    if not (sec > 0):
        raise ValueError(f"Invalid sec value: {sec!r} (expected > 0)")
    notes = raw.get("notes")
    if not isinstance(notes, list):
        raise ValueError("Hand 'notes' must be a list")
    anchors = raw.get("anchors")
    other_hand_notes = raw.get("other_hand_notes")
    return HandRequestData(
        hand=hand,
        sec=sec,
        notes=notes,
        anchors=anchors if isinstance(anchors, list) else None,
        other_hand_notes=other_hand_notes if isinstance(other_hand_notes, list) else None,
    )


def resolve_model_dir(model_dir: Path | str | None = None) -> Path:
    return Path(model_dir or os.environ.get("FINGERING_MODEL_DIR") or (ROOT / "models" / "local-service"))


def _sha_json(obj: Any) -> str:
    payload = json.dumps(obj, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class EnsembleServiceState:
    def __init__(self, model_dir: Path, device: torch.device):
        self.model_dir = model_dir
        self.device = device
        self.manifest: dict[str, Any] = {}
        self.base_models: list[tuple[torch.nn.Module, float, float]] = []
        self.refiners: list[tuple[torch.nn.Module, float, float]] = []
        self.ar_models: list[tuple[ArMotorNet, float, float]] = []
        self.use_tta: bool = True
        self.use_marginals: bool = True
        self.motif_pool: float = 0.0
        self.ar_alpha: float = 0.25
        self.ar_beam: int = 8
        self.structured_weights: dict[str, float] = {
            "unary": 1.0,
            "transition": 0.4,
            "intraChord": 0.6,
            "chordTuple": 0.0,
            "ergonomic": 0.05,
        }
        self._lock = threading.Lock()
        self._feat_cache: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()
        self._pred_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def load(self) -> None:
        _configure_cpu_threads(self.device)
        manifest_path = self.model_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing model manifest: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.use_tta = bool(self.manifest.get("use_tta", True))
        self.use_marginals = bool(self.manifest.get("use_marginals", True))
        self.motif_pool = float(self.manifest.get("motif_pool", 0.0))
        self.ar_alpha = float(self.manifest.get("ar_alpha", 0.25))
        self.ar_beam = int(self.manifest.get("ar_beam", 8))
        sw = self.manifest.get("structured_weights")
        if isinstance(sw, dict):
            self.structured_weights = {
                "unary": float(sw.get("unary", 1.0)),
                "transition": float(sw.get("transition", 0.4)),
                "intraChord": float(sw.get("intraChord", 0.6)),
                "chordTuple": float(sw.get("chordTuple", 0.0)),
                "ergonomic": float(sw.get("ergonomic", 0.05)),
            }

        self.base_models.clear()
        self.refiners.clear()
        self.ar_models.clear()
        for entry in self.manifest.get("models", []):
            ckpt_path = self.model_dir / entry["file"]
            w = float(entry.get("weight", 1.0))
            model, ckpt = load_any_checkpoint(ckpt_path, self.device)
            temp = float(entry.get("temperature", ckpt.get("temperature", 1.0)))
            if isinstance(model, IterativeMotorRefiner):
                self.refiners.append((model, w, temp))
            elif isinstance(model, ArMotorNet):
                self.ar_models.append((model, w, temp))
            else:
                self.base_models.append((model, w, temp))
        if not self.base_models:
            raise RuntimeError(f"No base models loaded from {manifest_path}")
        gc.collect()

    def _get_or_encode(self, hand_req: HandRequestData) -> tuple[str, dict[str, np.ndarray], np.ndarray | None]:
        score_key = _sha_json(
            [hand_req.hand, round(hand_req.sec, 8), hand_req.notes, hand_req.other_hand_notes]
        )
        with self._lock:
            cached = self._feat_cache.get(score_key)
            if cached is not None:
                self._feat_cache.move_to_end(score_key)
                base_enc = cached
            else:
                base_enc = None

        if base_enc is None:
            ex = {
                "name": f"req-{hand_req.hand}",
                "hand": hand_req.hand,
                "sec": hand_req.sec,
                "notes": hand_req.notes,
                "other_hand_notes": hand_req.other_hand_notes,
            }
            base_enc = encode_sequence(ex)
            with self._lock:
                self._feat_cache[score_key] = base_enc
                if len(self._feat_cache) > CACHE_CAPACITY:
                    self._feat_cache.popitem(last=False)

        order = base_enc["order"]
        n = len(order)
        anc = (
            np.asarray(hand_req.anchors, dtype=np.int64)[order]
            if hand_req.anchors is not None and len(hand_req.anchors) == n
            else None
        )
        return score_key, base_enc, anc

    @torch.inference_mode()
    def predict_hand(self, hand_req: HandRequestData) -> tuple[dict[str, Any], bool]:
        if not hand_req.notes:
            return {"unary": [], "marg_log_probs": [], "voice_pairs": [], "intra_pairs": []}, True

        score_key, enc, anc_ord = self._get_or_encode(hand_req)
        anc_key = _sha_json(hand_req.anchors or [])
        full_key = f"{score_key}:{anc_key}"

        with self._lock:
            hit = self._pred_cache.get(full_key)
            if hit is not None:
                self._pred_cache.move_to_end(full_key)
                return hit, True

        n = len(enc["x"])
        order = enc["order"]
        inv_order = np.argsort(order)
        ens_order = 2 if any(getattr(m, "crf_order", 1) == 2 for m, _, _ in self.base_models + self.refiners) else 1
        lg_total = np.zeros((n, 125 if ens_order == 2 else 25), dtype=np.float32)
        voice_u, voice_v = enc["voice_u"], enc["voice_v"]
        intra_u, intra_v = enc["intra_u"], enc["intra_v"]
        vp_total = np.zeros((len(voice_u), 25), dtype=np.float32)
        ip_total = np.zeros((len(intra_u), 25), dtype=np.float32)

        w_sum = sum(w for _, w, _ in self.base_models)
        black_t = torch.from_numpy(enc["x"][:, 1]).to(self.device)
        bpos = torch.from_numpy(enc["pos"]).to(self.device)
        bmid = torch.from_numpy(enc["midis"]).to(self.device)
        bt = torch.from_numpy(enc["t_sec"]).to(self.device)
        bdur = torch.from_numpy(enc["dur_sec"]).to(self.device)

        def add_pair_scores(model: torch.nn.Module, h_np: np.ndarray, weight: float, temp: float) -> None:
            nonlocal vp_total, ip_total
            h_t = torch.from_numpy(h_np).to(self.device)
            if len(voice_u) > 0:
                vu_t = torch.from_numpy(voice_u).to(self.device)
                vv_t = torch.from_numpy(voice_v).to(self.device)
                rel = compute_pair_rel_features(
                    bpos[vu_t], bpos[vv_t], bmid[vu_t], bmid[vv_t], bt[vu_t], bt[vv_t], black_t[vu_t], black_t[vv_t],
                    dur_u=bdur[vu_t],
                )
                vp = model.heads.score_pairs(h_t[vu_t], h_t[vv_t], rel).float().cpu().numpy()
                vp = _to_pmi_matrix(vp) / temp
                vp_total += weight * vp
            if len(intra_u) > 0:
                iu_t = torch.from_numpy(intra_u).to(self.device)
                iv_t = torch.from_numpy(intra_v).to(self.device)
                rel = compute_pair_rel_features(
                    bpos[iu_t], bpos[iv_t], bmid[iu_t], bmid[iv_t], bt[iu_t], bt[iv_t], black_t[iu_t], black_t[iv_t],
                    dur_u=bdur[iu_t],
                )
                ip = model.heads.score_pairs(h_t[iu_t], h_t[iv_t], rel).float().cpu().numpy()
                ip = _to_pmi_matrix(ip) / temp
                ip_total += weight * ip

        for model, w, temp in self.base_models:
            wn = w / w_sum
            m_tta = self.use_tta and getattr(model, "use_tta_default", True)
            h_np, lg_np = predict_full_sequence(model, enc, self.device, tta=m_tta)
            scaled = lg_np / temp
            if ens_order == 2 and scaled.shape[-1] == 25:
                scaled = lift_25_to_125_np(scaled)
            lg_total += wn * scaled
            add_pair_scores(model, h_np, wn, temp)

        if self.refiners:
            rw_sum = sum(w for _, w, _ in self.refiners)
            if ens_order == 2:
                q_cur = np.exp(crf_125_marginals_np(lg_total, anchors=anc_ord)[0])
            else:
                q_cur = np.exp(crf_25_marginals_np(lg_total, anchors=anc_ord))
            enc_ref = {
                **enc,
                "motor_x": compute_motor_state_features(q_cur, enc["pos"], enc["t_sec"], enc["slice_ids"]),
            }
            dl_sum = np.zeros_like(lg_total)
            for ref_m, rw, rtemp in self.refiners:
                rwn = rw / rw_sum
                r_tta = self.use_tta and getattr(ref_m, "use_tta_default", True)
                h_r, dl = predict_full_sequence(ref_m, enc_ref, self.device, tta=r_tta)
                dl_s = dl / rtemp
                if ens_order == 2 and dl_s.shape[-1] == 25:
                    dl_s = lift_25_to_125_np(dl_s)
                dl_sum += rwn * dl_s
                add_pair_scores(ref_m, h_r, rwn, rtemp)
            lg_total = lg_total + dl_sum
            lg_total = lg_total - lg_total.mean(axis=-1, keepdims=True)

        if self.motif_pool > 0.0:
            lg_total = _apply_motif_pooling(lg_total, enc["pos"], enc["slice_ids"], self.motif_pool)

        if ens_order == 2:
            marg_orig = crf_125_marginals_np(lg_total, anchors=anc_ord)[0][inv_order]
            crf_tr_pmi = _to_pmi_matrix(crf_125_transition_matrices_np(lg_total).reshape(-1, 25))
        else:
            marg_orig = crf_25_marginals_np(lg_total, anchors=anc_ord)[inv_order]
            crf_tr_pmi = _to_pmi_matrix(crf_25_transition_matrices_np(lg_total).reshape(-1, 25))
        if self.ar_models and self.ar_alpha > 0.0:
            anc_orig = (
                np.asarray(hand_req.anchors, dtype=np.int64)
                if hand_req.anchors is not None and len(hand_req.anchors) == n
                else None
            )
            marg_orig = blend_ar_marginals_np(
                marg_orig,
                self.ar_models,
                enc,
                self.device,
                anc_ord,
                anc_orig,
                inv_order,
                self.use_tta,
                self.ar_alpha,
                self.ar_beam,
            )
        tr_by_edge = {
            (int(order[t]), int(order[t + 1])): crf_tr_pmi[t]
            for t in range(max(0, n - 1))
        }

        voice_pairs = []
        seen_vp = set()
        for idx, (u, v) in enumerate(zip(voice_u, voice_v)):
            uo, vo = int(order[u]), int(order[v])
            mat = vp_total[idx]
            if (uo, vo) in tr_by_edge:
                mat = 0.5 * mat + 0.5 * tr_by_edge[(uo, vo)]
            voice_pairs.append([uo, vo, mat.round(4).tolist()])
            seen_vp.add((uo, vo))
        for t in range(n - 1):
            uo, vo = int(order[t]), int(order[t + 1])
            if (uo, vo) not in seen_vp:
                voice_pairs.append([uo, vo, tr_by_edge[(uo, vo)].round(4).tolist()])

        intra_pairs = [
            [int(order[u]), int(order[v]), ip_total[idx].round(4).tolist()]
            for idx, (u, v) in enumerate(zip(intra_u, intra_v))
        ]

        marg_list = marg_orig.round(5).tolist()
        result = {
            "unary": marg_list,
            "marg_log_probs": marg_list,
            "voice_pairs": voice_pairs,
            "intra_pairs": intra_pairs,
        }
        with self._lock:
            self._pred_cache[full_key] = result
            if len(self._pred_cache) > CACHE_CAPACITY:
                self._pred_cache.popitem(last=False)
        return result, False

    def predict_hands(self, hands: list[Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        results_by_hand: dict[str, Any] = {}
        cache_hits = 0
        for raw_req in hands:
            h_req = parse_hand_request(raw_req)
            res, hit = self.predict_hand(h_req)
            results_by_hand[h_req.hand] = res
            if hit:
                cache_hits += 1
        return {
            "hands": results_by_hand,
            "use_marginals": self.use_marginals,
            "structured_weights": self.structured_weights,
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "cache_hits": cache_hits,
            "device": str(self.device),
            "version": self.manifest.get("version", "v2.9"),
        }


def run_oneshot_predict(payload: dict[str, Any], model_dir: Path | str | None = None) -> dict[str, Any]:
    """Run one-shot ensemble inference for a single request payload and return JSON-ready output."""
    if not isinstance(payload, dict) or not isinstance(payload.get("hands"), list):
        raise ValueError("Request payload must be a JSON object with a 'hands' list")
    resolved_dir = resolve_model_dir(model_dir)
    t_load0 = time.perf_counter()
    state = EnsembleServiceState(resolved_dir, select_device())
    state.load()
    load_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)
    result = state.predict_hands(payload["hands"])
    result["load_ms"] = load_ms
    result["mode"] = "on-demand"
    return result


def create_app(model_dir: Path | None = None) -> Any:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field

    class HandPredictRequest(BaseModel):
        hand: str = Field(..., pattern="^(RH|LH)$")
        sec: float = Field(..., gt=0)
        notes: list[list[float]]
        anchors: list[int] | None = None
        other_hand_notes: list[list[float]] | None = None

    class PredictRequest(BaseModel):
        hands: list[HandPredictRequest]

    resolved_dir = resolve_model_dir(model_dir)
    state = EnsembleServiceState(resolved_dir, select_device())

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if (state.model_dir / "manifest.json").exists():
            state.load()
        yield

    app = FastAPI(title="Auto-Fingering V2.9 Inference Service", lifespan=lifespan)
    app.state.ensemble = state

    @app.get("/health")
    def health() -> dict[str, Any]:
        loaded = len(state.base_models) > 0
        return {
            "ok": loaded,
            "version": state.manifest.get("version", "v2.9"),
            "device": str(state.device),
            "base_models": len(state.base_models),
            "refiners": len(state.refiners),
            "ar_models": len(state.ar_models),
            "models": len(state.base_models) + len(state.refiners) + len(state.ar_models),
            "use_marginals": state.use_marginals,
            "use_tta": state.use_tta,
            "motif_pool": state.motif_pool,
            "structured_weights": state.structured_weights,
        }

    @app.post("/predict")
    def predict(req: PredictRequest) -> dict[str, Any]:
        if not state.base_models:
            if (state.model_dir / "manifest.json").exists():
                state.load()
            else:
                raise HTTPException(
                    status_code=503,
                    detail=f"No ensemble weights loaded in {state.model_dir}. Run scripts/fingering/download_weights.py first.",
                )
        return state.predict_hands(req.hands)

    return app


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="One-shot PyTorch piano fingering inference CLI.")
    parser.add_argument("--oneshot", action="store_true", help="Run a single prediction and exit immediately.")
    parser.add_argument("--health", action="store_true", help="Print model manifest & device info and exit.")
    parser.add_argument("--model-dir", type=str, default=None, help="Directory containing manifest.json and .pt files.")
    parser.add_argument("--input", type=str, default="-", help="Input JSON path (default: stdin '-').")
    parser.add_argument("--output", type=str, default="-", help="Output JSON path (default: stdout '-').")
    args = parser.parse_args(argv)

    resolved_dir = resolve_model_dir(args.model_dir)
    if args.health:
        manifest_path = resolved_dir / "manifest.json"
        if not manifest_path.exists():
            print(json.dumps({"ok": False, "error": f"Missing model manifest: {manifest_path}"}))
            return 1
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        models = manifest.get("models", [])
        out = {
            "ok": len(models) > 0,
            "mode": "on-demand",
            "version": manifest.get("version", "v2.9"),
            "device": str(select_device()),
            "models": len(models),
            "use_marginals": bool(manifest.get("use_marginals", True)),
            "use_tta": bool(manifest.get("use_tta", True)),
        }
        print(json.dumps(out, ensure_ascii=True))
        return 0 if out["ok"] else 1

    raw_text = (
        sys.stdin.read()
        if args.input == "-"
        else Path(args.input).read_text(encoding="utf-8")
    )
    payload = json.loads(raw_text)
    result = run_oneshot_predict(payload, model_dir=resolved_dir)
    encoded = json.dumps(result, separators=(",", ":"), ensure_ascii=True)
    if args.output == "-":
        sys.stdout.write(encoded)
        sys.stdout.flush()
    else:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(encoded, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())

try:
    app = create_app()
except ImportError:
    app = None
