"""Lightweight ONNX Runtime + PyTorch fallback inference engine for V2.9 structured piano fingering.

Supports:
- Lightweight ONNX Runtime inference (`onnxruntime` + `numpy`, zero `torch` import at runtime)
  with CPUExecutionProvider (Apple Silicon AMX/NEON & x86 AVX) or optional CoreMLExecutionProvider
  (Apple Silicon GPU / Neural Engine on macOS via `FINGERING_ORT_PROVIDER=coreml`).
- Automatic fallback to PyTorch (`mps` / `cpu` / `cuda`) when ONNX artifacts or `onnxruntime`
  are unavailable, or when `FINGERING_BACKEND=torch` is explicitly set.
- On-demand one-shot CLI execution (`python3 server/fingering_service.py --oneshot ...`) with
  streaming per-model loading in ONNX mode so peak RAM holds only one model at a time and exits
  with zero resident memory overhead.
- Optional FastAPI HTTP server (`uvicorn server.fingering_service:app`) when `fastapi` and
  `uvicorn` are installed.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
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

ROOT = Path(__file__).resolve().parents[1]
V2_PY_DIR = ROOT / "python" / "fingering_v2"
if str(V2_PY_DIR) not in sys.path:
    sys.path.insert(0, str(V2_PY_DIR))

from crf_np import (  # noqa: E402
    apply_motif_pooling_np,
    compute_pair_rel_features_np,
    crf_25_marginals_np,
    crf_25_transition_matrices_np,
    crf_125_marginals_np,
    crf_125_transition_matrices_np,
    lift_25_to_125_np,
    to_pmi_matrix_np,
)
from features import encode_sequence  # noqa: E402

CACHE_CAPACITY = 6
DEFAULT_WINDOW = 2048
DEFAULT_STRIDE = 1024

_to_pmi_matrix = to_pmi_matrix_np


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _default_cpu_threads() -> int:
    for key in ("FINGERING_ORT_THREADS", "TORCH_NUM_THREADS", "OMP_NUM_THREADS"):
        raw = (os.environ.get(key) or "").strip()
        if raw.isdigit() and int(raw) > 0:
            return int(raw)
    # Keep thread pools compact for 2M-param sequence models to avoid OpenMP/arena memory bloat.
    return min(4, max(1, os.cpu_count() or 4))


def select_device() -> Any:
    """Select PyTorch device: MPS/CPU by default for low-memory interactive inference; opt into CUDA."""
    import torch

    forced = (os.environ.get("FINGERING_DEVICE") or "").strip().lower()
    if forced:
        return torch.device(forced)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _configure_cpu_threads(device: Any) -> None:
    if getattr(device, "type", str(device)) != "cpu":
        return
    if os.environ.get("TORCH_NUM_THREADS") or os.environ.get("OMP_NUM_THREADS"):
        return
    import torch

    target = _default_cpu_threads()
    try:
        torch.set_num_threads(target)
    except RuntimeError:
        pass


def resolve_model_dir(model_dir: Path | str | None = None) -> Path:
    return Path(model_dir or os.environ.get("FINGERING_MODEL_DIR") or (ROOT / "models" / "local-service"))


def resolve_onnx_bundle(model_dir: Path) -> tuple[Path, dict[str, Any]] | None:
    """Locate a valid, up-to-date ONNX manifest inside `model_dir` or `model_dir/onnx`."""
    candidates: list[tuple[Path, Path | None]] = []
    direct_manifest = model_dir / "manifest.json"
    nested_dir = model_dir / "onnx"
    nested_manifest = nested_dir / "manifest.json"

    if direct_manifest.exists():
        try:
            direct_data = json.loads(direct_manifest.read_text(encoding="utf-8"))
        except Exception:
            direct_data = None
        if isinstance(direct_data, dict) and direct_data.get("format") == "onnx-v1":
            candidates.append((model_dir, None))
        elif nested_manifest.exists():
            candidates.append((nested_dir, direct_manifest))
    elif nested_manifest.exists():
        candidates.append((nested_dir, None))

    for onnx_dir, source_manifest_path in candidates:
        mpath = onnx_dir / "manifest.json"
        try:
            data = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict) or data.get("format") != "onnx-v1":
            continue
        if source_manifest_path is not None and source_manifest_path.exists():
            expected_sha = data.get("source_manifest_sha256")
            if expected_sha:
                actual_sha = hashlib.sha256(source_manifest_path.read_bytes()).hexdigest()
                if actual_sha != expected_sha:
                    # Source PyTorch manifest changed since ONNX export; avoid serving stale weights.
                    continue
        models = data.get("models")
        if not isinstance(models, list) or not models:
            continue
        all_exist = True
        for entry in models:
            bb = entry.get("file")
            pr = entry.get("pair_file")
            if not bb or not (onnx_dir / bb).exists():
                all_exist = False
                break
            if pr and not (onnx_dir / pr).exists():
                all_exist = False
                break
        if all_exist:
            return onnx_dir, data
    return None


def resolve_backend(model_dir: Path) -> str:
    """Return 'onnx' or 'torch' based on `FINGERING_BACKEND`, installed runtimes, and available artifacts."""
    forced = (os.environ.get("FINGERING_BACKEND") or "auto").strip().lower()
    if forced in ("onnx", "ort", "onnxruntime"):
        return "onnx"
    if forced in ("torch", "pytorch"):
        return "torch"
    if forced != "auto":
        raise ValueError(f"Unsupported FINGERING_BACKEND={forced!r} (expected 'auto', 'onnx', or 'torch')")

    if _has_module("onnxruntime") and resolve_onnx_bundle(model_dir) is not None:
        return "onnx"
    if _has_module("torch"):
        return "torch"
    if _has_module("onnxruntime"):
        return "onnx"
    raise RuntimeError(
        "Neither `onnxruntime` nor `torch` is installed. "
        "Install lightweight runtime with `pip install onnxruntime numpy` or PyTorch with `pip install torch numpy`."
    )


def _resolve_ort_providers(onnx_dir: Path) -> tuple[list[Any], str]:
    """Build ONNX Runtime execution provider list and human-readable device tag."""
    import onnxruntime as ort

    avail = set(ort.get_available_providers())
    requested = (os.environ.get("FINGERING_ORT_PROVIDER") or "auto").strip().lower()

    if requested in ("coreml", "coreml-gpu", "coreml-ane", "mps", "gpu"):
        if "CoreMLExecutionProvider" in avail:
            cache_dir = onnx_dir / ".coreml-cache"
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
            except OSError:
                cache_dir = None
            compute_units = "CPUAndGPU" if requested in ("coreml-gpu", "mps", "gpu") else "ALL"
            opts: dict[str, str] = {
                "ModelFormat": "MLProgram",
                "MLComputeUnits": compute_units,
                "RequireStaticInputShapes": "0",
            }
            if cache_dir is not None:
                opts["ModelCacheDirectory"] = str(cache_dir)
            tag = "onnx:coreml-gpu" if compute_units == "CPUAndGPU" else "onnx:coreml"
            return [("CoreMLExecutionProvider", opts), "CPUExecutionProvider"], tag
        # Graceful fallback on non-macOS hosts
        return ["CPUExecutionProvider"], "onnx:cpu"

    # Default ('auto' or 'cpu'): CPUExecutionProvider gives minimal cold-start latency,
    # zero CoreML shape-recompilation stalls on dynamic sequence lengths, and tiny peak RAM.
    return ["CPUExecutionProvider"], "onnx:cpu"


def _make_ort_session_options(oneshot: bool = False) -> Any:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = _default_cpu_threads()
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.enable_mem_pattern = True
    # In one-shot mode, disabling the pre-allocated CPU memory arena minimizes peak RSS
    # when streaming multiple models sequentially.
    so.enable_cpu_mem_arena = not oneshot
    try:
        so.log_severity_level = 3  # errors only
    except Exception:
        pass
    return so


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


def _sha_json(obj: Any) -> str:
    payload = json.dumps(obj, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _parse_structured_weights(sw: Any) -> dict[str, float]:
    if isinstance(sw, dict):
        return {
            "unary": float(sw.get("unary", 1.0)),
            "transition": float(sw.get("transition", 0.4)),
            "intraChord": float(sw.get("intraChord", 0.6)),
            "chordTuple": float(sw.get("chordTuple", 0.0)),
            "ergonomic": float(sw.get("ergonomic", 0.05)),
        }
    return {
        "unary": 1.0,
        "transition": 0.4,
        "intraChord": 0.6,
        "chordTuple": 0.0,
        "ergonomic": 0.05,
    }


def _finalize_hand_potentials(
    enc: dict[str, np.ndarray],
    lg_total: np.ndarray,
    vp_total: np.ndarray,
    ip_total: np.ndarray,
    ens_order: int,
    anc_ord: np.ndarray | None,
    motif_pool: float,
    ar_blender: Any | None = None,
) -> dict[str, Any]:
    n = len(enc["x"])
    order = enc["order"]
    inv_order = np.argsort(order)
    voice_u, voice_v = enc["voice_u"], enc["voice_v"]
    intra_u, intra_v = enc["intra_u"], enc["intra_v"]

    if motif_pool > 0.0:
        lg_total = apply_motif_pooling_np(lg_total, enc["pos"], enc["slice_ids"], motif_pool)

    if ens_order == 2:
        marg_orig = crf_125_marginals_np(lg_total, anchors=anc_ord)[0][inv_order]
        crf_tr_pmi = to_pmi_matrix_np(crf_125_transition_matrices_np(lg_total).reshape(-1, 25))
    else:
        marg_orig = crf_25_marginals_np(lg_total, anchors=anc_ord)[inv_order]
        crf_tr_pmi = to_pmi_matrix_np(crf_25_transition_matrices_np(lg_total).reshape(-1, 25))

    if ar_blender is not None:
        marg_orig = ar_blender(marg_orig, inv_order)

    tr_by_edge = {
        (int(order[t]), int(order[t + 1])): crf_tr_pmi[t]
        for t in range(max(0, n - 1))
    }

    voice_pairs = []
    seen_vp: set[tuple[int, int]] = set()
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
    return {
        "unary": marg_list,
        "marg_log_probs": marg_list,
        "voice_pairs": voice_pairs,
        "intra_pairs": intra_pairs,
    }


def _precompute_pair_rel_np(enc: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Compute voice & intra-chord 18-dim pair relative features once per hand."""
    black = enc["x"][:, 1]
    pos = enc["pos"]
    midis = enc["midis"]
    t_sec = enc["t_sec"]
    dur_sec = enc["dur_sec"]
    voice_u, voice_v = enc["voice_u"], enc["voice_v"]
    intra_u, intra_v = enc["intra_u"], enc["intra_v"]

    if len(voice_u) > 0:
        v_rel = compute_pair_rel_features_np(
            pos[voice_u], pos[voice_v], midis[voice_u], midis[voice_v],
            t_sec[voice_u], t_sec[voice_v], black[voice_u], black[voice_v],
            dur_u=dur_sec[voice_u],
        )
    else:
        v_rel = np.zeros((0, 18), dtype=np.float32)

    if len(intra_u) > 0:
        i_rel = compute_pair_rel_features_np(
            pos[intra_u], pos[intra_v], midis[intra_u], midis[intra_v],
            t_sec[intra_u], t_sec[intra_v], black[intra_u], black[intra_v],
            dur_u=dur_sec[intra_u],
        )
    else:
        i_rel = np.zeros((0, 18), dtype=np.float32)

    return v_rel, i_rel


def _predict_full_sequence_onnx(
    sess: Any,
    entry: dict[str, Any],
    enc: dict[str, np.ndarray],
    tta: bool,
    window: int = DEFAULT_WINDOW,
    stride: int = DEFAULT_STRIDE,
) -> tuple[np.ndarray, np.ndarray]:
    """Sliding-window overlap-averaged ONNX inference matching `train.predict_full_sequence`."""
    n = len(enc["x"])
    in_dim = int(entry["in_dim"])
    repr_dim = int(entry["repr_dim"])
    out_dim = 125 if int(entry.get("crf_order", 1)) == 2 else 25
    input_names: list[str] = list(entry.get("inputs", ["x"]))

    if n <= window:
        starts = [0]
    else:
        starts = list(range(0, n - window + 1, stride))
        if starts[-1] + window < n:
            starts.append(n - window)

    h_sum = np.zeros((n, repr_dim), dtype=np.float64)
    l_sum = np.zeros((n, out_dim), dtype=np.float64)
    cnt = np.zeros(n, dtype=np.float64)

    for st in starts:
        en = min(n, st + window)
        L = en - st
        x_slice = np.ascontiguousarray(enc["x"][st:en, :in_dim], dtype=np.float32)
        if tta:
            x_flip = x_slice.copy()
            x_flip[:, 3] = -x_flip[:, 3]
            x_in = np.stack([x_slice, x_flip], axis=0)
        else:
            x_in = x_slice[None, :, :]

        feeds: dict[str, np.ndarray] = {"x": x_in}
        if "pos" in input_names:
            feeds["pos"] = np.ascontiguousarray(enc["pos"][st:en], dtype=np.float32)[None, :]
        if "t_sec" in input_names:
            feeds["t_sec"] = np.ascontiguousarray(enc["t_sec"][st:en], dtype=np.float32)[None, :]
        if "slice_ids" in input_names:
            sl_slice = enc["slice_ids"][st:en] - enc["slice_ids"][st]
            feeds["slice_ids"] = np.ascontiguousarray(sl_slice, dtype=np.int64)[None, :]

        h_out, lg_out = sess.run(None, feeds)

        h_np = h_out[0] if not tta else 0.5 * (h_out[0] + h_out[1])
        lg_f = lg_out.astype(np.float32, copy=False)
        lg_f = lg_f - lg_f.mean(axis=-1, keepdims=True)
        lg_np = lg_f[0] if not tta else 0.5 * (lg_f[0] + lg_f[1])

        if len(starts) == 1:
            lg_np = lg_np - lg_np.mean(axis=-1, keepdims=True)
            return h_np.astype(np.float32, copy=False), lg_np.astype(np.float32, copy=False)

        w = np.ones(L, dtype=np.float64)
        fade = min(64, L // 4)
        if st > 0 and fade > 0:
            w[:fade] = np.linspace(0.2, 1.0, fade)
        if en < n and fade > 0:
            w[-fade:] = np.linspace(1.0, 0.2, fade)

        h_sum[st:en] += h_np * w[:, None]
        l_sum[st:en] += lg_np * w[:, None]
        cnt[st:en] += w

    h_avg = (h_sum / cnt[:, None]).astype(np.float32)
    l_avg = (l_sum / cnt[:, None]).astype(np.float32)
    l_avg = l_avg - l_avg.mean(axis=-1, keepdims=True)
    return h_avg, l_avg


def _score_pairs_onnx(
    pair_sess: Any,
    h_np: np.ndarray,
    voice_u: np.ndarray,
    voice_v: np.ndarray,
    v_rel: np.ndarray,
    intra_u: np.ndarray,
    intra_v: np.ndarray,
    i_rel: np.ndarray,
    temp: float,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Score voice and intra-chord pairs in a single batched ONNX Runtime call."""
    nv = len(voice_u)
    ni = len(intra_u)
    if nv == 0 and ni == 0:
        return None, None

    if nv > 0 and ni > 0:
        all_u = np.concatenate([voice_u, intra_u])
        all_v = np.concatenate([voice_v, intra_v])
        all_rel = np.concatenate([v_rel, i_rel], axis=0)
    elif nv > 0:
        all_u, all_v, all_rel = voice_u, voice_v, v_rel
    else:
        all_u, all_v, all_rel = intra_u, intra_v, i_rel

    logits = pair_sess.run(
        None,
        {
            "h_u": np.ascontiguousarray(h_np[all_u], dtype=np.float32),
            "h_v": np.ascontiguousarray(h_np[all_v], dtype=np.float32),
            "rel": np.ascontiguousarray(all_rel, dtype=np.float32),
        },
    )[0]
    pmi = to_pmi_matrix_np(logits) / float(temp)
    vp = pmi[:nv] if nv > 0 else None
    ip = pmi[nv:] if ni > 0 else None
    return vp, ip


class OnnxEnsembleServiceState:
    """Lightweight ONNX Runtime ensemble state (zero PyTorch dependency)."""

    def __init__(self, model_dir: Path, oneshot: bool = False):
        self.model_dir = model_dir
        self.oneshot = oneshot
        self.onnx_dir: Path = model_dir
        self.manifest: dict[str, Any] = {}
        self.model_entries: list[dict[str, Any]] = []
        self.base_models: list[tuple[Any, Any | None, dict[str, Any], float, float]] = []
        self.refiners: list[Any] = []
        self.ar_models: list[Any] = []
        self.use_tta: bool = True
        self.use_marginals: bool = True
        self.motif_pool: float = 0.0
        self.structured_weights: dict[str, float] = _parse_structured_weights(None)
        self.device: str = "onnx:cpu"
        self.backend: str = "onnx"
        self._providers: list[Any] = ["CPUExecutionProvider"]
        self._lock = threading.Lock()
        self._feat_cache: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()
        self._pred_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def _load_manifest(self) -> None:
        bundle = resolve_onnx_bundle(self.model_dir)
        if bundle is None:
            raise FileNotFoundError(
                f"Missing valid ONNX model bundle in {self.model_dir} (expected manifest.json or onnx/manifest.json). "
                "Run `python3 scripts/fingering/export_onnx.py` first."
            )
        self.onnx_dir, self.manifest = bundle
        self.use_tta = bool(self.manifest.get("use_tta", True))
        self.use_marginals = bool(self.manifest.get("use_marginals", True))
        self.motif_pool = float(self.manifest.get("motif_pool", 0.0))
        self.structured_weights = _parse_structured_weights(self.manifest.get("structured_weights"))
        self.model_entries = list(self.manifest.get("models", []))
        if not self.model_entries:
            raise RuntimeError(f"No ONNX models listed in {self.onnx_dir / 'manifest.json'}")
        self._providers, self.device = _resolve_ort_providers(self.onnx_dir)

    def _open_session(self, path: Path) -> Any:
        import onnxruntime as ort

        so = _make_ort_session_options(oneshot=self.oneshot)
        try:
            return ort.InferenceSession(str(path), sess_options=so, providers=self._providers)
        except Exception:
            if self._providers != ["CPUExecutionProvider"]:
                self._providers = ["CPUExecutionProvider"]
                self.device = "onnx:cpu"
                return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
            raise

    def load(self) -> None:
        self._load_manifest()
        self.base_models.clear()
        for entry in self.model_entries:
            bb_sess = self._open_session(self.onnx_dir / entry["file"])
            pr_file = entry.get("pair_file")
            pr_sess = self._open_session(self.onnx_dir / pr_file) if pr_file else None
            w = float(entry.get("weight", 1.0))
            temp = float(entry.get("temperature", 1.0))
            self.base_models.append((bb_sess, pr_sess, entry, w, temp))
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
        ens_order = 2 if any(int(entry.get("crf_order", 1)) == 2 for _, _, entry, _, _ in self.base_models) else 1
        lg_total = np.zeros((n, 125 if ens_order == 2 else 25), dtype=np.float32)
        voice_u, voice_v = enc["voice_u"], enc["voice_v"]
        intra_u, intra_v = enc["intra_u"], enc["intra_v"]
        vp_total = np.zeros((len(voice_u), 25), dtype=np.float32)
        ip_total = np.zeros((len(intra_u), 25), dtype=np.float32)
        v_rel, i_rel = _precompute_pair_rel_np(enc)

        w_sum = sum(w for _, _, _, w, _ in self.base_models)
        for bb_sess, pr_sess, entry, w, temp in self.base_models:
            wn = w / w_sum
            m_tta = self.use_tta and bool(entry.get("use_tta_default", True))
            h_np, lg_np = _predict_full_sequence_onnx(bb_sess, entry, enc, tta=m_tta)
            scaled = lg_np / temp
            if ens_order == 2 and scaled.shape[-1] == 25:
                scaled = lift_25_to_125_np(scaled)
            lg_total += wn * scaled
            if pr_sess is not None:
                vp, ip = _score_pairs_onnx(pr_sess, h_np, voice_u, voice_v, v_rel, intra_u, intra_v, i_rel, temp)
                if vp is not None:
                    vp_total += wn * vp
                if ip is not None:
                    ip_total += wn * ip

        result = _finalize_hand_potentials(
            enc, lg_total, vp_total, ip_total, ens_order, anc_ord, self.motif_pool
        )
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
            "device": self.device,
            "backend": "onnx",
            "precision": self.manifest.get("precision", "fp32"),
            "version": self.manifest.get("version", "v2.9"),
        }

    def predict_hands_streaming(self, hands: list[Any]) -> tuple[dict[str, Any], float]:
        """One-shot streaming inference: loads one ONNX model at a time across all hands, then releases it.

        Minimizes peak memory footprint while loading each model from disk exactly once.
        """
        t_wall0 = time.perf_counter()
        t_load_total = 0.0
        t_load0 = time.perf_counter()
        self._load_manifest()
        t_load_total += time.perf_counter() - t_load0

        parsed_hands = [parse_hand_request(raw) for raw in hands]
        results_by_hand: dict[str, Any] = {}
        active_hands: list[dict[str, Any]] = []

        ens_order = 2 if any(int(entry.get("crf_order", 1)) == 2 for entry in self.model_entries) else 1
        out_dim = 125 if ens_order == 2 else 25

        for h_req in parsed_hands:
            if not h_req.notes:
                results_by_hand[h_req.hand] = {
                    "unary": [],
                    "marg_log_probs": [],
                    "voice_pairs": [],
                    "intra_pairs": [],
                }
                continue
            _, enc, anc_ord = self._get_or_encode(h_req)
            n = len(enc["x"])
            v_rel, i_rel = _precompute_pair_rel_np(enc)
            active_hands.append(
                {
                    "req": h_req,
                    "enc": enc,
                    "anc_ord": anc_ord,
                    "v_rel": v_rel,
                    "i_rel": i_rel,
                    "lg_total": np.zeros((n, out_dim), dtype=np.float32),
                    "vp_total": np.zeros((len(enc["voice_u"]), 25), dtype=np.float32),
                    "ip_total": np.zeros((len(enc["intra_u"]), 25), dtype=np.float32),
                }
            )

        if active_hands:
            w_sum = sum(float(entry.get("weight", 1.0)) for entry in self.model_entries)
            any_pairs = any(len(h["enc"]["voice_u"]) + len(h["enc"]["intra_u"]) > 0 for h in active_hands)

            for entry in self.model_entries:
                w = float(entry.get("weight", 1.0))
                wn = w / w_sum
                temp = float(entry.get("temperature", 1.0))
                m_tta = self.use_tta and bool(entry.get("use_tta_default", True))

                tl0 = time.perf_counter()
                bb_sess = self._open_session(self.onnx_dir / entry["file"])
                t_load_total += time.perf_counter() - tl0

                hs_per_hand: list[np.ndarray] = []
                for h_item in active_hands:
                    h_np, lg_np = _predict_full_sequence_onnx(bb_sess, entry, h_item["enc"], tta=m_tta)
                    scaled = lg_np / temp
                    if ens_order == 2 and scaled.shape[-1] == 25:
                        scaled = lift_25_to_125_np(scaled)
                    h_item["lg_total"] += wn * scaled
                    hs_per_hand.append(h_np)

                del bb_sess

                pr_file = entry.get("pair_file")
                if pr_file and any_pairs:
                    tl1 = time.perf_counter()
                    pr_sess = self._open_session(self.onnx_dir / pr_file)
                    t_load_total += time.perf_counter() - tl1

                    for h_item, h_np in zip(active_hands, hs_per_hand):
                        enc = h_item["enc"]
                        vp, ip = _score_pairs_onnx(
                            pr_sess,
                            h_np,
                            enc["voice_u"],
                            enc["voice_v"],
                            h_item["v_rel"],
                            enc["intra_u"],
                            enc["intra_v"],
                            h_item["i_rel"],
                            temp,
                        )
                        if vp is not None:
                            h_item["vp_total"] += wn * vp
                        if ip is not None:
                            h_item["ip_total"] += wn * ip
                    del pr_sess

                del hs_per_hand

            for h_item in active_hands:
                results_by_hand[h_item["req"].hand] = _finalize_hand_potentials(
                    h_item["enc"],
                    h_item["lg_total"],
                    h_item["vp_total"],
                    h_item["ip_total"],
                    ens_order,
                    h_item["anc_ord"],
                    self.motif_pool,
                )

        total_elapsed_ms = (time.perf_counter() - t_wall0) * 1000.0
        load_ms = round(t_load_total * 1000.0, 2)
        inference_ms = round(max(0.0, total_elapsed_ms - load_ms), 2)
        result = {
            "hands": results_by_hand,
            "use_marginals": self.use_marginals,
            "structured_weights": self.structured_weights,
            "inference_ms": inference_ms,
            "cache_hits": 0,
            "device": self.device,
            "backend": "onnx",
            "precision": self.manifest.get("precision", "fp32"),
            "version": self.manifest.get("version", "v2.9"),
        }
        return result, load_ms


class EnsembleServiceState:
    """PyTorch fallback inference engine (used when ONNX artifacts/runtime are unavailable or opted out)."""

    def __init__(self, model_dir: Path, device: Any):
        self.model_dir = model_dir
        self.device = device
        self.backend = "torch"
        self.manifest: dict[str, Any] = {}
        self.base_models: list[tuple[Any, float, float]] = []
        self.refiners: list[tuple[Any, float, float]] = []
        self.ar_models: list[tuple[Any, float, float]] = []
        self.use_tta: bool = True
        self.use_marginals: bool = True
        self.motif_pool: float = 0.0
        self.ar_alpha: float = 0.25
        self.ar_beam: int = 8
        self.structured_weights: dict[str, float] = _parse_structured_weights(None)
        self._lock = threading.Lock()
        self._feat_cache: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()
        self._pred_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def load(self) -> None:
        from models import ArMotorNet, IterativeMotorRefiner
        from predict_eval import load_any_checkpoint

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
        self.structured_weights = _parse_structured_weights(self.manifest.get("structured_weights"))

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

    def predict_hand(self, hand_req: HandRequestData) -> tuple[dict[str, Any], bool]:
        if not hand_req.notes:
            return {"unary": [], "marg_log_probs": [], "voice_pairs": [], "intra_pairs": []}, True

        import torch
        from models import compute_motor_state_features
        from predict_eval import blend_ar_marginals_np
        from train import predict_full_sequence

        score_key, enc, anc_ord = self._get_or_encode(hand_req)
        anc_key = _sha_json(hand_req.anchors or [])
        full_key = f"{score_key}:{anc_key}"

        with self._lock:
            hit = self._pred_cache.get(full_key)
            if hit is not None:
                self._pred_cache.move_to_end(full_key)
                return hit, True

        with torch.inference_mode():
            n = len(enc["x"])
            ens_order = 2 if any(getattr(m, "crf_order", 1) == 2 for m, _, _ in self.base_models + self.refiners) else 1
            lg_total = np.zeros((n, 125 if ens_order == 2 else 25), dtype=np.float32)
            voice_u, voice_v = enc["voice_u"], enc["voice_v"]
            intra_u, intra_v = enc["intra_u"], enc["intra_v"]
            vp_total = np.zeros((len(voice_u), 25), dtype=np.float32)
            ip_total = np.zeros((len(intra_u), 25), dtype=np.float32)
            v_rel_np, i_rel_np = _precompute_pair_rel_np(enc)
            v_rel_t = torch.from_numpy(v_rel_np).to(self.device) if len(voice_u) > 0 else None
            i_rel_t = torch.from_numpy(i_rel_np).to(self.device) if len(intra_u) > 0 else None
            vu_t = torch.from_numpy(voice_u).to(self.device) if len(voice_u) > 0 else None
            vv_t = torch.from_numpy(voice_v).to(self.device) if len(voice_u) > 0 else None
            iu_t = torch.from_numpy(intra_u).to(self.device) if len(intra_u) > 0 else None
            iv_t = torch.from_numpy(intra_v).to(self.device) if len(intra_u) > 0 else None

            def add_pair_scores(model: Any, h_np: np.ndarray, weight: float, temp: float) -> None:
                nonlocal vp_total, ip_total
                h_t = torch.from_numpy(h_np).to(self.device)
                if vu_t is not None and vv_t is not None and v_rel_t is not None:
                    vp = model.heads.score_pairs(h_t[vu_t], h_t[vv_t], v_rel_t).float().cpu().numpy()
                    vp_total += weight * (to_pmi_matrix_np(vp) / temp)
                if iu_t is not None and iv_t is not None and i_rel_t is not None:
                    ip = model.heads.score_pairs(h_t[iu_t], h_t[iv_t], i_rel_t).float().cpu().numpy()
                    ip_total += weight * (to_pmi_matrix_np(ip) / temp)

            w_sum = sum(w for _, w, _ in self.base_models)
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

            ar_blender = None
            if self.ar_models and self.ar_alpha > 0.0:
                anc_orig = (
                    np.asarray(hand_req.anchors, dtype=np.int64)
                    if hand_req.anchors is not None and len(hand_req.anchors) == n
                    else None
                )

                def _blend_ar(marg_orig: np.ndarray, inv_order: np.ndarray) -> np.ndarray:
                    return blend_ar_marginals_np(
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

                ar_blender = _blend_ar

            result = _finalize_hand_potentials(
                enc, lg_total, vp_total, ip_total, ens_order, anc_ord, self.motif_pool, ar_blender=ar_blender
            )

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
            "device": f"torch:{self.device}",
            "backend": "torch",
            "version": self.manifest.get("version", "v2.9"),
        }


def create_service_state(model_dir: Path, oneshot: bool = False) -> OnnxEnsembleServiceState | EnsembleServiceState:
    backend = resolve_backend(model_dir)
    if backend == "onnx":
        return OnnxEnsembleServiceState(model_dir, oneshot=oneshot)
    return EnsembleServiceState(model_dir, select_device())


def run_oneshot_predict(payload: dict[str, Any], model_dir: Path | str | None = None) -> dict[str, Any]:
    """Run one-shot ensemble inference for a single request payload and return JSON-ready output."""
    if not isinstance(payload, dict) or not isinstance(payload.get("hands"), list):
        raise ValueError("Request payload must be a JSON object with a 'hands' list")
    resolved_dir = resolve_model_dir(model_dir)
    backend = resolve_backend(resolved_dir)
    if backend == "onnx":
        state = OnnxEnsembleServiceState(resolved_dir, oneshot=True)
        result, load_ms = state.predict_hands_streaming(payload["hands"])
        result["load_ms"] = load_ms
        result["mode"] = "on-demand"
        return result

    t_load0 = time.perf_counter()
    state_pt = EnsembleServiceState(resolved_dir, select_device())
    state_pt.load()
    load_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)
    result = state_pt.predict_hands(payload["hands"])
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
    state = create_service_state(resolved_dir, oneshot=False)

    def _has_weights() -> bool:
        return resolve_onnx_bundle(state.model_dir) is not None or (state.model_dir / "manifest.json").exists()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if _has_weights():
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
            "backend": state.backend,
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
            if _has_weights():
                state.load()
            else:
                raise HTTPException(
                    status_code=503,
                    detail=f"No ensemble weights loaded in {state.model_dir}. Run scripts/fingering/download_weights.py first.",
                )
        return state.predict_hands(req.hands)

    return app


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lightweight ONNX/PyTorch piano fingering inference CLI.")
    parser.add_argument("--oneshot", action="store_true", help="Run a single prediction and exit immediately.")
    parser.add_argument("--health", action="store_true", help="Print model manifest & backend info and exit.")
    parser.add_argument("--model-dir", type=str, default=None, help="Directory containing manifest.json or onnx/.")
    parser.add_argument("--input", type=str, default="-", help="Input JSON path (default: stdin '-').")
    parser.add_argument("--output", type=str, default="-", help="Output JSON path (default: stdout '-').")
    args = parser.parse_args(argv)

    resolved_dir = resolve_model_dir(args.model_dir)
    if args.health:
        try:
            backend = resolve_backend(resolved_dir)
        except Exception as err:
            print(json.dumps({"ok": False, "error": str(err)}))
            return 1

        if backend == "onnx":
            bundle = resolve_onnx_bundle(resolved_dir)
            if bundle is None:
                print(json.dumps({"ok": False, "backend": "onnx", "error": f"Missing ONNX bundle in {resolved_dir}"}))
                return 1
            onnx_dir, manifest = bundle
            _, device_tag = _resolve_ort_providers(onnx_dir)
            models = manifest.get("models", [])
            out = {
                "ok": len(models) > 0,
                "mode": "on-demand",
                "backend": "onnx",
                "precision": manifest.get("precision", "fp32"),
                "version": manifest.get("version", "v2.9"),
                "device": device_tag,
                "models": len(models),
                "use_marginals": bool(manifest.get("use_marginals", True)),
                "use_tta": bool(manifest.get("use_tta", True)),
            }
            print(json.dumps(out, ensure_ascii=True))
            return 0 if out["ok"] else 1

        manifest_path = resolved_dir / "manifest.json"
        if not manifest_path.exists():
            print(json.dumps({"ok": False, "backend": "torch", "error": f"Missing model manifest: {manifest_path}"}))
            return 1
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        models = manifest.get("models", [])
        out = {
            "ok": len(models) > 0,
            "mode": "on-demand",
            "backend": "torch",
            "version": manifest.get("version", "v2.9"),
            "device": f"torch:{select_device()}",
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
