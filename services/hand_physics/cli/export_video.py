"""Offline CLI to render HD performance demonstration videos via headless Blender.

Run from repo root:
    .venv-physics/bin/python -m services.hand_physics.cli.export_video \\
        --trajectory traj.json --output out.mp4 --fps 30 --engine cycles --camera top-down

Or from `services/hand_physics`:
    ../../.venv-physics/bin/python -m cli.export_video --trajectory traj.json --output out.mp4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[3]
HAND_PHYSICS_DIR = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_BLEND_PATH = REPO_ROOT / "assets" / "hands" / "m-hand.blend"
DEFAULT_MANIFEST_PATH = REPO_ROOT / "public" / "assets" / "hands" / "hand-manifest.json"
RENDER_SCRIPT_PATH = HAND_PHYSICS_DIR / "blender_tools" / "render_video.py"


class MissingToolError(RuntimeError):
    """Raised when an external executable (Blender or FFmpeg) is unavailable."""


def resolve_executable(
    explicit_path: str | None,
    env_var: str,
    binary_name: str,
    install_hint: str,
) -> str:
    """Resolve an external executable cleanly or raise `MissingToolError`."""
    candidate = explicit_path or os.environ.get(env_var)
    if candidate:
        p = Path(candidate)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
        raise MissingToolError(
            f"Error: {binary_name} executable not found at '{candidate}'. {install_hint}"
        )

    found = shutil.which(binary_name)
    if found:
        return found
    raise MissingToolError(
        f"Error: '{binary_name}' executable not found on PATH. {install_hint}"
    )


def parse_resolution(spec: str) -> tuple[int, int]:
    """Parse `WIDTHxHEIGHT` resolution string."""
    parts = spec.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid --resolution '{spec}': expected WIDTHxHEIGHT (e.g. 1920x1080)")
    w, h = int(parts[0]), int(parts[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid --resolution '{spec}': dimensions must be positive")
    return w, h


def load_measure_map(measure_map_path: Path | None, trajectory_doc: dict[str, Any]) -> dict[int, tuple[float, float]]:
    """Load `measureIndex -> (startSec, endSec)` from `--measure-map` or trajectory metadata."""
    raw: Any = None
    if measure_map_path is not None:
        raw = json.loads(measure_map_path.read_text(encoding="utf-8"))
    elif "measureMap" in trajectory_doc:
        raw = trajectory_doc["measureMap"]
    elif "measures" in trajectory_doc:
        raw = trajectory_doc["measures"]

    if raw is None:
        raise ValueError(
            "Measure slicing requested (--start-measure / --end-measure) without --measure-map <json>."
        )

    out: dict[int, tuple[float, float]] = {}
    items = raw.get("measures") if isinstance(raw, dict) and "measures" in raw else raw
    if isinstance(items, list):
        for item in items:
            idx = int(item["measureIndex"])
            out[idx] = (float(item["startSec"]), float(item["endSec"]))
    elif isinstance(items, dict):
        for k, v in items.items():
            idx = int(k)
            if isinstance(v, (list, tuple)) and len(v) >= 2:
                out[idx] = (float(v[0]), float(v[1]))
            elif isinstance(v, dict):
                out[idx] = (float(v["startSec"]), float(v["endSec"]))
    if not out:
        raise ValueError("Empty measure map supplied.")
    return out


def resolve_time_window(
    frames: Sequence[dict[str, Any]],
    *,
    start_sec: float | None = None,
    end_sec: float | None = None,
    start_measure: int | None = None,
    end_measure: int | None = None,
    measure_map: dict[int, tuple[float, float]] | None = None,
) -> tuple[float, float]:
    """Resolve explicit `[t_start, t_end]` in seconds from time or measure bounds."""
    if not frames:
        raise ValueError("Trajectory contains zero frames.")

    t_min = float(frames[0]["timeSec"])
    t_max = float(frames[-1]["timeSec"])

    t0 = t_min
    t1 = t_max

    if start_measure is not None or end_measure is not None:
        if not measure_map:
            raise ValueError("Measure map is required when --start-measure or --end-measure is set.")
        sorted_measures = sorted(measure_map.keys())
        m_start = start_measure if start_measure is not None else sorted_measures[0]
        m_end = end_measure if end_measure is not None else sorted_measures[-1]
        if m_end < m_start:
            m_start, m_end = m_end, m_start
        if m_start not in measure_map or m_end not in measure_map:
            raise ValueError(
                f"Measure range [{m_start}, {m_end}] outside available measures [{sorted_measures[0]}..{sorted_measures[-1]}]."
            )
        t0 = measure_map[m_start][0]
        t1 = measure_map[m_end][1]

    if start_sec is not None:
        t0 = float(start_sec)
    if end_sec is not None:
        t1 = float(end_sec)

    t0 = max(t_min, t0)
    t1 = min(t_max, t1)
    if t1 < t0:
        raise ValueError(f"Resolved end time ({t1:.4f}s) precedes start time ({t0:.4f}s).")
    return t0, t1


def _lerp_vec(a: Sequence[float], b: Sequence[float], alpha: float) -> list[float]:
    return [float(x) + (float(y) - float(x)) * alpha for x, y in zip(a, b)]


def _interpolate_frame(a: dict[str, Any], b: dict[str, Any], t: float) -> dict[str, Any]:
    ta = float(a["timeSec"])
    tb = float(b["timeSec"])
    span = tb - ta
    alpha = 0.0 if span <= 1e-9 else max(0.0, min(1.0, (t - ta) / span))
    nearest = a if alpha < 0.5 else b

    hands: dict[str, Any] = {}
    for h in ("LH", "RH"):
        ha = a["hands"][h]
        hb = b["hands"][h]
        hands[h] = {
            "jointAngles": _lerp_vec(ha["jointAngles"], hb["jointAngles"], alpha),
            "tipPositionsMm": [
                _lerp_vec(ha["tipPositionsMm"][i], hb["tipPositionsMm"][i], alpha)
                for i in range(5)
            ],
            "wristMm": _lerp_vec(ha["wristMm"], hb["wristMm"], alpha),
            "hidden": bool(nearest["hands"][h].get("hidden", False)),
            "timingDeviation": bool(nearest["hands"][h].get("timingDeviation", False)),
            "unorderedArpeggio": bool(nearest["hands"][h].get("unorderedArpeggio", False)),
            "reasons": list(nearest["hands"][h].get("reasons", [])),
            "maxOverlapMm": float(ha.get("maxOverlapMm", 0.0))
            + (float(hb.get("maxOverlapMm", 0.0)) - float(ha.get("maxOverlapMm", 0.0))) * alpha,
        }

    return {
        "timeSec": float(t),
        "hands": hands,
        "keyDepthsMm": _lerp_vec(a["keyDepthsMm"], b["keyDepthsMm"], alpha),
    }


def resample_trajectory(
    frames: Sequence[dict[str, Any]],
    t_start: float,
    t_end: float,
    fps: int,
) -> list[dict[str, Any]]:
    """Slice and uniformly resample `HandSimFrame` sequence at `fps` across `[t_start, t_end]`."""
    if fps <= 0:
        raise ValueError(f"--fps must be positive, got {fps}")
    if not frames:
        raise ValueError("Cannot resample empty trajectory.")

    sorted_frames = sorted(frames, key=lambda f: float(f["timeSec"]))
    n_frames = max(1, int(math.floor((t_end - t_start) * fps + 1e-9)) + 1)
    times = [min(t_end, t_start + k / float(fps)) for k in range(n_frames)]

    out: list[dict[str, Any]] = []
    idx = 0
    last_idx = len(sorted_frames) - 1
    for t in times:
        while idx < last_idx and float(sorted_frames[idx + 1]["timeSec"]) < t:
            idx += 1
        if idx >= last_idx:
            out.append(_interpolate_frame(sorted_frames[last_idx], sorted_frames[last_idx], t))
        else:
            out.append(_interpolate_frame(sorted_frames[idx], sorted_frames[idx + 1], t))
    return out


def compute_pose_bone_trs_pure(
    bone_manifest: dict[str, Any],
    joint_angles: Sequence[float],
) -> tuple[list[float], list[float]]:
    """Pure-Python reference keyframe transform matching `render_video.compute_pose_bone_trs`.

    Returns `(location_m [x, y, z], quaternion_wxyz [w, x, y, z])` in Blender PoseBone local space.
    """
    loc = [0.0, 0.0, 0.0]
    rot = Rotation.identity()
    for dof in sorted(bone_manifest["dofs"], key=lambda d: int(d["composeOrder"])):
        idx = int(dof["index"])
        val = float(joint_angles[idx])
        ax = [float(c) for c in dof["mjcfAxisLocal"]]
        norm = math.sqrt(sum(c * c for c in ax)) or 1.0
        ax = [c / norm for c in ax]
        if dof["kind"] == "translation":
            delta_m = (val / 1000.0) - float(dof["refValueM"])
            loc = [loc[i] + ax[i] * delta_m for i in range(3)]
        else:
            rot = rot * Rotation.from_rotvec([c * val for c in ax])
    xyzw = rot.as_quat()
    wxyz = [float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2])]
    return loc, wxyz


def compute_key_hinge_angle_rad(depth_mm: float, lever_m: float, travel_m: float) -> float:
    """Convert linear key-front depression (mm) to hinge angle (rad)."""
    clamped_m = max(0.0, min(float(travel_m), float(depth_mm) / 1000.0))
    ratio = max(0.0, min(1.0, clamped_m / float(lever_m)))
    return math.asin(ratio)


def encode_frames_to_mp4(
    frames_dir: Path,
    output_mp4: Path,
    fps: int,
    ffmpeg_bin: str,
) -> None:
    """Encode Blender PNG sequence (`frame_000001.png` ...) to H.264 `.mp4`."""
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    pattern = str(frames_dir / "frame_%06d.png")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-framerate",
        str(fps),
        "-start_number",
        "1",
        "-i",
        pattern,
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg encoding failed (exit {proc.returncode}):\n{proc.stderr.strip()}")


def export_video(
    *,
    trajectory_path: Path,
    output_path: Path,
    start_sec: float | None = None,
    end_sec: float | None = None,
    start_measure: int | None = None,
    end_measure: int | None = None,
    measure_map_path: Path | None = None,
    fps: int = 30,
    engine: str = "cycles",
    camera: str = "top-down",
    resolution: str = "1920x1080",
    samples: int = 16,
    blender_bin: str | None = None,
    ffmpeg_bin: str | None = None,
    blend_path: Path = DEFAULT_BLEND_PATH,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    frames_dir: Path | None = None,
    keep_frames: bool = False,
    pose_diagnostics_path: Path | None = None,
) -> dict[str, Any]:
    """Run full headless Blender + FFmpeg export pipeline and return summary metadata."""
    blender_exe = resolve_executable(
        blender_bin,
        "BLENDER_BIN",
        "blender",
        "Install Blender (e.g. `sudo apt install blender`) or pass `--blender-bin /path/to/blender`.",
    )
    ffmpeg_exe = resolve_executable(
        ffmpeg_bin,
        "FFMPEG_BIN",
        "ffmpeg",
        "Install FFmpeg (e.g. `sudo apt install ffmpeg`) or pass `--ffmpeg-bin /path/to/ffmpeg`.",
    )

    if not blend_path.exists():
        raise FileNotFoundError(f"Source blend file not found: {blend_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Hand manifest not found: {manifest_path}")
    if not trajectory_path.exists():
        raise FileNotFoundError(f"Trajectory JSON not found: {trajectory_path}")

    width, height = parse_resolution(resolution)
    traj_doc = json.loads(trajectory_path.read_text(encoding="utf-8"))
    raw_frames = traj_doc.get("frames") if isinstance(traj_doc, dict) else traj_doc
    if not isinstance(raw_frames, list) or not raw_frames:
        raise ValueError(f"Trajectory '{trajectory_path}' contains no frames.")

    measure_map = None
    if start_measure is not None or end_measure is not None:
        measure_map = load_measure_map(measure_map_path, traj_doc if isinstance(traj_doc, dict) else {})

    t_start, t_end = resolve_time_window(
        raw_frames,
        start_sec=start_sec,
        end_sec=end_sec,
        start_measure=start_measure,
        end_measure=end_measure,
        measure_map=measure_map,
    )
    sampled_frames = resample_trajectory(raw_frames, t_start, t_end, fps)

    def _run_with_dir(work_frames_dir: Path) -> dict[str, Any]:
        work_frames_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", prefix="render_job_", delete=False, encoding="utf-8"
        ) as cfg_file:
            cfg_path = Path(cfg_file.name)
            job_cfg: dict[str, Any] = {
                "manifestPath": str(manifest_path.resolve()),
                "framesDir": str(work_frames_dir.resolve()),
                "fps": int(fps),
                "engine": engine,
                "camera": camera,
                "width": width,
                "height": height,
                "samples": int(samples),
                "frames": sampled_frames,
            }
            if pose_diagnostics_path is not None:
                job_cfg["poseDiagnosticsPath"] = str(pose_diagnostics_path.resolve())
            json.dump(job_cfg, cfg_file)

        try:
            cmd = [
                blender_exe,
                "--background",
                str(blend_path.resolve()),
                "--python-exit-code",
                "1",
                "--python",
                str(RENDER_SCRIPT_PATH.resolve()),
                "--",
                "--config",
                str(cfg_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout).strip()
                raise RuntimeError(f"Blender render failed (exit {proc.returncode}):\n{detail}")

            encode_frames_to_mp4(work_frames_dir, output_path, fps, ffmpeg_exe)
        finally:
            cfg_path.unlink(missing_ok=True)

        return {
            "outputPath": str(output_path),
            "frameCount": len(sampled_frames),
            "fps": fps,
            "startSec": t_start,
            "endSec": t_end,
            "engine": engine,
            "camera": camera,
            "resolution": f"{width}x{height}",
        }

    if frames_dir is not None or keep_frames:
        target_dir = frames_dir if frames_dir is not None else output_path.parent / f"{output_path.stem}_frames"
        return _run_with_dir(target_dir)

    with tempfile.TemporaryDirectory(prefix="hand_video_frames_") as tmpdir:
        return _run_with_dir(Path(tmpdir))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="export_video",
        description="Render HD dual-hand + 88-key piano demonstration videos from MuJoCo trajectories via headless Blender.",
    )
    parser.add_argument("--trajectory", required=True, type=Path, help="Input HandSimResponse trajectory JSON.")
    parser.add_argument("--output", required=True, type=Path, help="Output MP4 video file path.")
    parser.add_argument("--start-sec", type=float, default=None, help="Optional slice start time in seconds.")
    parser.add_argument("--end-sec", type=float, default=None, help="Optional slice end time in seconds.")
    parser.add_argument("--start-measure", type=int, default=None, help="Optional start measure index.")
    parser.add_argument("--end-measure", type=int, default=None, help="Optional end measure index.")
    parser.add_argument("--measure-map", type=Path, default=None, help="Optional JSON mapping measure indices to [startSec, endSec].")
    parser.add_argument("--fps", type=int, default=30, help="Output video frame rate (default: 30).")
    parser.add_argument("--engine", choices=("eevee", "cycles"), default="cycles", help="Blender render engine (default: cycles).")
    parser.add_argument("--camera", choices=("top-down", "angled"), default="top-down", help="Camera preset (default: top-down).")
    parser.add_argument("--resolution", default="1920x1080", help="Output resolution WIDTHxHEIGHT (default: 1920x1080).")
    parser.add_argument("--samples", type=int, default=16, help="Render samples per frame (default: 16).")
    parser.add_argument("--blender-bin", default=None, help="Path to Blender binary (or set BLENDER_BIN).")
    parser.add_argument("--ffmpeg-bin", default=None, help="Path to FFmpeg binary (or set FFMPEG_BIN).")
    parser.add_argument("--blend", type=Path, default=DEFAULT_BLEND_PATH, help="Read-only source .blend path.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH, help="Path to hand-manifest.json.")
    parser.add_argument("--frames-dir", type=Path, default=None, help="Optional directory to keep rendered PNG frames.")
    parser.add_argument("--keep-frames", action="store_true", help="Preserve rendered PNG frames beside output video.")
    parser.add_argument("--pose-diagnostics", type=Path, default=None, help="Optional JSON output for evaluated Blender bone/key pose checks.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        summary = export_video(
            trajectory_path=args.trajectory,
            output_path=args.output,
            start_sec=args.start_sec,
            end_sec=args.end_sec,
            start_measure=args.start_measure,
            end_measure=args.end_measure,
            measure_map_path=args.measure_map,
            fps=args.fps,
            engine=args.engine,
            camera=args.camera,
            resolution=args.resolution,
            samples=args.samples,
            blender_bin=args.blender_bin,
            ffmpeg_bin=args.ffmpeg_bin,
            blend_path=args.blend,
            manifest_path=args.manifest,
            frames_dir=args.frames_dir,
            keep_frames=args.keep_frames,
            pose_diagnostics_path=args.pose_diagnostics,
        )
    except (MissingToolError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
