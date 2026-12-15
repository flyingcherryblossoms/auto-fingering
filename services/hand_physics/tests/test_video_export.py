"""Automated unit and headless Blender + FFmpeg smoke tests for the offline video CLI."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from app.protocol import (
    HAND_SIM_MIN_MIDI,
    HAND_SIM_PROTOCOL_VERSION,
    HandSimRequest,
    KeyContactInput,
    compute_key_contacts_hash,
    is_black_key,
)
from app.simulator import MuJoCoHandSimulator
from cli.export_video import (
    DEFAULT_BLEND_PATH,
    DEFAULT_MANIFEST_PATH,
    MissingToolError,
    compute_key_hinge_angle_rad,
    compute_pose_bone_trs_pure,
    load_measure_map,
    main as cli_main,
    resample_trajectory,
    resolve_executable,
    resolve_time_window,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _synthetic_frame(t: float, c4_depth: float = 0.0, wrist_x: float = 650.0) -> dict:
    manifest = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    frames_hands = {}
    for hk in ("LH", "RH"):
        dofs = manifest["hands"][hk]["dofs"]
        angles = [
            (d["refValueM"] * 1000.0 if d["kind"] == "translation" else 0.0)
            for d in dofs
        ]
        if hk == "RH":
            angles[0] = wrist_x
            angles[13] = 0.45  # f2_mcp_flex
            angles[14] = 0.55  # f2_pip_flex
        frames_hands[hk] = {
            "jointAngles": angles,
            "tipPositionsMm": [[0.0, 0.0, 0.0] for _ in range(5)],
            "wristMm": [angles[0], angles[1], angles[2]],
            "hidden": False,
            "timingDeviation": False,
            "unorderedArpeggio": False,
            "reasons": [],
            "maxOverlapMm": 0.0,
        }
    depths = [0.0] * 88
    depths[60 - HAND_SIM_MIN_MIDI] = c4_depth
    return {"timeSec": t, "hands": frames_hands, "keyDepthsMm": depths}


def test_trajectory_time_and_measure_slicing_and_resampling(tmp_path: Path):
    raw_frames = [
        _synthetic_frame(0.0, c4_depth=0.0, wrist_x=600.0),
        _synthetic_frame(0.5, c4_depth=10.0, wrist_x=650.0),
        _synthetic_frame(1.0, c4_depth=0.0, wrist_x=700.0),
    ]
    mmap_path = tmp_path / "measures.json"
    mmap_path.write_text(
        json.dumps([
            {"measureIndex": 0, "startSec": 0.0, "endSec": 0.5},
            {"measureIndex": 1, "startSec": 0.5, "endSec": 1.0},
        ]),
        encoding="utf-8",
    )
    mmap = load_measure_map(mmap_path, {})
    t0, t1 = resolve_time_window(raw_frames, start_measure=0, end_measure=1, measure_map=mmap)
    assert (t0, t1) == pytest.approx((0.0, 1.0))

    t0_m, t1_m = resolve_time_window(raw_frames, start_measure=1, end_measure=1, measure_map=mmap)
    assert (t0_m, t1_m) == pytest.approx((0.5, 1.0))

    # Override measure bounds with explicit --start-sec / --end-sec
    t0_s, t1_s = resolve_time_window(raw_frames, start_sec=0.25, end_sec=0.75)
    assert (t0_s, t1_s) == pytest.approx((0.25, 0.75))

    sampled = resample_trajectory(raw_frames, t0_s, t1_s, fps=10)
    assert len(sampled) == 6
    assert sampled[0]["timeSec"] == pytest.approx(0.25)
    assert sampled[0]["keyDepthsMm"][60 - HAND_SIM_MIN_MIDI] == pytest.approx(5.0)
    assert sampled[0]["hands"]["RH"]["jointAngles"][0] == pytest.approx(625.0)
    # Peak at t=0.5s (index ~2-3 depending on step: 0.25, 0.35, 0.45, 0.55)
    assert sampled[2]["timeSec"] == pytest.approx(0.45)
    assert sampled[2]["keyDepthsMm"][60 - HAND_SIM_MIN_MIDI] == pytest.approx(9.0)


def test_keyframe_pose_math_matches_mujoco_forward_kinematics():
    manifest = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    mjcf_path = REPO_ROOT / "services" / "hand_physics" / "assets" / "piano_hands_m.xml"
    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    data = mujoco.MjData(model)

    # Arbitrary non-zero 28-DOF vector per hand (translations in mm in protocol, m in MJCF)
    q_lh = np.array([
        0.39, 0.20, 0.049, 0.25, 0.20, -0.15, 0.18, 0.26,
        -0.40, 0.48, 0.32, 0.40,
        -0.12, 0.40, 0.75, 0.45,
        0.02, 0.45, 0.80, 0.50,
        0.10, 0.50, 0.85, 0.55,
        0.20, 0.55, 0.90, 0.60,
    ])
    q_rh = np.array([
        0.71, 0.19, 0.051, -0.22, -0.12, 0.18, 0.14, 0.24,
        0.35, 0.55, 0.30, 0.42,
        0.16, 0.36, 0.65, 0.38,
        -0.04, 0.42, 0.76, 0.46,
        0.08, 0.46, 0.82, 0.50,
        0.18, 0.50, 0.88, 0.56,
    ])

    mujoco.mj_resetData(model, data)
    for hk, qv in (("LH", q_lh), ("RH", q_rh)):
        for i, dof in enumerate(manifest["hands"][hk]["dofs"]):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, dof["mjcfJoint"])
            data.qpos[model.jnt_qposadr[jid]] = float(qv[i])
    mujoco.mj_forward(model, data)

    for hk, qv in (("LH", q_lh), ("RH", q_rh)):
        h_man = manifest["hands"][hk]
        protocol_angles = [
            (float(qv[i]) * 1000.0 if d["kind"] == "translation" else float(qv[i]))
            for i, d in enumerate(h_man["dofs"])
        ]

        # Reconstruct Blender PoseBone FK in world Z-up coordinates
        world_mats: dict[str, np.ndarray] = {}
        for bname, binfo in h_man["bones"].items():
            parent = binfo["parent"]
            wpos = np.array(binfo["worldRestPositionM"], dtype=float)
            w, x, y, z = binfo["worldRestQuaternionWXYZ"]
            wrot = Rotation.from_quat([x, y, z, w]).as_matrix()
            m_rest_world = np.eye(4)
            m_rest_world[:3, :3] = wrot
            m_rest_world[:3, 3] = wpos

            if parent is None:
                m_rel_rest = m_rest_world
                m_parent = np.eye(4)
            else:
                pwpos = np.array(h_man["bones"][parent]["worldRestPositionM"], dtype=float)
                pw, px, py, pz = h_man["bones"][parent]["worldRestQuaternionWXYZ"]
                m_p_rest = np.eye(4)
                m_p_rest[:3, :3] = Rotation.from_quat([px, py, pz, pw]).as_matrix()
                m_p_rest[:3, 3] = pwpos
                m_rel_rest = np.linalg.inv(m_p_rest) @ m_rest_world
                m_parent = world_mats[parent]

            loc, qwxyz = compute_pose_bone_trs_pure(binfo, protocol_angles)
            m_pose = np.eye(4)
            m_pose[:3, :3] = Rotation.from_quat([qwxyz[1], qwxyz[2], qwxyz[3], qwxyz[0]]).as_matrix()
            m_pose[:3, 3] = np.array(loc, dtype=float)
            world_mats[bname] = m_parent @ m_rel_rest @ m_pose

            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            err_mm = float(np.linalg.norm(world_mats[bname][:3, 3] - data.xpos[bid]) * 1000.0)
            assert err_mm <= 0.5, f"{bname} FK err={err_mm:.4f} mm"

        for sdata in h_man["sites"]["tip"].values():
            p_tip = (world_mats[sdata["bone"]] @ np.array([*sdata["localPosBoneM"], 1.0]))[:3]
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, sdata["mjcfSite"])
            err_mm = float(np.linalg.norm(p_tip - data.site_xpos[sid]) * 1000.0)
            assert err_mm <= 0.5

    # Verify key hinge angle formula against lever travel
    assert compute_key_hinge_angle_rad(10.0, 0.175, 0.010) == pytest.approx(math.asin(0.010 / 0.175), abs=1e-7)
    assert compute_key_hinge_angle_rad(8.0, 0.135, 0.008) == pytest.approx(math.asin(0.008 / 0.135), abs=1e-7)
    assert compute_key_hinge_angle_rad(-1.0, 0.175, 0.010) == pytest.approx(0.0)


def test_missing_blender_binary_returns_actionable_error_and_nonzero_exit(tmp_path: Path):
    traj = tmp_path / "traj.json"
    traj.write_text(json.dumps({"frames": [_synthetic_frame(0.0)]}), encoding="utf-8")
    out_mp4 = tmp_path / "out.mp4"

    with pytest.raises(MissingToolError) as exc_info:
        resolve_executable("/nonexistent/path/to/blender", "BLENDER_BIN", "blender", "Install Blender.")
    assert "blender" in str(exc_info.value).lower()

    # Run CLI main directly
    exit_code = cli_main([
        "--trajectory", str(traj),
        "--output", str(out_mp4),
        "--blender-bin", "/nonexistent/path/to/blender",
    ])
    assert exit_code != 0
    assert not out_mp4.exists()

    # Run as subprocess module to confirm stderr guidance and zero Python traceback
    env = dict(os.environ)
    env["PATH"] = ""
    env.pop("BLENDER_BIN", None)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "services.hand_physics.cli.export_video",
            "--trajectory",
            str(traj),
            "--output",
            str(out_mp4),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "blender" in proc.stderr.lower()
    assert "--blender-bin" in proc.stderr
    assert "Traceback" not in proc.stderr


def test_headless_cycles_smoke_render_mp4_and_alignment(tmp_path: Path):
    if shutil.which("blender") is None or shutil.which("ffmpeg") is None:
        pytest.skip("Blender or FFmpeg not installed on host")

    blend_sha_before = _sha256_file(DEFAULT_BLEND_PATH)

    # Generate a real 0.4 s MuJoCo C4+E4+G4 chord trajectory
    contacts = [
        KeyContactInput(hand="RH", finger=1, midi=60, startSec=0.08, endSec=0.34),
        KeyContactInput(hand="RH", finger=3, midi=64, startSec=0.08, endSec=0.34),
        KeyContactInput(hand="RH", finger=5, midi=67, startSec=0.08, endSec=0.34),
    ]
    req = HandSimRequest(
        protocolVersion=HAND_SIM_PROTOCOL_VERSION,
        contactsHash=compute_key_contacts_hash(contacts),
        contacts=contacts,
        windowStartSec=0.0,
        windowEndSec=0.40,
        sampleRateHz=20.0,
    )
    sim = MuJoCoHandSimulator()
    resp = sim.simulate(req)
    traj_path = tmp_path / "chord_traj.json"
    traj_path.write_text(resp.model_dump_json(), encoding="utf-8")

    out_mp4 = tmp_path / "chord_smoke.mp4"
    diag_path = tmp_path / "pose_diag.json"
    frames_dir = tmp_path / "frames"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "services.hand_physics.cli.export_video",
            "--trajectory",
            str(traj_path),
            "--output",
            str(out_mp4),
            "--start-sec",
            "0.0",
            "--end-sec",
            "0.40",
            "--fps",
            "10",
            "--engine",
            "cycles",
            "--camera",
            "top-down",
            "--resolution",
            "320x180",
            "--samples",
            "4",
            "--frames-dir",
            str(frames_dir),
            "--pose-diagnostics",
            str(diag_path),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    assert out_mp4.exists() and out_mp4.stat().st_size > 1000
    assert _sha256_file(DEFAULT_BLEND_PATH) == blend_sha_before, "m-hand.blend must remain read-only!"

    # Probe rendered MP4 with ffprobe
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames,r_frame_rate,width,height",
            "-of",
            "json",
            str(out_mp4),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    assert int(stream["nb_read_frames"]) == 5
    assert stream["r_frame_rate"] == "10/1"
    assert int(stream["width"]) == 320
    assert int(stream["height"]) == 180

    # Verify evaluated Blender pose bone & fingertip coordinates and key hinge angles
    # match the resampled input MuJoCo trajectory AND direct MuJoCo mj_forward within <= 0.5 mm!
    manifest = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    mjcf_model = mujoco.MjModel.from_xml_path(
        str(REPO_ROOT / "services" / "hand_physics" / "assets" / "piano_hands_m.xml")
    )
    mjcf_data = mujoco.MjData(mjcf_model)

    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    resampled = resample_trajectory(json.loads(traj_path.read_text())["frames"], 0.0, 0.40, 10)
    max_tip_err_mm = 0.0
    max_key_err_mm = 0.0
    for entry in diag:
        fr_idx = int(entry["frame"]) - 1
        fr = resampled[fr_idx]
        mujoco.mj_resetData(mjcf_model, mjcf_data)
        for hk in ("LH", "RH"):
            angles = fr["hands"][hk]["jointAngles"]
            for i, dof in enumerate(manifest["hands"][hk]["dofs"]):
                jid = mujoco.mj_name2id(mjcf_model, mujoco.mjtObj.mjOBJ_JOINT, dof["mjcfJoint"])
                val = float(angles[i]) / 1000.0 if dof["kind"] == "translation" else float(angles[i])
                mjcf_data.qpos[mjcf_model.jnt_qposadr[jid]] = val
        mujoco.mj_forward(mjcf_model, mjcf_data)

        for hk in ("LH", "RH"):
            for bname, p_bl in entry["hands"][hk]["bonesWorldM"].items():
                bid = mujoco.mj_name2id(mjcf_model, mujoco.mjtObj.mjOBJ_BODY, bname)
                err_bone_mm = float(np.linalg.norm(np.array(p_bl) - mjcf_data.xpos[bid]) * 1000.0)
                assert err_bone_mm <= 0.05, f"Frame {fr_idx} {bname} bone err={err_bone_mm:.4f} mm"
            for f_idx in range(1, 6):
                tip_bl = np.array(entry["hands"][hk]["tipsWorldM"][str(f_idx)], dtype=float)
                sid = mujoco.mj_name2id(
                    mjcf_model, mujoco.mjtObj.mjOBJ_SITE, manifest["hands"][hk]["sites"]["tip"][str(f_idx)]["mjcfSite"]
                )
                err_fk_mm = float(np.linalg.norm(tip_bl - mjcf_data.site_xpos[sid]) * 1000.0)
                max_tip_err_mm = max(max_tip_err_mm, err_fk_mm)
                assert err_fk_mm <= 0.05, f"Frame {fr_idx} {hk} f{f_idx} FK err={err_fk_mm:.4f} mm"

        for midi in (60, 64, 67):
            lever = 0.135 if is_black_key(midi) else 0.175
            depth_bl_mm = lever * math.sin(float(entry["keyAnglesRad"][str(midi)])) * 1000.0
            depth_mj_mm = max(0.0, float(fr["keyDepthsMm"][midi - HAND_SIM_MIN_MIDI]))
            key_err_mm = abs(depth_bl_mm - depth_mj_mm)
            max_key_err_mm = max(max_key_err_mm, key_err_mm)
            assert key_err_mm <= 0.05

    assert max_tip_err_mm <= 0.5
    assert max_key_err_mm <= 0.05
