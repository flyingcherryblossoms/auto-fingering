"""Headless Blender keyframing and rendering script for MuJoCo hand trajectories.

Invoked by `services/hand_physics/cli/export_video.py`:
    blender --background assets/hands/m-hand.blend --python services/hand_physics/blender_tools/render_video.py -- --config <job.json>

Opens `m-hand.blend` strictly read-only, keyframes all 28 DOFs per hand from
`HandSimFrame.hands.{LH,RH}.jointAngles` using `hand-manifest.json` axes,
keyframes all 88 `PianoKeys88` hinges from `keyDepthsMm`, configures dual-color
translucent materials and top-down or 3/4 angled camera, and renders PNG frames.
"""

from __future__ import annotations

import glob
import json
import math
import sys
from pathlib import Path

# Attach .venv-physics site-packages if numpy is missing in system Blender Python.
try:
    import numpy  # noqa: F401
except ModuleNotFoundError:
    _repo = Path(__file__).resolve().parents[3]
    for _site in sorted(glob.glob(str(_repo / ".venv-physics" / "lib" / "python*" / "site-packages"))):
        if _site not in sys.path:
            sys.path.append(_site)

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

MIN_MIDI = 21
MAX_MIDI = 108


def compute_pose_bone_trs(
    bone_manifest: dict,
    joint_angles: list[float],
) -> tuple[Vector, Quaternion]:
    """Compute Blender PoseBone `(location, rotation_quaternion)` from 28-DOF `jointAngles`.

    `jointAngles[0..2]` (`wrist_tx`, `wrist_ty`, `wrist_tz`) are in millimetres per
    `src/handSim/protocol.ts`; rotational DOFs `3..27` are in radians.
    """
    loc = Vector((0.0, 0.0, 0.0))
    quat = Quaternion((1.0, 0.0, 0.0, 0.0))
    for dof in sorted(bone_manifest["dofs"], key=lambda d: int(d["composeOrder"])):
        idx = int(dof["index"])
        val = float(joint_angles[idx])
        axis = Vector(dof["mjcfAxisLocal"]).normalized()
        if dof["kind"] == "translation":
            val_m = val / 1000.0
            delta_m = val_m - float(dof["refValueM"])
            loc = loc + axis * delta_m
        else:
            quat = quat @ Quaternion(axis, val)
    return loc, quat.normalized()


def compute_key_hinge_angle_rad(depth_mm: float, lever_m: float, travel_m: float) -> float:
    """Convert linear key-front depression (mm) to Blender key hinge +X rotation (rad)."""
    clamped_m = max(0.0, min(float(travel_m), float(depth_mm) / 1000.0))
    ratio = max(0.0, min(1.0, clamped_m / float(lever_m)))
    return math.asin(ratio)


def _setup_translucent_hand_material(mesh_obj: bpy.types.Object, rgba: tuple[float, float, float], opacity: float = 0.58) -> None:
    if not mesh_obj.data.materials:
        return
    mat = mesh_obj.data.materials[0]
    mat.use_nodes = True
    mat.use_backface_culling = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (rgba[0], rgba[1], rgba[2], 1.0)
    bsdf.inputs["Roughness"].default_value = 0.42
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.35

    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "Color"

    mult = nt.nodes.new("ShaderNodeMath")
    mult.operation = "MULTIPLY"
    mult.inputs[1].default_value = opacity

    mix_trans = nt.nodes.new("ShaderNodeMixShader")
    mix_cull = nt.nodes.new("ShaderNodeMixShader")

    nt.links.new(attr.outputs["Alpha"], mult.inputs[0])
    nt.links.new(mult.outputs["Value"], mix_trans.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix_trans.inputs[1])
    nt.links.new(bsdf.outputs["BSDF"], mix_trans.inputs[2])

    # Cull internal backfaces in Cycles so translucent fingers/palm never show inner overlap artifacts
    nt.links.new(geom.outputs["Backfacing"], mix_cull.inputs["Fac"])
    nt.links.new(mix_trans.outputs["Shader"], mix_cull.inputs[1])
    nt.links.new(transp.outputs["BSDF"], mix_cull.inputs[2])
    nt.links.new(mix_cull.outputs["Shader"], out.inputs["Surface"])
    mat.blend_method = "BLEND"


def _setup_lighting_and_backdrop(scene: bpy.types.Scene) -> None:
    # Subtle studio backdrop beneath keybed
    bpy.ops.mesh.primitive_plane_add(size=3.0, location=(0.611, -0.22, -0.044))
    bg_plane = bpy.context.active_object
    bg_plane.name = "StudioBackdrop"
    bg_mat = bpy.data.materials.new("StudioBackdropMat")
    bg_mat.use_nodes = True
    bg_bsdf = bg_mat.node_tree.nodes.get("Principled BSDF")
    bg_bsdf.inputs["Base Color"].default_value = (0.89, 0.91, 0.93, 1.0)
    bg_bsdf.inputs["Roughness"].default_value = 0.85
    bg_plane.data.materials.append(bg_mat)

    # World ambient light
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg_node = world.node_tree.nodes.get("Background")
    if bg_node:
        bg_node.inputs[0].default_value = (0.95, 0.96, 0.98, 1.0)
        bg_node.inputs[1].default_value = 0.75

    # Key directional sun light + soft overhead fill
    sun_data = bpy.data.lights.new("StudioKeySun", type="SUN")
    sun_data.energy = 2.8
    sun_obj = bpy.data.objects.new("StudioKeySun", sun_data)
    scene.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (0.38, 0.25, 0.22)

    fill_data = bpy.data.lights.new("StudioFillArea", type="AREA")
    fill_data.energy = 22.0
    fill_data.size = 1.4
    fill_obj = bpy.data.objects.new("StudioFillArea", fill_data)
    scene.collection.objects.link(fill_obj)
    fill_obj.location = (0.611, -0.35, 0.75)
    fill_obj.rotation_euler = (0.25, 0.0, 0.0)


def _setup_camera(scene: bpy.types.Scene, camera_preset: str, frames: list[dict]) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new("RenderCam")
    cam_obj = bpy.data.objects.new("RenderCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    if camera_preset == "top-down":
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = 1.26
        cam_obj.location = (0.611, -0.145, 0.80)
        cam_obj.rotation_euler = (0.0, 0.0, 0.0)
    elif camera_preset == "angled":
        # Compute mean active wrist X to frame the performed register cleanly
        xs: list[float] = []
        for fr in frames:
            for h in ("LH", "RH"):
                hs = fr["hands"][h]
                if not hs.get("hidden", False):
                    xs.append(float(hs["wristMm"][0]) / 1000.0)
        focus_x = sum(xs) / len(xs) if xs else 0.55
        focus_x = max(0.22, min(1.00, focus_x))
        target = Vector((focus_x, -0.10, 0.015))
        cam_data.type = "PERSP"
        cam_data.lens = 42.0
        cam_obj.location = (min(1.25, focus_x + 0.24), -0.52, 0.27)
        cam_obj.rotation_euler = (target - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
    else:
        raise ValueError(f"Unsupported camera preset: {camera_preset}")

    return cam_obj


def _apply_frame_pose(
    frame_data: dict,
    manifest: dict,
    key_meta: dict[int, tuple[bpy.types.Object, float, float]],
    keyframe_idx: int | None = None,
) -> None:
    """Apply a single `HandSimFrame` onto armatures and 88 keys (optionally inserting keyframes)."""
    for hand_key in ("LH", "RH"):
        arm_obj = bpy.data.objects[f"{hand_key}_Armature"]
        mesh_obj = bpy.data.objects[f"{hand_key}_Mesh"]
        h_state = frame_data["hands"][hand_key]
        joints = h_state["jointAngles"]
        is_hidden = bool(h_state.get("hidden", False))

        mesh_obj.hide_render = is_hidden
        if keyframe_idx is not None:
            mesh_obj.keyframe_insert(data_path="hide_render", frame=keyframe_idx)

        h_man = manifest["hands"][hand_key]
        for bname, b_man in h_man["bones"].items():
            pb = arm_obj.pose.bones[bname]
            pb.rotation_mode = "QUATERNION"
            loc, quat = compute_pose_bone_trs(b_man, joints)
            pb.location = loc
            pb.rotation_quaternion = quat
            if keyframe_idx is not None:
                pb.keyframe_insert(data_path="location", frame=keyframe_idx)
                pb.keyframe_insert(data_path="rotation_quaternion", frame=keyframe_idx)

    depths = frame_data["keyDepthsMm"]
    for midi in range(MIN_MIDI, MAX_MIDI + 1):
        k_obj, lever_m, travel_m = key_meta[midi]
        angle = compute_key_hinge_angle_rad(float(depths[midi - MIN_MIDI]), lever_m, travel_m)
        k_obj.rotation_mode = "XYZ"
        k_obj.rotation_euler = Euler((angle, 0.0, 0.0), "XYZ")
        if keyframe_idx is not None:
            k_obj.keyframe_insert(data_path="rotation_euler", frame=keyframe_idx)


def _set_linear_fcurves(arm_obj: bpy.types.Object) -> None:
    if arm_obj.animation_data and arm_obj.animation_data.action:
        for fc in arm_obj.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"


def _evaluate_pose_diagnostics(
    manifest: dict,
    sample_frames: list[tuple[int, dict]],
    key_meta: dict[int, tuple[bpy.types.Object, float, float]],
) -> list[dict]:
    """Evaluate Blender world bone/site coordinates and key angles at selected frames."""
    scene = bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()
    results: list[dict] = []
    for frame_num, fr in sample_frames:
        scene.frame_set(frame_num)
        depsgraph.update()
        entry: dict = {"frame": frame_num, "timeSec": fr["timeSec"], "hands": {}, "keyAnglesRad": {}}
        for hand_key in ("LH", "RH"):
            arm_obj = bpy.data.objects[f"{hand_key}_Armature"]
            arm_eval = arm_obj.evaluated_get(depsgraph)
            h_man = manifest["hands"][hand_key]
            bones_world = {}
            for bname in h_man["bones"]:
                pb = arm_eval.pose.bones[bname]
                world_mat = arm_eval.matrix_world @ pb.matrix
                p = world_mat.translation
                bones_world[bname] = [float(p.x), float(p.y), float(p.z)]
            tips_world = {}
            for f_str, sdata in h_man["sites"]["tip"].items():
                pb = arm_eval.pose.bones[sdata["bone"]]
                world_mat = arm_eval.matrix_world @ pb.matrix
                p = world_mat @ Vector(sdata["localPosBoneM"])
                tips_world[f_str] = [float(p.x), float(p.y), float(p.z)]
            entry["hands"][hand_key] = {"bonesWorldM": bones_world, "tipsWorldM": tips_world}
        for midi in range(MIN_MIDI, MAX_MIDI + 1):
            k_obj, _, _ = key_meta[midi]
            k_eval = k_obj.evaluated_get(depsgraph)
            entry["keyAnglesRad"][str(midi)] = float(k_eval.rotation_euler[0])
        results.append(entry)
    return results


def run_render_job(config_path: Path) -> None:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    manifest = json.loads(Path(cfg["manifestPath"]).read_text(encoding="utf-8"))
    frames = cfg["frames"]
    if not frames:
        raise RuntimeError("No trajectory frames supplied to render_video.py")

    scene = bpy.context.scene
    scene.render.fps = int(cfg["fps"])
    scene.render.resolution_x = int(cfg["width"])
    scene.render.resolution_y = int(cfg["height"])
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"

    engine = cfg["engine"]
    if engine == "cycles":
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = int(cfg["samples"])
        scene.cycles.use_denoising = False
        scene.cycles.transparent_max_bounces = 12
    elif engine == "eevee":
        scene.render.engine = "BLENDER_EEVEE"
        scene.eevee.taa_render_samples = int(cfg["samples"])
    else:
        raise ValueError(f"Unsupported engine: {engine}")

    _setup_translucent_hand_material(bpy.data.objects["LH_Mesh"], (0.3176, 0.2706, 0.7490), opacity=0.62)
    _setup_translucent_hand_material(bpy.data.objects["RH_Mesh"], (0.0000, 0.4667, 0.3961), opacity=0.62)
    _setup_lighting_and_backdrop(scene)
    _setup_camera(scene, cfg["camera"], frames)

    key_meta: dict[int, tuple[bpy.types.Object, float, float]] = {}
    for midi in range(MIN_MIDI, MAX_MIDI + 1):
        k_obj = bpy.data.objects[f"key_{midi}"]
        meta = json.loads(k_obj["key_meta_json"])
        key_meta[midi] = (k_obj, float(meta["lever_m"]), float(meta["travel_m"]))

    for idx, fr in enumerate(frames, start=1):
        _apply_frame_pose(fr, manifest, key_meta, keyframe_idx=idx)

    _set_linear_fcurves(bpy.data.objects["LH_Armature"])
    _set_linear_fcurves(bpy.data.objects["RH_Armature"])
    for midi in range(MIN_MIDI, MAX_MIDI + 1):
        _set_linear_fcurves(key_meta[midi][0])

    scene.frame_start = 1
    scene.frame_end = len(frames)

    # Optional pose evaluation dump for automated verification tests
    diag_path = cfg.get("poseDiagnosticsPath")
    if diag_path:
        sample_indices = sorted({1, max(1, len(frames) // 2), len(frames)})
        sample_pairs = [(i, frames[i - 1]) for i in sample_indices]
        diag = _evaluate_pose_diagnostics(manifest, sample_pairs, key_meta)
        Path(diag_path).write_text(json.dumps(diag, indent=2), encoding="utf-8")

    if cfg.get("skipRender"):
        return

    frames_dir = Path(cfg["framesDir"])
    frames_dir.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(frames_dir / "frame_######")
    try:
        bpy.ops.render.render(animation=True)
    except RuntimeError as exc:
        if engine == "eevee":
            raise RuntimeError(
                "Blender BLENDER_EEVEE failed in headless mode (likely missing OpenGL/EGL display context). "
                "Retry with `--engine cycles` for headless CPU rendering or launch under Xvfb/EGL."
            ) from exc
        raise


def _parse_config_arg(argv: list[str]) -> Path:
    if "--" in argv:
        extra = argv[argv.index("--") + 1 :]
        for i, arg in enumerate(extra):
            if arg == "--config" and i + 1 < len(extra):
                return Path(extra[i + 1]).resolve()
    raise SystemExit("Usage: blender --background m-hand.blend --python render_video.py -- --config <job.json>")


if __name__ == "__main__":
    run_render_job(_parse_config_arg(sys.argv))
