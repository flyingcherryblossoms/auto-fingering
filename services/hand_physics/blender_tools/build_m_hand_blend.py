"""Procedurally build the Apache-2.0 single-source `assets/hands/m-hand.blend`.

Run headlessly via:
    blender --background --python services/hand_physics/blender_tools/build_m_hand_blend.py

This script builds:
1. Collection `PianoKeys88`: 88 individually articulated key meshes (`key_21`..`key_108`)
   with realistic white-key T/L cutouts and black-key geometry, plus `Fallboard` and
   `Keybed` matching `src/handSim/protocol.ts` and ADR-0006 in 1:1 metric coordinates
   (1 BU = 1 m, Z-up right-handed).
2. Collections `LH` and `RH`: anatomically proportioned standard adult "M" left and
   right hand armatures (19 canonical bones, 28 DOFs per hand) and sculpted smooth
   pure-quad meshes with per-bone skinning weights, UV coordinates, and wrist-fade
   alpha vertex colors (`COLOR_0`), plus embedded single-source physics metadata so
   `export_assets.py` reads strictly from `m-hand.blend`.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector

# ---------------------------------------------------------------------------
# Canonical constants aligned to src/handSim/protocol.ts & src/solver/keyboard.ts
# ---------------------------------------------------------------------------

HAND_SIM_MIN_MIDI = 21
HAND_SIM_MAX_MIDI = 108
HAND_SIM_WHITE_KEY_COUNT = 52
REAL_WHITE_KEY_WIDTH_M = 0.0235
PIANO_WHITE_KEY_W_PX = 24.0
PIANO_BLACK_KEY_H_PX = 100.0
PIANO_KEYS_Y_PX = 20.0
PIANO_KEYBED_BOTTOM_Y_PX = 162.0
PX_TO_M = REAL_WHITE_KEY_WIDTH_M / PIANO_WHITE_KEY_W_PX

FALLBOARD_REAR_Y_M = -PIANO_KEYS_Y_PX * PX_TO_M            # -0.0195833333 m
BLACK_KEY_FRONT_Y_M = -(PIANO_KEYS_Y_PX + PIANO_BLACK_KEY_H_PX) * PX_TO_M  # -0.1175 m
WHITE_KEY_FRONT_Y_M = -PIANO_KEYBED_BOTTOM_Y_PX * PX_TO_M  # -0.158625 m

WHITE_KEY_TOP_Z_M = 0.0
WHITE_KEY_TRAVEL_M = 0.010
WHITE_KEY_LEVER_M = 0.175
WHITE_KEY_HINGE_Y_M = WHITE_KEY_FRONT_Y_M + WHITE_KEY_LEVER_M  # +0.016375 m
WHITE_KEY_THICKNESS_M = 0.012
WHITE_KEY_FRONT_WIDTH_M = 0.0226
WHITE_KEY_REAR_CUT_Y_M = BLACK_KEY_FRONT_Y_M - 0.0006      # -0.1181 m

BLACK_KEY_TOP_Z_M = 0.012
BLACK_KEY_TRAVEL_M = 0.008
BLACK_KEY_LEVER_M = 0.135
BLACK_KEY_HINGE_Y_M = BLACK_KEY_FRONT_Y_M + BLACK_KEY_LEVER_M  # +0.0175 m
BLACK_KEY_THICKNESS_M = 0.012
BLACK_KEY_WIDTH_M = 0.0138
BLACK_TO_WHITE_STEM_GAP_M = 0.00045

BLACK_SEMITONES = frozenset({1, 3, 6, 8, 10})
SEMITONE_TO_KEY_POS = (
    0.5,    # C
    0.928,  # C# / Db
    1.5,    # D
    2.072,  # D# / Eb
    2.5,    # E
    3.5,    # F
    3.916,  # F# / Gb
    4.5,    # G
    5.0,    # G# / Ab
    5.5,    # A
    6.084,  # A# / Bb
    6.5,    # B
)
SEMITONE_TO_WHITE_INDEX = (0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6)

M_HAND_JOINT_NAMES = (
    "wrist_tx",
    "wrist_ty",
    "wrist_tz",
    "forearm_roll",
    "wrist_pitch",
    "wrist_yaw",
    "cmc4_flex",
    "cmc5_flex",
    "f1_cmc_abd",
    "f1_cmc_flex",
    "f1_mcp_flex",
    "f1_ip_flex",
    "f2_mcp_abd",
    "f2_mcp_flex",
    "f2_pip_flex",
    "f2_dip_flex",
    "f3_mcp_abd",
    "f3_mcp_flex",
    "f3_pip_flex",
    "f3_dip_flex",
    "f4_mcp_abd",
    "f4_mcp_flex",
    "f4_pip_flex",
    "f4_dip_flex",
    "f5_mcp_abd",
    "f5_mcp_flex",
    "f5_pip_flex",
    "f5_dip_flex",
)

M_HAND_BONE_SUFFIXES = (
    "forearm",
    "palm",
    "cmc4",
    "cmc5",
    "f1_mc",
    "f1_pp",
    "f1_dp",
    "f2_pp",
    "f2_mp",
    "f2_dp",
    "f3_pp",
    "f3_mp",
    "f3_dp",
    "f4_pp",
    "f4_mp",
    "f4_dp",
    "f5_pp",
    "f5_mp",
    "f5_dp",
)

METACARPAL_1_LENGTH_M = 0.041
BASE_FINGER_LENGTH_M = {
    1: 0.059,
    2: 0.075,
    3: 0.083,
    4: 0.078,
    5: 0.064,
}
PAD_RADIUS_M = {
    1: 0.0080,
    2: 0.0066,
    3: 0.0068,
    4: 0.0064,
    5: 0.0057,
}

# Rest wrist positions in MuJoCo world coordinates (metres, Z-up):
# LH hovers naturally around C3-G3; RH hovers naturally around C4-G4.
REST_WRIST_WORLD_MJ_M = {
    "LH": Vector((0.350, -0.220, 0.055)),
    "RH": Vector((0.650, -0.220, 0.055)),
}

HAND_COLORS_RGBA = {
    "LH": (0.3176, 0.2706, 0.7490, 1.0),  # #5145bf
    "RH": (0.0000, 0.4667, 0.3961, 1.0),  # #007765
}


def is_black_key(midi: int) -> bool:
    return (midi % 12) in BLACK_SEMITONES


def key_pos(midi: int) -> float:
    octave = (midi // 12) - 1
    return octave * 7.0 + SEMITONE_TO_KEY_POS[midi % 12]


def white_key_index(midi: int) -> int:
    octave = (midi // 12) - 1
    return octave * 7 + SEMITONE_TO_WHITE_INDEX[midi % 12]


A0_WHITE_INDEX = white_key_index(HAND_SIM_MIN_MIDI)


def midi_to_white_unit_x(midi: int) -> float:
    val = key_pos(midi) - A0_WHITE_INDEX
    return max(0.35, min(float(HAND_SIM_WHITE_KEY_COUNT) - 0.35, val))


def key_x_m(midi: int) -> float:
    return midi_to_white_unit_x(midi) * REAL_WHITE_KEY_WIDTH_M


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _smoothstep(t: float) -> float:
    x = _clamp(t, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _mix_vec(a: Vector, b: Vector, t: float) -> Vector:
    return a.lerp(b, t)


def _orthonormal_basis(tangent: Vector, up_hint: Vector) -> tuple[Vector, Vector, Vector]:
    """Return orthonormal (side_x, tangent_y, dorsal_z) matching a bone frame."""
    y = tangent.normalized()
    z = up_hint - y * up_hint.dot(y)
    if z.length < 1e-6:
        alt = Vector((1.0, 0.0, 0.0)) if abs(y.x) < 0.9 else Vector((0.0, 0.0, 1.0))
        z = alt - y * alt.dot(y)
    z.normalize()
    x = y.cross(z).normalized()
    z = x.cross(y).normalized()
    return x, y, z


# ---------------------------------------------------------------------------
# Materials & Collections
# ---------------------------------------------------------------------------


def _ensure_collection(name: str, parent: bpy.types.Collection | None = None) -> bpy.types.Collection:
    col = bpy.data.collections.new(name)
    if parent is None:
        bpy.context.scene.collection.children.link(col)
    else:
        parent.children.link(col)
    return col


def _make_material(name: str, rgba: tuple[float, float, float, float], roughness: float, alpha_attr: str | None = None) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = roughness
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.35
    if alpha_attr is not None:
        attr_node = nt.nodes.new("ShaderNodeAttribute")
        attr_node.attribute_name = alpha_attr
        nt.links.new(attr_node.outputs["Alpha"], bsdf.inputs["Alpha"])
        mat.blend_method = "BLEND"
    return mat


# ---------------------------------------------------------------------------
# 88-Key Piano Geometry
# ---------------------------------------------------------------------------


def _white_key_bounds(midi: int) -> dict[str, float]:
    xc = key_x_m(midi)
    half_front = WHITE_KEY_FRONT_WIDTH_M * 0.5
    front_left = xc - half_front
    front_right = xc + half_front

    black_half = BLACK_KEY_WIDTH_M * 0.5
    rear_left = front_left
    rear_right = front_right
    if midi > HAND_SIM_MIN_MIDI and is_black_key(midi - 1):
        rear_left = max(front_left, key_x_m(midi - 1) + black_half + BLACK_TO_WHITE_STEM_GAP_M)
    if midi < HAND_SIM_MAX_MIDI and is_black_key(midi + 1):
        rear_right = min(front_right, key_x_m(midi + 1) - black_half - BLACK_TO_WHITE_STEM_GAP_M)

    return {
        "midi": midi,
        "is_black": 0,
        "key_x_m": xc,
        "front_y_m": WHITE_KEY_FRONT_Y_M,
        "rear_cut_y_m": WHITE_KEY_REAR_CUT_Y_M,
        "hinge_y_m": WHITE_KEY_HINGE_Y_M,
        "hinge_z_m": WHITE_KEY_TOP_Z_M,
        "lever_m": WHITE_KEY_LEVER_M,
        "travel_m": WHITE_KEY_TRAVEL_M,
        "top_z_m": WHITE_KEY_TOP_Z_M,
        "thickness_m": WHITE_KEY_THICKNESS_M,
        "front_left_x_m": front_left,
        "front_right_x_m": front_right,
        "rear_left_x_m": rear_left,
        "rear_right_x_m": rear_right,
    }


def _black_key_bounds(midi: int) -> dict[str, float]:
    xc = key_x_m(midi)
    half_w = BLACK_KEY_WIDTH_M * 0.5
    return {
        "midi": midi,
        "is_black": 1,
        "key_x_m": xc,
        "front_y_m": BLACK_KEY_FRONT_Y_M,
        "hinge_y_m": BLACK_KEY_HINGE_Y_M,
        "hinge_z_m": BLACK_KEY_TOP_Z_M,
        "lever_m": BLACK_KEY_LEVER_M,
        "travel_m": BLACK_KEY_TRAVEL_M,
        "top_z_m": BLACK_KEY_TOP_Z_M,
        "thickness_m": BLACK_KEY_THICKNESS_M,
        "half_width_m": half_w,
    }


def _create_box_mesh(name: str, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> bpy.types.Mesh:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    verts = [
        bm.verts.new((x0, y0, z0)),
        bm.verts.new((x1, y0, z0)),
        bm.verts.new((x1, y1, z0)),
        bm.verts.new((x0, y1, z0)),
        bm.verts.new((x0, y0, z1)),
        bm.verts.new((x1, y0, z1)),
        bm.verts.new((x1, y1, z1)),
        bm.verts.new((x0, y1, z1)),
    ]
    bm.faces.new((verts[0], verts[3], verts[2], verts[1]))
    bm.faces.new((verts[4], verts[5], verts[6], verts[7]))
    bm.faces.new((verts[0], verts[1], verts[5], verts[4]))
    bm.faces.new((verts[1], verts[2], verts[6], verts[5]))
    bm.faces.new((verts[2], verts[3], verts[7], verts[6]))
    bm.faces.new((verts[3], verts[0], verts[4], verts[7]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def _create_white_key_mesh(name: str, b: dict[str, float]) -> bpy.types.Mesh:
    """Create a realistic T/L-shaped white key mesh pivoted in local hinge coordinates."""
    hy = b["hinge_y_m"]
    hz = b["hinge_z_m"]
    fl = b["front_left_x_m"] - b["key_x_m"]
    fr = b["front_right_x_m"] - b["key_x_m"]
    rl = b["rear_left_x_m"] - b["key_x_m"]
    rr = b["rear_right_x_m"] - b["key_x_m"]
    fy = b["front_y_m"] - hy
    cy = b["rear_cut_y_m"] - hy
    ry = 0.0
    z_top = b["top_z_m"] - hz
    z_bot = z_top - b["thickness_m"]

    # Build a clean T/L 2D footprint out of 3 quads (left wing, center strip, right wing)
    # when notches exist, or a single rectangle for unnotched keys (C8), then extrude.
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()

    def make_prism(x0: float, x1: float, y0: float, y1: float) -> None:
        if x1 - x0 < 1e-6 or y1 - y0 < 1e-6:
            return
        v = [
            bm.verts.new((x0, y0, z_bot)),
            bm.verts.new((x1, y0, z_bot)),
            bm.verts.new((x1, y1, z_bot)),
            bm.verts.new((x0, y1, z_bot)),
            bm.verts.new((x0, y0, z_top)),
            bm.verts.new((x1, y0, z_top)),
            bm.verts.new((x1, y1, z_top)),
            bm.verts.new((x0, y1, z_top)),
        ]
        bm.faces.new((v[0], v[3], v[2], v[1]))
        bm.faces.new((v[4], v[5], v[6], v[7]))
        bm.faces.new((v[0], v[1], v[5], v[4]))
        bm.faces.new((v[1], v[2], v[6], v[5]))
        bm.faces.new((v[2], v[3], v[7], v[6]))
        bm.faces.new((v[3], v[0], v[4], v[7]))

    make_prism(fl, fr, fy, cy)
    make_prism(rl, rr, cy, ry)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def _create_black_key_mesh(name: str, b: dict[str, float]) -> bpy.types.Mesh:
    """Create a tapered black key mesh in local hinge coordinates."""
    hy = b["hinge_y_m"]
    hz = b["hinge_z_m"]
    hw_bot = b["half_width_m"]
    hw_top = hw_bot * 0.86
    fy_bot = b["front_y_m"] - hy
    fy_top = fy_bot + 0.005
    ry = 0.0
    z_top = b["top_z_m"] - hz
    z_bot = z_top - b["thickness_m"]

    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    v = [
        bm.verts.new((-hw_bot, fy_bot, z_bot)),
        bm.verts.new((hw_bot, fy_bot, z_bot)),
        bm.verts.new((hw_bot, ry, z_bot)),
        bm.verts.new((-hw_bot, ry, z_bot)),
        bm.verts.new((-hw_top, fy_top, z_top)),
        bm.verts.new((hw_top, fy_top, z_top)),
        bm.verts.new((hw_top, ry, z_top)),
        bm.verts.new((-hw_top, ry, z_top)),
    ]
    bm.faces.new((v[0], v[3], v[2], v[1]))
    bm.faces.new((v[4], v[5], v[6], v[7]))
    bm.faces.new((v[0], v[1], v[5], v[4]))
    bm.faces.new((v[1], v[2], v[6], v[5]))
    bm.faces.new((v[2], v[3], v[7], v[6]))
    bm.faces.new((v[3], v[0], v[4], v[7]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def build_piano_collection() -> bpy.types.Collection:
    col = _ensure_collection("PianoKeys88")
    mat_ivory = _make_material("Piano_Ivory", (0.94, 0.95, 0.95, 1.0), 0.25)
    mat_ebony = _make_material("Piano_Ebony", (0.09, 0.12, 0.13, 1.0), 0.35)
    mat_fallboard = _make_material("Piano_Fallboard", (0.12, 0.18, 0.19, 1.0), 0.45)
    mat_keybed = _make_material("Piano_Keybed", (0.08, 0.10, 0.11, 1.0), 0.65)

    # Fallboard sits cleanly above the black-key tops (z >= +16 mm) and rear of keys (y >= -19.5833 mm).
    fb_bounds = {
        "x0": -0.012,
        "x1": HAND_SIM_WHITE_KEY_COUNT * REAL_WHITE_KEY_WIDTH_M + 0.012,
        "y0": FALLBOARD_REAR_Y_M,
        "y1": 0.060,
        "z0": 0.016,
        "z1": 0.086,
    }
    fb_mesh = _create_box_mesh(
        "Fallboard_Mesh",
        fb_bounds["x0"], fb_bounds["x1"],
        fb_bounds["y0"], fb_bounds["y1"],
        fb_bounds["z0"], fb_bounds["z1"],
    )
    fb_mesh.materials.append(mat_fallboard)
    fb_obj = bpy.data.objects.new("Fallboard", fb_mesh)
    fb_obj["piano_part"] = "fallboard"
    fb_obj["bounds_json"] = json.dumps(fb_bounds)
    col.objects.link(fb_obj)

    # Keybed sits safely below max depressed white key bottom (-0.022 m).
    kb_bounds = {
        "x0": -0.012,
        "x1": HAND_SIM_WHITE_KEY_COUNT * REAL_WHITE_KEY_WIDTH_M + 0.012,
        "y0": -0.165,
        "y1": 0.030,
        "z0": -0.042,
        "z1": -0.025,
    }
    kb_mesh = _create_box_mesh(
        "Keybed_Mesh",
        kb_bounds["x0"], kb_bounds["x1"],
        kb_bounds["y0"], kb_bounds["y1"],
        kb_bounds["z0"], kb_bounds["z1"],
    )
    kb_mesh.materials.append(mat_keybed)
    kb_obj = bpy.data.objects.new("Keybed", kb_mesh)
    kb_obj["piano_part"] = "keybed"
    kb_obj["bounds_json"] = json.dumps(kb_bounds)
    col.objects.link(kb_obj)

    for midi in range(HAND_SIM_MIN_MIDI, HAND_SIM_MAX_MIDI + 1):
        black = is_black_key(midi)
        info = _black_key_bounds(midi) if black else _white_key_bounds(midi)
        kname = f"key_{midi}"
        mesh = _create_black_key_mesh(f"{kname}_Mesh", info) if black else _create_white_key_mesh(f"{kname}_Mesh", info)
        mesh.materials.append(mat_ebony if black else mat_ivory)
        obj = bpy.data.objects.new(kname, mesh)
        obj.location = (info["key_x_m"], info["hinge_y_m"], info["hinge_z_m"])
        obj["piano_part"] = "key"
        obj["key_meta_json"] = json.dumps(info)
        col.objects.link(obj)

    return col


# ---------------------------------------------------------------------------
# Canonical M-Hand Skeleton Specification
# ---------------------------------------------------------------------------


def _rh_skeleton_landmarks_m() -> dict[str, tuple[Vector, Vector, Vector]]:
    """Return {suffix: (head_local_m, tail_local_m, dorsal_up_hint)} relative to RH wrist (0,0,0)."""
    # Thumb metacarpal (41 mm) and phalanges (33.04 + 25.96 = 59 mm)
    cmc1 = Vector((-0.024, 0.024, -0.008))
    mc1_dir = Vector((-0.026, 0.031, -0.006)).normalized()
    mcp1 = cmc1 + mc1_dir * METACARPAL_1_LENGTH_M
    pp1_dir = Vector((-0.012, 0.031, -0.004)).normalized()
    ip1 = mcp1 + pp1_dir * (BASE_FINGER_LENGTH_M[1] * 0.56)
    dp1_dir = Vector((-0.008, 0.025, -0.003)).normalized()
    tip1 = ip1 + dp1_dir * (BASE_FINGER_LENGTH_M[1] * 0.44)
    thumb_up = Vector((-0.72, 0.0, 0.69)).normalized()

    def finger_chain(mcp: Vector, length_m: float) -> tuple[Vector, Vector, Vector, Vector]:
        l_pp = length_m * 0.46
        l_mp = length_m * 0.30
        l_dp = length_m * 0.24
        pip = mcp + Vector((0.0, l_pp, 0.0))
        dip = pip + Vector((0.0, l_mp, 0.0))
        tip = dip + Vector((0.0, l_dp, 0.0))
        return mcp, pip, dip, tip

    mcp2, pip2, dip2, tip2 = finger_chain(Vector((-0.022, 0.074, 0.001)), BASE_FINGER_LENGTH_M[2])
    mcp3, pip3, dip3, tip3 = finger_chain(Vector((-0.001, 0.078, 0.002)), BASE_FINGER_LENGTH_M[3])
    mcp4, pip4, dip4, tip4 = finger_chain(Vector((0.019, 0.074, 0.000)), BASE_FINGER_LENGTH_M[4])
    mcp5, pip5, dip5, tip5 = finger_chain(Vector((0.038, 0.064, -0.004)), BASE_FINGER_LENGTH_M[5])

    cmc4 = Vector((0.009, 0.024, -0.001))
    cmc5 = Vector((0.018, 0.022, -0.003))
    up = Vector((0.0, 0.0, 1.0))

    return {
        "forearm": (Vector((0.0, 0.0, 0.0)), Vector((0.0, -0.180, 0.0)), up),
        "palm": (Vector((0.0, 0.0, 0.0)), mcp3.copy(), up),
        "cmc4": (cmc4, mcp4.copy(), up),
        "cmc5": (cmc5, mcp5.copy(), up),
        "f1_mc": (cmc1, mcp1, thumb_up),
        "f1_pp": (mcp1, ip1, thumb_up),
        "f1_dp": (ip1, tip1, thumb_up),
        "f2_pp": (mcp2, pip2, up),
        "f2_mp": (pip2, dip2, up),
        "f2_dp": (dip2, tip2, up),
        "f3_pp": (mcp3, pip3, up),
        "f3_mp": (pip3, dip3, up),
        "f3_dp": (dip3, tip3, up),
        "f4_pp": (mcp4, pip4, up),
        "f4_mp": (pip4, dip4, up),
        "f4_dp": (dip4, tip4, up),
        "f5_pp": (mcp5, pip5, up),
        "f5_mp": (pip5, dip5, up),
        "f5_dp": (dip5, tip5, up),
    }


BONE_PARENTS = {
    "forearm": None,
    "palm": "forearm",
    "cmc4": "palm",
    "cmc5": "palm",
    "f1_mc": "palm",
    "f1_pp": "f1_mc",
    "f1_dp": "f1_pp",
    "f2_pp": "palm",
    "f2_mp": "f2_pp",
    "f2_dp": "f2_mp",
    "f3_pp": "palm",
    "f3_mp": "f3_pp",
    "f3_dp": "f3_mp",
    "f4_pp": "cmc4",
    "f4_mp": "f4_pp",
    "f4_dp": "f4_mp",
    "f5_pp": "cmc5",
    "f5_mp": "f5_pp",
    "f5_dp": "f5_mp",
}


def _hand_landmarks_world(hand: str) -> dict[str, tuple[Vector, Vector, Vector]]:
    """Return world-space (head, tail, dorsal_up) for LH or RH."""
    sign_x = 1.0 if hand == "RH" else -1.0
    wrist = REST_WRIST_WORLD_MJ_M[hand]
    rh = _rh_skeleton_landmarks_m()
    out: dict[str, tuple[Vector, Vector, Vector]] = {}
    for suffix, (h, t, u) in rh.items():
        hw = wrist + Vector((h.x * sign_x, h.y, h.z))
        tw = wrist + Vector((t.x * sign_x, t.y, t.z))
        uw = Vector((u.x * sign_x, u.y, u.z)).normalized()
        out[suffix] = (hw, tw, uw)
    return out


def _hand_dof_specs(hand: str, landmarks: dict[str, tuple[Vector, Vector, Vector]]) -> list[dict]:
    """Build exact canonical 28-DOF specifications in M_HAND_JOINT_NAMES order."""
    sign_x = 1.0 if hand == "RH" else -1.0
    prefix = "lh" if hand == "LH" else "rh"
    wrist = REST_WRIST_WORLD_MJ_M[hand]

    # Thumb anatomical flexion axis in world space:
    # By BAC-CAB identity, (u x y_b) x y_b = -u (palmarly inward toward pinky & downward -Z)
    # for both RH and LH once `u` and `y_b` are already mirrored.
    def thumb_flex_axis(bone_suffix: str) -> Vector:
        h, t, u = landmarks[bone_suffix]
        y_b = (t - h).normalized()
        return u.cross(y_b).normalized()

    # Palmar arch diagonal hinge axes so positive cmc4/cmc5 flex cups ulnar side downward (-Z) & inward
    cmc4_axis = Vector((-0.94, 0.0, 0.34 * sign_x)).normalized()
    cmc5_axis = Vector((-0.92, 0.0, 0.39 * sign_x)).normalized()

    # Abduction axes: positive = outward/ulnar for fingers 2..5; positive = radial outward for thumb
    abd_finger_axis = Vector((0.0, 0.0, -sign_x))
    abd_thumb_axis = Vector((0.0, 0.0, sign_x))

    # Note: for forearm_roll, + = pronation (thumb side downward);
    # for wrist_yaw, + = ulnar deviation (toward pinky);
    # for wrist_pitch, + = palmar flexion (fingers downward -Z, axis -X).
    roll_axis = Vector((0.0, -sign_x, 0.0))
    yaw_axis = Vector((0.0, 0.0, -sign_x))

    specs = [
        {
            "index": 0, "name": "wrist_tx", "bone": f"{prefix}_forearm", "kind": "translation",
            "world_axis": [1.0, 0.0, 0.0], "ref_value_m": float(wrist.x),
            "range": [-0.20, 1.45], "damping": 6.5, "armature": 0.025, "forcerange": [-120.0, 120.0],
            "pd_kp": 260.0, "pd_kd": 32.0,
        },
        {
            "index": 1, "name": "wrist_ty", "bone": f"{prefix}_forearm", "kind": "translation",
            "world_axis": [0.0, -1.0, 0.0], "ref_value_m": float(-wrist.y),
            "range": [-0.10, 0.45], "damping": 6.5, "armature": 0.025, "forcerange": [-120.0, 120.0],
            "pd_kp": 260.0, "pd_kd": 32.0,
        },
        {
            "index": 2, "name": "wrist_tz", "bone": f"{prefix}_forearm", "kind": "translation",
            "world_axis": [0.0, 0.0, 1.0], "ref_value_m": float(wrist.z),
            "range": [-0.015, 0.28], "damping": 6.5, "armature": 0.025, "forcerange": [-120.0, 120.0],
            "pd_kp": 280.0, "pd_kd": 34.0,
        },
        {
            "index": 3, "name": "forearm_roll", "bone": f"{prefix}_forearm", "kind": "rotation",
            "world_axis": list(roll_axis), "ref_value_m": 0.0,
            "range": [-1.20, 1.20], "damping": 0.25, "armature": 0.004, "forcerange": [-10.0, 10.0],
            "pd_kp": 28.0, "pd_kd": 2.4,
        },
        {
            "index": 4, "name": "wrist_pitch", "bone": f"{prefix}_palm", "kind": "rotation",
            "world_axis": [-1.0, 0.0, 0.0], "ref_value_m": 0.0,
            "range": [-0.85, 0.95], "damping": 0.18, "armature": 0.0025, "forcerange": [-8.0, 8.0],
            "pd_kp": 24.0, "pd_kd": 2.0,
        },
        {
            "index": 5, "name": "wrist_yaw", "bone": f"{prefix}_palm", "kind": "rotation",
            "world_axis": list(yaw_axis), "ref_value_m": 0.0,
            "range": [-0.65, 0.65], "damping": 0.18, "armature": 0.0025, "forcerange": [-8.0, 8.0],
            "pd_kp": 24.0, "pd_kd": 2.0,
        },
        {
            "index": 6, "name": "cmc4_flex", "bone": f"{prefix}_cmc4", "kind": "rotation",
            "world_axis": list(cmc4_axis), "ref_value_m": 0.0,
            "range": [-0.08, 0.42], "damping": 0.06, "armature": 0.0012, "forcerange": [-3.0, 3.0],
            "pd_kp": 10.0, "pd_kd": 0.8,
        },
        {
            "index": 7, "name": "cmc5_flex", "bone": f"{prefix}_cmc5", "kind": "rotation",
            "world_axis": list(cmc5_axis), "ref_value_m": 0.0,
            "range": [-0.08, 0.55], "damping": 0.06, "armature": 0.0012, "forcerange": [-3.0, 3.0],
            "pd_kp": 10.0, "pd_kd": 0.8,
        },
        {
            "index": 8, "name": "f1_cmc_abd", "bone": f"{prefix}_f1_mc", "kind": "rotation",
            "world_axis": list(abd_thumb_axis), "ref_value_m": 0.0,
            "range": [-1.15, 0.95], "damping": 0.05, "armature": 0.0010, "forcerange": [-3.5, 3.5],
            "pd_kp": 11.0, "pd_kd": 0.9,
        },
        {
            "index": 9, "name": "f1_cmc_flex", "bone": f"{prefix}_f1_mc", "kind": "rotation",
            "world_axis": list(thumb_flex_axis("f1_mc")), "ref_value_m": 0.0,
            "range": [-0.65, 1.15], "damping": 0.05, "armature": 0.0010, "forcerange": [-3.5, 3.5],
            "pd_kp": 11.0, "pd_kd": 0.9,
        },
        {
            "index": 10, "name": "f1_mcp_flex", "bone": f"{prefix}_f1_pp", "kind": "rotation",
            "world_axis": list(thumb_flex_axis("f1_pp")), "ref_value_m": 0.0,
            "range": [-0.25, 1.30], "damping": 0.035, "armature": 0.0006, "forcerange": [-2.2, 2.2],
            "pd_kp": 8.0, "pd_kd": 0.6,
        },
        {
            "index": 11, "name": "f1_ip_flex", "bone": f"{prefix}_f1_dp", "kind": "rotation",
            "world_axis": list(thumb_flex_axis("f1_dp")), "ref_value_m": 0.0,
            "range": [-0.20, 1.45], "damping": 0.025, "armature": 0.0004, "forcerange": [-1.6, 1.6],
            "pd_kp": 6.0, "pd_kd": 0.45,
        },
    ]

    idx = 12
    for f in (2, 3, 4, 5):
        abd_range = [-0.55, 0.55] if f in (3, 4) else [-0.65, 0.65]
        specs.extend([
            {
                "index": idx, "name": f"f{f}_mcp_abd", "bone": f"{prefix}_f{f}_pp", "kind": "rotation",
                "world_axis": list(abd_finger_axis), "ref_value_m": 0.0,
                "range": abd_range, "damping": 0.035, "armature": 0.0007, "forcerange": [-2.2, 2.2],
                "pd_kp": 8.5, "pd_kd": 0.65,
            },
            {
                "index": idx + 1, "name": f"f{f}_mcp_flex", "bone": f"{prefix}_f{f}_pp", "kind": "rotation",
                "world_axis": [-1.0, 0.0, 0.0], "ref_value_m": 0.0,
                "range": [-0.55, 1.60], "damping": 0.035, "armature": 0.0007, "forcerange": [-2.4, 2.4],
                "pd_kp": 9.0, "pd_kd": 0.70,
            },
            {
                "index": idx + 2, "name": f"f{f}_pip_flex", "bone": f"{prefix}_f{f}_mp", "kind": "rotation",
                "world_axis": [-1.0, 0.0, 0.0], "ref_value_m": 0.0,
                "range": [0.0, 1.92], "damping": 0.025, "armature": 0.0005, "forcerange": [-1.8, 1.8],
                "pd_kp": 7.0, "pd_kd": 0.50,
            },
            {
                "index": idx + 3, "name": f"f{f}_dip_flex", "bone": f"{prefix}_f{f}_dp", "kind": "rotation",
                "world_axis": [-1.0, 0.0, 0.0], "ref_value_m": 0.0,
                "range": [-0.10, 1.45], "damping": 0.018, "armature": 0.00035, "forcerange": [-1.2, 1.2],
                "pd_kp": 5.0, "pd_kd": 0.35,
            },
        ])
        idx += 4

    assert tuple(s["name"] for s in specs) == M_HAND_JOINT_NAMES
    return specs


def _hand_colliders_and_masses(hand: str, landmarks: dict[str, tuple[Vector, Vector, Vector]]) -> dict[str, dict]:
    """Return per-bone capsule collider specs (world rest endpoints) and masses."""
    prefix = "lh" if hand == "LH" else "rh"
    sign_x = 1.0 if hand == "RH" else -1.0
    wrist = REST_WRIST_WORLD_MJ_M[hand]

    # Collision bitmasks:
    # 1: LH fingers, 2: RH fingers, 4: keys, 8: fallboard/keybed,
    # 16: LH palm/forearm/cmc4/cmc5/f1_mc, 32: RH palm/forearm/cmc4/cmc5/f1_mc.
    if hand == "LH":
        finger_ct, finger_ca = 1, 15    # 1|2|4|8
        palm_ct, palm_ca = 16, 46       # 2|4|8|32
    else:
        finger_ct, finger_ca = 2, 15    # 1|2|4|8
        palm_ct, palm_ca = 32, 29       # 1|4|8|16

    def pt_w(x: float, y: float, z: float) -> list[float]:
        return [float(wrist.x + x * sign_x), float(wrist.y + y), float(wrist.z + z)]

    colliders: dict[str, dict] = {
        f"{prefix}_forearm": {
            "mass": 0.42,
            "contype": palm_ct,
            "conaffinity": palm_ca,
            "capsules": [
                {"from": pt_w(0.0, -0.160, 0.0), "to": pt_w(0.0, -0.020, 0.0), "radius": 0.0165},
            ],
        },
        f"{prefix}_palm": {
            "mass": 0.24,
            "contype": palm_ct,
            "conaffinity": palm_ca,
            "capsules": [
                # Central & radial metacarpal capsules kept slightly proximal of MCPs so fingers move freely
                {"from": pt_w(-0.014, 0.015, -0.001), "to": pt_w(-0.019, 0.060, 0.000), "radius": 0.0095},
                {"from": pt_w(0.000, 0.014, 0.000), "to": pt_w(-0.001, 0.064, 0.001), "radius": 0.0100},
            ],
        },
        f"{prefix}_cmc4": {
            "mass": 0.032,
            "contype": palm_ct,
            "conaffinity": palm_ca,
            "capsules": [
                {"from": pt_w(0.010, 0.026, -0.001), "to": pt_w(0.018, 0.062, 0.000), "radius": 0.0078},
            ],
        },
        f"{prefix}_cmc5": {
            "mass": 0.028,
            "contype": palm_ct,
            "conaffinity": palm_ca,
            "capsules": [
                {"from": pt_w(0.020, 0.025, -0.003), "to": pt_w(0.035, 0.055, -0.004), "radius": 0.0072},
            ],
        },
    }

    # Thumb metacarpal + phalanges
    h_mc, t_mc, _ = landmarks["f1_mc"]
    colliders[f"{prefix}_f1_mc"] = {
        "mass": 0.026,
        "contype": palm_ct,
        "conaffinity": palm_ca,
        "capsules": [{"from": list(h_mc), "to": list(t_mc), "radius": 0.0092}],
    }
    h_1p, t_1p, _ = landmarks["f1_pp"]
    colliders[f"{prefix}_f1_pp"] = {
        "mass": 0.016,
        "contype": finger_ct,
        "conaffinity": finger_ca,
        "capsules": [{"from": list(h_1p), "to": list(t_1p), "radius": 0.0085}],
    }
    h_1d, t_1d, _ = landmarks["f1_dp"]
    colliders[f"{prefix}_f1_dp"] = {
        "mass": 0.012,
        "contype": finger_ct,
        "conaffinity": finger_ca,
        "capsules": [{"from": list(h_1d), "to": list(t_1d), "radius": PAD_RADIUS_M[1]}],
    }

    # Fingers 2..5 phalanges
    for f in (2, 3, 4, 5):
        r_tip = PAD_RADIUS_M[f]
        r_mp = r_tip * 1.07
        r_pp = r_tip * 1.13
        for seg, mass, r in (("pp", 0.014, r_pp), ("mp", 0.010, r_mp), ("dp", 0.008, r_tip)):
            h, t, _ = landmarks[f"f{f}_{seg}"]
            # Slightly inset capsule start from joint center on pp to leave MCP clearance
            p0 = h.lerp(t, 0.12 if seg == "pp" else 0.05)
            colliders[f"{prefix}_f{f}_{seg}"] = {
                "mass": mass,
                "contype": finger_ct,
                "conaffinity": finger_ca,
                "capsules": [{"from": list(p0), "to": list(t), "radius": r}],
            }

    return colliders


# ---------------------------------------------------------------------------
# Armature Construction
# ---------------------------------------------------------------------------


def _build_armature(hand: str, col: bpy.types.Collection) -> tuple[bpy.types.Object, dict]:
    prefix = "lh" if hand == "LH" else "rh"
    landmarks = _hand_landmarks_world(hand)
    dof_specs = _hand_dof_specs(hand, landmarks)
    colliders = _hand_colliders_and_masses(hand, landmarks)

    arm_data = bpy.data.armatures.new(f"{hand}_ArmatureData")
    arm_data.display_type = "STICK"
    arm_obj = bpy.data.objects.new(f"{hand}_Armature", arm_data)
    col.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    edit_bones: dict[str, bpy.types.EditBone] = {}
    for suffix in M_HAND_BONE_SUFFIXES:
        bname = f"{prefix}_{suffix}"
        eb = arm_data.edit_bones.new(bname)
        head, tail, up = landmarks[suffix]
        eb.head = head
        eb.tail = tail
        eb.align_roll(up)
        parent_suffix = BONE_PARENTS[suffix]
        if parent_suffix is not None:
            eb.parent = edit_bones[parent_suffix]
            eb.use_connect = False
        edit_bones[suffix] = eb

    bpy.ops.object.mode_set(mode="OBJECT")

    # Compute exact rest matrices & sites directly from Blender's built armature
    sites: dict[str, dict[str, dict]] = {"tip": {}, "distal": {}}
    for f in range(1, 6):
        dp_name = f"{prefix}_f{f}_dp"
        dp_bone = arm_data.bones[dp_name]
        _, tip_w, _ = landmarks[f"f{f}_dp"]
        distal_w, _, _ = landmarks[f"f{f}_dp"]
        m_inv = dp_bone.matrix_local.inverted()
        tip_local = m_inv @ tip_w
        distal_local = m_inv @ distal_w
        sites["tip"][str(f)] = {
            "bone": dp_name,
            "mjcfSite": f"{prefix}_f{f}_tip",
            "localPosBoneM": [float(tip_local.x), float(tip_local.y), float(tip_local.z)],
            "padRadiusM": PAD_RADIUS_M[f],
        }
        sites["distal"][str(f)] = {
            "bone": dp_name,
            "mjcfSite": f"{prefix}_f{f}_distal",
            "localPosBoneM": [float(distal_local.x), float(distal_local.y), float(distal_local.z)],
        }

    # Record per-hand metadata cleanly on the Armature object
    wrist_w = REST_WRIST_WORLD_MJ_M[hand]
    meta = {
        "hand": hand,
        "prefix": prefix,
        "colorHex": "#5145bf" if hand == "LH" else "#007765",
        "restWristWorldMjM": [float(wrist_w.x), float(wrist_w.y), float(wrist_w.z)],
        "restWristProtocolMm": [
            float(wrist_w.x * 1000.0),
            float(-wrist_w.y * 1000.0),
            float(wrist_w.z * 1000.0),
        ],
        "boneSuffixes": list(M_HAND_BONE_SUFFIXES),
        "boneParents": {f"{prefix}_{k}": (f"{prefix}_{v}" if v else None) for k, v in BONE_PARENTS.items()},
        "dofs": dof_specs,
        "colliders": colliders,
        "sites": sites,
        "wristFade": {
            "attribute": "COLOR_0",
            "uvChannel": "TEXCOORD_0",
            "forearmLengthM": 0.180,
            "fadeStartDistFromWristM": 0.045,
            "fadeEndDistFromWristM": 0.175,
        },
    }
    arm_obj["hand_meta_json"] = json.dumps(meta)
    return arm_obj, meta


# ---------------------------------------------------------------------------
# MakeHuman hm08 (CC0) Retargeted Anatomical M-Hand Mesh Builder
# ---------------------------------------------------------------------------

MAKEHUMAN_SOURCE_PATH = (
    Path(__file__).resolve().parents[3]
    / "assets"
    / "hands"
    / "sources"
    / "makehuman_hm08_rhand_cc0.json"
)

_MH_TO_CANONICAL_BONE = {
    "lowerarm01.R": "forearm",
    "lowerarm02.R": "forearm",
    "wrist.R": "palm",
    "metacarpal1.R": "palm",
    "metacarpal2.R": "palm",
    "metacarpal3.R": "cmc4",
    "metacarpal4.R": "cmc5",
    "finger1-1.R": "f1_mc",
    "finger1-2.R": "f1_pp",
    "finger1-3.R": "f1_dp",
    "finger2-1.R": "f2_pp",
    "finger2-2.R": "f2_mp",
    "finger2-3.R": "f2_dp",
    "finger3-1.R": "f3_pp",
    "finger3-2.R": "f3_mp",
    "finger3-3.R": "f3_dp",
    "finger4-1.R": "f4_pp",
    "finger4-2.R": "f4_mp",
    "finger4-3.R": "f4_dp",
    "finger5-1.R": "f5_pp",
    "finger5-2.R": "f5_mp",
    "finger5-3.R": "f5_dp",
}


def _affine_retarget_matrix(
    src_head: Vector,
    src_tail: Vector,
    src_up: Vector,
    tgt_head: Vector,
    tgt_tail: Vector,
    tgt_up: Vector,
    radial_scale: float,
    axial_scale_override: float | None = None,
) -> Matrix:
    """Return a 4x4 affine matrix mapping a MakeHuman bone frame onto a canonical bone frame."""
    sx, sy, sz = _orthonormal_basis(src_tail - src_head, src_up)
    tx, ty, tz = _orthonormal_basis(tgt_tail - tgt_head, tgt_up)
    src_len = max(1e-6, (src_tail - src_head).length)
    tgt_len = max(1e-6, (tgt_tail - tgt_head).length)
    axial_scale = axial_scale_override if axial_scale_override is not None else (tgt_len / src_len)

    f_src = Matrix((sx, sy, sz)).transposed()
    f_tgt = Matrix((tx, ty, tz)).transposed()
    s_mat = Matrix((
        (radial_scale, 0.0, 0.0),
        (0.0, axial_scale, 0.0),
        (0.0, 0.0, radial_scale),
    ))
    a_3x3 = f_tgt @ s_mat @ f_src.transposed()
    shift = tgt_head - (a_3x3 @ src_head)

    m = a_3x3.to_4x4()
    m[0][3] = shift.x
    m[1][3] = shift.y
    m[2][3] = shift.z
    return m


def _retarget_makehuman_rh_mesh() -> tuple[
    list[Vector],
    list[list[int]],
    list[tuple[float, float]],
    list[list[int]],
    list[dict[str, float]],
]:
    """Load MakeHuman hm08 CC0 right hand+forearm and retarget onto canonical RH landmarks."""
    if not MAKEHUMAN_SOURCE_PATH.exists():
        raise FileNotFoundError(f"Missing MakeHuman CC0 source extract: {MAKEHUMAN_SOURCE_PATH}")
    src = json.loads(MAKEHUMAN_SOURCE_PATH.read_text(encoding="utf-8"))
    mh_bones = src["mhBones"]
    raw_verts = [Vector((p[0], p[1], p[2])) for p in src["vertices"]]
    faces: list[list[int]] = [list(f) for f in src["faces"]]
    uvs: list[tuple[float, float]] = [(float(u[0]), float(u[1])) for u in src["uvs"]]
    face_uvs: list[list[int]] = [list(fuv) for fuv in src["faceUvs"]]

    # Align MakeHuman coordinates into RH wrist frame (+X index->pinky, +Y wrist->middle, +Z dorsal up, metres)
    w_r = Vector(mh_bones["wrist.R"]["head"])
    f2_h = Vector(mh_bones["finger2-1.R"]["head"])
    f3_h = Vector(mh_bones["finger3-1.R"]["head"])
    f5_h = Vector(mh_bones["finger5-1.R"]["head"])
    f3_t = Vector(mh_bones["finger3-3.R"]["tail"])

    y_ax = (f3_h - w_r).normalized()
    x_hint = f5_h - f2_h
    x_hint = (x_hint - y_ax * x_hint.dot(y_ax)).normalized()
    z_ax = x_hint.cross(y_ax).normalized()
    if (f3_t - f3_h).dot(z_ax) > 0.0:
        z_ax = -z_ax
    x_ax = y_ax.cross(z_ax).normalized()
    if (f5_h - f2_h).dot(x_ax) < 0.0:
        z_ax = -z_ax
        x_ax = y_ax.cross(z_ax).normalized()
    r_mh = Matrix((x_ax, y_ax, z_ax))

    def to_m(pt: Vector | list[float]) -> Vector:
        v = pt if isinstance(pt, Vector) else Vector(pt)
        return (r_mh @ (v - w_r)) * 0.1

    src_pts = [to_m(v) for v in raw_verts]

    # Map MakeHuman 22 right-arm/hand bone weights -> 19 canonical M-hand suffixes
    w_canon: list[dict[str, float]] = [{} for _ in range(len(src_pts))]
    for mh_bone, canon_suffix in _MH_TO_CANONICAL_BONE.items():
        for vi, weight in src["weights"].get(mh_bone, []):
            if weight > 1e-5:
                wd = w_canon[int(vi)]
                wd[canon_suffix] = wd.get(canon_suffix, 0.0) + float(weight)

    for wd in w_canon:
        tot = sum(wd.values())
        if tot > 1e-6:
            for k in list(wd.keys()):
                wd[k] /= tot
        else:
            wd["forearm"] = 1.0

    # Source & target segment definitions matching _rh_skeleton_landmarks_m()
    rh_landmarks = _rh_skeleton_landmarks_m()
    up_z = Vector((0.0, 0.0, 1.0))
    mh_thumb_up = Vector((-0.55, 0.15, 0.82)).normalized()

    mh_cmc1 = to_m(mh_bones["finger1-1.R"]["head"])
    mh_mcp1 = to_m(mh_bones["finger1-2.R"]["head"])
    mh_ip1 = to_m(mh_bones["finger1-3.R"]["head"])
    mh_tip1 = to_m(mh_bones["finger1-3.R"]["tail"])
    # Extend source CMC1 slightly proximally along the metacarpal line to avoid thumb-base crease ripple
    f1_dir_s = (mh_mcp1 - mh_cmc1).normalized()
    mh_cmc1_ext = mh_mcp1 - f1_dir_s * 0.036

    mh_mcp2 = to_m(mh_bones["finger2-1.R"]["head"])
    mh_mcp3 = to_m(mh_bones["finger3-1.R"]["head"])
    mh_mcp4 = to_m(mh_bones["finger4-1.R"]["head"])
    mh_mcp5 = to_m(mh_bones["finger5-1.R"]["head"])

    src_segs: dict[str, tuple[Vector, Vector, Vector]] = {
        "forearm": (Vector((0.0, 0.0, 0.0)), to_m(mh_bones["lowerarm01.R"]["head"]), up_z),
        "palm": (Vector((0.0, 0.0, 0.0)), mh_mcp3, up_z),
        "cmc4": (to_m(mh_bones["metacarpal3.R"]["head"]), mh_mcp4, up_z),
        "cmc5": (to_m(mh_bones["metacarpal4.R"]["head"]), mh_mcp5, up_z),
        "f1_mc": (mh_cmc1_ext, mh_mcp1, mh_thumb_up),
        "f1_pp": (mh_mcp1, mh_ip1, mh_thumb_up),
        "f1_dp": (mh_ip1, mh_tip1, mh_thumb_up),
    }
    tgt_segs: dict[str, tuple[Vector, Vector, Vector]] = {
        "forearm": (Vector((0.0, 0.0, 0.0)), Vector((0.0, -0.220, 0.0)), up_z),
        "palm": rh_landmarks["palm"],
        "cmc4": rh_landmarks["cmc4"],
        "cmc5": rh_landmarks["cmc5"],
        "f1_mc": rh_landmarks["f1_mc"],
        "f1_pp": rh_landmarks["f1_pp"],
        "f1_dp": rh_landmarks["f1_dp"],
    }

    for fn in (2, 3, 4, 5):
        p0 = to_m(mh_bones[f"finger{fn}-1.R"]["head"])
        p1 = to_m(mh_bones[f"finger{fn}-2.R"]["head"])
        p2 = to_m(mh_bones[f"finger{fn}-3.R"]["head"])
        p3 = to_m(mh_bones[f"finger{fn}-3.R"]["tail"])
        src_segs[f"f{fn}_pp"] = (p0, p1, up_z)
        src_segs[f"f{fn}_mp"] = (p1, p2, up_z)
        src_segs[f"f{fn}_dp"] = (p2, p3, up_z)
        tgt_segs[f"f{fn}_pp"] = rh_landmarks[f"f{fn}_pp"]
        tgt_segs[f"f{fn}_mp"] = rh_landmarks[f"f{fn}_mp"]
        tgt_segs[f"f{fn}_dp"] = rh_landmarks[f"f{fn}_dp"]

    bone_mats: dict[str, Matrix] = {}
    for bname, (hs, ts, ups) in src_segs.items():
        ht, tt, upt = tgt_segs[bname]
        ls = max(1e-6, (ts - hs).length)
        lt = max(1e-6, (tt - ht).length)
        sy = lt / ls
        if bname == "forearm":
            rs = 0.96
            sy_use = min(1.0, sy)
        elif bname in ("palm", "cmc4", "cmc5"):
            rs = 0.97
            sy_use = sy
        else:
            rs = _clamp(sy ** 0.15, 0.94, 1.06)
            sy_use = sy
        bone_mats[bname] = _affine_retarget_matrix(hs, ts, ups, ht, tt, upt, rs, sy_use)

    tgt_pts: list[Vector] = []
    for i, pt in enumerate(src_pts):
        acc = Vector((0.0, 0.0, 0.0))
        for bname, w in w_canon[i].items():
            acc += (bone_mats[bname] @ pt) * w
        tgt_pts.append(acc)

    # Localized Laplacian smoothing ONLY on wrist seam & thumb-base crease (never fingertips/knuckles)
    neighbors: list[set[int]] = [set() for _ in range(len(tgt_pts))]
    for face in faces:
        n = len(face)
        for idx in range(n):
            a = face[idx]
            b = face[(idx + 1) % n]
            neighbors[a].add(b)
            neighbors[b].add(a)

    smooth_mask: list[float] = []
    for i, pt in enumerate(tgt_pts):
        wd = w_canon[i]
        is_wrist_band = (-0.025 <= pt.y <= 0.020) and (
            wd.get("forearm", 0.0) > 0.02 and wd.get("palm", 0.0) > 0.02
        )
        is_thumb_crease = (
            pt.x < -0.022
            and 0.015 <= pt.y <= 0.055
            and wd.get("palm", 0.0) > 0.05
            and wd.get("f1_mc", 0.0) > 0.05
        )
        smooth_mask.append(0.25 if (is_wrist_band or is_thumb_crease) else 0.0)

    for _ in range(3):
        updated = list(tgt_pts)
        for i, factor in enumerate(smooth_mask):
            if factor <= 0.0 or not neighbors[i]:
                continue
            avg = Vector((0.0, 0.0, 0.0))
            for nb in neighbors[i]:
                avg += tgt_pts[nb]
            avg /= float(len(neighbors[i]))
            updated[i] = tgt_pts[i].lerp(avg, factor)
        tgt_pts = updated

    return tgt_pts, faces, uvs, face_uvs, w_canon


def _build_hand_mesh(hand: str, arm_obj: bpy.types.Object, col: bpy.types.Collection) -> bpy.types.Object:
    prefix = "lh" if hand == "LH" else "rh"
    sign_x = 1.0 if hand == "RH" else -1.0
    wrist = REST_WRIST_WORLD_MJ_M[hand]

    tgt_pts_rh, raw_faces, uvs, raw_face_uvs, w_canon = _retarget_makehuman_rh_mesh()

    # Mirror X and reverse polygon/UV winding for LH so outward normals remain consistent
    pts_w = [
        wrist + Vector((pt.x * sign_x, pt.y, pt.z))
        for pt in tgt_pts_rh
    ]
    if hand == "LH":
        faces = [list(reversed(f)) for f in raw_faces]
        face_uvs = [list(reversed(fuv)) for fuv in raw_face_uvs]
    else:
        faces = raw_faces
        face_uvs = raw_face_uvs

    mesh_data = bpy.data.meshes.new(f"{hand}_MeshData")
    mesh_data.from_pydata([tuple(p) for p in pts_w], [], faces)

    # Validate manifold interior edges and recalculate normals cleanly
    bm = bmesh.new()
    bm.from_mesh(mesh_data)
    non_manifold = [e for e in bm.edges if not e.is_manifold and not e.is_boundary]
    if non_manifold:
        bm.free()
        raise RuntimeError(f"{hand} base mesh has {len(non_manifold)} non-manifold interior edges")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh_data)
    bm.free()

    # Populate original MakeHuman UVMap before Subsurf so subdivision interpolates UVs smoothly
    uv_layer = mesh_data.uv_layers.new(name="UVMap")
    for poly, fuv in zip(mesh_data.polygons, face_uvs):
        for li, uv_idx in zip(poly.loop_indices, fuv):
            uv_layer.data[li].uv = uvs[uv_idx]

    mesh_obj = bpy.data.objects.new(f"{hand}_Mesh", mesh_data)
    col.objects.link(mesh_obj)

    # Create canonical vertex groups in exact bone order and populate before subdivision
    for suffix in M_HAND_BONE_SUFFIXES:
        mesh_obj.vertex_groups.new(name=f"{prefix}_{suffix}")
    for vi, wmap in enumerate(w_canon):
        for gsuffix, wval in wmap.items():
            if wval > 1e-6:
                mesh_obj.vertex_groups[f"{prefix}_{gsuffix}"].add([vi], float(wval), "REPLACE")

    # Apply Catmull-Clark Subdivision Surface (levels=1) for smooth organic curves while keeping <5 MB
    subsurf = mesh_obj.modifiers.new(name="Subsurf", type="SUBSURF")
    subsurf.levels = 1
    subsurf.render_levels = 1
    subsurf.boundary_smooth = "PRESERVE_CORNERS"
    bpy.context.view_layer.objects.active = mesh_obj
    bpy.ops.object.modifier_apply(modifier=subsurf.name)

    # Normalize vertex weights and cap to max 4 influences per vertex (glTF JOINTS_0/WEIGHTS_0 limit)
    for v in mesh_obj.data.vertices:
        pairs = sorted(
            ((g.group, g.weight) for g in v.groups if g.weight > 1e-5),
            key=lambda p: p[1],
            reverse=True,
        )[:4]
        total = sum(w for _, w in pairs)
        for g in list(v.groups):
            mesh_obj.vertex_groups[g.group].remove([v.index])
        if total <= 1e-6:
            mesh_obj.vertex_groups[f"{prefix}_palm"].add([v.index], 1.0, "REPLACE")
        else:
            for gid, w in pairs:
                mesh_obj.vertex_groups[gid].add([v.index], w / total, "REPLACE")

    # Smooth shading & updated normals
    for poly in mesh_obj.data.polygons:
        poly.use_smooth = True
    mesh_obj.data.update()

    # Precompute inverse bone matrices & lengths for distal phalanx nail beds
    dp_info: list[tuple[int, int, Matrix, float, float]] = []
    for f in range(1, 6):
        dp_name = f"{prefix}_f{f}_dp"
        dp_bone = arm_obj.data.bones[dp_name]
        gid = mesh_obj.vertex_groups[dp_name].index
        dp_len = max(1e-6, (dp_bone.tail_local - dp_bone.head_local).length)
        dp_info.append((f, gid, dp_bone.matrix_local.inverted(), dp_len, PAD_RADIUS_M[f]))

    # Encode wrist-fade Alpha + anatomical palm/web AO + fingernail mask in COLOR_0 ("Color")
    color_attr = mesh_obj.data.color_attributes.new(name="Color", type="FLOAT_COLOR", domain="POINT")
    for v in mesh_obj.data.vertices:
        x_rh = (v.co.x - wrist.x) * sign_x
        y_rel = v.co.y - wrist.y
        fade = _smoothstep((y_rel - (-0.175)) / 0.130)

        # 1. Palm-to-tip tonal luminosity gradient (richer palm, luminous fingers <= 0.95)
        grad = _lerp(0.82, 0.95, _smoothstep((y_rel - 0.005) / 0.145))

        # 2. Subtle palmar cavity & inter-finger web AO
        n_w = v.normal
        ao = 1.0
        if n_w.z < -0.15:
            ao *= _lerp(1.0, 0.84, _smoothstep((-n_w.z - 0.15) / 0.65))
        if 0.055 <= y_rel <= 0.135 and -0.025 <= x_rh <= 0.040 and abs(n_w.x) > 0.45:
            ao *= _lerp(1.0, 0.84, _smoothstep((abs(n_w.x) - 0.45) / 0.45))
        base_shade = _clamp(grad * ao, 0.68, 0.95)

        # 3. Sculpted dorsal fingernail highlight mask (0.98..1.00) in distal phalanx bone space
        nail_mask = 0.0
        v_weights = {g.group: g.weight for g in v.groups}
        for _f, gid, m_inv, dp_len, r_pad in dp_info:
            if v_weights.get(gid, 0.0) <= 0.35:
                continue
            p_loc = m_inv @ v.co
            n_loc = (m_inv.to_3x3() @ n_w).normalized()
            t_along = p_loc.y / dp_len
            d_nail = math.sqrt(
                (p_loc.x / (0.64 * r_pad)) ** 2 + ((t_along - 0.66) / 0.28) ** 2
            )
            shape = _smoothstep((1.08 - d_nail) / 0.24)
            dorsal = _smoothstep((n_loc.z - 0.42) / 0.24) * _smoothstep((p_loc.z - 0.15 * r_pad) / (0.20 * r_pad))
            nail_mask = max(nail_mask, shape * dorsal)

        shade = _lerp(base_shade, 1.0, nail_mask)
        color_attr.data[v.index].color = (shade, shade, shade, fade)

    mat = _make_material(
        f"M_Hand_{hand}",
        HAND_COLORS_RGBA[hand],
        roughness=0.48,
        alpha_attr="Color",
    )
    mesh_obj.data.materials.append(mat)

    # Bind armature modifier
    arm_mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod.object = arm_obj
    arm_mod.use_vertex_groups = True
    mesh_obj.parent = arm_obj
    return mesh_obj


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def build_m_hand_blend(output_path: Path) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0

    build_piano_collection()
    for hand in ("LH", "RH"):
        col = _ensure_collection(hand)
        arm_obj, _ = _build_armature(hand, col)
        _build_hand_mesh(hand, arm_obj, col)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output_path), compress=True)
    size_kb = output_path.stat().st_size / 1024.0
    print(f"[build_m_hand_blend] Wrote {output_path} ({size_kb:.1f} KB)")


def _parse_output_arg(argv: list[str]) -> Path:
    repo_root = Path(__file__).resolve().parents[3]
    default_out = repo_root / "assets" / "hands" / "m-hand.blend"
    if "--" in argv:
        extra = argv[argv.index("--") + 1 :]
        for i, arg in enumerate(extra):
            if arg == "--output" and i + 1 < len(extra):
                return Path(extra[i + 1]).resolve()
    return default_out


if __name__ == "__main__":
    build_m_hand_blend(_parse_output_arg(sys.argv))
