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
# Sculpted Pure-Quad Anatomical M-Hand Mesh Builder
# ---------------------------------------------------------------------------


def _finger_section_radii(finger: int, seg: str, t: float) -> tuple[float, float]:
    """Return (rx_width, rz_thickness) in metres along a finger segment."""
    r_tip = PAD_RADIUS_M[finger]
    if finger == 1:
        if seg == "mc":
            rx = _lerp(0.0112, 0.0096, t)
            rz = _lerp(0.0102, 0.0088, t)
        elif seg == "pp":
            # Gentle waist between MCP1 and IP1
            flare = 0.0005 * (1.0 - 4.0 * t * (1.0 - t))
            rx = _lerp(0.0094, 0.0086, t) + flare
            rz = _lerp(0.0086, 0.0079, t) + flare * 0.7
        else:
            rx = _lerp(0.0085, r_tip * 0.96, t)
            rz = _lerp(0.0078, r_tip * 0.86, t)
        return rx, rz

    # Fingers 2..5
    if seg == "pp":
        flare = 0.00045 * (1.0 - 4.0 * t * (1.0 - t))
        rx = _lerp(r_tip * 1.18, r_tip * 1.08, t) + flare
        rz = _lerp(r_tip * 1.08, r_tip * 0.98, t) + flare * 0.7
    elif seg == "mp":
        flare = 0.00035 * (1.0 - 4.0 * t * (1.0 - t))
        rx = _lerp(r_tip * 1.08, r_tip * 1.01, t) + flare
        rz = _lerp(r_tip * 0.98, r_tip * 0.90, t) + flare * 0.7
    else:
        rx = _lerp(r_tip * 1.01, r_tip * 0.94, t)
        rz = _lerp(r_tip * 0.90, r_tip * 0.84, t)
    return rx, rz


def _palm_ring_coords_rh(station_idx: int) -> tuple[list[Vector], Vector, list[Vector], Vector]:
    """Compute the 26 RH palm/forearm ring points (12 dorsal, U_mid, 12 palmar, R_mid)."""
    # 9 stations from proximal forearm cuff to knuckle ridge
    y_stations = [-0.180, -0.100, -0.025, 0.000, 0.012, 0.024, 0.036, 0.054, 0.072]
    y_base = y_stations[station_idx]

    # X bounds from forearm -> wrist -> palm -> MCP2..5 columns
    knuckle_x = [
        -0.0292, -0.0220, -0.0148,
        -0.0084, -0.0010, 0.0064,
        0.0120, 0.0190, 0.0260,
        0.0318, 0.0380, 0.0442,
    ]
    knuckle_y = [
        0.073, 0.074, 0.075,
        0.077, 0.078, 0.077,
        0.075, 0.074, 0.072,
        0.068, 0.064, 0.060,
    ]
    knuckle_z_mid = [
        0.0008, 0.0010, 0.0014,
        0.0018, 0.0020, 0.0016,
        0.0006, 0.0000, -0.0012,
        -0.0025, -0.0040, -0.0052,
    ]
    # Half-heights at knuckle columns matching finger pp bases
    knuckle_rz = [
        0.0064, 0.0074, 0.0064,
        0.0066, 0.0076, 0.0066,
        0.0062, 0.0071, 0.0062,
        0.0056, 0.0064, 0.0055,
    ]

    # Station width profile (x_left, x_right)
    width_profile = [
        (-0.029, 0.029),   # 0: forearm end (wider toward elbow)
        (-0.0275, 0.0275), # 1: forearm mid
        (-0.027, 0.0265),  # 2: forearm distal
        (-0.028, 0.027),   # 3: wrist
        (-0.032, 0.029),   # 4: carpal heel / CMC1 start
        (-0.034, 0.033),   # 5: thenar peak / CMC1 mid
        (-0.033, 0.037),   # 6: mid palm / CMC1 end
        (-0.031, 0.041),   # 7: distal palm
        (-0.0292, 0.0442), # 8: knuckle ridge
    ]
    xl, xr = width_profile[station_idx]

    # Dorsal & palmar Z center & half-thickness profiles
    thickness_profile = [
        (0.001, 0.0175),   # 0: forearm
        (0.001, 0.0165),   # 1
        (0.000, 0.0145),   # 2
        (0.000, 0.0138),   # 3: wrist
        (0.000, 0.0140),   # 4
        (0.001, 0.0142),   # 5
        (0.0015, 0.0132),  # 6
        (0.0015, 0.0110),  # 7
        (0.0010, 0.0080),  # 8
    ]
    zc_base, rz_base = thickness_profile[station_idx]

    dorsal: list[Vector] = []
    palmar: list[Vector] = []
    for col in range(12):
        u = (knuckle_x[col] - knuckle_x[0]) / (knuckle_x[-1] - knuckle_x[0])
        if station_idx == 8:
            x = knuckle_x[col]
            y = knuckle_y[col]
            zc = knuckle_z_mid[col]
            rz = knuckle_rz[col]
        else:
            x = _lerp(xl, xr, u)
            # Smoothly transition Y curvature into the knuckle arch
            arch_blend = _smoothstep((station_idx - 5.0) / 3.0)
            y = _lerp(y_base, knuckle_y[col] - (0.072 - y_base), arch_blend)
            # Elliptical lateral falloff so forearm/palm edges are smoothly rounded
            s_lat = 2.0 * u - 1.0
            lat_round = math.sqrt(max(0.20, 1.0 - 0.65 * s_lat * s_lat))
            # Anatomical palmar arch + thenar & hypothenar pads
            thenar = 0.0045 * math.exp(-((u - 0.14) / 0.18) ** 2) * math.exp(-((y_base - 0.028) / 0.018) ** 2)
            hypothenar = 0.0030 * math.exp(-((u - 0.88) / 0.16) ** 2) * math.exp(-((y_base - 0.032) / 0.020) ** 2)
            hollow = 0.0028 * math.exp(-((u - 0.52) / 0.25) ** 2) * math.exp(-((y_base - 0.042) / 0.018) ** 2)
            dorsal_arch = 0.0025 * (1.0 - s_lat * s_lat) * _smoothstep((y_base + 0.02) / 0.06)
            zc = zc_base + dorsal_arch * 0.35 - 0.002 * max(0.0, u - 0.65)
            rz = rz_base * lat_round
            z_top = zc + rz + dorsal_arch
            z_bot = zc - rz - thenar - hypothenar + hollow
            # Make subtle knuckle scallops along cols 1,4,7,10 near distal palm
            if station_idx == 7 and col in (1, 4, 7, 10):
                z_top += 0.0012
            dorsal.append(Vector((x, y, z_top)))
            palmar.append(Vector((x, y, z_bot)))
            continue

        # Station 8 explicit dorsal / palmar with subtle knuckle dome & finger groove
        is_center = col in (1, 4, 7, 10)
        dome = 0.0012 if is_center else -0.0005
        dorsal.append(Vector((x, y, zc + rz + dome)))
        palmar.append(Vector((x, y, zc - rz - (0.0006 if is_center else 0.0))))

    # Radial & ulnar side midpoint vertices rounded slightly outward
    out_r = 0.0048 if station_idx < 8 else 0.0022
    out_u = 0.0048 if station_idx < 8 else 0.0020
    r_mid = Vector((dorsal[0].x - out_r, dorsal[0].y, 0.5 * (dorsal[0].z + palmar[0].z)))
    u_mid = Vector((dorsal[11].x + out_u, dorsal[11].y, 0.5 * (dorsal[11].z + palmar[11].z)))
    return dorsal, u_mid, palmar, r_mid


def _make_oct_ring_from_frame(
    center: Vector, x_ax: Vector, z_ax: Vector, rx: float, rz: float,
    dorsal_flat: float = 0.0, palmar_flat: float = 0.0,
) -> list[Vector]:
    """Return 8 vertices around cross-section matching [top_L, top_C, top_R, side_R, bot_R, bot_C, bot_L, side_L]."""
    c_diag = 0.72
    pts = [
        center - x_ax * (rx * c_diag) + z_ax * (rz * (c_diag - dorsal_flat)),   # 0: top_L
        center + z_ax * (rz * (1.0 - dorsal_flat)),                            # 1: top_C
        center + x_ax * (rx * c_diag) + z_ax * (rz * (c_diag - dorsal_flat)),   # 2: top_R
        center + x_ax * rx,                                                    # 3: side_R
        center + x_ax * (rx * c_diag) - z_ax * (rz * (c_diag - palmar_flat)),   # 4: bot_R
        center - z_ax * (rz * (1.0 - palmar_flat)),                            # 5: bot_C
        center - x_ax * (rx * c_diag) - z_ax * (rz * (c_diag - palmar_flat)),   # 6: bot_L
        center - x_ax * rx,                                                    # 7: side_L
    ]
    return pts


def _bridge_loops(bm: bmesh.types.BMesh, loop_a: list[bmesh.types.BMVert], loop_b: list[bmesh.types.BMVert]) -> None:
    n = len(loop_a)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((loop_a[i], loop_a[j], loop_b[j], loop_b[i]))


def _cap_oct_loop_quads(bm: bmesh.types.BMesh, loop: list[bmesh.types.BMVert], apex: Vector, tangent: Vector, x_ax: Vector, z_ax: Vector, rx: float, rz: float, tag_fn) -> None:
    """Cap an 8-vertex loop with a smooth rounded pure-quad dome."""
    mid_ring: list[bmesh.types.BMVert] = []
    ring_center = apex - tangent * (rz * 0.45)
    for pt in _make_oct_ring_from_frame(ring_center, x_ax, z_ax, rx * 0.52, rz * 0.52):
        v = bm.verts.new(pt)
        tag_fn(v)
        mid_ring.append(v)
    _bridge_loops(bm, loop, mid_ring)

    c = bm.verts.new(apex)
    tag_fn(c)
    bm.faces.new((mid_ring[7], mid_ring[0], mid_ring[1], c))
    bm.faces.new((mid_ring[1], mid_ring[2], mid_ring[3], c))
    bm.faces.new((mid_ring[3], mid_ring[4], mid_ring[5], c))
    bm.faces.new((mid_ring[5], mid_ring[6], mid_ring[7], c))


def _build_hand_mesh(hand: str, arm_obj: bpy.types.Object, col: bpy.types.Collection) -> bpy.types.Object:
    prefix = "lh" if hand == "LH" else "rh"
    sign_x = 1.0 if hand == "RH" else -1.0
    wrist = REST_WRIST_WORLD_MJ_M[hand]
    rh_landmarks = _rh_skeleton_landmarks_m()

    bm = bmesh.new()
    # We track per-vertex group weights in a dict keyed by BMVert before converting to mesh
    vert_weights: dict[bmesh.types.BMVert, dict[str, float]] = {}

    def add_vert(pt_rh: Vector, weights: dict[str, float]) -> bmesh.types.BMVert:
        pt_w = wrist + Vector((pt_rh.x * sign_x, pt_rh.y, pt_rh.z))
        v = bm.verts.new(pt_w)
        # Prefix bone names
        vert_weights[v] = {f"{prefix}_{k}": float(val) for k, val in weights.items() if val > 1e-6}
        return v

    def palm_weights(pt_rh: Vector, station_idx: int, col_or_side: float) -> dict[str, float]:
        y = pt_rh.y
        x = pt_rh.x
        if y < -0.020:
            return {"forearm": 1.0}
        if y < 0.015:
            w_palm = _smoothstep((y - (-0.020)) / 0.035)
            return {"forearm": 1.0 - w_palm, "palm": w_palm}
        # Between y = 0.015 and y = 0.078: blend cmc4/cmc5 on ulnar palm, palm elsewhere
        w_cmc4 = _smoothstep((x - 0.004) / 0.012) * (1.0 - _smoothstep((x - 0.026) / 0.010)) * _smoothstep((y - 0.018) / 0.020)
        w_cmc5 = _smoothstep((x - 0.022) / 0.012) * _smoothstep((y - 0.018) / 0.020)
        w_sum_cmc = min(1.0, w_cmc4 + w_cmc5)
        w_palm = max(0.0, 1.0 - w_sum_cmc)
        out = {"palm": w_palm, "cmc4": w_cmc4, "cmc5": w_cmc5}
        if station_idx == 8:
            # Slight knuckle crease blend onto proximal phalanx
            if col_or_side <= 2:
                f_bone = "f2_pp"
            elif col_or_side <= 5:
                f_bone = "f3_pp"
            elif col_or_side <= 8:
                f_bone = "f4_pp"
            else:
                f_bone = "f5_pp"
            for k in list(out.keys()):
                out[k] *= 0.80
            out[f_bone] = 0.20
        return out

    # 1. Build the 9 palm/forearm rings (26 verts each)
    rings: list[dict[str, object]] = []
    for s in range(9):
        d_pts, u_pt, p_pts, r_pt = _palm_ring_coords_rh(s)
        d_verts = [add_vert(pt, palm_weights(pt, s, float(i))) for i, pt in enumerate(d_pts)]
        u_vert = add_vert(u_pt, palm_weights(u_pt, s, 11.0))
        p_verts = [add_vert(pt, palm_weights(pt, s, float(i))) for i, pt in enumerate(p_pts)]
        r_vert = add_vert(r_pt, palm_weights(r_pt, s, 0.0))
        loop26 = d_verts + [u_vert] + list(reversed(p_verts)) + [r_vert]
        rings.append({"d": d_verts, "u": u_vert, "p": p_verts, "r": r_vert, "loop": loop26})

    # Connect rings s = 0..7
    radial_faces_to_remove: list[bmesh.types.BMFace] = []
    for s in range(8):
        la: list[bmesh.types.BMVert] = rings[s]["loop"]  # type: ignore[assignment]
        lb: list[bmesh.types.BMVert] = rings[s + 1]["loop"]  # type: ignore[assignment]
        for i in range(26):
            j = (i + 1) % 26
            face = bm.faces.new((la[i], la[j], lb[j], lb[i]))
            # Radial wall faces between stations 4..6 (indices 24: p0->r, 25: r->d0)
            if s in (4, 5) and i in (24, 25):
                radial_faces_to_remove.append(face)

    # Remove the 2x2 radial grid (and its orphaned center vertex r[5]) to open the 8-vertex thumb socket
    for f in radial_faces_to_remove:
        bm.faces.remove(f)
    bm.verts.remove(rings[5]["r"])  # type: ignore[arg-type]

    # 2. Extrude Thumb (f1) from the 8-vertex radial socket
    # Boundary order around the opening looking outward from -X (counterclockwise outward normal):
    # d[4]->d[5]->d[6]->r[6]->p[6]->p[5]->p[4]->r[4]
    thumb_socket_loop: list[bmesh.types.BMVert] = [
        rings[4]["d"][0],  # type: ignore[index]
        rings[5]["d"][0],  # type: ignore[index]
        rings[6]["d"][0],  # type: ignore[index]
        rings[6]["r"],     # type: ignore[assignment]
        rings[6]["p"][0],  # type: ignore[index]
        rings[5]["p"][0],  # type: ignore[index]
        rings[4]["p"][0],  # type: ignore[index]
        rings[4]["r"],     # type: ignore[assignment]
    ]

    # Wait: check winding of bridging `thumb_socket_loop` to the first thumb ring!
    # In palm ring bridging: la[24]=p0 -> la[25]=r -> lb[25]=r_next -> lb[24]=p0_next,
    # so outward normal of radial wall faces has edges d0[4]->d0[5]->d0[6]->r[6]->p0[6]->p0[5]->p0[4]->r[4]
    # going CLOCKWISE when viewed from -X! So reversing or bridging (loop[i], loop[i+1], next[i+1], next[i])
    # Wait: let's match vertex positions [top_L(prox), top_C(mid), top_R(dist), side_R(dist), bot_R(dist), bot_C(mid), bot_L(prox), side_L(prox)]!
    # Look at thumb_socket_loop:
    # 0=d[4] (dorsal prox), 1=d[5] (dorsal mid), 2=d[6] (dorsal dist), 3=r[6] (side dist),
    # 4=p[6] (palmar dist), 5=p[5] (palmar mid), 6=p[4] (palmar prox), 7=r[4] (side prox)!
    # When thumb extends toward -X/+Y, its local `side_L` = proximal (-Y / toward wrist), `side_R` = distal (+Y / toward index)!
    # Let's verify: x_b = y_b x z_b points toward palm/distal (+Y/+X), so `-x_b` is proximal (`side_L`), `+x_b` is distal (`side_R`)!
    # That matches indices 0..7 EXACTLY!
    cmc1, mcp1, _ = rh_landmarks["f1_mc"]
    _, ip1, _ = rh_landmarks["f1_pp"]
    _, tip1, thumb_up = rh_landmarks["f1_dp"]

    def extrude_segment_rings(
        prev_loop: list[bmesh.types.BMVert],
        stations: list[tuple[Vector, Vector, Vector, float, float, dict[str, float], float, float]],
    ) -> tuple[list[bmesh.types.BMVert], Vector, Vector, Vector, float, float]:
        cur = prev_loop
        last_t = Vector((0, 1, 0))
        last_x = Vector((1, 0, 0))
        last_z = Vector((0, 0, 1))
        last_rx, last_rz = 0.008, 0.007
        for center_rh, tan_rh, up_rh, rx, rz, w_dict, df, pf in stations:
            x_ax, y_ax, z_ax = _orthonormal_basis(tan_rh, up_rh)
            pts = _make_oct_ring_from_frame(center_rh, x_ax, z_ax, rx, rz, df, pf)
            nxt = [add_vert(p, w_dict) for p in pts]
            _bridge_loops(bm, cur, nxt)
            cur = nxt
            last_t, last_x, last_z, last_rx, last_rz = y_ax, x_ax, z_ax, rx, rz
        return cur, last_t, last_x, last_z, last_rx, last_rz

    t_mc_tan = (mcp1 - cmc1).normalized()
    t_pp_tan = (ip1 - mcp1).normalized()
    t_dp_tan = (tip1 - ip1).normalized()
    palm_up = Vector((0.0, 0.0, 1.0))
    thumb_stations = [
        # Smoothly flare forward & outward from the radial socket without folding behind r[6]
        (Vector((-0.041, 0.038, -0.006)), t_mc_tan, palm_up.lerp(thumb_up, 0.30).normalized(), 0.0125, 0.0102, {"palm": 0.45, "f1_mc": 0.55}, 0.0, 0.0),
        (cmc1.lerp(mcp1, 0.72) + Vector((-0.001, 0.002, 0.001)), t_mc_tan, palm_up.lerp(thumb_up, 0.70).normalized(), 0.0105, 0.0092, {"palm": 0.10, "f1_mc": 0.90}, 0.0, 0.0),
        (mcp1, (t_mc_tan + t_pp_tan).normalized(), thumb_up, 0.0095, 0.0086, {"f1_mc": 0.50, "f1_pp": 0.50}, 0.0, 0.0),
        (mcp1.lerp(ip1, 0.50), t_pp_tan, thumb_up, *_finger_section_radii(1, "pp", 0.5), {"f1_pp": 1.0}, 0.0, 0.0),
        (ip1, (t_pp_tan + t_dp_tan).normalized(), thumb_up, 0.0087, 0.0080, {"f1_pp": 0.50, "f1_dp": 0.50}, 0.04, 0.0),
        (ip1.lerp(tip1, 0.55), t_dp_tan, thumb_up, *_finger_section_radii(1, "dp", 0.55), {"f1_dp": 1.0}, 0.08, 0.02),
        (tip1, t_dp_tan, thumb_up, *_finger_section_radii(1, "dp", 1.0), {"f1_dp": 1.0}, 0.12, 0.04),
    ]
    t_end_loop, t_tan, t_x, t_z, t_rx, t_rz = extrude_segment_rings(thumb_socket_loop, thumb_stations)
    t_apex_rh = tip1 + t_tan * (PAD_RADIUS_M[1] * 0.85)
    t_tan_w = Vector((t_tan.x * sign_x, t_tan.y, t_tan.z)).normalized()
    t_x_w = Vector((t_x.x * sign_x, t_x.y, t_x.z)).normalized()
    t_z_w = Vector((t_z.x * sign_x, t_z.y, t_z.z)).normalized()
    t_apex_w = wrist + Vector((t_apex_rh.x * sign_x, t_apex_rh.y, t_apex_rh.z))
    _cap_oct_loop_quads(
        bm, t_end_loop, t_apex_w, t_tan_w, t_x_w, t_z_w, t_rx, t_rz,
        lambda v: vert_weights.__setitem__(v, {f"{prefix}_f1_dp": 1.0}),
    )

    # 3. Build web saddles between F2-F3, F3-F4, F4-F5 at station 8, then extrude fingers 2..5
    r8_d: list[bmesh.types.BMVert] = rings[8]["d"]  # type: ignore[assignment]
    r8_p: list[bmesh.types.BMVert] = rings[8]["p"]  # type: ignore[assignment]
    r8_r: bmesh.types.BMVert = rings[8]["r"]        # type: ignore[assignment]
    r8_u: bmesh.types.BMVert = rings[8]["u"]        # type: ignore[assignment]

    # Create inner web side midpoints for F2_ulnar, F3_radial, F3_ulnar, F4_radial, F4_ulnar, F5_radial
    web_pairs = [
        (2, 3, "palm", "palm", 0.0),
        (5, 6, "palm", "cmc4", 0.5),
        (8, 9, "cmc4", "cmc5", 1.0),
    ]
    web_side_verts: dict[int, bmesh.types.BMVert] = {}
    for col_l, col_r, b_l, b_r, _ in web_pairs:
        pl = 0.5 * (r8_d[col_l].co + r8_p[col_l].co)
        pr = 0.5 * (r8_d[col_r].co + r8_p[col_r].co)
        # Convert back to RH local for add_vert, nudging slightly outward/distal into web saddle
        pl_rh = Vector(((pl.x - wrist.x) * sign_x - 0.0012, (pl.y - wrist.y) + 0.0015, pl.z - wrist.z))
        pr_rh = Vector(((pr.x - wrist.x) * sign_x + 0.0012, (pr.y - wrist.y) + 0.0015, pr.z - wrist.z))
        vl = add_vert(pl_rh, {b_l: 0.85, f"f{col_l // 3 + 2}_pp": 0.15})
        vr = add_vert(pr_rh, {b_r: 0.85, f"f{col_r // 3 + 2}_pp": 0.15})
        web_side_verts[col_l] = vl
        web_side_verts[col_r] = vr
        # Dorsal web quad & Palmar web quad
        bm.faces.new((r8_d[col_l], r8_d[col_r], vr, vl))
        bm.faces.new((vl, vr, r8_p[col_r], r8_p[col_l]))

    # Now define each finger's 8-vertex socket at station 8
    finger_sockets = {
        2: ([r8_d[0], r8_d[1], r8_d[2], web_side_verts[2], r8_p[2], r8_p[1], r8_p[0], r8_r], "palm"),
        3: ([r8_d[3], r8_d[4], r8_d[5], web_side_verts[5], r8_p[5], r8_p[4], r8_p[3], web_side_verts[3]], "palm"),
        4: ([r8_d[6], r8_d[7], r8_d[8], web_side_verts[8], r8_p[8], r8_p[7], r8_p[6], web_side_verts[6]], "cmc4"),
        5: ([r8_d[9], r8_d[10], r8_d[11], r8_u, r8_p[11], r8_p[10], r8_p[9], web_side_verts[9]], "cmc5"),
    }

    for f in (2, 3, 4, 5):
        socket_loop, palm_parent = finger_sockets[f]
        mcp, pip, _ = rh_landmarks[f"f{f}_pp"]
        _, dip, _ = rh_landmarks[f"f{f}_mp"]
        _, tip, _ = rh_landmarks[f"f{f}_dp"]
        tan = Vector((0.0, 1.0, 0.0))

        rx0, rz0 = _finger_section_radii(f, "pp", 0.0)
        rx_pp_m, rz_pp_m = _finger_section_radii(f, "pp", 0.5)
        rx_pip, rz_pip = _finger_section_radii(f, "pp", 1.0)
        rx_mp_m, rz_mp_m = _finger_section_radii(f, "mp", 0.5)
        rx_dip, rz_dip = _finger_section_radii(f, "mp", 1.0)
        rx_dp_m, rz_dp_m = _finger_section_radii(f, "dp", 0.5)
        rx_tip, rz_tip = _finger_section_radii(f, "dp", 1.0)

        stations = [
            (mcp + Vector((0.0, 0.004, 0.0)), tan, palm_up, rx0, rz0, {palm_parent: 0.45, f"f{f}_pp": 0.55}, 0.0, 0.0),
            (mcp.lerp(pip, 0.52), tan, palm_up, rx_pp_m, rz_pp_m, {f"f{f}_pp": 1.0}, 0.0, 0.0),
            (pip, tan, palm_up, rx_pip, rz_pip, {f"f{f}_pp": 0.50, f"f{f}_mp": 0.50}, 0.02, 0.0),
            (pip.lerp(dip, 0.50), tan, palm_up, rx_mp_m, rz_mp_m, {f"f{f}_mp": 1.0}, 0.03, 0.0),
            (dip, tan, palm_up, rx_dip, rz_dip, {f"f{f}_mp": 0.50, f"f{f}_dp": 0.50}, 0.05, 0.01),
            (dip.lerp(tip, 0.55), tan, palm_up, rx_dp_m, rz_dp_m, {f"f{f}_dp": 1.0}, 0.09, 0.02),
            (tip, tan, palm_up, rx_tip, rz_tip, {f"f{f}_dp": 1.0}, 0.13, 0.04),
        ]
        end_loop, f_tan, f_x, f_z, f_rx, f_rz = extrude_segment_rings(socket_loop, stations)
        apex_rh = tip + Vector((0.0, PAD_RADIUS_M[f] * 0.90, 0.0))
        f_tan_w = Vector((f_tan.x * sign_x, f_tan.y, f_tan.z)).normalized()
        f_x_w = Vector((f_x.x * sign_x, f_x.y, f_x.z)).normalized()
        f_z_w = Vector((f_z.x * sign_x, f_z.y, f_z.z)).normalized()
        apex_w = wrist + Vector((apex_rh.x * sign_x, apex_rh.y, apex_rh.z))
        _cap_oct_loop_quads(
            bm, end_loop, apex_w, f_tan_w, f_x_w, f_z_w, f_rx, f_rz,
            lambda v, fb=f: vert_weights.__setitem__(v, {f"{prefix}_f{fb}_dp": 1.0}),
        )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # Check manifoldness of the base cage (only the open wrist cuff boundary at s=0 should have boundary edges)
    non_manifold = [e for e in bm.edges if not e.is_manifold and not e.is_boundary]
    if non_manifold:
        raise RuntimeError(f"{hand} base cage has {len(non_manifold)} non-manifold interior edges")

    mesh_data = bpy.data.meshes.new(f"{hand}_MeshData")
    bm.to_mesh(mesh_data)

    # Map vertex weights by index from bm -> mesh_data
    idx_weights: list[dict[str, float]] = [{} for _ in range(len(bm.verts))]
    for v in bm.verts:
        idx_weights[v.index] = vert_weights.get(v, {f"{prefix}_palm": 1.0})
    bm.free()

    mesh_obj = bpy.data.objects.new(f"{hand}_Mesh", mesh_data)
    col.objects.link(mesh_obj)

    # Create canonical vertex groups in exact bone order and populate before subdivision
    for suffix in M_HAND_BONE_SUFFIXES:
        mesh_obj.vertex_groups.new(name=f"{prefix}_{suffix}")
    for vi, wmap in enumerate(idx_weights):
        for gname, wval in wmap.items():
            mesh_obj.vertex_groups[gname].add([vi], wval, "REPLACE")

    # Apply Catmull-Clark Subdivision Surface (levels=2) for smooth organic curves and joint interpolation
    subsurf = mesh_obj.modifiers.new(name="Subsurf", type="SUBSURF")
    subsurf.levels = 2
    subsurf.render_levels = 2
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

    # Smooth shading
    for poly in mesh_obj.data.polygons:
        poly.use_smooth = True

    # UVMap (TEXCOORD_0) and wrist-fade vertex color attribute (COLOR_0)
    uv_layer = mesh_obj.data.uv_layers.new(name="UVMap")
    color_attr = mesh_obj.data.color_attributes.new(name="Color", type="FLOAT_COLOR", domain="POINT")
    for v in mesh_obj.data.vertices:
        y_rel = v.co.y - wrist.y
        fade = _smoothstep((y_rel - (-0.175)) / 0.130)
        color_attr.data[v.index].color = (1.0, 1.0, 1.0, fade)

    for poly in mesh_obj.data.polygons:
        for li in poly.loop_indices:
            v = mesh_obj.data.vertices[mesh_obj.data.loops[li].vertex_index]
            u = _clamp(((v.co.x - wrist.x) * sign_x + 0.075) / 0.145, 0.0, 1.0)
            v_uv = _clamp((v.co.y - wrist.y + 0.180) / 0.345, 0.0, 1.0)
            uv_layer.data[li].uv = (u, v_uv)

    mat = _make_material(
        f"M_Hand_{hand}",
        HAND_COLORS_RGBA[hand],
        roughness=0.52,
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
