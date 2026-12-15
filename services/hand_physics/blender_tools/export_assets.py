"""Headless exporter reading ONLY `assets/hands/m-hand.blend` to produce:

- `public/assets/hands/hand-left.glb`
- `public/assets/hands/hand-right.glb`
- `public/assets/hands/hand-manifest.json`
- `services/hand_physics/assets/piano_hands_m.xml`

Run via:
    blender --background assets/hands/m-hand.blend --python services/hand_physics/blender_tools/export_assets.py
"""

from __future__ import annotations

import glob
import json
import math
import os
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# Ubuntu Blender 4.0.2 runs against /usr/bin/python3.12 without system numpy;
# attach the project's .venv-physics site-packages if numpy is missing.
try:
    import numpy  # noqa: F401
except ModuleNotFoundError:
    _repo = Path(__file__).resolve().parents[3]
    for _site in sorted(glob.glob(str(_repo / ".venv-physics" / "lib" / "python*" / "site-packages"))):
        if _site not in sys.path:
            sys.path.append(_site)

import bpy
from mathutils import Matrix, Quaternion, Vector


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _read_glb_nodes(glb_path: Path) -> dict[str, dict]:
    """Parse glTF JSON chunk from a .glb file and return nodes keyed by name."""
    with glb_path.open("rb") as f:
        magic, _version, _total_len = struct.unpack("<III", f.read(12))
        if magic != 0x46546C67:
            raise ValueError(f"Invalid GLB magic in {glb_path}: {hex(magic)}")
        chunk_len, chunk_type = struct.unpack("<II", f.read(8))
        if chunk_type != 0x4E4F534A:
            raise ValueError(f"Expected JSON chunk first in {glb_path}")
        gltf = json.loads(f.read(chunk_len).decode("utf-8"))
    nodes: dict[str, dict] = {}
    for node in gltf.get("nodes", []):
        name = node.get("name")
        if name:
            nodes[name] = node
    return nodes


def _export_hand_glb(hand: str, out_path: Path) -> dict[str, dict]:
    """Export ONLY the isolated `LH` or `RH` collection armature + mesh to `.glb`."""
    col = bpy.data.collections.get(hand)
    if col is None:
        raise RuntimeError(f"Collection '{hand}' not found in m-hand.blend")

    bpy.ops.object.select_all(action="DESELECT")
    for obj in col.objects:
        obj.select_set(True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=False,
        export_skins=True,
        export_def_bones=False,
        export_colors=True,
        export_texcoords=True,
        export_normals=True,
        export_animations=False,
        export_cameras=False,
        export_lights=False,
    )
    return _read_glb_nodes(out_path)


def _fmt_vec(vals: list[float] | tuple[float, ...] | Vector, precision: int = 8) -> str:
    return " ".join(f"{float(v):.{precision}g}" for v in vals)


def _fmt_quat_wxyz(q: Quaternion, precision: int = 8) -> str:
    q = q.normalized()
    return f"{q.w:.{precision}g} {q.x:.{precision}g} {q.y:.{precision}g} {q.z:.{precision}g}"


def _build_hand_manifest_and_xml_data(
    hand: str,
    glb_nodes: dict[str, dict],
) -> tuple[dict, dict]:
    """Extract canonical rest transforms, local axes, sites, and colliders from `bpy.data`."""
    arm_obj = bpy.data.objects[f"{hand}_Armature"]
    mesh_obj = bpy.data.objects[f"{hand}_Mesh"]
    meta = json.loads(arm_obj["hand_meta_json"])
    prefix = meta["prefix"]

    # Armature object transform should be identity; incorporate matrix_world for completeness.
    arm_world = arm_obj.matrix_world
    bones_data = arm_obj.data.bones

    bone_world_mats: dict[str, Matrix] = {}
    ordered_bones = [arm_obj.data.bones[f"{prefix}_{s}"] for s in meta["boneSuffixes"]]
    for b in ordered_bones:
        bone_world_mats[b.name] = arm_world @ b.matrix_local

    # Check Armature node transform in GLB
    arm_node = glb_nodes.get(arm_obj.name, {})
    if "translation" in arm_node or "rotation" in arm_node:
        raise RuntimeError(
            f"Expected identity transform on {arm_obj.name} in GLB, got {arm_node}"
        )

    # Group DOFs by bone while preserving exact canonical order
    dofs_by_bone: dict[str, list[dict]] = {b.name: [] for b in bones_data}
    flat_dofs: list[dict] = []

    for dof in meta["dofs"]:
        bname = dof["bone"]
        m_world = bone_world_mats[bname]
        r_inv = m_world.to_3x3().inverted()
        world_axis = Vector(dof["world_axis"]).normalized()
        local_axis = (r_inv @ world_axis).normalized()

        # In glTF: root node translation is in Armature (world glTF Y-up) space: (x, z, -y)
        # while rotational joint axes are in the bone's own glTF local rest space,
        # which equals the Blender bone local space identically (`M_root_gl = C @ M_bl`).
        if dof["kind"] == "translation":
            gltf_axis = [float(world_axis.x), float(world_axis.z), float(-world_axis.y)]
        else:
            gltf_axis = [float(local_axis.x), float(local_axis.y), float(local_axis.z)]

        compose_order = len(dofs_by_bone[bname])
        entry = {
            "index": int(dof["index"]),
            "name": dof["name"],
            "mjcfJoint": f"{prefix}_{dof['name']}",
            "bone": bname,
            "kind": dof["kind"],
            "gltfAxis": gltf_axis,
            "mjcfAxisLocal": [float(local_axis.x), float(local_axis.y), float(local_axis.z)],
            "worldRestAxisMj": [float(world_axis.x), float(world_axis.y), float(world_axis.z)],
            "refValueM": float(dof["ref_value_m"]),
            "range": [float(dof["range"][0]), float(dof["range"][1])],
            "composeOrder": compose_order,
            "damping": float(dof["damping"]),
            "armature": float(dof["armature"]),
            "forcerange": [float(dof["forcerange"][0]), float(dof["forcerange"][1])],
            "defaultPdGains": {
                "kp": float(dof["pd_kp"]),
                "kd": float(dof["pd_kd"]),
            },
        }
        dofs_by_bone[bname].append(entry)
        flat_dofs.append(entry)

    bones_manifest: dict[str, dict] = {}
    bones_mjcf: dict[str, dict] = {}

    ordered_bones = [arm_obj.data.bones[f"{prefix}_{s}"] for s in meta["boneSuffixes"]]
    for b in ordered_bones:
        bname = b.name
        parent_name = b.parent.name if b.parent else None
        m_world = bone_world_mats[bname]
        if parent_name is None:
            m_rel = m_world
        else:
            m_rel = bone_world_mats[parent_name].inverted() @ m_world

        pos_mj = m_rel.translation
        quat_mj = m_rel.to_3x3().to_quaternion().normalized()
        world_pos_mj = m_world.translation
        world_quat_mj = m_world.to_3x3().to_quaternion().normalized()

        # Verify against actual exported GLB node TRS
        node = glb_nodes.get(bname)
        if node is None:
            raise RuntimeError(f"Bone {bname} missing from exported GLB nodes")
        gl_pos = [float(x) for x in node.get("translation", [0.0, 0.0, 0.0])]
        gl_quat_xyzw = [float(x) for x in node.get("rotation", [0.0, 0.0, 0.0, 1.0])]

        bones_manifest[bname] = {
            "parent": parent_name,
            "restPosition": gl_pos,
            "restQuaternionXYZW": gl_quat_xyzw,
            "worldRestPositionM": [float(world_pos_mj.x), float(world_pos_mj.y), float(world_pos_mj.z)],
            "worldRestQuaternionWXYZ": [
                float(world_quat_mj.w),
                float(world_quat_mj.x),
                float(world_quat_mj.y),
                float(world_quat_mj.z),
            ],
            "lengthM": float((b.tail_local - b.head_local).length),
            "dofs": dofs_by_bone[bname],
        }

        # Transform collider capsule endpoints from world into this bone's local frame
        col_spec = meta["colliders"][bname]
        m_inv = m_world.inverted()
        local_capsules = []
        for cap in col_spec["capsules"]:
            p0 = m_inv @ Vector(cap["from"])
            p1 = m_inv @ Vector(cap["to"])
            local_capsules.append({
                "from": [float(p0.x), float(p0.y), float(p0.z)],
                "to": [float(p1.x), float(p1.y), float(p1.z)],
                "radius": float(cap["radius"]),
            })

        bones_mjcf[bname] = {
            "name": bname,
            "parent": parent_name,
            "pos": pos_mj,
            "quat": quat_mj,
            "dofs": dofs_by_bone[bname],
            "mass": float(col_spec["mass"]),
            "contype": int(col_spec["contype"]),
            "conaffinity": int(col_spec["conaffinity"]),
            "capsules": local_capsules,
        }

    manifest_hand = {
        "glbPath": f"/assets/hands/hand-{'left' if hand == 'LH' else 'right'}.glb",
        "armatureName": arm_obj.name,
        "meshName": mesh_obj.name,
        "colorHex": meta["colorHex"],
        "restWristWorldMjM": meta["restWristWorldMjM"],
        "restWristProtocolMm": meta["restWristProtocolMm"],
        "quaternionOrder": "local_right_multiply_in_dof_order",
        "boneSuffixes": meta["boneSuffixes"],
        "bones": bones_manifest,
        "dofs": flat_dofs,
        "sites": meta["sites"],
        "wristFade": meta["wristFade"],
    }

    mjcf_hand = {
        "hand": hand,
        "prefix": prefix,
        "bones": bones_mjcf,
        "dofs": flat_dofs,
        "sites": meta["sites"],
    }
    return manifest_hand, mjcf_hand


def _collect_piano_from_blend() -> tuple[dict, dict, list[dict]]:
    col = bpy.data.collections.get("PianoKeys88")
    if col is None:
        raise RuntimeError("Collection 'PianoKeys88' not found in m-hand.blend")

    fallboard = None
    keybed = None
    keys: list[dict] = []
    for obj in col.objects:
        part = obj.get("piano_part")
        if part == "fallboard":
            fallboard = json.loads(obj["bounds_json"])
        elif part == "keybed":
            keybed = json.loads(obj["bounds_json"])
        elif part == "key":
            keys.append(json.loads(obj["key_meta_json"]))

    if fallboard is None or keybed is None or len(keys) != 88:
        raise RuntimeError(f"Incomplete PianoKeys88 in blend (keys={len(keys)})")

    keys.sort(key=lambda k: int(k["midi"]))
    return fallboard, keybed, keys


def _write_mjcf(
    out_xml: Path,
    fallboard: dict,
    keybed: dict,
    keys: list[dict],
    hands_mjcf: dict[str, dict],
) -> None:
    root = ET.Element("mujoco", {"model": "piano_hands_m"})
    ET.SubElement(root, "compiler", {
        "angle": "radian",
        "coordinate": "local",
        "inertiafromgeom": "auto",
    })
    ET.SubElement(root, "option", {
        "timestep": "0.002",
        "gravity": "0 0 -9.81",
        "integrator": "implicitfast",
        "cone": "pyramidal",
        "noslip_iterations": "3",
        "impratio": "1.0",
    })

    # Defaults
    default = ET.SubElement(root, "default")
    d_key = ET.SubElement(default, "default", {"class": "piano_key"})
    ET.SubElement(d_key, "geom", {
        "type": "box",
        "condim": "4",
        "friction": "0.45 0.01 0.002",
        "solref": "0.012 1.15",
        "solimp": "0.90 0.96 0.001 0.5 2",
        "contype": "4",
        "conaffinity": "0",
        "margin": "0.0",
    })
    ET.SubElement(d_key, "joint", {
        "type": "hinge",
        "axis": "1 0 0",
        "limited": "true",
        "armature": "0.0002",
        "solreflimit": "0.002 1.0",
        "solimplimit": "0.995 0.999 0.0001",
    })

    d_phalanx = ET.SubElement(default, "default", {"class": "hand_phalanx"})
    ET.SubElement(d_phalanx, "geom", {
        "type": "capsule",
        "condim": "4",
        "friction": "0.65 0.015 0.003",
        "solref": "0.010 1.15",
        "solimp": "0.90 0.96 0.001 0.5 2",
    })
    ET.SubElement(d_phalanx, "joint", {
        "solreflimit": "0.002 1.0",
        "solimplimit": "0.995 0.999 0.0001",
    })

    d_palm = ET.SubElement(default, "default", {"class": "hand_palm"})
    ET.SubElement(d_palm, "geom", {
        "type": "capsule",
        "condim": "3",
        "friction": "0.50 0.01 0.002",
        "solref": "0.012 1.15",
        "solimp": "0.90 0.96 0.001 0.5 2",
    })
    ET.SubElement(d_palm, "joint", {
        "solreflimit": "0.002 1.0",
        "solimplimit": "0.995 0.999 0.0001",
    })

    # Assets (visual materials for MuJoCo viewer / offline sanity)
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "material", {"name": "mat_white_key", "rgba": "0.95 0.96 0.96 1"})
    ET.SubElement(asset, "material", {"name": "mat_black_key", "rgba": "0.10 0.13 0.14 1"})
    ET.SubElement(asset, "material", {"name": "mat_fallboard", "rgba": "0.13 0.20 0.20 1"})
    ET.SubElement(asset, "material", {"name": "mat_lh", "rgba": "0.318 0.271 0.749 0.85"})
    ET.SubElement(asset, "material", {"name": "mat_rh", "rgba": "0.000 0.467 0.396 0.85"})

    world = ET.SubElement(root, "worldbody")

    # Static piano cabinet elements: Fallboard & Keybed
    fb_pos = [
        0.5 * (fallboard["x0"] + fallboard["x1"]),
        0.5 * (fallboard["y0"] + fallboard["y1"]),
        0.5 * (fallboard["z0"] + fallboard["z1"]),
    ]
    fb_size = [
        0.5 * (fallboard["x1"] - fallboard["x0"]),
        0.5 * (fallboard["y1"] - fallboard["y0"]),
        0.5 * (fallboard["z1"] - fallboard["z0"]),
    ]
    ET.SubElement(world, "geom", {
        "name": "fallboard",
        "type": "box",
        "pos": _fmt_vec(fb_pos),
        "size": _fmt_vec(fb_size),
        "contype": "8",
        "conaffinity": "0",
        "material": "mat_fallboard",
    })

    kb_pos = [
        0.5 * (keybed["x0"] + keybed["x1"]),
        0.5 * (keybed["y0"] + keybed["y1"]),
        0.5 * (keybed["z0"] + keybed["z1"]),
    ]
    kb_size = [
        0.5 * (keybed["x1"] - keybed["x0"]),
        0.5 * (keybed["y1"] - keybed["y0"]),
        0.5 * (keybed["z1"] - keybed["z0"]),
    ]
    ET.SubElement(world, "geom", {
        "name": "keybed",
        "type": "box",
        "pos": _fmt_vec(kb_pos),
        "size": _fmt_vec(kb_size),
        "contype": "8",
        "conaffinity": "0",
        "material": "mat_fallboard",
    })

    # 88 Hinged Keys
    for k in keys:
        midi = int(k["midi"])
        is_black = bool(k["is_black"])
        kx = float(k["key_x_m"])
        hy = float(k["hinge_y_m"])
        hz = float(k["hinge_z_m"])
        lever = float(k["lever_m"])
        travel = float(k["travel_m"])
        thick = float(k["thickness_m"])
        max_angle = math.asin(travel / lever)

        body = ET.SubElement(world, "body", {
            "name": f"key_{midi}",
            "pos": _fmt_vec([kx, hy, hz]),
            "gravcomp": "1",
        })
        ET.SubElement(body, "joint", {
            "name": f"key_{midi}_hinge",
            "class": "piano_key",
            "range": f"0 {max_angle:.8g}",
            "stiffness": "1.15" if is_black else "1.40",
            "damping": "0.042" if is_black else "0.052",
            "springref": "-0.015",
        })

        if is_black:
            fy = float(k["front_y_m"]) - hy
            hw = float(k["half_width_m"])
            ET.SubElement(body, "geom", {
                "name": f"key_{midi}_geom",
                "class": "piano_key",
                "pos": _fmt_vec([0.0, 0.5 * fy, -0.5 * thick]),
                "size": _fmt_vec([hw, 0.5 * abs(fy), 0.5 * thick]),
                "mass": "0.036",
                "material": "mat_black_key",
            })
            ET.SubElement(body, "site", {
                "name": f"key_{midi}_front",
                "pos": _fmt_vec([0.0, fy, 0.0]),
                "size": "0.002",
            })
        else:
            fy = float(k["front_y_m"]) - hy
            cy = float(k["rear_cut_y_m"]) - hy
            fl = float(k["front_left_x_m"]) - kx
            fr = float(k["front_right_x_m"]) - kx
            rl = float(k["rear_left_x_m"]) - kx
            rr = float(k["rear_right_x_m"]) - kx
            ET.SubElement(body, "geom", {
                "name": f"key_{midi}_front_geom",
                "class": "piano_key",
                "pos": _fmt_vec([0.5 * (fl + fr), 0.5 * (fy + cy), -0.5 * thick]),
                "size": _fmt_vec([0.5 * (fr - fl), 0.5 * (cy - fy), 0.5 * thick]),
                "mass": "0.032",
                "material": "mat_white_key",
            })
            ET.SubElement(body, "geom", {
                "name": f"key_{midi}_rear_geom",
                "class": "piano_key",
                "pos": _fmt_vec([0.5 * (rl + rr), 0.5 * cy, -0.5 * thick]),
                "size": _fmt_vec([0.5 * (rr - rl), 0.5 * abs(cy), 0.5 * thick]),
                "mass": "0.020",
                "material": "mat_white_key",
            })
            ET.SubElement(body, "site", {
                "name": f"key_{midi}_front",
                "pos": _fmt_vec([0.0, fy, 0.0]),
                "size": "0.002",
            })

    # Hand kinematic trees
    for hand in ("LH", "RH"):
        hm = hands_mjcf[hand]
        prefix = hm["prefix"]
        mat_name = f"mat_{prefix}"
        bones = hm["bones"]
        children: dict[str | None, list[str]] = {}
        for bname, binfo in bones.items():
            children.setdefault(binfo["parent"], []).append(bname)

        # Map bone -> fingertip / distal sites on dp bones
        sites_by_bone: dict[str, list[dict]] = {}
        for skey in ("distal", "tip"):
            for f_str, sdata in hm["sites"][skey].items():
                sites_by_bone.setdefault(sdata["bone"], []).append({
                    "name": sdata["mjcfSite"],
                    "pos": sdata["localPosBoneM"],
                    "size": float(sdata.get("padRadiusM", 0.002)) if skey == "tip" else 0.002,
                    "rgba": "1 0.85 0.2 0.8" if skey == "tip" else "0.2 0.9 1 0.8",
                })
        sites_by_bone.setdefault(f"{prefix}_palm", []).append({
            "name": f"{prefix}_wrist_site",
            "pos": [0.0, 0.0, 0.0],
            "size": 0.003,
            "rgba": "1 1 1 0.8",
        })

        def emit_body(parent_el: ET.Element, bname: str) -> None:
            binfo = bones[bname]
            is_palm_part = any(bname.endswith(s) for s in ("forearm", "palm", "cmc4", "cmc5", "f1_mc"))
            cls_name = "hand_palm" if is_palm_part else "hand_phalanx"
            body_el = ET.SubElement(parent_el, "body", {
                "name": bname,
                "pos": _fmt_vec(binfo["pos"]),
                "quat": _fmt_quat_wxyz(binfo["quat"]),
            })

            for dof in binfo["dofs"]:
                j_attrs = {
                    "name": dof["mjcfJoint"],
                    "class": cls_name,
                    "type": "slide" if dof["kind"] == "translation" else "hinge",
                    "pos": "0 0 0",
                    "axis": _fmt_vec(dof["mjcfAxisLocal"]),
                    "limited": "true",
                    "range": f"{dof['range'][0]:.6g} {dof['range'][1]:.6g}",
                    "damping": f"{dof['damping']:.6g}",
                    "armature": f"{dof['armature']:.6g}",
                }
                if dof["kind"] == "translation" and abs(dof["refValueM"]) > 0.0:
                    j_attrs["ref"] = f"{dof['refValueM']:.8g}"
                ET.SubElement(body_el, "joint", j_attrs)

            caps = binfo["capsules"]
            per_cap_mass = binfo["mass"] / max(1, len(caps))
            for ci, cap in enumerate(caps):
                ET.SubElement(body_el, "geom", {
                    "name": f"{bname}_col{ci}" if len(caps) > 1 else f"{bname}_col",
                    "class": cls_name,
                    "fromto": _fmt_vec(cap["from"] + cap["to"]),
                    "size": f"{cap['radius']:.6g}",
                    "mass": f"{per_cap_mass:.6g}",
                    "contype": str(binfo["contype"]),
                    "conaffinity": str(binfo["conaffinity"]),
                    "material": mat_name,
                })

            for s in sites_by_bone.get(bname, []):
                ET.SubElement(body_el, "site", {
                    "name": s["name"],
                    "pos": _fmt_vec(s["pos"]),
                    "size": f"{min(s['size'], 0.0025):.6g}",
                    "rgba": s["rgba"],
                })

            for child_name in children.get(bname, []):
                emit_body(body_el, child_name)

        for root_bname in children.get(None, []):
            emit_body(world, root_bname)

    # Actuators (56 motor DOFs: LH 0..27 then RH 28..55)
    actuator = ET.SubElement(root, "actuator")
    for hand in ("LH", "RH"):
        for dof in hands_mjcf[hand]["dofs"]:
            lo, hi = dof["forcerange"]
            ET.SubElement(actuator, "motor", {
                "name": f"act_{dof['mjcfJoint']}",
                "joint": dof["mjcfJoint"],
                "ctrllimited": "true",
                "ctrlrange": f"{lo:.6g} {hi:.6g}",
            })

    ET.indent(root, space="  ")
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(out_xml, encoding="utf-8", xml_declaration=True)


def export_all(
    public_hands_dir: Path | None = None,
    mjcf_path: Path | None = None,
) -> None:
    repo = _repo_root()
    pub_dir = public_hands_dir or (repo / "public" / "assets" / "hands")
    xml_out = mjcf_path or (repo / "services" / "hand_physics" / "assets" / "piano_hands_m.xml")

    lh_glb = pub_dir / "hand-left.glb"
    rh_glb = pub_dir / "hand-right.glb"
    manifest_path = pub_dir / "hand-manifest.json"

    glb_nodes = {
        "LH": _export_hand_glb("LH", lh_glb),
        "RH": _export_hand_glb("RH", rh_glb),
    }

    fallboard, keybed, keys = _collect_piano_from_blend()

    hands_manifest = {}
    hands_mjcf = {}
    for hand in ("LH", "RH"):
        m_hand, x_hand = _build_hand_manifest_and_xml_data(hand, glb_nodes[hand])
        hands_manifest[hand] = m_hand
        hands_mjcf[hand] = x_hand

    joint_names = [d["name"] for d in hands_manifest["RH"]["dofs"]]
    bone_suffixes = list(hands_manifest["RH"].get("boneSuffixes") or [b.removeprefix("rh_") for b in hands_manifest["RH"]["bones"].keys()])

    manifest = {
        "version": 1,
        "handModel": "M",
        "units": {
            "assets": "m",
            "protocolTranslation": "mm",
            "protocolAngle": "rad",
        },
        "coordinateFrame": {
            "mujoco": "Z-up right-handed: +X A0->C8, +Y toward fallboard (y_mj = -y_svg_mm/1000), +Z up from white key top",
            "gltf": "Y-up right-handed: +X A0->C8, +Y up (z_mj), +Z toward pianist (-y_mj = +y_svg_mm/1000)",
        },
        "piano": {
            "minMidi": 21,
            "maxMidi": 108,
            "whiteKeyWidthM": 0.0235,
            "pianoWidthM": 52 * 0.0235,
            "fallboardRearYM": float(fallboard["y0"]),
            "blackKeyFrontYM": float(next(k["front_y_m"] for k in keys if k["is_black"])),
            "whiteKeyFrontYM": float(next(k["front_y_m"] for k in keys if not k["is_black"])),
            "whiteKeyTopZM": 0.0,
            "whiteKeyTravelM": 0.010,
            "blackKeyTopZM": 0.012,
            "blackKeyTravelM": 0.008,
        },
        "jointNames": joint_names,
        "boneSuffixes": bone_suffixes,
        "proportionsMm": {
            "metacarpal1LengthMm": 41.0,
            "baseFingerLengthMm": {"1": 59.0, "2": 75.0, "3": 83.0, "4": 78.0, "5": 64.0},
            "padRadiusMm": {"1": 8.0, "2": 6.6, "3": 6.8, "4": 6.4, "5": 5.7},
        },
        "hands": hands_manifest,
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    _write_mjcf(xml_out, fallboard, keybed, keys, hands_mjcf)

    print(
        f"[export_assets] Wrote {lh_glb} ({lh_glb.stat().st_size / 1024:.1f} KB), "
        f"{rh_glb} ({rh_glb.stat().st_size / 1024:.1f} KB), "
        f"{manifest_path}, and {xml_out}"
    )


if __name__ == "__main__":
    export_all()
