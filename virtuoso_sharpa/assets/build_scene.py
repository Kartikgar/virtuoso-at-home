"""Programmatic builder for the 146-DoF Virtuoso-Sharpa MuJoCo scene.

Combines:
  - 88-key spring-loaded RoboPianist piano (qpos[0:88])
  - Torso pedestal + dual 7-DoF Tianji M6_CCS arms (qpos[88:95], qpos[117:124])
  - Dual 22-DoF Sharpa Wave hands with official visual STLs + fast primitive
    collision geometry for MuJoCo Warp (qpos[95:117], qpos[124:146])

Outputs:
  - assets/virtuoso_146dof.xml
  - assets/scene_metadata.json
"""

from __future__ import annotations

import json
import math
import pathlib
import xml.etree.ElementTree as ET
from typing import Any

import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from virtuoso_sharpa.spec import (
    FINGERTIP_SITE_NAMES,
    NUM_ARM_JOINTS,
    NUM_FINGER_JOINTS,
    NUM_FINGERTIPS,
    NUM_KEYS,
    NUM_ROBOT_JOINTS,
    PALM_SITE_NAMES,
    QPOS_KEYS,
    QPOS_LEFT_ARM,
    QPOS_LEFT_HAND,
    QPOS_RIGHT_ARM,
    QPOS_RIGHT_HAND,
    QPOS_ROBOT,
    TOTAL_DOFS,
)

# ---------------------------------------------------------------------------
# Piano geometry constants (exact RoboPianist dimensions)
# ---------------------------------------------------------------------------
NUM_WHITE_KEYS = 52
WHITE_KEY_WIDTH = 0.0225
WHITE_KEY_LENGTH = 0.15
WHITE_KEY_HEIGHT = WHITE_KEY_WIDTH
SPACING_BETWEEN_WHITE_KEYS = 0.001
PIANO_LENGTH = NUM_WHITE_KEYS * WHITE_KEY_WIDTH + (NUM_WHITE_KEYS - 1) * SPACING_BETWEEN_WHITE_KEYS

BLACK_KEY_WIDTH = 0.01
BLACK_KEY_LENGTH = 0.09
BLACK_KEY_HEIGHT = 0.018
BLACK_OFFSET_FROM_WHITE = 0.0125

WHITE_KEY_X_OFFSET = 0.0
WHITE_KEY_Z_OFFSET = WHITE_KEY_HEIGHT / 2.0
BLACK_KEY_X_OFFSET = -WHITE_KEY_LENGTH / 2.0 + BLACK_KEY_LENGTH / 2.0
BLACK_KEY_Z_OFFSET = WHITE_KEY_HEIGHT + BLACK_OFFSET_FROM_WHITE - BLACK_KEY_HEIGHT / 2.0

BASE_HEIGHT = 0.04
BASE_LENGTH = 0.10
BASE_WIDTH = PIANO_LENGTH
BASE_X_OFFSET = -WHITE_KEY_LENGTH / 2.0 - 0.5 * BASE_LENGTH - 0.002  # -0.127
BASE_POS = np.array([BASE_X_OFFSET, 0.0, BASE_HEIGHT / 2.0])  # [-0.127, 0.0, 0.02]
PIANO_WORLD_POS = np.array([0.0, 0.0, 0.099])

WHITE_KEY_TRAVEL_DISTANCE = 0.01
WHITE_KEY_MAX_ANGLE = math.atan(WHITE_KEY_TRAVEL_DISTANCE / WHITE_KEY_LENGTH)
BLACK_KEY_TRAVEL_DISTANCE = 0.008
BLACK_KEY_MAX_ANGLE = math.atan(BLACK_KEY_TRAVEL_DISTANCE / BLACK_KEY_LENGTH)

WHITE_KEY_MASS = 0.04
BLACK_KEY_MASS = 0.02
KEY_SPRINGREF_RAD = -1.0 * math.pi / 180.0
KEY_STIFFNESS = 2.0
KEY_DAMPING = 0.05
KEY_ARMATURE = 0.001

# Key press coordinates in key-local X (world frame adds piano_pos + key_pos)
WHITE_PRESS_X_WORLD = 0.045
BLACK_PRESS_X_WORLD = -0.005

# ---------------------------------------------------------------------------
# Torso & Tianji M6_CCS constants (exact Virtuoso rig.bin + arm.xacro)
# ---------------------------------------------------------------------------
TORSO_ROOT_POS = np.array([0.5901, 0.0005, -0.7456])
TORSO_ROOT_QUAT = np.array([0.0, 0.0, 0.0, 1.0])  # w, x, y, z (180 deg around Z)
TORSO_TOP_POS = np.array([0.0, 0.0, 0.981])

LEFT_SHOULDER_POS = np.array([0.0, 0.037, 0.14])
LEFT_SHOULDER_QUAT = np.array([0.70710528, -0.70710828, 0.0, 0.0])
RIGHT_SHOULDER_POS = np.array([0.0, -0.037, 0.14])
RIGHT_SHOULDER_QUAT = np.array([0.70710528, 0.70710828, 0.0, 0.0])

WRIST_FLANGE_POS = np.array([0.0, -0.101, 0.0])
LEFT_FLANGE_QUAT = np.array([0.0, 0.0, 0.70710678, -0.70710678])
RIGHT_FLANGE_QUAT = np.array([0.70710678, 0.70710678, 0.0, 0.0])

PALM_SITE_LOCAL_POS = np.array([0.0, 0.0, 0.08])

PI = math.pi
# Tianji M6_CCS 7-DoF link chain from m6_ccs_description/xacro/arm.xacro
TIANJI_LINKS: list[dict[str, Any]] = [
    {
        "idx": 1,
        "joint_xyz": [0.0, 0.0, 0.1745],
        "joint_rpy": [0.0, 0.0, 0.0],
        "range": [-PI * 178 / 180, PI * 178 / 180],
        "effort": 108.0,
        "kp": 400.0,
        "kv": 40.0,
        "armature": 0.08,
        "damping": 2.0,
        "mass": 1.9705,
        "com": [0.00002347, 0.00557150, -0.03075998],
        "inertia": [0.00492293, 0.00526513, 0.00188107, 0.00000550, 0.00000193, 0.00033232],
        "mesh_l": "tianji_link1",
        "mesh_r": "tianji_link1",
    },
    {
        "idx": 2,
        "joint_xyz": [0.0, 0.0, 0.0],
        "joint_rpy": [PI / 2, 0.0, 0.0],
        "range": [-PI * 118 / 180, PI * 118 / 180],
        "effort": 108.0,
        "kp": 400.0,
        "kv": 40.0,
        "armature": 0.08,
        "damping": 2.0,
        "mass": 2.24398,
        "com": [0.00013483, 0.06170460, 0.00950639],
        "inertia": [0.01194933, 0.00361581, 0.01098356, 0.00000336, 0.00000091, -0.00132804],
        "mesh_l": "tianji_link2",
        "mesh_r": "tianji_link2_r",
    },
    {
        "idx": 3,
        "joint_xyz": [0.0, 0.287, 0.0],
        "joint_rpy": [-PI / 2, 0.0, 0.0],
        "range": [-PI * 168 / 180, PI * 168 / 180],
        "effort": 66.0,
        "kp": 300.0,
        "kv": 30.0,
        "armature": 0.05,
        "damping": 1.5,
        "mass": 1.9242,
        "com": [0.00968562, 0.00246599, -0.04627302],
        "inertia": [0.00718224, 0.00762563, 0.00178597, 0.00004413, 0.00089552, 0.00022096],
        "mesh_l": "tianji_link3",
        "mesh_r": "tianji_link3",
    },
    {
        "idx": 4,
        "joint_xyz": [0.018, 0.0, 0.0],
        "joint_rpy": [-PI / 2, 0.0, PI],
        "range": [-PI * 143 / 180, PI * 58 / 180],
        "effort": 66.0,
        "kp": 300.0,
        "kv": 30.0,
        "armature": 0.05,
        "damping": 1.5,
        "mass": 1.6085,
        "com": [0.00850411, -0.04718223, 0.00941509],
        "inertia": [0.00580480, 0.00223807, 0.00533060, -0.00066669, -0.00012722, 0.00070523],
        "mesh_l": "tianji_link4",
        "mesh_r": "tianji_link4",
    },
    {
        "idx": 5,
        "joint_xyz": [0.018, -0.314, 0.0],
        "joint_rpy": [-PI / 2, 0.0, PI],
        "range": [-PI * 168 / 180, PI * 168 / 180],
        "effort": 18.0,
        "kp": 140.0,
        "kv": 14.0,
        "armature": 0.02,
        "damping": 0.8,
        "mass": 2.0883,
        "com": [-0.00051127, -0.00101064, -0.11271739],
        "inertia": [0.00626603, 0.00564387, 0.00243632, 0.00004009, -0.00005338, 0.00006193],
        "mesh_l": "tianji_link5",
        "mesh_r": "tianji_link5_r",
        "mirror_com_xy": True,
    },
    {
        "idx": 6,
        "joint_xyz": [0.0, 0.0, 0.0],
        "joint_rpy": [PI / 2, -PI / 2, 0.0],
        "range": [-PI * 58 / 180, PI * 58 / 180],
        "effort": 18.0,
        "kp": 140.0,
        "kv": 14.0,
        "armature": 0.02,
        "damping": 0.8,
        "mass": 0.72496,
        "com": [0.00032659, -0.00531336, 0.00030182],
        "inertia": [0.00046040, 0.00051716, 0.00042521, -0.00000189, -0.00000083, -0.00000346],
        "mesh_l": "tianji_link6",
        "mesh_r": "tianji_link6",
        "mirror_com_yz": True,
    },
    {
        "idx": 7,
        "joint_xyz": [0.0, 0.0, 0.0],
        "joint_rpy": [PI / 2, -PI / 2, 0.0],
        "range": [-PI * 78 / 180, PI * 78 / 180],
        "effort": 18.0,
        "kp": 140.0,
        "kv": 14.0,
        "armature": 0.02,
        "damping": 0.8,
        "mass": 0.68606,
        "com": [-0.00009108, -0.03153255, 0.00889371],
        "inertia": [0.00173687, 0.00089035, 0.00139406, -0.00000345, -0.00000116, 0.00030680],
        "mesh_l": "tianji_link7",
        "mesh_r": "tianji_link7_r",
    },
]


def _fmt(vals: Any) -> str:
    return " ".join(f"{float(v):.8g}" for v in vals)


def _rpy_to_mj_quat(rpy: list[float]) -> np.ndarray:
    """Convert URDF extrinsic XYZ (roll, pitch, yaw) to MuJoCo (w, x, y, z) quat."""
    xyzw = Rotation.from_euler("xyz", rpy).as_quat()
    return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)


def _export_tianji_stl_meshes(root_dir: pathlib.Path) -> pathlib.Path:
    """Convert Tianji M6_CCS .glb visual meshes to clean binary .stl files."""
    src_dir = root_dir / "third_party/robot-descriptions-tianji/m6_ccs_description/meshes"
    out_dir = root_dir / "assets/meshes/tianji"
    out_dir.mkdir(parents=True, exist_ok=True)

    mesh_specs = [
        ("base.glb", "tianji_base.stl", None),
        ("link1.glb", "tianji_link1.stl", None),
        ("link2.glb", "tianji_link2.stl", None),
        ("link2.glb", "tianji_link2_r.stl", np.array([1.0, 1.0, -1.0])),
        ("link3.glb", "tianji_link3.stl", None),
        ("link4.glb", "tianji_link4.stl", None),
        ("link5.glb", "tianji_link5.stl", None),
        ("link5.glb", "tianji_link5_r.stl", np.array([1.0, -1.0, 1.0])),
        ("link6.glb", "tianji_link6.stl", None),
        ("link7.glb", "tianji_link7.stl", None),
        ("link7_r.glb", "tianji_link7_r.stl", None),
    ]
    for src_name, dst_name, mirror_scale in mesh_specs:
        dst_path = out_dir / dst_name
        if dst_path.exists():
            continue
        mesh = trimesh.load(src_dir / src_name, force="mesh")
        if mirror_scale is not None:
            mesh = mesh.copy()
            mesh.vertices = mesh.vertices * mirror_scale
            mesh.faces = mesh.faces[:, ::-1]
        mesh.export(dst_path, file_type="stl")

    return out_dir


def _build_piano_key_specs() -> list[dict[str, Any]]:
    """Build exact 88-key RoboPianist specifications sorted 0 (A0) .. 87 (C8)."""
    white_key_indices = [
        0, 2, 3, 5, 7, 8, 10, 12, 14, 15, 17, 19, 20, 22, 24, 26, 27, 29, 31,
        32, 34, 36, 38, 39, 41, 43, 44, 46, 48, 50, 51, 53, 55, 56, 58, 60, 62,
        63, 65, 67, 68, 70, 72, 74, 75, 77, 79, 80, 82, 84, 86, 87,
    ]
    black_twin_indices = [4, 6, 16, 18, 28, 30, 40, 42, 52, 54, 64, 66, 76, 78]
    black_triplet_indices = [
        1, 9, 11, 13, 21, 23, 25, 33, 35, 37, 45, 47, 49, 57, 59, 61, 69, 71,
        73, 81, 83, 85,
    ]

    pitch = WHITE_KEY_WIDTH + SPACING_BETWEEN_WHITE_KEYS
    keys: dict[int, dict[str, Any]] = {}

    for i, key_idx in enumerate(white_key_indices):
        y = -PIANO_LENGTH * 0.5 + WHITE_KEY_WIDTH * 0.5 + i * pitch
        keys[key_idx] = {
            "idx": key_idx,
            "is_black": False,
            "pos": [WHITE_KEY_X_OFFSET, y, WHITE_KEY_Z_OFFSET],
            "max_angle": WHITE_KEY_MAX_ANGLE,
            "press_pos": [
                PIANO_WORLD_POS[0] + WHITE_PRESS_X_WORLD,
                PIANO_WORLD_POS[1] + y,
                PIANO_WORLD_POS[2] + WHITE_KEY_HEIGHT,
            ],
        }

    # Lone black key on far left (A#0 = key 1)
    y_lone = WHITE_KEY_WIDTH + 0.5 * (-PIANO_LENGTH + SPACING_BETWEEN_WHITE_KEYS)
    keys[black_triplet_indices[0]] = {
        "idx": black_triplet_indices[0],
        "is_black": True,
        "pos": [BLACK_KEY_X_OFFSET, y_lone, BLACK_KEY_Z_OFFSET],
        "max_angle": BLACK_KEY_MAX_ANGLE,
        "press_pos": [
            PIANO_WORLD_POS[0] + BLACK_PRESS_X_WORLD,
            PIANO_WORLD_POS[1] + y_lone,
            PIANO_WORLD_POS[2] + WHITE_KEY_HEIGHT + BLACK_OFFSET_FROM_WHITE,
        ],
    }

    # Twin black keys
    n = 0
    for twin_i in range(2, NUM_WHITE_KEYS - 1, 7):
        for j in range(2):
            key_idx = black_twin_indices[n]
            y = -PIANO_LENGTH * 0.5 + (j + 1) * pitch + twin_i * pitch
            keys[key_idx] = {
                "idx": key_idx,
                "is_black": True,
                "pos": [BLACK_KEY_X_OFFSET, y, BLACK_KEY_Z_OFFSET],
                "max_angle": BLACK_KEY_MAX_ANGLE,
                "press_pos": [
                    PIANO_WORLD_POS[0] + BLACK_PRESS_X_WORLD,
                    PIANO_WORLD_POS[1] + y,
                    PIANO_WORLD_POS[2] + WHITE_KEY_HEIGHT + BLACK_OFFSET_FROM_WHITE,
                ],
            }
            n += 1

    # Triplet black keys
    n = 1
    for triplet_i in range(5, NUM_WHITE_KEYS - 1, 7):
        for j in range(3):
            key_idx = black_triplet_indices[n]
            y = -PIANO_LENGTH * 0.5 + (j + 1) * pitch + triplet_i * pitch
            keys[key_idx] = {
                "idx": key_idx,
                "is_black": True,
                "pos": [BLACK_KEY_X_OFFSET, y, BLACK_KEY_Z_OFFSET],
                "max_angle": BLACK_KEY_MAX_ANGLE,
                "press_pos": [
                    PIANO_WORLD_POS[0] + BLACK_PRESS_X_WORLD,
                    PIANO_WORLD_POS[1] + y,
                    PIANO_WORLD_POS[2] + WHITE_KEY_HEIGHT + BLACK_OFFSET_FROM_WHITE,
                ],
            }
            n += 1

    return [keys[i] for i in range(NUM_KEYS)]


def _append_sharpa_hand(
    parent_body: ET.Element,
    asset_el: ET.Element,
    actuator_el: ET.Element,
    contact_el: ET.Element,
    side: str,
    root_dir: pathlib.Path,
) -> None:
    """Import Sharpa Wave hand XML onto `parent_body` with primitive collision geoms."""
    hand_dir = root_dir / f"third_party/sharpa-urdf-usd-xml/wave_01/{side}_sharpa_wave"
    xml_path = hand_dir / f"{side}_sharpa_wave_with_flange.xml"
    tree = ET.parse(xml_path)
    src_root = tree.getroot()

    # Prefix mesh names by side to avoid left/right asset name collisions
    mesh_name_map: dict[str, str] = {}
    mesh_rel_prefix = f"../third_party/sharpa-urdf-usd-xml/wave_01/{side}_sharpa_wave/meshes"
    src_asset = src_root.find("asset")
    assert src_asset is not None
    visual_meshes_used: set[str] = set()

    # Collect visual meshes only (group="1")
    src_worldbody = src_root.find("worldbody")
    assert src_worldbody is not None
    for geom in src_worldbody.iter("geom"):
        if geom.attrib.get("group") == "1" and "mesh" in geom.attrib:
            visual_meshes_used.add(geom.attrib["mesh"])

    for m_el in src_asset.findall("mesh"):
        orig_name = m_el.attrib["name"]
        if orig_name not in visual_meshes_used:
            continue
        new_name = f"{side}_sharpa_{orig_name}"
        mesh_name_map[orig_name] = new_name
        ET.SubElement(
            asset_el,
            "mesh",
            name=new_name,
            file=f"{mesh_rel_prefix}/{m_el.attrib['file']}",
        )

    # Collision bitmasks:
    #   piano keys & base: contype=0, conaffinity=1
    #   left hand:         contype=5 (bits 0+2), conaffinity=2 (bit 1) -> hits keys & right hand
    #   right hand:        contype=3 (bits 0+1), conaffinity=4 (bit 2) -> hits keys & left hand
    if side == "left":
        contype, conaffinity = "5", "2"
        flange_quat = LEFT_FLANGE_QUAT
    else:
        contype, conaffinity = "3", "4"
        flange_quat = RIGHT_FLANGE_QUAT

    # Recursive body copy replacing heavy group="3" STL colliders with primitives
    def copy_body(src_b: ET.Element, dst_parent: ET.Element, is_root: bool = False) -> ET.Element:
        b_name = src_b.attrib["name"]
        attrs = dict(src_b.attrib)
        if is_root:
            attrs["pos"] = _fmt(WRIST_FLANGE_POS)
            attrs["quat"] = _fmt(flange_quat)
            attrs["gravcomp"] = "1"
        dst_b = ET.SubElement(dst_parent, "body", attrs)

        for child in src_b:
            tag = child.tag
            if tag == "inertial":
                ET.SubElement(dst_b, "inertial", dict(child.attrib))
            elif tag == "joint":
                ET.SubElement(dst_b, "joint", dict(child.attrib))
            elif tag == "geom":
                # Keep visual meshes only (group="1"); skip heavy group="3" STL colliders
                if child.attrib.get("group") == "1":
                    g_attrs = dict(child.attrib)
                    if "mesh" in g_attrs:
                        g_attrs["mesh"] = mesh_name_map[g_attrs["mesh"]]
                    if "name" in g_attrs and not g_attrs["name"].startswith(side):
                        g_attrs["name"] = f"{side}_{g_attrs['name']}"
                    g_attrs["contype"] = "0"
                    g_attrs["conaffinity"] = "0"
                    g_attrs["density"] = "0"
                    # Polish visual colors: sleek metallic charcoal hand + subtle teal elastomer tips
                    if "elastomer" in g_attrs.get("mesh", "") or "elastomer" in g_attrs.get("name", ""):
                        g_attrs["rgba"] = "0.18 0.72 0.65 1"
                    else:
                        g_attrs["rgba"] = "0.86 0.88 0.92 1"
                    ET.SubElement(dst_b, "geom", g_attrs)
            elif tag == "body":
                copy_body(child, dst_b, is_root=False)

        # Add clean primitive collision geoms (group="3") and canonical sites
        if is_root:
            # Palm collision box + canonical palm site for arm IK
            ET.SubElement(
                dst_b,
                "geom",
                name=f"{side}_palm_col",
                type="box",
                pos="0 0 0.072",
                size="0.015 0.036 0.040",
                group="3",
                contype=contype,
                conaffinity=conaffinity,
                density="0",
                rgba="0.3 0.5 0.9 0.3",
            )
            ET.SubElement(
                dst_b,
                "site",
                name=f"{side}_palm",
                pos=_fmt(PALM_SITE_LOCAL_POS),
                size="0.008",
                rgba="0.1 0.8 1.0 0.6",
                group="4",
            )
        elif b_name.endswith("_thumb_DP"):
            ET.SubElement(
                dst_b,
                "geom",
                name=f"{side}_thumb_tip_col",
                type="capsule",
                fromto="0.016 0.0005 0 0.0235 0.0005 0",
                size="0.0072",
                group="3",
                contype=contype,
                conaffinity=conaffinity,
                density="0",
                **{"class": "elastomer_geom"},
                rgba="0.2 0.9 0.4 0.35",
            )
            ET.SubElement(
                dst_b,
                "site",
                name=f"{side}_thumb_tip",
                pos="0.024 0.0072 0",
                size="0.004",
                rgba="1.0 0.3 0.2 0.9",
                group="4",
            )
        elif b_name.endswith("_DP"):
            # Index / Middle / Ring / Pinky distal phalanx
            finger = b_name[len(side) + 1 : -3]  # e.g. "index"
            ET.SubElement(
                dst_b,
                "geom",
                name=f"{side}_{finger}_tip_col",
                type="capsule",
                fromto="0.013 0.001 0 0.021 0.001 0",
                size="0.0065",
                group="3",
                contype=contype,
                conaffinity=conaffinity,
                density="0",
                **{"class": "elastomer_geom"},
                rgba="0.2 0.9 0.4 0.35",
            )
            ET.SubElement(
                dst_b,
                "site",
                name=f"{side}_{finger}_tip",
                pos="0.022 0.0070 0",
                size="0.004",
                rgba="1.0 0.3 0.2 0.9",
                group="4",
            )
        elif b_name.endswith("_MP"):
            ET.SubElement(
                dst_b,
                "geom",
                name=f"{b_name}_col",
                type="capsule",
                fromto="0.006 0 0 0.025 0 0",
                size="0.0062",
                group="3",
                contype=contype,
                conaffinity=conaffinity,
                density="0",
                rgba="0.5 0.5 0.9 0.25",
            )
        elif b_name.endswith("_thumb_PP"):
            ET.SubElement(
                dst_b,
                "geom",
                name=f"{b_name}_col",
                type="capsule",
                fromto="0.010 0 0 0.032 0 0",
                size="0.0072",
                group="3",
                contype=contype,
                conaffinity=conaffinity,
                density="0",
                rgba="0.5 0.5 0.9 0.25",
            )

        return dst_b

    src_hand_root = src_worldbody.find("body")
    assert src_hand_root is not None
    copy_body(src_hand_root, parent_body, is_root=True)

    # Copy actuators with official kp/dampratio and slightly boosted PIP/DIP authority for crisp key presses
    src_act = src_root.find("actuator")
    assert src_act is not None
    for act in src_act.findall("position"):
        a_attrs = dict(act.attrib)
        jname = a_attrs["joint"]
        # Ensure distal finger joints can reliably depress both white (~1.3N) and black (~2.8N) keys
        if jname.endswith("_PIP") or jname.endswith("_DIP") or jname.endswith("_IP"):
            a_attrs["kp"] = "1.8"
        a_attrs["forcerange"] = "-5.0 5.0"
        ET.SubElement(actuator_el, "position", a_attrs)

    # Copy contact excludes
    src_contact = src_root.find("contact")
    if src_contact is not None:
        for exc in src_contact.findall("exclude"):
            b1 = exc.attrib["body1"]
            b2 = exc.attrib["body2"]
            if b1 != b2:
                ET.SubElement(contact_el, "exclude", body1=b1, body2=b2)


def _append_tianji_arm(
    torso_top: ET.Element,
    asset_el: ET.Element,
    actuator_el: ET.Element,
    contact_el: ET.Element,
    side: str,
    root_dir: pathlib.Path,
) -> None:
    """Append one 7-DoF Tianji M6_CCS arm + attached 22-DoF Sharpa Wave hand."""
    direction = 1.0 if side == "left" else -1.0
    sh_pos = LEFT_SHOULDER_POS if side == "left" else RIGHT_SHOULDER_POS
    sh_quat = LEFT_SHOULDER_QUAT if side == "left" else RIGHT_SHOULDER_QUAT

    base_body = ET.SubElement(
        torso_top,
        "body",
        name=f"{side}_base_link",
        pos=_fmt(sh_pos),
        quat=_fmt(sh_quat),
    )
    ET.SubElement(
        base_body,
        "inertial",
        pos="0.00032267 4.798e-05 0.04066353",
        mass="1.1962",
        fullinertia="0.00107329 0.00107003 0.00127315 -1.68e-06 -1.05e-05 -3.43e-06",
    )
    ET.SubElement(
        base_body,
        "geom",
        name=f"{side}_base_visual",
        type="mesh",
        mesh="tianji_base",
        group="1",
        contype="0",
        conaffinity="0",
        density="0",
        rgba="0.22 0.24 0.28 1",
    )

    parent = base_body
    for spec in TIANJI_LINKS:
        i = spec["idx"]
        q = _rpy_to_mj_quat(spec["joint_rpy"])
        link_body = ET.SubElement(
            parent,
            "body",
            name=f"{side}_link{i}",
            pos=_fmt(spec["joint_xyz"]),
            quat=_fmt(q),
            gravcomp="1",
        )
        com = list(spec["com"])
        ixx, iyy, izz, ixy, ixz, iyz = spec["inertia"]
        if spec.get("mirror_com_xy"):
            com[0] *= direction
            com[1] *= direction
            ixz *= direction
            iyz *= direction
        if spec.get("mirror_com_yz"):
            com[1] *= direction
            com[2] *= direction
            ixy *= direction
            ixz *= direction
        ET.SubElement(
            link_body,
            "inertial",
            pos=_fmt(com),
            mass=f"{spec['mass']:.6g}",
            fullinertia=_fmt([ixx, iyy, izz, ixy, ixz, iyz]),
        )
        jname = f"{side}_joint{i}"
        ET.SubElement(
            link_body,
            "joint",
            name=jname,
            type="hinge",
            pos="0 0 0",
            axis="0 0 1",
            range=_fmt(spec["range"]),
            armature=f"{spec['armature']:.4g}",
            damping=f"{spec['damping']:.4g}",
        )
        mesh_name = spec["mesh_l"] if side == "left" else spec["mesh_r"]
        rgba = "0.90 0.91 0.93 1" if i % 2 == 1 else "0.20 0.22 0.26 1"
        ET.SubElement(
            link_body,
            "geom",
            name=f"{side}_link{i}_visual",
            type="mesh",
            mesh=mesh_name,
            group="1",
            contype="0",
            conaffinity="0",
            density="0",
            rgba=rgba,
        )
        ET.SubElement(
            actuator_el,
            "position",
            name=f"{jname}_ctrl",
            joint=jname,
            kp=f"{spec['kp']:.4g}",
            kv=f"{spec['kv']:.4g}",
            ctrlrange=_fmt(spec["range"]),
            forcerange=_fmt([-spec["effort"], spec["effort"]]),
        )
        parent = link_body

    # Attach 22-DoF Sharpa Wave hand to link7 wrist flange
    _append_sharpa_hand(parent, asset_el, actuator_el, contact_el, side, root_dir)


def _solve_home_keyframe(model: mujoco.MjModel) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve ergonomic piano-playing home posture for both arms and hands.

    Places:
      - Left palm above C3-C4 region (y = -0.14 m), palm facing -Z, fingers pointing -X
      - Right palm above C5-G5 region (y = +0.14 m), palm facing -Z, fingers pointing -X
      - Fingertips hovering ~2.5 cm above white keys (z ~ 0.147 m)
    """
    data = mujoco.MjData(model)
    qpos = np.zeros(model.nq, dtype=np.float64)

    # Set comfortable arched piano posture on both hands
    finger_defaults = {
        "thumb_CMC_FE": 0.45,
        "thumb_CMC_AA": 0.05,
        "thumb_MCP_FE": 0.25,
        "thumb_MCP_AA": 0.0,
        "thumb_IP": 0.20,
        "index_MCP_FE": 0.35,
        "index_MCP_AA": 0.0,
        "index_PIP": 0.45,
        "index_DIP": 0.20,
        "middle_MCP_FE": 0.38,
        "middle_MCP_AA": 0.0,
        "middle_PIP": 0.48,
        "middle_DIP": 0.20,
        "ring_MCP_FE": 0.36,
        "ring_MCP_AA": 0.0,
        "ring_PIP": 0.46,
        "ring_DIP": 0.20,
        "pinky_CMC": 0.05,
        "pinky_MCP_FE": 0.30,
        "pinky_MCP_AA": 0.0,
        "pinky_PIP": 0.40,
        "pinky_DIP": 0.18,
    }
    for jid in range(model.njnt):
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        for suffix, val in finger_defaults.items():
            if jname and jname.endswith(suffix):
                lo, hi = model.jnt_range[jid]
                qpos[model.jnt_qposadr[jid]] = np.clip(val, lo, hi)

    # Desired palm rotation matrix in world frame:
    #   +X_hand -> -Z_world (palmar surface facing DOWN toward keys)
    #   +Y_hand -> -Y_world (left thumb at -Y_hand -> +Y_world inner; right thumb at +Y_hand -> -Y_world inner)
    #   +Z_hand -> -X_world (fingers pointing forward toward piano backbar)
    # Verify det(R) = +1: columns = [[-0,0,-1], [0,-1,0], [-1,0,0]] -> det = -1*(-1)*(-1) = -1? Wait!
    # Check: (-Z) x (-Y) = -(Z x Y) = -(-X) = +X != -X!
    # Let's check actual hand axes carefully using MuJoCo right here!
    # Wait:
    #   For LEFT hand: thumb is at y=-0.026, pinky at y=+0.026. If +Z_hand -> -X_world and thumb (-Y_hand) -> +Y_world (inner),
    #   then +Y_hand -> -Y_world, and +X_hand = Y_hand x Z_hand = (-Y_world) x (-X_world) = -Z_world!
    #   Wait: det([[0,0,-1],[0,-1,0],[-1,0,0]]) = (-1)*(0 - (-1)*(-1)) = +1!
    #   Let's check explicitly:
    #   c0 = [0, 0, -1], c1 = [0, -1, 0], c2 = [-1, 0, 0]
    #   c0 x c1 = [0,0,-1] x [0,-1,0] = [-1, 0, 0] = c2! YES! Right-handed (det = +1)!
    #   NOW CHECK RIGHT HAND: thumb is at y=+0.026, pinky at y=-0.026!
    #   For RIGHT hand, thumb (+Y_hand) must point INNER = -Y_world!
    #   So +Y_hand -> -Y_world, +Z_hand -> -X_world, +X_hand -> -Z_world —Wait:
    #   For LEFT hand, thumb is at -Y_hand, so if +Y_hand -> -Y_world, then thumb (-Y_hand) -> +Y_world (INNER)!
    #   For RIGHT hand, thumb is at +Y_hand, so if +Y_hand -> -Y_world, then thumb (+Y_hand) -> -Y_world (INNER)!
    #   WAIT A SECOND! That means BOTH left and right hands use the EXACT SAME rotation matrix
    #   R_target = [[0, 0, -1], [0, -1, 0], [-1, 0, 0]]?!
    #   Let's double check palmar flexion direction for BOTH left and right hands!!
    #   Look at right_index_MCP_VL in XML: pos="0.001 0.0303 0.1254" quat="0.499998 -0.500002 -0.5 -0.5"
    #   Same quat as left_index_MCP_VL! So flexing MCP_FE bends fingers toward +X_hand on BOTH hands!
    #   When +X_hand -> -Z_world, flexing bends fingers DOWNWARD toward the keys on BOTH hands!
    #   AND on left hand, thumb (-Y_hand) is at +Y_world (inner/right), pinky (+Y_hand) is at -Y_world (outer/left)!
    #   AND on right hand, thumb (+Y_hand) is at -Y_world (inner/left), pinky (-Y_hand) is at +Y_world (outer/right)!
    #   Slight natural tilt: pitch fingers slightly downward by ~8 deg around Y_world so wrist is slightly elevated.
    R_base = np.array(
        [
            [0.0, 0.0, -1.0],
            [0.0, -1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    R_tilt = Rotation.from_euler("y", -0.08).as_matrix()  # slight natural downward pitch
    R_target_left = R_tilt @ R_base
    R_target_right = R_tilt @ R_base

    # Human-pianist ergonomic seeds: elbows comfortably down at torso sides,
    # forearms horizontal extending toward keys, all 7 joints >= 20 deg inside limits.
    qpos[QPOS_LEFT_ARM] = np.array([-1.56, 1.21, 1.93, -2.13, 1.42, 0.48, -0.50])
    qpos[QPOS_RIGHT_ARM] = np.array([1.57, 1.25, -1.94, -2.12, -1.47, 0.48, 0.51])

    # Target palm positions centered over TwinkleTwinkleRousseau left/right regions
    targets = [
        ("left", QPOS_LEFT_ARM, np.array([0.126, -0.140, 0.200]), R_target_left),
        ("right", QPOS_RIGHT_ARM, np.array([0.126, 0.140, 0.200]), R_target_right),
    ]

    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)

    for side, arm_slice, pos_tgt, rot_tgt in targets:
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_palm")
        j_start = arm_slice.start
        j_end = arm_slice.stop
        arm_lo = np.array([model.jnt_range[j][0] for j in range(j_start, j_end)])
        arm_hi = np.array([model.jnt_range[j][1] for j in range(j_start, j_end)])
        q_pref = qpos[arm_slice].copy()

        for step in range(250):
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            p_cur = data.site_xpos[sid]
            R_cur = data.site_xmat[sid].reshape(3, 3)

            e_pos = pos_tgt - p_cur
            e_rot = Rotation.from_matrix(rot_tgt @ R_cur.T).as_rotvec()
            err = np.concatenate([e_pos, e_rot])
            if np.linalg.norm(e_pos) < 1e-6 and np.linalg.norm(e_rot) < 1e-5:
                break

            mujoco.mj_jacSite(model, data, jacp, jacr, sid)
            J = np.vstack([jacp[:, arm_slice], jacr[:, arm_slice]])  # (6, 7)
            lam = 0.01
            J_pinv = J.T @ np.linalg.inv(J @ J.T + (lam**2) * np.eye(6))
            null_proj = np.eye(7) - J_pinv @ J
            k_null = 0.05 if step < 150 else 0.0
            dq = J_pinv @ (0.7 * err) + null_proj @ (k_null * (q_pref - qpos[arm_slice]))
            dq = np.clip(dq, -0.15, 0.15)
            qpos[arm_slice] = np.clip(qpos[arm_slice] + dq, arm_lo + 0.05, arm_hi - 0.05)

    # Fine-tune palm Z so lowest fingertip hovers ~0.025 m above white key top (0.1215 -> tip z ~ 0.1465)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    for side, arm_slice, pos_tgt, rot_tgt in targets:
        tip_names = [n for n in FINGERTIP_SITE_NAMES if n.startswith(side)]
        tip_zs = [data.site_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, n)][2] for n in tip_names]
        min_tip_z = min(tip_zs)
        desired_min_tip_z = PIANO_WORLD_POS[2] + WHITE_KEY_HEIGHT + 0.025  # 0.1465 m
        dz = desired_min_tip_z - min_tip_z
        pos_tgt_adj = pos_tgt + np.array([0.0, 0.0, dz])

        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_palm")
        j_start, j_end = arm_slice.start, arm_slice.stop
        arm_lo = np.array([model.jnt_range[j][0] for j in range(j_start, j_end)])
        arm_hi = np.array([model.jnt_range[j][1] for j in range(j_start, j_end)])
        q_pref = qpos[arm_slice].copy()
        for step in range(150):
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            p_cur = data.site_xpos[sid]
            R_cur = data.site_xmat[sid].reshape(3, 3)
            e_pos = pos_tgt_adj - p_cur
            e_rot = Rotation.from_matrix(rot_tgt @ R_cur.T).as_rotvec()
            err = np.concatenate([e_pos, e_rot])
            if np.linalg.norm(e_pos) < 1e-6 and np.linalg.norm(e_rot) < 1e-5:
                break
            mujoco.mj_jacSite(model, data, jacp, jacr, sid)
            J = np.vstack([jacp[:, arm_slice], jacr[:, arm_slice]])
            J_pinv = J.T @ np.linalg.inv(J @ J.T + (0.01**2) * np.eye(6))
            null_proj = np.eye(7) - J_pinv @ J
            k_null = 0.02 if step < 80 else 0.0
            dq = J_pinv @ (0.7 * err) + null_proj @ (k_null * (q_pref - qpos[arm_slice]))
            qpos[arm_slice] = np.clip(qpos[arm_slice] + np.clip(dq, -0.1, 0.1), arm_lo + 0.05, arm_hi - 0.05)

    # Final forward check and extract wrist_home_poses
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    wrist_home_poses: dict[str, Any] = {}
    for side in ("left", "right"):
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_palm")
        p = data.site_xpos[sid].copy()
        R = data.site_xmat[sid].reshape(3, 3).copy()
        xyzw = Rotation.from_matrix(R).as_quat()
        quat_wxyz = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)
        wrist_home_poses[side] = {
            "pos": p.tolist(),
            "quat": quat_wxyz.tolist(),
            "rotmat": R.tolist(),
        }

    return qpos, wrist_home_poses


def _extract_arm_kinematics(model: mujoco.MjModel) -> dict[str, Any]:
    """Extract exact MuJoCo body/joint kinematic chain from world to left/right palm sites."""
    data = mujoco.MjData(model)
    data.qpos[:] = 0.0
    mujoco.mj_forward(model, data)

    kin: dict[str, Any] = {}
    for side in ("left", "right"):
        base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_base_link")
        base_pos = data.xpos[base_bid].copy()
        base_rot = data.xmat[base_bid].reshape(3, 3).copy()
        base_xyzw = Rotation.from_matrix(base_rot).as_quat()
        base_quat = np.array([base_xyzw[3], base_xyzw[0], base_xyzw[1], base_xyzw[2]])

        joints_chain = []
        for idx in range(1, 8):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_link{idx}")
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_joint{idx}")
            joints_chain.append(
                {
                    "name": f"{side}_joint{idx}",
                    "body_pos": model.body_pos[bid].tolist(),
                    "body_quat": model.body_quat[bid].tolist(),
                    "axis": model.jnt_axis[jid].tolist(),
                    "range": model.jnt_range[jid].tolist(),
                }
            )

        # Rigid transform from link7 frame to palm site frame
        link7_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_link7")
        palm_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_palm")
        R7 = data.xmat[link7_bid].reshape(3, 3)
        p7 = data.xpos[link7_bid]
        Rp = data.site_xmat[palm_sid].reshape(3, 3)
        pp = data.site_xpos[palm_sid]

        rel_pos = (R7.T @ (pp - p7)).tolist()
        rel_R = R7.T @ Rp
        rel_xyzw = Rotation.from_matrix(rel_R).as_quat()
        rel_quat = [float(rel_xyzw[3]), float(rel_xyzw[0]), float(rel_xyzw[1]), float(rel_xyzw[2])]

        kin[side] = {
            "base_pos": base_pos.tolist(),
            "base_quat": base_quat.tolist(),
            "joints": joints_chain,
            "ee_rel_pos": rel_pos,
            "ee_rel_quat": rel_quat,
        }
    return kin


def build_virtuoso_scene(
    root_dir: str | pathlib.Path = ".",
    xml_out: str | pathlib.Path | None = None,
    meta_out: str | pathlib.Path | None = None,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Generate `assets/virtuoso_146dof.xml` and `assets/scene_metadata.json`."""
    root_path = pathlib.Path(root_dir).resolve()
    xml_path = pathlib.Path(xml_out) if xml_out else root_path / "assets/virtuoso_146dof.xml"
    meta_path = pathlib.Path(meta_out) if meta_out else root_path / "assets/scene_metadata.json"
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Convert Tianji GLB meshes to STL
    _export_tianji_stl_meshes(root_path)

    # 2. Construct MJCF XML tree
    mjcf = ET.Element("mujoco", model="virtuoso_sharpa_146dof")
    ET.SubElement(mjcf, "compiler", angle="radian", autolimits="true")
    ET.SubElement(
        mjcf,
        "option",
        timestep="0.004",
        integrator="implicitfast",
        iterations="20",
        ls_iterations="20",
        cone="pyramidal",
        gravity="0 0 -9.81",
    )
    ET.SubElement(mjcf, "size", njmax="320", nconmax="64")

    # Visual settings for crisp offscreen HD rendering
    visual = ET.SubElement(mjcf, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="720", fovy="45")
    ET.SubElement(visual, "headlight", diffuse="0.55 0.55 0.58", ambient="0.28 0.28 0.30", specular="0.3 0.3 0.3")
    ET.SubElement(visual, "quality", shadowsize="2048")

    # Assets
    asset = ET.SubElement(mjcf, "asset")
    ET.SubElement(
        asset,
        "texture",
        name="skybox",
        type="skybox",
        builtin="gradient",
        rgb1="0.16 0.19 0.24",
        rgb2="0.07 0.08 0.11",
        width="512",
        height="512",
    )
    ET.SubElement(
        asset,
        "texture",
        name="floor_tex",
        type="2d",
        builtin="checker",
        rgb1="0.18 0.19 0.21",
        rgb2="0.14 0.15 0.17",
        width="512",
        height="512",
        mark="edge",
        markrgb="0.22 0.23 0.25",
    )
    ET.SubElement(
        asset,
        "material",
        name="floor_mat",
        texture="floor_tex",
        texrepeat="8 8",
        reflectance="0.08",
    )
    ET.SubElement(asset, "material", name="white_key_mat", rgba="0.94 0.93 0.90 1", specular="0.35", shininess="0.5")
    ET.SubElement(asset, "material", name="black_key_mat", rgba="0.08 0.08 0.10 1", specular="0.45", shininess="0.6")
    ET.SubElement(asset, "material", name="piano_case_mat", rgba="0.10 0.09 0.11 1", specular="0.35", shininess="0.4")

    # Tianji STL mesh assets
    tianji_mesh_names = [
        "tianji_base",
        "tianji_link1",
        "tianji_link2",
        "tianji_link2_r",
        "tianji_link3",
        "tianji_link4",
        "tianji_link5",
        "tianji_link5_r",
        "tianji_link6",
        "tianji_link7",
        "tianji_link7_r",
    ]
    for mname in tianji_mesh_names:
        ET.SubElement(asset, "mesh", name=mname, file=f"meshes/tianji/{mname}.stl")

    # Defaults (piano keys + Sharpa joint & elastomer classes)
    default = ET.SubElement(mjcf, "default")

    d_white = ET.SubElement(default, "default", **{"class": "white_key"})
    ET.SubElement(
        d_white,
        "geom",
        type="box",
        material="white_key_mat",
        size=_fmt([WHITE_KEY_LENGTH / 2, WHITE_KEY_WIDTH / 2, WHITE_KEY_HEIGHT / 2]),
        mass=f"{WHITE_KEY_MASS}",
        contype="0",
        conaffinity="1",
        friction="0.4 0.005 0.0001",
    )
    ET.SubElement(
        d_white,
        "joint",
        type="hinge",
        axis="0 1 0",
        pos=_fmt([-WHITE_KEY_LENGTH / 2, 0.0, 0.0]),
        damping=f"{KEY_DAMPING}",
        armature=f"{KEY_ARMATURE}",
        stiffness=f"{KEY_STIFFNESS}",
        springref=f"{KEY_SPRINGREF_RAD:.8f}",
        range=_fmt([0.0, WHITE_KEY_MAX_ANGLE]),
        solreflimit="0.005 1.0",
        solimplimit="0.95 0.99 0.0005",
    )

    d_black = ET.SubElement(default, "default", **{"class": "black_key"})
    ET.SubElement(
        d_black,
        "geom",
        type="box",
        material="black_key_mat",
        size=_fmt([BLACK_KEY_LENGTH / 2, BLACK_KEY_WIDTH / 2, BLACK_KEY_HEIGHT / 2]),
        mass=f"{BLACK_KEY_MASS}",
        contype="0",
        conaffinity="1",
        friction="0.4 0.005 0.0001",
    )
    ET.SubElement(
        d_black,
        "joint",
        type="hinge",
        axis="0 1 0",
        pos=_fmt([-BLACK_KEY_LENGTH / 2, 0.0, 0.0]),
        damping=f"{KEY_DAMPING}",
        armature=f"{KEY_ARMATURE}",
        stiffness=f"{KEY_STIFFNESS}",
        springref=f"{KEY_SPRINGREF_RAD:.8f}",
        range=_fmt([0.0, BLACK_KEY_MAX_ANGLE]),
        solreflimit="0.005 1.0",
        solimplimit="0.95 0.99 0.0005",
    )

    # Sharpa joint defaults (official frictionloss + safe GPU armature >= 0.0015 for implicitfast stability)
    sharpa_joint_classes = [
        ("CMC_joint", "0.0032", "0.132", "0.01"),
        ("PCMC_joint", "0.0015", "0.012", "0.005"),
        ("MCP_joint", "0.00265", "0.07456", "0.01"),
        ("PIP_joint", "0.0015", "0.01276", "0.005"),
        ("DIP_joint", "0.0015", "0.00379", "0.005"),
    ]
    for cname, arm, fl, damp in sharpa_joint_classes:
        dc = ET.SubElement(default, "default", **{"class": cname})
        ET.SubElement(dc, "joint", armature=arm, frictionloss=fl, damping=damp)

    d_elas = ET.SubElement(default, "default", **{"class": "elastomer_geom"})
    ET.SubElement(d_elas, "geom", solref="0.02 0.95", solimp="0.9 0.95 0.001", friction="0.8 0.005 0.0001")

    # Worldbody
    worldbody = ET.SubElement(mjcf, "worldbody")
    ET.SubElement(
        worldbody,
        "light",
        name="key_light",
        pos="0.4 -0.4 1.6",
        dir="-0.25 0.25 -1.0",
        diffuse="0.95 0.94 0.92",
        specular="0.35 0.35 0.35",
        castshadow="true",
    )
    ET.SubElement(
        worldbody,
        "light",
        name="fill_light",
        pos="-0.3 0.6 1.2",
        dir="0.2 -0.3 -1.0",
        diffuse="0.40 0.45 0.55",
        specular="0.15 0.15 0.15",
        castshadow="false",
    )
    ET.SubElement(
        worldbody,
        "geom",
        name="floor",
        type="plane",
        pos="0 0 -0.7456",
        size="4 4 0.1",
        material="floor_mat",
        contype="0",
        conaffinity="0",
    )

    # Cameras for evaluation video rendering
    ET.SubElement(
        worldbody,
        "camera",
        name="hero_cam",
        pos="0.58 -0.62 0.56",
        xyaxes="0.72 0.69 0.0 -0.35 0.36 0.86",
        fovy="44",
    )
    ET.SubElement(
        worldbody,
        "camera",
        name="top_cam",
        pos="0.08 0.0 0.88",
        xyaxes="0.0 1.0 0.0 -1.0 0.0 0.0",
        fovy="50",
    )
    ET.SubElement(
        worldbody,
        "camera",
        name="front_cam",
        pos="-0.55 0.0 0.52",
        xyaxes="0.0 -1.0 0.0 0.55 0.0 0.83",
        fovy="46",
    )

    # ------------------------------------------------------------------
    # 3. Piano (qpos[0:88])
    # ------------------------------------------------------------------
    piano_body = ET.SubElement(worldbody, "body", name="piano", pos=_fmt(PIANO_WORLD_POS))

    # Piano backbar base at [-0.127, 0, 0.02]
    piano_base = ET.SubElement(piano_body, "body", name="piano_base", pos=_fmt(BASE_POS))
    ET.SubElement(
        piano_base,
        "geom",
        name="piano_base_geom",
        type="box",
        size=_fmt([BASE_LENGTH / 2, BASE_WIDTH / 2, BASE_HEIGHT / 2]),
        material="piano_case_mat",
        contype="0",
        conaffinity="1",
    )
    # Visual keyboard chassis & stand (non-colliding so keys swing freely)
    ET.SubElement(
        piano_body,
        "geom",
        name="piano_bed_visual",
        type="box",
        pos="-0.035 0 -0.026",
        size=_fmt([0.145, PIANO_LENGTH / 2 + 0.03, 0.024]),
        material="piano_case_mat",
        group="1",
        contype="0",
        conaffinity="0",
    )
    ET.SubElement(
        piano_body,
        "geom",
        name="piano_cheek_left",
        type="box",
        pos="-0.035 -0.628 0.005",
        size="0.145 0.017 0.040",
        material="piano_case_mat",
        group="1",
        contype="0",
        conaffinity="0",
    )
    ET.SubElement(
        piano_body,
        "geom",
        name="piano_cheek_right",
        type="box",
        pos="-0.035 0.628 0.005",
        size="0.145 0.017 0.040",
        material="piano_case_mat",
        group="1",
        contype="0",
        conaffinity="0",
    )
    # Piano stand legs down to floor (z = -0.7456 - 0.099 = -0.8446)
    for leg_idx, ly in enumerate((-0.56, 0.56)):
        ET.SubElement(
            piano_body,
            "geom",
            name=f"piano_leg_{leg_idx}",
            type="box",
            pos=_fmt([-0.04, ly, -0.445]),
            size="0.035 0.025 0.40",
            material="piano_case_mat",
            group="1",
            contype="0",
            conaffinity="0",
        )

    key_specs = _build_piano_key_specs()
    key_geom_names: list[str] = []
    for ks in key_specs:
        idx = ks["idx"]
        kclass = "black_key" if ks["is_black"] else "white_key"
        prefix = "black" if ks["is_black"] else "white"
        kb = ET.SubElement(piano_body, "body", name=f"{prefix}_key_{idx}", pos=_fmt(ks["pos"]))
        gname = f"key_geom_{idx}"
        key_geom_names.append(gname)
        ET.SubElement(kb, "geom", name=gname, **{"class": kclass})
        ET.SubElement(kb, "joint", name=f"key_joint_{idx}", **{"class": kclass})

    # ------------------------------------------------------------------
    # 4. Torso + Dual Tianji Arms + Dual Sharpa Hands (qpos[88:146])
    # ------------------------------------------------------------------
    actuator = ET.SubElement(mjcf, "actuator")
    contact = ET.SubElement(mjcf, "contact")

    torso_root = ET.SubElement(
        worldbody,
        "body",
        name="torso_root",
        pos=_fmt(TORSO_ROOT_POS),
        quat=_fmt(TORSO_ROOT_QUAT),
    )
    # Visual torso pedestal & column (non-colliding)
    ET.SubElement(
        torso_root,
        "geom",
        name="pedestal_base_visual",
        type="box",
        pos="0 0 0.06",
        size="0.22 0.24 0.06",
        rgba="0.16 0.17 0.20 1",
        group="1",
        contype="0",
        conaffinity="0",
    )
    ET.SubElement(
        torso_root,
        "geom",
        name="pedestal_column_visual",
        type="cylinder",
        pos="0 0 0.52",
        size="0.065 0.46",
        rgba="0.22 0.24 0.28 1",
        group="1",
        contype="0",
        conaffinity="0",
    )

    torso_top = ET.SubElement(torso_root, "body", name="torso_top", pos=_fmt(TORSO_TOP_POS))
    ET.SubElement(
        torso_top,
        "geom",
        name="torso_chest_visual",
        type="box",
        pos="0 0 0.11",
        size="0.07 0.055 0.12",
        rgba="0.18 0.20 0.24 1",
        group="1",
        contype="0",
        conaffinity="0",
    )

    # Order matters for qpos layout: LEFT first (88:117), then RIGHT (117:146)
    _append_tianji_arm(torso_top, asset, actuator, contact, "left", root_path)
    _append_tianji_arm(torso_top, asset, actuator, contact, "right", root_path)

    # Write initial XML without home keyframe, compile, verify DoFs, then solve & bake home keyframe
    ET.indent(mjcf, space="  ")
    ET.ElementTree(mjcf).write(xml_path, encoding="utf-8", xml_declaration=False)

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    assert model.nq == TOTAL_DOFS, f"Expected nq={TOTAL_DOFS}, got {model.nq}"
    assert model.nv == TOTAL_DOFS, f"Expected nv={TOTAL_DOFS}, got {model.nv}"
    assert model.nu == NUM_ROBOT_JOINTS, f"Expected nu={NUM_ROBOT_JOINTS}, got {model.nu}"

    q_home, wrist_home_poses = _solve_home_keyframe(model)
    ctrl_home = q_home[QPOS_ROBOT].copy()

    # Bake <key name="home"/> into XML and rewrite
    keyframe_el = ET.SubElement(mjcf, "keyframe")
    ET.SubElement(
        keyframe_el,
        "key",
        name="home",
        qpos=_fmt(q_home),
        ctrl=_fmt(ctrl_home),
    )
    ET.indent(mjcf, space="  ")
    ET.ElementTree(mjcf).write(xml_path, encoding="utf-8", xml_declaration=False)

    # Reload final XML to verify clean compilation and extract metadata
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    joint_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(model.njnt)]
    actuator_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in range(model.nu)]

    # Verify canonical sites exist
    for sname in list(FINGERTIP_SITE_NAMES) + list(PALM_SITE_NAMES):
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, sname)
        assert sid >= 0, f"Missing required site: {sname}"

    arm_limits = np.vstack([model.jnt_range[QPOS_LEFT_ARM], model.jnt_range[QPOS_RIGHT_ARM]])
    finger_limits = np.vstack([model.jnt_range[QPOS_LEFT_HAND], model.jnt_range[QPOS_RIGHT_HAND]])
    assert arm_limits.shape == (NUM_ARM_JOINTS, 2)
    assert finger_limits.shape == (NUM_FINGER_JOINTS, 2)

    q_arm_home = np.concatenate([q_home[QPOS_LEFT_ARM], q_home[QPOS_RIGHT_ARM]])
    q_finger_home = np.concatenate([q_home[QPOS_LEFT_HAND], q_home[QPOS_RIGHT_HAND]])

    arm_kinematics = _extract_arm_kinematics(model)

    metadata: dict[str, Any] = {
        "total_dofs": TOTAL_DOFS,
        "num_keys": NUM_KEYS,
        "num_arm_joints": NUM_ARM_JOINTS,
        "num_finger_joints": NUM_FINGER_JOINTS,
        "num_fingertips": NUM_FINGERTIPS,
        "key_press_pos": [ks["press_pos"] for ks in key_specs],
        "key_is_black": [bool(ks["is_black"]) for ks in key_specs],
        "key_max_angle": [float(ks["max_angle"]) for ks in key_specs],
        "key_geom_names": key_geom_names,
        "q_home": q_home.tolist(),
        "ctrl_home": ctrl_home.tolist(),
        "q_arm_home": q_arm_home.tolist(),
        "q_finger_home": q_finger_home.tolist(),
        "arm_limits": arm_limits.tolist(),
        "finger_limits": finger_limits.tolist(),
        "wrist_home_poses": wrist_home_poses,
        "arm_kinematics": arm_kinematics,
        "site_names": list(FINGERTIP_SITE_NAMES),
        "palm_site_names": list(PALM_SITE_NAMES),
        "joint_names": joint_names,
        "actuator_names": actuator_names,
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return xml_path, meta_path


if __name__ == "__main__":
    xml_p, meta_p = build_virtuoso_scene(".")
    print(f"Built scene: {xml_p}")
    print(f"Saved metadata: {meta_p}")
