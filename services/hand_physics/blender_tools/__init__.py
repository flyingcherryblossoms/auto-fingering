"""Headless Blender asset builder and exporter for the canonical M hand and 88-key piano."""

from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
HAND_PHYSICS_DIR = TOOLS_DIR.parent
REPO_ROOT = HAND_PHYSICS_DIR.parent.parent
DEFAULT_BLEND_PATH = REPO_ROOT / "assets" / "hands" / "m-hand.blend"
DEFAULT_PUBLIC_HANDS_DIR = REPO_ROOT / "public" / "assets" / "hands"
DEFAULT_MJCF_PATH = HAND_PHYSICS_DIR / "assets" / "piano_hands_m.xml"

__all__ = [
    "TOOLS_DIR",
    "HAND_PHYSICS_DIR",
    "REPO_ROOT",
    "DEFAULT_BLEND_PATH",
    "DEFAULT_PUBLIC_HANDS_DIR",
    "DEFAULT_MJCF_PATH",
]
