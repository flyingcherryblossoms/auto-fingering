"""Canonical Key Contact v1 protocol models, constants, and hashing."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Annotated, Literal, Sequence

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

HAND_SIM_PROTOCOL_VERSION: Literal[1] = 1
HAND_SIM_KEY_COUNT: int = 88
HAND_SIM_MIN_MIDI: int = 21
HAND_SIM_MAX_MIDI: int = 108
HAND_SIM_WHITE_KEY_COUNT: int = 52
HAND_SIM_MAX_OVERLAP_MM: float = 5.0
MM_PER_METER: float = 1000.0

PIANO_WHITE_KEY_W: float = 24.0
PIANO_BLACK_KEY_H: float = 100.0
PIANO_KEYS_Y: float = 20.0
PIANO_KEYBED_BOTTOM_Y: float = 162.0
REAL_WHITE_KEY_WIDTH_MM: float = 23.5
PIANO_MM_TO_PX: float = PIANO_WHITE_KEY_W / REAL_WHITE_KEY_WIDTH_MM
PIANO_PX_TO_MM: float = REAL_WHITE_KEY_WIDTH_MM / PIANO_WHITE_KEY_W

Hand = Literal["LH", "RH"]
Finger = Literal[1, 2, 3, 4, 5]
SpanPreset = Literal["S", "M", "L"]


@dataclass(frozen=True)
class WorldFrameMm:
    piano_min_midi: int = HAND_SIM_MIN_MIDI
    piano_max_midi: int = HAND_SIM_MAX_MIDI
    key_count: int = HAND_SIM_KEY_COUNT
    white_key_count: int = HAND_SIM_WHITE_KEY_COUNT
    white_key_width_mm: float = REAL_WHITE_KEY_WIDTH_MM
    piano_width_mm: float = HAND_SIM_WHITE_KEY_COUNT * REAL_WHITE_KEY_WIDTH_MM
    fallboard_rear_y_mm: float = PIANO_KEYS_Y * PIANO_PX_TO_MM
    black_key_front_y_mm: float = (PIANO_KEYS_Y + PIANO_BLACK_KEY_H) * PIANO_PX_TO_MM
    white_key_front_y_mm: float = PIANO_KEYBED_BOTTOM_Y * PIANO_PX_TO_MM
    white_key_top_z_mm: float = 0.0
    white_key_travel_mm: float = 10.0
    black_key_top_z_mm: float = 12.0
    black_key_travel_mm: float = 8.0


WORLD_FRAME_MM = WorldFrameMm()

M_HAND_PAD_RADIUS_MM: dict[int, float] = {
    1: 8.0,
    2: 6.6,
    3: 6.8,
    4: 6.4,
    5: 5.7,
}

BASE_FINGER_LENGTH_MM: dict[int, float] = {
    1: 59.0,
    2: 75.0,
    3: 83.0,
    4: 78.0,
    5: 64.0,
}

METACARPAL_1_LENGTH_MM: float = 41.0

# Canonical 28-DOF standard "M" hand skeleton joint list per hand.
# wrist_tx / wrist_ty / wrist_tz are in mm in protocol JSON (m in MJCF/glTF);
# all rotational DOFs are in radians.
M_HAND_JOINT_NAMES: tuple[str, ...] = (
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

M_HAND_BONE_SUFFIXES: tuple[str, ...] = (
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

_BLACK_SEMITONES: frozenset[int] = frozenset({1, 3, 6, 8, 10})
_SEMITONE_TO_KEY_POS: tuple[float, ...] = (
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
_SEMITONE_TO_WHITE_INDEX: tuple[int, ...] = (0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6)


def is_black_key(midi: int) -> bool:
    return (midi % 12) in _BLACK_SEMITONES


def key_pos(midi: int) -> float:
    octave = (midi // 12) - 1
    return octave * 7.0 + _SEMITONE_TO_KEY_POS[midi % 12]


def white_key_index(midi: int) -> int:
    octave = (midi // 12) - 1
    return octave * 7 + _SEMITONE_TO_WHITE_INDEX[midi % 12]


_A0_WHITE_INDEX: int = white_key_index(HAND_SIM_MIN_MIDI)


def midi_to_white_unit_x(midi: int) -> float:
    val = key_pos(midi) - _A0_WHITE_INDEX
    return max(0.35, min(float(HAND_SIM_WHITE_KEY_COUNT) - 0.35, val))


def key_x_mm(midi: int) -> float:
    """Convert a MIDI key (21..108) to world +X in mm aligned to the SVG keyboard."""
    return midi_to_white_unit_x(midi) * REAL_WHITE_KEY_WIDTH_MM


def hand_prefix(hand: Hand) -> Literal["lh", "rh"]:
    return "lh" if hand == "LH" else "rh"


def get_m_hand_prefixed_joint_names(hand: Hand) -> list[str]:
    prefix = hand_prefix(hand)
    return [f"{prefix}_{joint}" for joint in M_HAND_JOINT_NAMES]


def get_m_hand_bone_names(hand: Hand) -> list[str]:
    prefix = hand_prefix(hand)
    return [f"{prefix}_{bone}" for bone in M_HAND_BONE_SUFFIXES]


def _check_finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("Expected finite number")
    return float(value)


FiniteFloat = Annotated[float, AfterValidator(_check_finite)]
Vec3Mm = tuple[FiniteFloat, FiniteFloat, FiniteFloat]


class KeyContactInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    hand: Hand
    finger: Finger
    midi: int = Field(ge=HAND_SIM_MIN_MIDI, le=HAND_SIM_MAX_MIDI)
    startSec: FiniteFloat
    endSec: FiniteFloat
    noteUid: str | None = None
    silentSubstitution: bool | None = None
    arpeggioOrder: int | None = Field(default=None, ge=0)
    ambiguousArpeggio: bool | None = None
    phraseId: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _validate_interval(self) -> KeyContactInput:
        if self.endSec < self.startSec:
            raise ValueError("Invalid KeyContactInput: endSec < startSec")
        return self


class HandSimCacheStats(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cacheHits: int = Field(ge=0)
    recomputedWindows: int = Field(ge=0)
    preservedHands: int = Field(ge=0)
    totalWindows: int = Field(ge=0)
    readyWindows: int = Field(ge=0)
    cachedScores: int = Field(default=0, ge=0)


class HandSimRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    protocolVersion: Literal[1]
    contactsHash: str = Field(min_length=1)
    contacts: list[KeyContactInput]
    windowStartSec: FiniteFloat | None = None
    windowEndSec: FiniteFloat | None = None
    sampleRateHz: FiniteFloat | None = Field(default=None, gt=0.0, le=500.0)
    handSpanProfile: SpanPreset | None = None
    invalidatedPhraseIds: list[int] | None = None
    focusSec: FiniteFloat | None = None
    previousContactsHash: str | None = None
    sessionId: str | None = None
    focusEpoch: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _validate_window(self) -> HandSimRequest:
        if (
            self.windowStartSec is not None
            and self.windowEndSec is not None
            and self.windowEndSec < self.windowStartSec
        ):
            raise ValueError("Invalid HandSimRequest: windowEndSec < windowStartSec")
        return self


class HandSimHandState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    jointAngles: list[FiniteFloat] = Field(min_length=28, max_length=28)
    tipPositionsMm: list[Vec3Mm] = Field(min_length=5, max_length=5)
    wristMm: Vec3Mm
    hidden: bool
    timingDeviation: bool
    unorderedArpeggio: bool
    reasons: list[str]
    maxOverlapMm: FiniteFloat
    distalJointPositionsMm: list[Vec3Mm] | None = Field(
        default=None, min_length=5, max_length=5
    )


class HandSimHands(BaseModel):
    model_config = ConfigDict(extra="forbid")

    LH: HandSimHandState
    RH: HandSimHandState


class HandSimFrame(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timeSec: FiniteFloat
    hands: HandSimHands
    keyDepthsMm: list[FiniteFloat] = Field(min_length=88, max_length=88)
    extraMidis: list[int] | None = None


class HandSimResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    protocolVersion: Literal[1] = HAND_SIM_PROTOCOL_VERSION
    contactsHash: str = Field(min_length=1)
    handModel: Literal["M"] = "M"
    sampleRateHz: FiniteFloat = Field(gt=0.0)
    windowStartSec: FiniteFloat
    windowEndSec: FiniteFloat
    frames: list[HandSimFrame]
    complete: bool = True
    readyWindowIndices: list[int] | None = None
    totalWindows: int | None = Field(default=None, ge=1)
    windowSizeSec: FiniteFloat | None = Field(default=None, gt=0.0)
    scoreStartSec: FiniteFloat | None = None
    scoreEndSec: FiniteFloat | None = None
    focusEpoch: int | None = Field(default=None, ge=0)
    cacheStats: HandSimCacheStats | None = None


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status: Literal["ok"] = "ok"
    protocolVersion: int = HAND_SIM_PROTOCOL_VERSION
    handModel: Literal["M"] = "M"
    mujocoVersion: str
    modelLoaded: bool = False


def _format_js_number(value: float) -> str:
    rounded = round(float(value), 9)
    if rounded == 0.0:
        return "0"
    if rounded.is_integer():
        return str(int(rounded))
    abs_v = abs(rounded)
    if 1e-6 <= abs_v < 1e-4:
        return f"{rounded:.9f}".rstrip("0").rstrip(".")
    if abs_v < 1e-6:
        mantissa, exp = f"{rounded:.9e}".split("e")
        mantissa = mantissa.rstrip("0").rstrip(".")
        exp_int = int(exp)
        return f"{mantissa}e{exp_int}"
    return json.dumps(rounded)


def _js_json_dumps(obj: object) -> str:
    if isinstance(obj, bool):
        return "true" if obj else "false"
    if obj is None:
        return "null"
    if isinstance(obj, int):
        return str(obj)
    if isinstance(obj, float):
        return _format_js_number(obj)
    if isinstance(obj, str):
        return json.dumps(obj, ensure_ascii=False)
    if isinstance(obj, list):
        return "[" + ",".join(_js_json_dumps(item) for item in obj) + "]"
    if isinstance(obj, dict):
        items = [f"{json.dumps(str(k), ensure_ascii=False)}:{_js_json_dumps(v)}" for k, v in obj.items()]
        return "{" + ",".join(items) + "}"
    raise TypeError(f"Unsupported type for JS JSON serialization: {type(obj)!r}")


def _normalize_number(value: float) -> int | float:
    rounded = round(float(value), 9)
    if rounded == 0.0:
        return 0
    if rounded.is_integer():
        return int(rounded)
    return rounded


def _canonical_contact_tuple(contact: KeyContactInput) -> dict[str, object]:
    return {
        "hand": contact.hand,
        "finger": int(contact.finger),
        "midi": int(contact.midi),
        "startSec": _normalize_number(contact.startSec),
        "endSec": _normalize_number(contact.endSec),
        "noteUid": contact.noteUid,
        "silentSubstitution": bool(contact.silentSubstitution),
        "arpeggioOrder": contact.arpeggioOrder,
        "ambiguousArpeggio": bool(contact.ambiguousArpeggio),
        "phraseId": contact.phraseId,
    }


def _contact_sort_key(c: dict[str, object]) -> tuple[object, ...]:
    return (
        c["startSec"],
        0 if c["hand"] == "LH" else 1,
        c["midi"],
        c["finger"],
        c["endSec"],
        "" if c["noteUid"] is None else str(c["noteUid"]),
        1 if c["silentSubstitution"] else 0,
        -1 if c["arpeggioOrder"] is None else int(c["arpeggioOrder"]),  # type: ignore[arg-type]
        1 if c["ambiguousArpeggio"] else 0,
        -1 if c["phraseId"] is None else int(c["phraseId"]),  # type: ignore[arg-type]
    )


def compute_key_contacts_hash(contacts: Sequence[KeyContactInput]) -> str:
    """Compute SHA-256 hash matching `computeKeyContactsHash` in src/handSim/protocol.ts."""
    canonical = sorted(
        (_canonical_contact_tuple(c) for c in contacts),
        key=_contact_sort_key,
    )
    payload = _js_json_dumps(
        {
            "protocolVersion": HAND_SIM_PROTOCOL_VERSION,
            "contacts": canonical,
        }
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
