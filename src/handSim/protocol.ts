import { sha256 } from "../domain/sha256";
import type { Finger, Hand, SpanPreset } from "../domain/types";
import { midiToWhiteUnitX, type HandPostureIndex } from "../components/handPostureModel";
import {
  BASE_FINGER_LENGTH_MM,
  METACARPAL_1_LENGTH_MM,
  PIANO_BLACK_KEY_H,
  PIANO_KEYBED_BOTTOM_Y,
  PIANO_KEYS_Y,
  PIANO_MM_TO_PX,
  PIANO_PX_TO_MM,
  PIANO_WHITE_KEY_W,
  REAL_WHITE_KEY_WIDTH_MM,
} from "../solver/handKinematics";

export {
  BASE_FINGER_LENGTH_MM,
  METACARPAL_1_LENGTH_MM,
  PIANO_MM_TO_PX,
  PIANO_PX_TO_MM,
  PIANO_WHITE_KEY_W,
  REAL_WHITE_KEY_WIDTH_MM,
};

export const HAND_SIM_PROTOCOL_VERSION = 1 as const;
export const HAND_SIM_KEY_COUNT = 88 as const;
export const HAND_SIM_MIN_MIDI = 21 as const;
export const HAND_SIM_MAX_MIDI = 108 as const;
export const HAND_SIM_WHITE_KEY_COUNT = 52 as const;
export const HAND_SIM_MAX_OVERLAP_MM = 5 as const;
export const MM_PER_METER = 1000 as const;

export const WORLD_FRAME_MM = {
  pianoMinMidi: HAND_SIM_MIN_MIDI,
  pianoMaxMidi: HAND_SIM_MAX_MIDI,
  keyCount: HAND_SIM_KEY_COUNT,
  whiteKeyCount: HAND_SIM_WHITE_KEY_COUNT,
  whiteKeyWidthMm: REAL_WHITE_KEY_WIDTH_MM,
  pianoWidthMm: HAND_SIM_WHITE_KEY_COUNT * REAL_WHITE_KEY_WIDTH_MM,
  fallboardRearYMm: PIANO_KEYS_Y * PIANO_PX_TO_MM,
  blackKeyFrontYMm: (PIANO_KEYS_Y + PIANO_BLACK_KEY_H) * PIANO_PX_TO_MM,
  whiteKeyFrontYMm: PIANO_KEYBED_BOTTOM_Y * PIANO_PX_TO_MM,
  whiteKeyTopZMm: 0,
  whiteKeyTravelMm: 10,
  blackKeyTopZMm: 12,
  blackKeyTravelMm: 8,
} as const;

export const M_HAND_PAD_RADIUS_MM: Record<Finger, number> = {
  1: 8,
  2: 6.6,
  3: 6.8,
  4: 6.4,
  5: 5.7,
};

/**
 * Canonical 28-DOF standard "M" hand skeleton joint list per hand.
 * Translations (`wrist_tx`, `wrist_ty`, `wrist_tz`) are in millimetres in protocol JSON
 * and metres in MJCF/glTF; all rotational DOFs are in radians.
 */
export const M_HAND_JOINT_NAMES = [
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
] as const;

export type MHandJointName = (typeof M_HAND_JOINT_NAMES)[number];

export const M_HAND_BONE_SUFFIXES = [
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
] as const;

export type MHandBoneSuffix = (typeof M_HAND_BONE_SUFFIXES)[number];
export type Vec3Mm = [number, number, number];

export function handPrefix(hand: Hand): "lh" | "rh" {
  return hand === "LH" ? "lh" : "rh";
}

export function getMHandPrefixedJointNames(hand: Hand): string[] {
  const prefix = handPrefix(hand);
  return M_HAND_JOINT_NAMES.map((joint) => `${prefix}_${joint}`);
}

export function getMHandBoneNames(hand: Hand): string[] {
  const prefix = handPrefix(hand);
  return M_HAND_BONE_SUFFIXES.map((bone) => `${prefix}_${bone}`);
}

/**
 * Converts a MIDI key (`21..108`) to world +X in millimetres aligned to the SVG keyboard.
 */
export function keyXMm(midi: number): number {
  return midiToWhiteUnitX(midi) * REAL_WHITE_KEY_WIDTH_MM;
}

export interface KeyContactInput {
  hand: Hand;
  finger: Finger;
  midi: number;
  startSec: number;
  endSec: number;
  noteUid?: string;
  silentSubstitution?: boolean;
  arpeggioOrder?: number;
  ambiguousArpeggio?: boolean;
  phraseId?: number;
}

export interface HandSimCacheStats {
  cacheHits: number;
  recomputedWindows: number;
  preservedHands: number;
  totalWindows: number;
  readyWindows: number;
  cachedScores?: number;
}

export interface HandSimRequest {
  protocolVersion: number;
  contactsHash: string;
  contacts: KeyContactInput[];
  windowStartSec?: number;
  windowEndSec?: number;
  sampleRateHz?: number;
  handSpanProfile?: SpanPreset;
  invalidatedPhraseIds?: number[];
  focusSec?: number;
  previousContactsHash?: string;
  sessionId?: string;
  focusEpoch?: number;
}

export interface HandSimHandState {
  jointAngles: number[];
  tipPositionsMm: [Vec3Mm, Vec3Mm, Vec3Mm, Vec3Mm, Vec3Mm];
  wristMm: Vec3Mm;
  hidden: boolean;
  timingDeviation: boolean;
  unorderedArpeggio: boolean;
  reasons: string[];
  maxOverlapMm: number;
  distalJointPositionsMm?: [Vec3Mm, Vec3Mm, Vec3Mm, Vec3Mm, Vec3Mm];
}

export interface HandSimFrame {
  timeSec: number;
  hands: Record<Hand, HandSimHandState>;
  keyDepthsMm: number[];
  extraMidis?: number[];
}

export interface HandSimResponse {
  protocolVersion: number;
  contactsHash: string;
  handModel: "M";
  sampleRateHz: number;
  windowStartSec: number;
  windowEndSec: number;
  frames: HandSimFrame[];
  complete: boolean;
  readyWindowIndices?: number[];
  totalWindows?: number;
  windowSizeSec?: number;
  scoreStartSec?: number;
  scoreEndSec?: number;
  focusEpoch?: number;
  cacheStats?: HandSimCacheStats;
}

function normalizeNumber(value: number): number {
  const clean = Object.is(value, -0) ? 0 : value;
  return Number(clean.toFixed(9));
}

function canonicalContactTuple(contact: KeyContactInput) {
  return {
    hand: contact.hand,
    finger: contact.finger,
    midi: contact.midi,
    startSec: normalizeNumber(contact.startSec),
    endSec: normalizeNumber(contact.endSec),
    noteUid: contact.noteUid ?? null,
    silentSubstitution: Boolean(contact.silentSubstitution),
    arpeggioOrder: contact.arpeggioOrder ?? null,
    ambiguousArpeggio: Boolean(contact.ambiguousArpeggio),
    phraseId: contact.phraseId ?? null,
  };
}

function compareContacts(
  a: ReturnType<typeof canonicalContactTuple>,
  b: ReturnType<typeof canonicalContactTuple>
): number {
  if (a.startSec !== b.startSec) return a.startSec - b.startSec;
  if (a.hand !== b.hand) return a.hand === "LH" ? -1 : 1;
  if (a.midi !== b.midi) return a.midi - b.midi;
  if (a.finger !== b.finger) return a.finger - b.finger;
  if (a.endSec !== b.endSec) return a.endSec - b.endSec;
  if ((a.noteUid ?? "") !== (b.noteUid ?? "")) {
    return (a.noteUid ?? "") < (b.noteUid ?? "") ? -1 : 1;
  }
  if (a.silentSubstitution !== b.silentSubstitution) return a.silentSubstitution ? 1 : -1;
  if ((a.arpeggioOrder ?? -1) !== (b.arpeggioOrder ?? -1)) {
    return (a.arpeggioOrder ?? -1) - (b.arpeggioOrder ?? -1);
  }
  if (a.ambiguousArpeggio !== b.ambiguousArpeggio) return a.ambiguousArpeggio ? 1 : -1;
  return (a.phraseId ?? -1) - (b.phraseId ?? -1);
}

/**
 * Extracts deterministic read-only Key Contact inputs from a solved `HandPostureIndex`.
 */
export function extractKeyContacts(postureIndex: HandPostureIndex): KeyContactInput[] {
  const { scoreDoc, sliceIndexById } = postureIndex;
  const orderedArpeggioBySliceAndUid = new Map<string, number>();

  for (const slice of scoreDoc.onsetSlices) {
    const directions = new Set(
      slice.notes.flatMap((n) => (n.arpeggioDirection ? [n.arpeggioDirection] : []))
    );
    if (directions.size !== 1) continue;
    const direction = [...directions][0];
    const rollNotes = slice.notes
      .filter((n) => !n.isTieStop)
      .sort((a, b) => a.midi - b.midi);
    if (rollNotes.length <= 1) continue;
    if (direction === "down") rollNotes.reverse();
    rollNotes.forEach((n, idx) => {
      orderedArpeggioBySliceAndUid.set(`${slice.sliceId}:${n.noteUid}`, idx);
    });
  }

  const contacts: KeyContactInput[] = [];
  for (const hand of ["LH", "RH"] as const) {
    const data = hand === "RH" ? postureIndex.rh : postureIndex.lh;
    const priorByNoteUid = new Map<string, { finger: Finger; endSec: number }>();

    for (const w of data.windows) {
      const prev = priorByNoteUid.get(w.ev.noteUid);
      const isSubstitution =
        prev !== undefined &&
        Math.abs(prev.endSec - w.onsetSec) <= 1e-9 &&
        prev.finger !== w.finger;

      const sliceIdx = sliceIndexById.get(w.sliceId);
      const phraseId =
        sliceIdx !== undefined ? scoreDoc.onsetSlices[sliceIdx]?.phraseId : undefined;
      const arpeggioOrder = w.ambiguousRoll
        ? undefined
        : orderedArpeggioBySliceAndUid.get(`${w.sliceId}:${w.ev.noteUid}`);

      const contact: KeyContactInput = {
        hand,
        finger: w.finger,
        midi: w.ev.midi,
        startSec: w.onsetSec,
        endSec: w.fingerEndSec,
        noteUid: w.ev.noteUid,
      };
      if (isSubstitution) contact.silentSubstitution = true;
      if (arpeggioOrder !== undefined) contact.arpeggioOrder = arpeggioOrder;
      if (w.ambiguousRoll) contact.ambiguousArpeggio = true;
      if (phraseId !== undefined) contact.phraseId = phraseId;

      contacts.push(contact);
      priorByNoteUid.set(w.ev.noteUid, { finger: w.finger, endSec: w.fingerEndSec });
    }
  }

  contacts.sort((a, b) => compareContacts(canonicalContactTuple(a), canonicalContactTuple(b)));
  return contacts;
}

/**
 * Computes a deterministic SHA-256 content hash over a set of `KeyContactInput` records.
 */
export function computeKeyContactsHash(contacts: readonly KeyContactInput[]): string {
  const canonical = contacts.map(canonicalContactTuple).sort(compareContacts);
  return sha256(
    JSON.stringify({
      protocolVersion: HAND_SIM_PROTOCOL_VERSION,
      contacts: canonical,
    })
  );
}

export function computeInvalidatedPhraseIds(
  prevContacts: readonly KeyContactInput[],
  nextContacts: readonly KeyContactInput[]
): number[] {
  const byPhrase = (list: readonly KeyContactInput[]) => {
    const grouped = new Map<number, string[]>();
    for (const c of list) {
      const tuple = canonicalContactTuple(c);
      if (tuple.phraseId === null) continue;
      const bucket = grouped.get(tuple.phraseId);
      const encoded = JSON.stringify(tuple);
      if (bucket) {
        bucket.push(encoded);
      } else {
        grouped.set(tuple.phraseId, [encoded]);
      }
    }
    for (const bucket of grouped.values()) {
      bucket.sort();
    }
    return grouped;
  };

  const prevByPhrase = byPhrase(prevContacts);
  const nextByPhrase = byPhrase(nextContacts);
  const allIds = new Set<number>([...prevByPhrase.keys(), ...nextByPhrase.keys()]);
  const dirty: number[] = [];
  for (const id of allIds) {
    const a = prevByPhrase.get(id) ?? [];
    const b = nextByPhrase.get(id) ?? [];
    if (a.length !== b.length || a.some((val, idx) => val !== b[idx])) {
      dirty.push(id);
    }
  }
  dirty.sort((a, b) => a - b);
  return dirty;
}

export function createHandSimRequest(
  contacts: readonly KeyContactInput[],
  options: {
    contactsHash?: string;
    windowStartSec?: number;
    windowEndSec?: number;
    sampleRateHz?: number;
    handSpanProfile?: SpanPreset;
    invalidatedPhraseIds?: number[];
    focusSec?: number;
    previousContactsHash?: string;
    sessionId?: string;
    focusEpoch?: number;
  } = {}
): HandSimRequest {
  const copy = contacts.map((c) => ({ ...c }));
  const request: HandSimRequest = {
    protocolVersion: HAND_SIM_PROTOCOL_VERSION,
    contactsHash: options.contactsHash ?? computeKeyContactsHash(copy),
    contacts: copy,
  };
  if (options.windowStartSec !== undefined) request.windowStartSec = options.windowStartSec;
  if (options.windowEndSec !== undefined) request.windowEndSec = options.windowEndSec;
  if (options.sampleRateHz !== undefined) request.sampleRateHz = options.sampleRateHz;
  if (options.handSpanProfile !== undefined) request.handSpanProfile = options.handSpanProfile;
  if (options.invalidatedPhraseIds !== undefined) {
    request.invalidatedPhraseIds = [...options.invalidatedPhraseIds];
  }
  if (options.focusSec !== undefined) request.focusSec = options.focusSec;
  if (options.previousContactsHash !== undefined) {
    request.previousContactsHash = options.previousContactsHash;
  }
  if (options.sessionId !== undefined) request.sessionId = options.sessionId;
  if (options.focusEpoch !== undefined) request.focusEpoch = options.focusEpoch;
  return request;
}

function assertFiniteNumber(value: unknown, label: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new Error(`Invalid ${label}: expected finite number`);
  }
  return value;
}

function assertBoolean(value: unknown, label: string): boolean {
  if (typeof value !== "boolean") {
    throw new Error(`Invalid ${label}: expected boolean`);
  }
  return value;
}

function assertHand(value: unknown, label: string): Hand {
  if (value !== "LH" && value !== "RH") {
    throw new Error(`Invalid ${label}: expected "LH" or "RH"`);
  }
  return value;
}

function assertFinger(value: unknown, label: string): Finger {
  if (value !== 1 && value !== 2 && value !== 3 && value !== 4 && value !== 5) {
    throw new Error(`Invalid ${label}: expected integer 1..5`);
  }
  return value;
}

function parseVec3Mm(value: unknown, label: string): Vec3Mm {
  if (!Array.isArray(value) || value.length !== 3) {
    throw new Error(`Invalid ${label}: expected 3-element tuple`);
  }
  return [
    assertFiniteNumber(value[0], `${label}[0]`),
    assertFiniteNumber(value[1], `${label}[1]`),
    assertFiniteNumber(value[2], `${label}[2]`),
  ];
}

function parseTips5(
  value: unknown,
  label: string
): [Vec3Mm, Vec3Mm, Vec3Mm, Vec3Mm, Vec3Mm] {
  if (!Array.isArray(value) || value.length !== 5) {
    throw new Error(`Invalid ${label}: expected 5 tip positions`);
  }
  return [
    parseVec3Mm(value[0], `${label}[0]`),
    parseVec3Mm(value[1], `${label}[1]`),
    parseVec3Mm(value[2], `${label}[2]`),
    parseVec3Mm(value[3], `${label}[3]`),
    parseVec3Mm(value[4], `${label}[4]`),
  ];
}

function parseKeyContactInput(raw: unknown, idx: number): KeyContactInput {
  if (!raw || typeof raw !== "object") {
    throw new Error(`Invalid contacts[${idx}]: expected object`);
  }
  const obj = raw as Record<string, unknown>;
  const midi = assertFiniteNumber(obj.midi, `contacts[${idx}].midi`);
  if (!Number.isInteger(midi) || midi < HAND_SIM_MIN_MIDI || midi > HAND_SIM_MAX_MIDI) {
    throw new Error(`Invalid contacts[${idx}].midi: out of 88-key range`);
  }
  const startSec = assertFiniteNumber(obj.startSec, `contacts[${idx}].startSec`);
  const endSec = assertFiniteNumber(obj.endSec, `contacts[${idx}].endSec`);
  if (endSec < startSec) {
    throw new Error(`Invalid contacts[${idx}]: endSec < startSec`);
  }
  const contact: KeyContactInput = {
    hand: assertHand(obj.hand, `contacts[${idx}].hand`),
    finger: assertFinger(obj.finger, `contacts[${idx}].finger`),
    midi,
    startSec,
    endSec,
  };
  if (obj.noteUid !== undefined) {
    if (typeof obj.noteUid !== "string") {
      throw new Error(`Invalid contacts[${idx}].noteUid: expected string`);
    }
    contact.noteUid = obj.noteUid;
  }
  if (obj.silentSubstitution !== undefined) {
    contact.silentSubstitution = assertBoolean(
      obj.silentSubstitution,
      `contacts[${idx}].silentSubstitution`
    );
  }
  if (obj.arpeggioOrder !== undefined) {
    const order = assertFiniteNumber(obj.arpeggioOrder, `contacts[${idx}].arpeggioOrder`);
    if (!Number.isInteger(order) || order < 0) {
      throw new Error(`Invalid contacts[${idx}].arpeggioOrder: expected non-negative integer`);
    }
    contact.arpeggioOrder = order;
  }
  if (obj.ambiguousArpeggio !== undefined) {
    contact.ambiguousArpeggio = assertBoolean(
      obj.ambiguousArpeggio,
      `contacts[${idx}].ambiguousArpeggio`
    );
  }
  if (obj.phraseId !== undefined) {
    const phraseId = assertFiniteNumber(obj.phraseId, `contacts[${idx}].phraseId`);
    if (!Number.isInteger(phraseId) || phraseId < 0) {
      throw new Error(`Invalid contacts[${idx}].phraseId: expected non-negative integer`);
    }
    contact.phraseId = phraseId;
  }
  return contact;
}

function parseHandState(raw: unknown, label: string): HandSimHandState {
  if (!raw || typeof raw !== "object") {
    throw new Error(`Invalid ${label}: expected object`);
  }
  const obj = raw as Record<string, unknown>;
  if (!Array.isArray(obj.jointAngles) || obj.jointAngles.length !== M_HAND_JOINT_NAMES.length) {
    throw new Error(
      `Invalid ${label}.jointAngles: expected ${M_HAND_JOINT_NAMES.length} values`
    );
  }
  const jointAngles = obj.jointAngles.map((v, i) =>
    assertFiniteNumber(v, `${label}.jointAngles[${i}]`)
  );
  if (!Array.isArray(obj.reasons) || !obj.reasons.every((r) => typeof r === "string")) {
    throw new Error(`Invalid ${label}.reasons: expected string[]`);
  }
  const state: HandSimHandState = {
    jointAngles,
    tipPositionsMm: parseTips5(obj.tipPositionsMm, `${label}.tipPositionsMm`),
    wristMm: parseVec3Mm(obj.wristMm, `${label}.wristMm`),
    hidden: assertBoolean(obj.hidden, `${label}.hidden`),
    timingDeviation: assertBoolean(obj.timingDeviation, `${label}.timingDeviation`),
    unorderedArpeggio: assertBoolean(obj.unorderedArpeggio, `${label}.unorderedArpeggio`),
    reasons: [...obj.reasons],
    maxOverlapMm: assertFiniteNumber(obj.maxOverlapMm, `${label}.maxOverlapMm`),
  };
  if (obj.distalJointPositionsMm !== undefined) {
    state.distalJointPositionsMm = parseTips5(
      obj.distalJointPositionsMm,
      `${label}.distalJointPositionsMm`
    );
  }
  return state;
}

function parseFrame(raw: unknown, idx: number): HandSimFrame {
  if (!raw || typeof raw !== "object") {
    throw new Error(`Invalid frames[${idx}]: expected object`);
  }
  const obj = raw as Record<string, unknown>;
  if (!obj.hands || typeof obj.hands !== "object") {
    throw new Error(`Invalid frames[${idx}].hands: expected object`);
  }
  const handsObj = obj.hands as Record<string, unknown>;
  if (!Array.isArray(obj.keyDepthsMm) || obj.keyDepthsMm.length !== HAND_SIM_KEY_COUNT) {
    throw new Error(
      `Invalid frames[${idx}].keyDepthsMm: expected ${HAND_SIM_KEY_COUNT} elements`
    );
  }
  const keyDepthsMm = obj.keyDepthsMm.map((d, k) =>
    assertFiniteNumber(d, `frames[${idx}].keyDepthsMm[${k}]`)
  );
  const frame: HandSimFrame = {
    timeSec: assertFiniteNumber(obj.timeSec, `frames[${idx}].timeSec`),
    hands: {
      LH: parseHandState(handsObj.LH, `frames[${idx}].hands.LH`),
      RH: parseHandState(handsObj.RH, `frames[${idx}].hands.RH`),
    },
    keyDepthsMm,
  };
  if (obj.extraMidis !== undefined) {
    if (!Array.isArray(obj.extraMidis)) {
      throw new Error(`Invalid frames[${idx}].extraMidis: expected number[]`);
    }
    frame.extraMidis = obj.extraMidis.map((m, k) =>
      assertFiniteNumber(m, `frames[${idx}].extraMidis[${k}]`)
    );
  }
  return frame;
}

export function serializeHandSimRequest(request: HandSimRequest): string {
  return JSON.stringify(parseHandSimRequest(request));
}

export function parseHandSimRequest(input: string | unknown): HandSimRequest {
  const raw = typeof input === "string" ? JSON.parse(input) : input;
  if (!raw || typeof raw !== "object") {
    throw new Error("Invalid HandSimRequest: expected object");
  }
  const obj = raw as Record<string, unknown>;
  if (obj.protocolVersion !== HAND_SIM_PROTOCOL_VERSION) {
    throw new Error(
      `Unsupported HandSimRequest protocolVersion: ${String(obj.protocolVersion)}`
    );
  }
  if (typeof obj.contactsHash !== "string" || obj.contactsHash.length === 0) {
    throw new Error("Invalid HandSimRequest.contactsHash");
  }
  if (!Array.isArray(obj.contacts)) {
    throw new Error("Invalid HandSimRequest.contacts: expected array");
  }
  const contacts = obj.contacts.map((c, i) => parseKeyContactInput(c, i));
  const parsed: HandSimRequest = {
    protocolVersion: HAND_SIM_PROTOCOL_VERSION,
    contactsHash: obj.contactsHash,
    contacts,
  };
  if (obj.windowStartSec !== undefined) {
    parsed.windowStartSec = assertFiniteNumber(obj.windowStartSec, "windowStartSec");
  }
  if (obj.windowEndSec !== undefined) {
    parsed.windowEndSec = assertFiniteNumber(obj.windowEndSec, "windowEndSec");
  }
  if (obj.sampleRateHz !== undefined) {
    parsed.sampleRateHz = assertFiniteNumber(obj.sampleRateHz, "sampleRateHz");
  }
  if (obj.handSpanProfile !== undefined) {
    if (
      obj.handSpanProfile !== "S" &&
      obj.handSpanProfile !== "M" &&
      obj.handSpanProfile !== "L"
    ) {
      throw new Error("Invalid HandSimRequest.handSpanProfile");
    }
    parsed.handSpanProfile = obj.handSpanProfile;
  }
  if (obj.invalidatedPhraseIds !== undefined) {
    if (!Array.isArray(obj.invalidatedPhraseIds)) {
      throw new Error("Invalid HandSimRequest.invalidatedPhraseIds");
    }
    parsed.invalidatedPhraseIds = obj.invalidatedPhraseIds.map((id, i) =>
      assertFiniteNumber(id, `invalidatedPhraseIds[${i}]`)
    );
  }
  if (obj.focusSec !== undefined) {
    parsed.focusSec = assertFiniteNumber(obj.focusSec, "focusSec");
  }
  if (obj.previousContactsHash !== undefined) {
    if (typeof obj.previousContactsHash !== "string" || obj.previousContactsHash.length === 0) {
      throw new Error("Invalid HandSimRequest.previousContactsHash");
    }
    parsed.previousContactsHash = obj.previousContactsHash;
  }
  if (obj.sessionId !== undefined) {
    if (typeof obj.sessionId !== "string" || obj.sessionId.length === 0) {
      throw new Error("Invalid HandSimRequest.sessionId");
    }
    parsed.sessionId = obj.sessionId;
  }
  if (obj.focusEpoch !== undefined) {
    const epoch = assertFiniteNumber(obj.focusEpoch, "focusEpoch");
    if (!Number.isInteger(epoch) || epoch < 0) {
      throw new Error("Invalid HandSimRequest.focusEpoch");
    }
    parsed.focusEpoch = epoch;
  }
  return parsed;
}

function parseCacheStats(raw: unknown): HandSimCacheStats {
  if (!raw || typeof raw !== "object") {
    throw new Error("Invalid HandSimResponse.cacheStats");
  }
  const obj = raw as Record<string, unknown>;
  const stats: HandSimCacheStats = {
    cacheHits: assertFiniteNumber(obj.cacheHits, "cacheStats.cacheHits"),
    recomputedWindows: assertFiniteNumber(obj.recomputedWindows, "cacheStats.recomputedWindows"),
    preservedHands: assertFiniteNumber(obj.preservedHands, "cacheStats.preservedHands"),
    totalWindows: assertFiniteNumber(obj.totalWindows, "cacheStats.totalWindows"),
    readyWindows: assertFiniteNumber(obj.readyWindows, "cacheStats.readyWindows"),
  };
  if (obj.cachedScores !== undefined) {
    stats.cachedScores = assertFiniteNumber(obj.cachedScores, "cacheStats.cachedScores");
  }
  return stats;
}

export function serializeHandSimResponse(response: HandSimResponse): string {
  return JSON.stringify(parseHandSimResponse(response));
}

export function parseHandSimResponse(input: string | unknown): HandSimResponse {
  const raw = typeof input === "string" ? JSON.parse(input) : input;
  if (!raw || typeof raw !== "object") {
    throw new Error("Invalid HandSimResponse: expected object");
  }
  const obj = raw as Record<string, unknown>;
  if (obj.protocolVersion !== HAND_SIM_PROTOCOL_VERSION) {
    throw new Error(
      `Unsupported HandSimResponse protocolVersion: ${String(obj.protocolVersion)}`
    );
  }
  if (typeof obj.contactsHash !== "string" || obj.contactsHash.length === 0) {
    throw new Error("Invalid HandSimResponse.contactsHash");
  }
  if (obj.handModel !== "M") {
    throw new Error(`Invalid HandSimResponse.handModel: ${String(obj.handModel)}`);
  }
  if (!Array.isArray(obj.frames)) {
    throw new Error("Invalid HandSimResponse.frames: expected array");
  }
  const parsed: HandSimResponse = {
    protocolVersion: HAND_SIM_PROTOCOL_VERSION,
    contactsHash: obj.contactsHash,
    handModel: "M",
    sampleRateHz: assertFiniteNumber(obj.sampleRateHz, "sampleRateHz"),
    windowStartSec: assertFiniteNumber(obj.windowStartSec, "windowStartSec"),
    windowEndSec: assertFiniteNumber(obj.windowEndSec, "windowEndSec"),
    frames: obj.frames.map((frame, idx) => parseFrame(frame, idx)),
    complete: assertBoolean(obj.complete, "complete"),
  };
  if (obj.readyWindowIndices !== undefined) {
    if (!Array.isArray(obj.readyWindowIndices)) {
      throw new Error("Invalid HandSimResponse.readyWindowIndices");
    }
    parsed.readyWindowIndices = obj.readyWindowIndices.map((v, idx) =>
      assertFiniteNumber(v, `readyWindowIndices[${idx}]`)
    );
  }
  if (obj.totalWindows !== undefined) {
    parsed.totalWindows = assertFiniteNumber(obj.totalWindows, "totalWindows");
  }
  if (obj.windowSizeSec !== undefined) {
    parsed.windowSizeSec = assertFiniteNumber(obj.windowSizeSec, "windowSizeSec");
  }
  if (obj.scoreStartSec !== undefined) {
    parsed.scoreStartSec = assertFiniteNumber(obj.scoreStartSec, "scoreStartSec");
  }
  if (obj.scoreEndSec !== undefined) {
    parsed.scoreEndSec = assertFiniteNumber(obj.scoreEndSec, "scoreEndSec");
  }
  if (obj.focusEpoch !== undefined) {
    parsed.focusEpoch = assertFiniteNumber(obj.focusEpoch, "focusEpoch");
  }
  if (obj.cacheStats !== undefined) {
    parsed.cacheStats = parseCacheStats(obj.cacheStats);
  }
  return parsed;
}
