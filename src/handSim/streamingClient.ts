import type { Hand } from "../domain/types";
import type { HandSimClient } from "./client";
import {
  HAND_SIM_KEY_COUNT,
  M_HAND_JOINT_NAMES,
  type HandSimCacheStats,
  type HandSimFrame,
  type HandSimHandState,
  type HandSimRequest,
  type HandSimResponse,
  type Vec3Mm,
} from "./protocol";

const JOINT_COUNT = M_HAND_JOINT_NAMES.length;
const TIPS_LEN = 15; // 5 fingers * 3 coords
const WRIST_LEN = 3;
const FLAG_HIDDEN = 1;
const FLAG_TIMING_DEV = 2;
const FLAG_UNORDERED_ARP = 4;
const FLAG_HAS_DISTAL = 8;
const EMPTY_REASONS: string[] = [];

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function lerpVec3(a: Vec3Mm, b: Vec3Mm, t: number): Vec3Mm {
  return [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];
}

function lerpTips(
  a: [Vec3Mm, Vec3Mm, Vec3Mm, Vec3Mm, Vec3Mm],
  b: [Vec3Mm, Vec3Mm, Vec3Mm, Vec3Mm, Vec3Mm],
  t: number
): [Vec3Mm, Vec3Mm, Vec3Mm, Vec3Mm, Vec3Mm] {
  return [
    lerpVec3(a[0], b[0], t),
    lerpVec3(a[1], b[1], t),
    lerpVec3(a[2], b[2], t),
    lerpVec3(a[3], b[3], t),
    lerpVec3(a[4], b[4], t),
  ];
}

function interpolateHandState(
  a: HandSimHandState,
  b: HandSimHandState,
  t: number
): HandSimHandState {
  const nearest = t < 0.5 ? a : b;
  const distalJointPositionsMm =
    a.distalJointPositionsMm && b.distalJointPositionsMm
      ? lerpTips(a.distalJointPositionsMm, b.distalJointPositionsMm, t)
      : nearest.distalJointPositionsMm;

  return {
    jointAngles: a.jointAngles.map((val, idx) => lerp(val, b.jointAngles[idx] ?? val, t)),
    tipPositionsMm: lerpTips(a.tipPositionsMm, b.tipPositionsMm, t),
    wristMm: lerpVec3(a.wristMm, b.wristMm, t),
    hidden: nearest.hidden,
    timingDeviation: nearest.timingDeviation,
    unorderedArpeggio: nearest.unorderedArpeggio,
    reasons: [...nearest.reasons],
    maxOverlapMm: Math.max(a.maxOverlapMm, b.maxOverlapMm),
    ...(distalJointPositionsMm ? { distalJointPositionsMm } : {}),
  };
}

export function interpolateHandSimFrames(
  a: HandSimFrame,
  b: HandSimFrame,
  timeSec: number
): HandSimFrame {
  const span = b.timeSec - a.timeSec;
  if (span <= 1e-9 || timeSec <= a.timeSec) return a;
  if (timeSec >= b.timeSec) return b;
  const t = Math.max(0, Math.min(1, (timeSec - a.timeSec) / span));
  const nearest = t < 0.5 ? a : b;

  return {
    timeSec,
    hands: {
      LH: interpolateHandState(a.hands.LH, b.hands.LH, t),
      RH: interpolateHandState(a.hands.RH, b.hands.RH, t),
    },
    keyDepthsMm: a.keyDepthsMm.map((d, idx) => lerp(d, b.keyDepthsMm[idx] ?? d, t)),
    ...(nearest.extraMidis ? { extraMidis: [...nearest.extraMidis] } : {}),
  };
}

export function sampleFramesAt(
  frames: readonly HandSimFrame[],
  scoreSec: number
): HandSimFrame | null {
  if (frames.length === 0) return null;
  if (scoreSec <= frames[0].timeSec) return frames[0];
  if (scoreSec >= frames[frames.length - 1].timeSec) return frames[frames.length - 1];

  let lo = 0;
  let hi = frames.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].timeSec <= scoreSec) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const a = frames[lo];
  const b = frames[hi];
  if (Math.abs(a.timeSec - scoreSec) <= 1e-7) return a;
  if (Math.abs(b.timeSec - scoreSec) <= 1e-7) return b;
  return interpolateHandSimFrames(a, b, scoreSec);
}

export interface WindowSlice {
  index: number;
  windowStartSec: number;
  windowEndSec: number;
  frames: HandSimFrame[];
}

interface PackedWindowSlice {
  index: number;
  windowStartSec: number;
  windowEndSec: number;
  count: number;
  times: Float64Array;
  lhJoints: Float32Array;
  rhJoints: Float32Array;
  lhTips: Float32Array;
  rhTips: Float32Array;
  lhDistal: Float32Array | null;
  rhDistal: Float32Array | null;
  lhWrist: Float32Array;
  rhWrist: Float32Array;
  flags: Uint8Array; // 2 bytes per frame: [LH, RH]
  maxOverlap: Float32Array; // 2 floats per frame: [LH, RH]
  lhReasons: Map<number, string[]> | null;
  rhReasons: Map<number, string[]> | null;
  // Sparse non-zero key depths to avoid storing 88 * N zeros per window
  depthOffsets: Uint32Array; // count + 1
  depthKeys: Uint8Array;
  depthVals: Float32Array;
  extraMidis: Map<number, number[]> | null;
}

function packWindowSlice(
  index: number,
  windowStartSec: number,
  windowEndSec: number,
  frames: readonly HandSimFrame[]
): PackedWindowSlice {
  const n = frames.length;
  const times = new Float64Array(n);
  const lhJoints = new Float32Array(n * JOINT_COUNT);
  const rhJoints = new Float32Array(n * JOINT_COUNT);
  const lhTips = new Float32Array(n * TIPS_LEN);
  const rhTips = new Float32Array(n * TIPS_LEN);
  const lhWrist = new Float32Array(n * WRIST_LEN);
  const rhWrist = new Float32Array(n * WRIST_LEN);
  const flags = new Uint8Array(n * 2);
  const maxOverlap = new Float32Array(n * 2);
  let lhDistal: Float32Array | null = null;
  let rhDistal: Float32Array | null = null;
  let lhReasons: Map<number, string[]> | null = null;
  let rhReasons: Map<number, string[]> | null = null;
  let extraMidis: Map<number, number[]> | null = null;

  // Count non-zero key depths for tight sparse typed-array allocation
  let totalNonZeroDepths = 0;
  for (let i = 0; i < n; i++) {
    const kd = frames[i].keyDepthsMm;
    for (let k = 0; k < kd.length; k++) {
      if (kd[k] !== 0) totalNonZeroDepths++;
    }
  }
  const depthOffsets = new Uint32Array(n + 1);
  const depthKeys = new Uint8Array(totalNonZeroDepths);
  const depthVals = new Float32Array(totalNonZeroDepths);
  let dCursor = 0;

  for (let i = 0; i < n; i++) {
    const fr = frames[i];
    times[i] = fr.timeSec;

    const jBase = i * JOINT_COUNT;
    const tBase = i * TIPS_LEN;
    const wBase = i * WRIST_LEN;
    const fBase = i * 2;

    const lh = fr.hands.LH;
    const rh = fr.hands.RH;

    for (let j = 0; j < JOINT_COUNT; j++) {
      lhJoints[jBase + j] = lh.jointAngles[j] ?? 0;
      rhJoints[jBase + j] = rh.jointAngles[j] ?? 0;
    }
    for (let f = 0; f < 5; f++) {
      const o = tBase + f * 3;
      const lt = lh.tipPositionsMm[f];
      lhTips[o] = lt[0];
      lhTips[o + 1] = lt[1];
      lhTips[o + 2] = lt[2];
      const rt = rh.tipPositionsMm[f];
      rhTips[o] = rt[0];
      rhTips[o + 1] = rt[1];
      rhTips[o + 2] = rt[2];
    }
    lhWrist[wBase] = lh.wristMm[0];
    lhWrist[wBase + 1] = lh.wristMm[1];
    lhWrist[wBase + 2] = lh.wristMm[2];
    rhWrist[wBase] = rh.wristMm[0];
    rhWrist[wBase + 1] = rh.wristMm[1];
    rhWrist[wBase + 2] = rh.wristMm[2];

    let lf =
      (lh.hidden ? FLAG_HIDDEN : 0) |
      (lh.timingDeviation ? FLAG_TIMING_DEV : 0) |
      (lh.unorderedArpeggio ? FLAG_UNORDERED_ARP : 0);
    if (lh.distalJointPositionsMm) {
      lf |= FLAG_HAS_DISTAL;
      if (!lhDistal) lhDistal = new Float32Array(n * TIPS_LEN);
      for (let f = 0; f < 5; f++) {
        const o = tBase + f * 3;
        const d = lh.distalJointPositionsMm[f];
        lhDistal[o] = d[0];
        lhDistal[o + 1] = d[1];
        lhDistal[o + 2] = d[2];
      }
    }
    flags[fBase] = lf;

    let rf =
      (rh.hidden ? FLAG_HIDDEN : 0) |
      (rh.timingDeviation ? FLAG_TIMING_DEV : 0) |
      (rh.unorderedArpeggio ? FLAG_UNORDERED_ARP : 0);
    if (rh.distalJointPositionsMm) {
      rf |= FLAG_HAS_DISTAL;
      if (!rhDistal) rhDistal = new Float32Array(n * TIPS_LEN);
      for (let f = 0; f < 5; f++) {
        const o = tBase + f * 3;
        const d = rh.distalJointPositionsMm[f];
        rhDistal[o] = d[0];
        rhDistal[o + 1] = d[1];
        rhDistal[o + 2] = d[2];
      }
    }
    flags[fBase + 1] = rf;

    maxOverlap[fBase] = lh.maxOverlapMm;
    maxOverlap[fBase + 1] = rh.maxOverlapMm;

    if (lh.reasons.length > 0) {
      if (!lhReasons) lhReasons = new Map();
      lhReasons.set(i, lh.reasons.slice());
    }
    if (rh.reasons.length > 0) {
      if (!rhReasons) rhReasons = new Map();
      rhReasons.set(i, rh.reasons.slice());
    }

    depthOffsets[i] = dCursor;
    const kd = fr.keyDepthsMm;
    for (let k = 0; k < kd.length; k++) {
      const v = kd[k];
      if (v !== 0) {
        depthKeys[dCursor] = k;
        depthVals[dCursor] = v;
        dCursor++;
      }
    }

    if (fr.extraMidis && fr.extraMidis.length > 0) {
      if (!extraMidis) extraMidis = new Map();
      extraMidis.set(i, fr.extraMidis.slice());
    }
  }
  depthOffsets[n] = dCursor;

  return {
    index,
    windowStartSec,
    windowEndSec,
    count: n,
    times,
    lhJoints,
    rhJoints,
    lhTips,
    rhTips,
    lhDistal,
    rhDistal,
    lhWrist,
    rhWrist,
    flags,
    maxOverlap,
    lhReasons,
    rhReasons,
    depthOffsets,
    depthKeys,
    depthVals,
    extraMidis,
  };
}

function unpackTips5(arr: Float32Array, base: number): [Vec3Mm, Vec3Mm, Vec3Mm, Vec3Mm, Vec3Mm] {
  return [
    [arr[base], arr[base + 1], arr[base + 2]],
    [arr[base + 3], arr[base + 4], arr[base + 5]],
    [arr[base + 6], arr[base + 7], arr[base + 8]],
    [arr[base + 9], arr[base + 10], arr[base + 11]],
    [arr[base + 12], arr[base + 13], arr[base + 14]],
  ];
}

function lerpPackedTips5(
  arr: Float32Array,
  baseA: number,
  baseB: number,
  t: number
): [Vec3Mm, Vec3Mm, Vec3Mm, Vec3Mm, Vec3Mm] {
  return [
    [lerp(arr[baseA], arr[baseB], t), lerp(arr[baseA + 1], arr[baseB + 1], t), lerp(arr[baseA + 2], arr[baseB + 2], t)],
    [lerp(arr[baseA + 3], arr[baseB + 3], t), lerp(arr[baseA + 4], arr[baseB + 4], t), lerp(arr[baseA + 5], arr[baseB + 5], t)],
    [lerp(arr[baseA + 6], arr[baseB + 6], t), lerp(arr[baseA + 7], arr[baseB + 7], t), lerp(arr[baseA + 8], arr[baseB + 8], t)],
    [lerp(arr[baseA + 9], arr[baseB + 9], t), lerp(arr[baseA + 10], arr[baseB + 10], t), lerp(arr[baseA + 11], arr[baseB + 11], t)],
    [lerp(arr[baseA + 12], arr[baseB + 12], t), lerp(arr[baseA + 13], arr[baseB + 13], t), lerp(arr[baseA + 14], arr[baseB + 14], t)],
  ];
}

function unpackPackedHand(
  joints: Float32Array,
  tips: Float32Array,
  distal: Float32Array | null,
  wrist: Float32Array,
  flagByte: number,
  overlap: number,
  reasonsMap: Map<number, string[]> | null,
  i: number
): HandSimHandState {
  const jBase = i * JOINT_COUNT;
  const tBase = i * TIPS_LEN;
  const wBase = i * WRIST_LEN;
  const jointAngles = new Array<number>(JOINT_COUNT);
  for (let j = 0; j < JOINT_COUNT; j++) jointAngles[j] = joints[jBase + j];
  const reasons = reasonsMap?.get(i);
  const state: HandSimHandState = {
    jointAngles,
    tipPositionsMm: unpackTips5(tips, tBase),
    wristMm: [wrist[wBase], wrist[wBase + 1], wrist[wBase + 2]],
    hidden: (flagByte & FLAG_HIDDEN) !== 0,
    timingDeviation: (flagByte & FLAG_TIMING_DEV) !== 0,
    unorderedArpeggio: (flagByte & FLAG_UNORDERED_ARP) !== 0,
    reasons: reasons ? reasons.slice() : EMPTY_REASONS,
    maxOverlapMm: overlap,
  };
  if (distal && (flagByte & FLAG_HAS_DISTAL) !== 0) {
    state.distalJointPositionsMm = unpackTips5(distal, tBase);
  }
  return state;
}

function unpackPackedFrame(win: PackedWindowSlice, i: number): HandSimFrame {
  const fBase = i * 2;
  const keyDepthsMm = new Array<number>(HAND_SIM_KEY_COUNT).fill(0);
  const dStart = win.depthOffsets[i];
  const dEnd = win.depthOffsets[i + 1];
  for (let p = dStart; p < dEnd; p++) {
    keyDepthsMm[win.depthKeys[p]] = win.depthVals[p];
  }
  const extra = win.extraMidis?.get(i);
  return {
    timeSec: win.times[i],
    hands: {
      LH: unpackPackedHand(
        win.lhJoints,
        win.lhTips,
        win.lhDistal,
        win.lhWrist,
        win.flags[fBase],
        win.maxOverlap[fBase],
        win.lhReasons,
        i
      ),
      RH: unpackPackedHand(
        win.rhJoints,
        win.rhTips,
        win.rhDistal,
        win.rhWrist,
        win.flags[fBase + 1],
        win.maxOverlap[fBase + 1],
        win.rhReasons,
        i
      ),
    },
    keyDepthsMm,
    ...(extra ? { extraMidis: extra.slice() } : {}),
  };
}

function interpPackedHand(
  joints: Float32Array,
  tips: Float32Array,
  distal: Float32Array | null,
  wrist: Float32Array,
  flagA: number,
  flagB: number,
  overlapA: number,
  overlapB: number,
  reasonsMap: Map<number, string[]> | null,
  ia: number,
  ib: number,
  nearestIdx: number,
  t: number
): HandSimHandState {
  const jA = ia * JOINT_COUNT;
  const jB = ib * JOINT_COUNT;
  const tA = ia * TIPS_LEN;
  const tB = ib * TIPS_LEN;
  const wA = ia * WRIST_LEN;
  const wB = ib * WRIST_LEN;
  const jointAngles = new Array<number>(JOINT_COUNT);
  for (let j = 0; j < JOINT_COUNT; j++) {
    jointAngles[j] = lerp(joints[jA + j], joints[jB + j], t);
  }
  const nearFlag = nearestIdx === ia ? flagA : flagB;
  const reasons = reasonsMap?.get(nearestIdx);
  const state: HandSimHandState = {
    jointAngles,
    tipPositionsMm: lerpPackedTips5(tips, tA, tB, t),
    wristMm: [
      lerp(wrist[wA], wrist[wB], t),
      lerp(wrist[wA + 1], wrist[wB + 1], t),
      lerp(wrist[wA + 2], wrist[wB + 2], t),
    ],
    hidden: (nearFlag & FLAG_HIDDEN) !== 0,
    timingDeviation: (nearFlag & FLAG_TIMING_DEV) !== 0,
    unorderedArpeggio: (nearFlag & FLAG_UNORDERED_ARP) !== 0,
    reasons: reasons ? reasons.slice() : EMPTY_REASONS,
    maxOverlapMm: Math.max(overlapA, overlapB),
  };
  if (distal) {
    const hasA = (flagA & FLAG_HAS_DISTAL) !== 0;
    const hasB = (flagB & FLAG_HAS_DISTAL) !== 0;
    if (hasA && hasB) {
      state.distalJointPositionsMm = lerpPackedTips5(distal, tA, tB, t);
    } else if ((nearFlag & FLAG_HAS_DISTAL) !== 0) {
      state.distalJointPositionsMm = unpackTips5(distal, nearestIdx * TIPS_LEN);
    }
  }
  return state;
}

function samplePackedWindowAt(win: PackedWindowSlice, scoreSec: number): HandSimFrame | null {
  const n = win.count;
  if (n === 0) return null;
  const times = win.times;
  if (scoreSec <= times[0]) return unpackPackedFrame(win, 0);
  if (scoreSec >= times[n - 1]) return unpackPackedFrame(win, n - 1);

  let lo = 0;
  let hi = n - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (times[mid] <= scoreSec) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const tA = times[lo];
  const tB = times[hi];
  if (Math.abs(tA - scoreSec) <= 1e-7) return unpackPackedFrame(win, lo);
  if (Math.abs(tB - scoreSec) <= 1e-7) return unpackPackedFrame(win, hi);

  const span = tB - tA;
  if (span <= 1e-9) return unpackPackedFrame(win, lo);
  const t = Math.max(0, Math.min(1, (scoreSec - tA) / span));
  const nearIdx = t < 0.5 ? lo : hi;

  const keyDepthsMm = new Array<number>(HAND_SIM_KEY_COUNT).fill(0);
  const oneMinusT = 1 - t;
  for (let p = win.depthOffsets[lo], end = win.depthOffsets[lo + 1]; p < end; p++) {
    keyDepthsMm[win.depthKeys[p]] = win.depthVals[p] * oneMinusT;
  }
  for (let p = win.depthOffsets[hi], end = win.depthOffsets[hi + 1]; p < end; p++) {
    keyDepthsMm[win.depthKeys[p]] += win.depthVals[p] * t;
  }

  const fA = lo * 2;
  const fB = hi * 2;
  const extra = win.extraMidis?.get(nearIdx);
  return {
    timeSec: scoreSec,
    hands: {
      LH: interpPackedHand(
        win.lhJoints,
        win.lhTips,
        win.lhDistal,
        win.lhWrist,
        win.flags[fA],
        win.flags[fB],
        win.maxOverlap[fA],
        win.maxOverlap[fB],
        win.lhReasons,
        lo,
        hi,
        nearIdx,
        t
      ),
      RH: interpPackedHand(
        win.rhJoints,
        win.rhTips,
        win.rhDistal,
        win.rhWrist,
        win.flags[fA + 1],
        win.flags[fB + 1],
        win.maxOverlap[fA + 1],
        win.maxOverlap[fB + 1],
        win.rhReasons,
        lo,
        hi,
        nearIdx,
        t
      ),
    },
    keyDepthsMm,
    ...(extra ? { extraMidis: extra.slice() } : {}),
  };
}

/**
 * Stores streamed simulation windows independently by index in compact TypedArrays
 * so unloaded gaps never produce cross-window false interpolation while keeping
 * JS heap usage ~10x smaller than raw object arrays.
 */
export class ScoreWindowTimeline {
  readonly contactsHash: string;
  sampleRateHz: number;
  windowSizeSec: number;
  scoreStartSec: number;
  scoreEndSec: number;
  totalWindows: number;
  complete = false;
  lastCacheStats: HandSimCacheStats | null = null;

  private readonly windows = new Map<number, PackedWindowSlice>();

  constructor(contactsHash: string, sampleRateHz = 60) {
    this.contactsHash = contactsHash;
    this.sampleRateHz = sampleRateHz;
    this.windowSizeSec = 1.0;
    this.scoreStartSec = 0;
    this.scoreEndSec = 0;
    this.totalWindows = 1;
  }

  get readyCount(): number {
    return this.windows.size;
  }

  getReadyIndices(): number[] {
    return Array.from(this.windows.keys()).sort((a, b) => a - b);
  }

  private windowBounds(idx: number): [number, number] {
    const t0 = this.scoreStartSec + idx * this.windowSizeSec;
    const t1 =
      idx >= this.totalWindows - 1
        ? this.scoreEndSec
        : Math.min(this.scoreEndSec, t0 + this.windowSizeSec);
    return [t0, Math.max(t0, t1)];
  }

  mergeResponse(response: HandSimResponse): number {
    if (response.contactsHash !== this.contactsHash) return 0;

    this.sampleRateHz = response.sampleRateHz;
    if (response.windowSizeSec !== undefined) {
      this.windowSizeSec = response.windowSizeSec;
    }
    if (response.scoreStartSec !== undefined) {
      this.scoreStartSec = response.scoreStartSec;
    }
    if (response.scoreEndSec !== undefined) {
      this.scoreEndSec = response.scoreEndSec;
    }
    if (response.totalWindows !== undefined) {
      this.totalWindows = Math.max(1, response.totalWindows);
    }
    if (response.cacheStats !== undefined) {
      this.lastCacheStats = response.cacheStats;
    }

    const sortedFrames = response.frames.slice().sort((a, b) => a.timeSec - b.timeSec);
    let newlyAdded = 0;

    if (response.readyWindowIndices && response.totalWindows !== undefined) {
      if (this.scoreEndSec <= this.scoreStartSec && sortedFrames.length > 0) {
        this.scoreStartSec = Math.min(0, response.windowStartSec);
        this.scoreEndSec = Math.max(
          response.windowEndSec,
          sortedFrames[sortedFrames.length - 1].timeSec
        );
      }

      const respHasSpan = response.windowEndSec - response.windowStartSec > 1e-6;
      const neededIndices = response.readyWindowIndices.filter((idx) => {
        if (this.windows.has(idx)) return false;
        if (!respHasSpan) return true;
        const [w0, w1] = this.windowBounds(idx);
        // Only populate windows whose interior actually overlaps this response's frame range;
        // prevents a single shared boundary frame (e.g. t=3.000 from [0,3]) from creating a
        // 1-frame ghost window for [3,4] that permanently freezes playback across that second.
        return w1 > response.windowStartSec + 1e-6 && w0 < response.windowEndSec - 1e-6;
      });
      if (neededIndices.length > 0 && sortedFrames.length > 0) {
        const neededSet = new Set(neededIndices);
        const buckets = new Map<number, HandSimFrame[]>();
        const step = Math.max(1e-6, this.windowSizeSec);
        const maxIdx = this.totalWindows - 1;
        for (let i = 0; i < sortedFrames.length; i++) {
          const f = sortedFrames[i];
          const rawIdx = Math.floor((f.timeSec - this.scoreStartSec) / step);
          const clampedIdx = Math.max(0, Math.min(maxIdx, rawIdx));
          // Assign frame to its primary window and also adjacent boundary window if within 1e-6.
          for (let cand = Math.max(0, clampedIdx - 1); cand <= Math.min(maxIdx, clampedIdx + 1); cand++) {
            if (!neededSet.has(cand)) continue;
            const [w0, w1] = this.windowBounds(cand);
            if (f.timeSec >= w0 - 1e-6 && f.timeSec <= w1 + 1e-6) {
              let list = buckets.get(cand);
              if (!list) {
                list = [];
                buckets.set(cand, list);
              }
              list.push(f);
            }
          }
        }
        for (const idx of neededIndices) {
          const sliceFrames = buckets.get(idx);
          if (!sliceFrames || sliceFrames.length === 0) continue;
          const [w0, w1] = this.windowBounds(idx);
          const expectedSpan = w1 - w0;
          const actualSpan = sliceFrames[sliceFrames.length - 1].timeSec - sliceFrames[0].timeSec;
          if (expectedSpan > 0.05 && (sliceFrames.length < 2 || actualSpan < 1e-4)) {
            continue;
          }
          this.windows.set(idx, packWindowSlice(idx, w0, w1, sliceFrames));
          newlyAdded += 1;
        }
      }

      // Single-batch fallback if custom window bounds had trailing frames outside standard grid
      if (newlyAdded === 0 && sortedFrames.length > 0 && this.windows.size === 0) {
        const idx = response.readyWindowIndices[0] ?? 0;
        this.windows.set(
          idx,
          packWindowSlice(idx, response.windowStartSec, response.windowEndSec, sortedFrames)
        );
        newlyAdded = 1;
      }

      this.complete = response.complete && this.windows.size >= this.totalWindows;
    } else if (!this.windows.has(0) && sortedFrames.length > 0) {
      this.scoreStartSec = response.windowStartSec;
      this.scoreEndSec = response.windowEndSec;
      this.totalWindows = 1;
      this.windows.set(
        0,
        packWindowSlice(0, response.windowStartSec, response.windowEndSec, sortedFrames)
      );
      this.complete = response.complete;
      newlyAdded = 1;
    } else if (response.complete && this.windows.size >= this.totalWindows) {
      this.complete = true;
    }

    return newlyAdded;
  }

  private findWindowForTime(scoreSec: number): PackedWindowSlice | null {
    if (this.windows.size === 0) return null;

    const step = Math.max(1e-6, this.windowSizeSec);
    const maxIdx = Math.max(0, this.totalWindows - 1);
    const rawIdx = Math.floor((scoreSec - this.scoreStartSec) / step);
    const estIdx = Math.max(0, Math.min(maxIdx, rawIdx));

    // O(1) direct neighborhood probe before any fallback.
    let boundaryFallback: PackedWindowSlice | null = null;
    for (let idx = Math.max(0, estIdx - 1); idx <= Math.min(maxIdx, estIdx + 1); idx++) {
      const win = this.windows.get(idx);
      if (!win) continue;
      if (scoreSec >= win.windowStartSec - 1e-6 && scoreSec <= win.windowEndSec + 1e-6) {
        if (scoreSec < win.windowEndSec - 1e-6 || win.index === maxIdx) {
          return win;
        }
        boundaryFallback = win;
      }
    }
    if (boundaryFallback) return boundaryFallback;

    const first = this.windows.get(0);
    if (first && scoreSec < first.windowStartSec) {
      return first;
    }
    const last = this.windows.get(maxIdx);
    if (last && scoreSec > last.windowEndSec) {
      return last;
    }

    // Fallback for non-uniform custom window bounds
    for (const win of this.windows.values()) {
      if (scoreSec >= win.windowStartSec - 1e-6 && scoreSec <= win.windowEndSec + 1e-6) {
        return win;
      }
    }
    return null;
  }

  hasCoverageFor(scoreSec: number): boolean {
    return this.findWindowForTime(scoreSec) !== null;
  }

  sampleAt(scoreSec: number): HandSimFrame | null {
    const win = this.findWindowForTime(scoreSec);
    if (!win) return null;
    return samplePackedWindowAt(win, scoreSec);
  }

  getFramesNear(minSec: number, maxSec: number): HandSimFrame[] {
    if (this.windows.size === 0) return [];
    const out: HandSimFrame[] = [];
    const step = Math.max(1e-6, this.windowSizeSec);
    const maxIdx = Math.max(0, this.totalWindows - 1);
    const loIdx = Math.max(0, Math.floor((minSec - this.scoreStartSec) / step) - 1);
    const hiIdx = Math.min(maxIdx, Math.ceil((maxSec - this.scoreStartSec) / step) + 1);
    for (let idx = loIdx; idx <= hiIdx; idx++) {
      const win = this.windows.get(idx);
      if (!win) continue;
      if (win.windowEndSec < minSec - 1e-6 || win.windowStartSec > maxSec + 1e-6) continue;
      for (let i = 0; i < win.count; i++) {
        const t = win.times[i];
        if (t < minSec - 1e-6 || t > maxSec + 1e-6) continue;
        if (out.length > 0 && t <= out[out.length - 1].timeSec + 1e-6) continue;
        out.push(unpackPackedFrame(win, i));
      }
    }
    return out;
  }
}

export function buildPriorityWindowRange(
  focusSec: number | undefined,
  contacts: readonly { startSec: number; endSec: number }[]
): { windowStartSec?: number; windowEndSec?: number } {
  if (focusSec === undefined || contacts.length === 0) return {};
  const minStart = Math.min(0, ...contacts.map((c) => c.startSec));
  const maxEnd = Math.max(...contacts.map((c) => c.endSec)) + 0.25;
  if (maxEnd - minStart <= 1.25) return {};
  const clampedFocus = Math.max(minStart, Math.min(maxEnd, focusSec));
  const wEnd = Math.min(maxEnd, Math.max(minStart + 3.0, clampedFocus + 2.5));
  const wStart = Math.max(minStart, Math.min(clampedFocus - 0.5, wEnd - 3.0));
  return { windowStartSec: Math.min(wStart, wEnd), windowEndSec: wEnd };
}

export interface StreamingHandlers {
  onUpdate: (timeline: ScoreWindowTimeline, response: HandSimResponse) => void;
  onUnavailable: () => void;
  isCurrent: () => boolean;
}

export interface StreamingClientOptions {
  useWebSocket?: boolean;
  pollWaitMs?: number;
  maxEmptyPolls?: number;
}

function linkAbortSignal(parent: AbortSignal | undefined): AbortController {
  const child = new AbortController();
  if (parent) {
    if (parent.aborted) {
      child.abort(parent.reason);
    } else {
      parent.addEventListener("abort", () => child.abort(parent.reason), { once: true });
    }
  }
  return child;
}

/**
 * Coordinates priority window loading, progressive WS/HTTP background streaming,
 * and AbortSignal cancellation on rapid scrub or anchor edits.
 */
export class StreamingHandSimClient {
  private readonly client: HandSimClient;
  private readonly useWebSocket: boolean;
  private readonly pollWaitMs: number;
  private readonly maxEmptyPolls: number;
  private focusAbortController: AbortController | null = null;

  constructor(client: HandSimClient, options: StreamingClientOptions = {}) {
    this.client = client;
    this.useWebSocket =
      options.useWebSocket ?? (!client.usesCustomFetch && typeof WebSocket !== "undefined");
    this.pollWaitMs = options.pollWaitMs ?? 200;
    this.maxEmptyPolls = options.maxEmptyPolls ?? 40;
  }

  abortFocus(): void {
    if (this.focusAbortController) {
      this.focusAbortController.abort();
      this.focusAbortController = null;
    }
  }

  async runStream(
    request: HandSimRequest,
    timeline: ScoreWindowTimeline,
    signal: AbortSignal,
    handlers: StreamingHandlers
  ): Promise<void> {
    if (signal.aborted || !handlers.isCurrent()) return;

    const firstRes = await this.client.simulateWindow(request, signal);
    if (signal.aborted || !handlers.isCurrent()) return;
    if (!firstRes || firstRes.contactsHash !== request.contactsHash) {
      handlers.onUnavailable();
      return;
    }

    timeline.mergeResponse(firstRes);
    handlers.onUpdate(timeline, firstRes);
    if (timeline.complete) {
      return;
    }

    if (this.useWebSocket && this.client.getWebSocketUrl()) {
      const wsCompleted = await this.streamViaWebSocket(request, timeline, signal, handlers);
      if (wsCompleted || signal.aborted || !handlers.isCurrent()) {
        return;
      }
    }

    await this.pollRemainingWindows(request.contactsHash, request.sampleRateHz, timeline, signal, handlers);
  }

  async prioritizeFocus(
    request: HandSimRequest,
    timeline: ScoreWindowTimeline,
    sessionSignal: AbortSignal,
    handlers: Pick<StreamingHandlers, "onUpdate" | "isCurrent">,
    expectedEpoch: number,
    getLatestEpoch: () => number
  ): Promise<void> {
    this.abortFocus();
    if (sessionSignal.aborted || !handlers.isCurrent()) return;
    if (request.focusSec !== undefined && timeline.hasCoverageFor(request.focusSec)) {
      return;
    }

    const focusController = linkAbortSignal(sessionSignal);
    this.focusAbortController = focusController;

    const response = await this.client.simulateWindow(request, focusController.signal);
    if (this.focusAbortController === focusController) {
      this.focusAbortController = null;
    }

    if (
      focusController.signal.aborted ||
      sessionSignal.aborted ||
      !handlers.isCurrent() ||
      expectedEpoch !== getLatestEpoch() ||
      !response ||
      response.contactsHash !== timeline.contactsHash
    ) {
      return;
    }

    timeline.mergeResponse(response);
    handlers.onUpdate(timeline, response);
  }

  private async pollRemainingWindows(
    contactsHash: string,
    sampleRateHz: number | undefined,
    timeline: ScoreWindowTimeline,
    signal: AbortSignal,
    handlers: Pick<StreamingHandlers, "onUpdate" | "isCurrent">
  ): Promise<void> {
    let emptyPolls = 0;
    while (!timeline.complete && !signal.aborted && handlers.isCurrent()) {
      const excludeIndices = timeline.getReadyIndices();
      const batch = await this.client.fetchWindows(
        contactsHash,
        {
          excludeIndices,
          sampleRateHz,
          waitMs: this.pollWaitMs,
        },
        signal
      );
      if (signal.aborted || !handlers.isCurrent() || !batch) return;
      if (batch.contactsHash !== timeline.contactsHash) return;

      const added = timeline.mergeResponse(batch);
      if (added > 0 || batch.complete) {
        emptyPolls = 0;
        handlers.onUpdate(timeline, batch);
      } else {
        emptyPolls += 1;
        if (emptyPolls >= this.maxEmptyPolls) return;
      }

      if (timeline.complete || (batch.complete && added === 0)) return;
    }
  }

  private streamViaWebSocket(
    request: HandSimRequest,
    timeline: ScoreWindowTimeline,
    signal: AbortSignal,
    handlers: Pick<StreamingHandlers, "onUpdate" | "isCurrent">
  ): Promise<boolean> {
    const wsUrl = this.client.getWebSocketUrl();
    if (!wsUrl || typeof WebSocket === "undefined") {
      return Promise.resolve(false);
    }

    return new Promise<boolean>((resolve) => {
      let settled = false;
      const ws = new WebSocket(wsUrl);

      const finish = (completed: boolean) => {
        if (settled) return;
        settled = true;
        signal.removeEventListener("abort", onAbort);
        if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
          ws.close();
        }
        resolve(completed);
      };

      const onAbort = () => finish(true);
      if (signal.aborted) {
        finish(true);
        return;
      }
      signal.addEventListener("abort", onAbort, { once: true });

      let retriedFull = false;
      ws.addEventListener("open", () => {
        if (settled || signal.aborted || !handlers.isCurrent()) {
          finish(true);
          return;
        }
        const excludeIndices = timeline.getReadyIndices();
        // When HTTP /simulate-window already populated the server cache for this hash,
        // avoid re-uploading the full contacts array (often 400-500+ KB) over WebSocket.
        if (excludeIndices.length > 0) {
          ws.send(
            JSON.stringify({
              type: "stream",
              cachedOnly: true,
              request: {
                protocolVersion: request.protocolVersion,
                contactsHash: request.contactsHash,
                sampleRateHz: request.sampleRateHz,
                sessionId: request.sessionId,
                focusEpoch: request.focusEpoch,
              },
              excludeIndices,
            })
          );
        } else {
          ws.send(
            JSON.stringify({
              type: "stream",
              request,
              excludeIndices,
            })
          );
        }
      });

      ws.addEventListener("message", (event) => {
        if (settled || signal.aborted || !handlers.isCurrent()) {
          finish(true);
          return;
        }
        try {
          const parsed = JSON.parse(String(event.data)) as HandSimResponse | { status?: string };
          if (!parsed || typeof parsed !== "object") {
            finish(false);
            return;
          }
          if (!("frames" in parsed)) {
            if (
              (parsed.status === "cache_miss" || parsed.status === "error") &&
              !retriedFull &&
              ws.readyState === WebSocket.OPEN
            ) {
              retriedFull = true;
              ws.send(
                JSON.stringify({
                  type: "stream",
                  request,
                  excludeIndices: timeline.getReadyIndices(),
                })
              );
              return;
            }
            finish(false);
            return;
          }
          if (parsed.contactsHash !== timeline.contactsHash) {
            finish(false);
            return;
          }
          const added = timeline.mergeResponse(parsed);
          if (added > 0 || parsed.complete) {
            handlers.onUpdate(timeline, parsed);
          }
          if (timeline.complete) {
            finish(true);
          } else if (parsed.complete && added === 0 && parsed.frames.length === 0) {
            // Server finished streaming with no further frames to send.
            finish(true);
          }
        } catch {
          finish(false);
        }
      });

      ws.addEventListener("error", () => finish(false));
      ws.addEventListener("close", () => finish(timeline.complete));
    });
  }
}

export function isHandInvalidForPractice(state: HandSimHandState, maxOverlapMm: number): boolean {
  return (
    state.hidden ||
    state.timingDeviation ||
    state.unorderedArpeggio ||
    state.maxOverlapMm > maxOverlapMm ||
    state.reasons.length > 0
  );
}

export function isFullFrameValid(frame: HandSimFrame, maxOverlapMm: number): boolean {
  return (["LH", "RH"] as Hand[]).every(
    (hand) => !isHandInvalidForPractice(frame.hands[hand], maxOverlapMm)
  );
}
