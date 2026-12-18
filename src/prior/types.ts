import type { Finger, Hand, OnsetSlice } from "../domain/types";

export type PriorMode = "local-service" | "sequence" | "temporal" | "model-assist";
export type ModelMode = PriorMode;
export type BundledModelMode = Exclude<PriorMode, "local-service">;
export function isBundledPriorDisabled(): boolean {
  const value = import.meta.env?.VITE_BUNDLE_PRIOR;
  return value === "0" || value === "false";
}

export const DEFAULT_PRIOR_MODE: PriorMode = "local-service";
export const LOCAL_SERVICE_LAMBDA = 1.0;
export const TEMPORAL_LAMBDA = 1.25;
export const SEQUENCE_LAMBDA = 10;

/**
 * The temporal and Lumikey priors use a capped log loss. The sequence
 * model instead estimates the expected number of mismatched fingers.
 */
export const DEFAULT_PRIOR_LAMBDA = 0.85;
export const DEFAULT_PRIOR_PER_NOTE_CAP = 6.0;

export function defaultStrength(mode: PriorMode) {
  if (mode === "local-service") return LOCAL_SERVICE_LAMBDA;
  if (mode === "sequence") return SEQUENCE_LAMBDA;
  return mode === "temporal" ? TEMPORAL_LAMBDA : DEFAULT_PRIOR_LAMBDA;
}

/**
 * Normalized note representation consumed by a `FingeringPrior` implementation.
 * Matches `@lumikey/piano-fingering-model` semantics (milliseconds for time/duration,
 * chord notes ordered lowest-to-highest).
 */
export interface PriorNoteInput {
  noteUid: string;
  sliceId: string;
  hand: Hand;
  midi: number;
  /** Onset time in milliseconds (`onsetSec * 1000`). */
  timeMs: number;
  /** Duration in milliseconds (`max(100, durationSec * 1000)`). */
  durationMs: number;
  /** Fixed anchor finger (`1..5`) when pinned by user or preserved score `<fingering>`. */
  anchorFinger?: Finger;
}

export interface StructuredPriorWeights {
  unary: number;
  transition: number;
  intraChord: number;
  chordTuple: number;
  ergonomic: number;
}

/**
 * Precomputed additive prior cost table per `OnsetSlice` and candidate index.
 * Kept external to `generateSliceCandidates` so P0 physical constraints and anchors
 * retain absolute veto power.
 */
export interface PriorTable {
  /** Marginal error is bounded per note. Older priors use the capped log loss. */
  loss?: "mismatch";
  /** Raw log probabilities per note UID, ordered by fingers 1 through 5. */
  noteLogProbsByUid: Record<string, Float32Array>;
  /** Multiplier `lambda >= 0` applied to the chosen loss (or structured logits). */
  lambda: number;
  /** Per-note cap on `-logProb` before multiplying by `lambda` (default `6.0`). */
  perNoteCap: number;
  /** Optional structured unary potentials per note UID (length 5). */
  unaryLogitsByUid?: Record<string, Float32Array>;
  /** Optional 5x5 transition potentials keyed by `${prevUid}->${currUid}`. */
  transitionLogitsByPair?: Map<string, Float32Array>;
  /** Optional 5x5 intra-chord pair potentials keyed by `${uidA}->${uidB}`. */
  intraChordLogitsByPair?: Map<string, Float32Array>;
  /** Optional slice-level chord tuple scores keyed by sliceId -> "1,3,5". */
  sliceTupleLogScoresBySliceId?: Map<string, Map<string, number>>;
  /** Blending weights for structured potential decoding. */
  structuredWeights?: StructuredPriorWeights;
}

/**
 * Seam interface for pluggable fingering priors (e.g. Lumikey Transformer, fake test prior,
 * or future HMM / motif-consistency models).
 */
export interface FingeringPrior {
  readonly loss?: "mismatch";
  /** True for a non-autoregressive model that needs no predicted finger history. */
  readonly scoreOnly?: boolean;
  readonly defaultLambda?: number;
  /**
   * Compute log-probabilities `log P(finger = 1..5)` for an ordered single-hand note sequence.
   *
   * @param hand `"RH"` or `"LH"`
   * @param notes Single-hand notes sorted by `(timeMs, midi)`
   * @param history In autoregressive models, use the first pass's fingers for a
   *                teacher-forced second pass. Without history these models predict
   *                greedily, respecting anchors. Score-only models ignore history.
   * @returns Flat `Float32Array` of length `notes.length * 5`, where `out[i * 5 + (f - 1)]`
   *          is `log P(finger = f | context)` for `notes[i]`.
   */
  logProbs(
    hand: Hand,
    notes: readonly PriorNoteInput[],
    history?: Readonly<Record<string, Finger>>
  ): Float32Array;
  /**
   * Optional structured potential builder returning unary, pairwise transition,
   * intra-chord, and chord-tuple scores directly for joint DP / A* decoding.
   */
  buildStructuredTable?(
    onsetSlices: readonly OnsetSlice[],
    options?: { ignoreExistingFingerings?: boolean; lambda?: number }
  ): PriorTable;
}

export function isStructuredPriorTable(prior?: PriorTable | null): boolean {
  return Boolean(prior && prior.lambda > 0 && prior.unaryLogitsByUid && prior.structuredWeights);
}

export function getStructuredErgonomicWeight(prior?: PriorTable | null): number {
  if (!isStructuredPriorTable(prior)) return 1.0;
  return prior!.structuredWeights!.ergonomic;
}

/**
 * Compute non-negative per-candidate structured slice costs (normalized against
 * the best candidate on the slice so A* heuristics remain strictly admissible).
 */
export function computeStructuredSliceCosts(
  slice: OnsetSlice,
  candidates: readonly Finger[][],
  prior: PriorTable
): number[] {
  const sw = prior.structuredWeights!;
  const scale = prior.lambda;
  const unaryMap = prior.unaryLogitsByUid!;
  const intraMap = prior.intraChordLogitsByPair;
  const tupleScores = prior.sliceTupleLogScoresBySliceId?.get(slice.sliceId);
  const k = slice.notes.length;

  const scores = new Array<number>(candidates.length);
  let maxScore = -Infinity;
  for (let c = 0; c < candidates.length; c++) {
    const cand = candidates[c];
    let s = 0;
    if (sw.unary !== 0) {
      let uSum = 0;
      for (let i = 0; i < k; i++) {
        const vec = unaryMap[slice.notes[i].noteUid];
        if (vec && vec.length >= 5) uSum += vec[cand[i] - 1];
      }
      s += sw.unary * uSum;
    }
    if (sw.intraChord !== 0 && intraMap && k >= 2) {
      let iSum = 0;
      let iCount = 0;
      for (let i = 0; i < k; i++) {
        for (let j = i + 1; j < k; j++) {
          const ui = slice.notes[i].noteUid;
          const uj = slice.notes[j].noteUid;
          const fwd = intraMap.get(`${ui}->${uj}`);
          if (fwd && fwd.length >= 25) {
            iSum += fwd[(cand[i] - 1) * 5 + (cand[j] - 1)];
            iCount++;
          } else {
            const rev = intraMap.get(`${uj}->${ui}`);
            if (rev && rev.length >= 25) {
              iSum += rev[(cand[j] - 1) * 5 + (cand[i] - 1)];
              iCount++;
            }
          }
        }
      }
      if (iCount > 0) s += sw.intraChord * iSum;
    }
    if (sw.chordTuple !== 0 && tupleScores) {
      const tVal = tupleScores.get(cand.join(","));
      if (tVal !== undefined && Number.isFinite(tVal)) {
        s += sw.chordTuple * tVal;
      }
    }
    const scaled = scale * s;
    scores[c] = scaled;
    if (scaled > maxScore) maxScore = scaled;
  }
  if (!Number.isFinite(maxScore)) return new Array<number>(candidates.length).fill(0);
  return scores.map(v => Math.max(0, maxScore - v));
}

function alignedPrevIndexForNote(
  prevSlice: OnsetSlice,
  currSlice: OnsetSlice,
  currIdx: number,
  bothChords: boolean,
  disjointChordLeap: boolean
): number {
  const prevLen = prevSlice.notes.length;
  const currLen = currSlice.notes.length;
  if (bothChords && prevLen === currLen) return currIdx;
  if (disjointChordLeap) return Math.round((currIdx * (prevLen - 1)) / Math.max(1, currLen - 1));
  const currMidi = currSlice.notes[currIdx].midi;
  let bestIdx = 0;
  let bestDiff = Math.abs(prevSlice.notes[0].midi - currMidi);
  for (let i = 1; i < prevLen; i++) {
    const diff = Math.abs(prevSlice.notes[i].midi - currMidi);
    if (diff < bestDiff) {
      bestDiff = diff;
      bestIdx = i;
    }
  }
  return bestIdx;
}

/**
 * Compute non-negative per-edge transition costs from structured 5x5 pairwise logits.
 */
export function computeStructuredTransitionCosts(
  prevSlice: OnsetSlice,
  prevExits: readonly (Finger[] | null)[],
  currSlice: OnsetSlice,
  currCands: readonly (Finger[] | null)[],
  prior: PriorTable
): number[][] | null {
  const sw = prior.structuredWeights;
  const transMap = prior.transitionLogitsByPair;
  if (!sw || sw.transition === 0 || !transMap || transMap.size === 0) return null;

  const prevLen = prevSlice.notes.length;
  const currLen = currSlice.notes.length;
  const bothChords = prevLen >= 2 && currLen >= 2;
  const disjointChordLeap =
    bothChords &&
    (currSlice.notes[currLen - 1].midi <= prevSlice.notes[0].midi ||
      currSlice.notes[0].midi >= prevSlice.notes[prevLen - 1].midi);

  const pairs: Array<{ prevIdx: number; currIdx: number; mat: Float32Array }> = [];
  for (let j = 0; j < currLen; j++) {
    const bestIdx = alignedPrevIndexForNote(prevSlice, currSlice, j, bothChords, disjointChordLeap);
    const mat = transMap.get(`${prevSlice.notes[bestIdx].noteUid}->${currSlice.notes[j].noteUid}`);
    if (mat && mat.length >= 25) {
      pairs.push({ prevIdx: bestIdx, currIdx: j, mat });
    }
  }
  // Fallback for models that only emit consecutive sequence-order chain transitions
  if (pairs.length === 0 && prevLen > 0 && currLen > 0) {
    const pIdx = prevSlice.hand === "RH" ? prevLen - 1 : 0;
    const cIdx = currSlice.hand === "RH" ? 0 : currLen - 1;
    const mat = transMap.get(`${prevSlice.notes[pIdx].noteUid}->${currSlice.notes[cIdx].noteUid}`);
    if (mat && mat.length >= 25) {
      pairs.push({ prevIdx: pIdx, currIdx: cIdx, mat });
    }
  }
  if (pairs.length === 0) return null;

  const weight = prior.lambda * sw.transition / pairs.length;
  const raw: number[][] = prevExits.map(p =>
    currCands.map(c => {
      if (!p || !c) return -Infinity;
      let sum = 0;
      for (const pair of pairs) {
        sum += pair.mat[(p[pair.prevIdx] - 1) * 5 + (c[pair.currIdx] - 1)];
      }
      return weight * sum;
    })
  );

  let maxScore = -Infinity;
  for (const row of raw) {
    for (const v of row) {
      if (v > maxScore) maxScore = v;
    }
  }
  if (!Number.isFinite(maxScore)) return null;
  return raw.map(row => row.map(v => (Number.isFinite(v) ? Math.max(0, maxScore - v) : Infinity)));
}

/**
 * Helper to compute the additive prior cost for a single slice candidate `cand`
 * from a precomputed `PriorTable`.
 * Returns `0` when `prior` is undefined/null, `lambda <= 0`, or notes are missing.
 */
export function computeCandidatePriorCost(
  slice: OnsetSlice,
  cand: readonly Finger[],
  prior?: PriorTable | null,
  shared?: Finger,
): number {
  if (!prior || prior.lambda <= 0) return 0;
  const { noteLogProbsByUid, lambda, perNoteCap } = prior;
  const cap = perNoteCap > 0 ? perNoteCap : DEFAULT_PRIOR_PER_NOTE_CAP;
  let sum = 0;
  for (let i = 0; i < slice.notes.length; i++) {
    const uid = slice.notes[i].noteUid;
    const logProbs = noteLogProbsByUid[uid];
    if (!logProbs || logProbs.length < 5) continue;
    const fIdx = cand[i] - 1;
    const lp = logProbs[fIdx];
    if (prior.loss === "mismatch") {
      // Expected number of incorrect digits for a complete path. At a
      // recurring position the shared path supplies a second estimate.
      const error = Number.isFinite(lp) ? 1 - Math.exp(Math.min(0, lp)) : 1;
      sum += shared ? (error + Number(cand[i] !== shared)) / 2 : error;
      continue;
    }
    const nll = Number.isFinite(lp) ? Math.max(0, -lp) : cap;
    sum += Math.min(cap, nll);
  }
  return lambda * sum;
}
