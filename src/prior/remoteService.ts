import type { Finger, Hand, OnsetSlice } from "../domain/types";
import {
  DEFAULT_PRIOR_PER_NOTE_CAP,
  type FingeringPrior,
  type PriorNoteInput,
  type PriorTable,
  type StructuredPriorWeights,
} from "./types";

export const DEFAULT_REMOTE_API_BASE = "/api/fingering";

export interface RemoteServiceHealth {
  ok: boolean;
  mode?: string;
  device?: string;
  baseModels?: number;
  refiners?: number;
  version?: string;
  modelFingerprint?: string;
  cacheEntries?: number;
  error?: string;
}

interface RemoteHandPrediction {
  unary: number[][];
  marg_log_probs: number[][];
  voice_pairs: Array<[number, number, number[]]>;
  intra_pairs: Array<[number, number, number[]]>;
}

interface RemotePredictResponse {
  hands: Partial<Record<Hand, RemoteHandPrediction>>;
  structured_weights?: Partial<StructuredPriorWeights>;
  device?: string;
  mode?: string;
  cached?: boolean;
  cache_source?: string;
  model_fingerprint?: string;
  elapsed_ms?: number;
}

interface EncodedHandPayload {
  hand: Hand;
  sec: number;
  notes: Array<[number, number, number]>;
  anchors: number[];
  noteUids: string[];
}

interface PersistedRemotePriorRecord {
  cacheKey: string;
  scoreKey: string;
  baseUrl: string;
  modelFingerprint?: string;
  response: RemotePredictResponse;
  lastAccessedAtMs: number;
}

const REQUEST_CACHE_LIMIT = 16;
const IDB_NAME = "auto-fingering-remote-prior-v1";
const IDB_STORE = "priors";
const IDB_MAX_ENTRIES = 32;

const priorCache = new Map<string, FingeringPrior>();
const scorePriorCache = new Map<string, FingeringPrior>();
const knownModelFingerprints = new Map<string, string>();
let idbPromise: Promise<IDBDatabase | null> | null = null;

function normalizeBaseUrl(baseUrl?: string): string {
  const trimmed = baseUrl?.trim();
  return (trimmed || DEFAULT_REMOTE_API_BASE).replace(/\/+$/, "");
}

function clampMidi(midi: number): number {
  return Math.max(21, Math.min(108, Math.round(midi)));
}

function estimateSecPerTick(slices: readonly OnsetSlice[]): number {
  for (const s of slices) {
    for (const n of s.notes) {
      if (n.durationTick > 0 && n.durationSec > 0) {
        return n.durationSec / n.durationTick;
      }
    }
  }
  for (let i = 1; i < slices.length; i++) {
    const dt = slices[i].onsetTick - slices[i - 1].onsetTick;
    const ds = slices[i].onsetSec - slices[i - 1].onsetSec;
    if (dt > 0 && ds > 0) return ds / dt;
  }
  return 1 / 960;
}

function encodeHandPayload(
  slices: readonly OnsetSlice[],
  hand: Hand,
  ignoreExistingFingerings: boolean
): EncodedHandPayload | null {
  const handSlices = slices.filter(s => s.hand === hand);
  if (handSlices.length === 0) return null;
  const sec = estimateSecPerTick(handSlices);

  const collected: Array<{
    tick: number;
    dur: number;
    midi: number;
    anchor: number;
    uid: string;
  }> = [];

  for (const slice of handSlices) {
    const sorted = [...slice.notes].sort((a, b) => a.midi - b.midi);
    for (const note of sorted) {
      if (note.isTieStop) continue;
      const hasEffectiveAnchor =
        note.anchorFinger !== undefined &&
        !(ignoreExistingFingerings && note.anchorRawPreserved);
      collected.push({
        tick: Math.round(note.onsetTick),
        dur: Math.max(1, Math.round(note.durationTick || Math.round(note.durationSec / sec) || 1)),
        midi: clampMidi(note.midi),
        anchor: hasEffectiveAnchor && note.anchorFinger ? note.anchorFinger : 0,
        uid: note.noteUid,
      });
    }
  }

  if (collected.length === 0) return null;
  collected.sort((a, b) => a.tick - b.tick || a.midi - b.midi);

  return {
    hand,
    sec,
    notes: collected.map(c => [c.tick, c.dur, c.midi]),
    anchors: collected.map(c => c.anchor),
    noteUids: collected.map(c => c.uid),
  };
}

function buildRequestKey(
  endpointUrl: string,
  payloads: readonly EncodedHandPayload[]
): string {
  return JSON.stringify([
    endpointUrl,
    payloads.map(p => [p.hand, Number(p.sec.toFixed(6)), p.notes, p.anchors]),
  ]);
}

function buildScoreKey(
  endpointUrl: string,
  payloads: readonly EncodedHandPayload[]
): string {
  return JSON.stringify([
    endpointUrl,
    payloads.map(p => [p.hand, Number(p.sec.toFixed(6)), p.notes]),
  ]);
}

function rememberPrior(key: string, scoreKey: string, prior: FingeringPrior): void {
  priorCache.delete(key);
  priorCache.set(key, prior);
  while (priorCache.size > REQUEST_CACHE_LIMIT) {
    const first = priorCache.keys().next().value;
    if (first === undefined) break;
    priorCache.delete(first);
  }
  scorePriorCache.delete(scoreKey);
  scorePriorCache.set(scoreKey, prior);
  while (scorePriorCache.size > REQUEST_CACHE_LIMIT) {
    const first = scorePriorCache.keys().next().value;
    if (first === undefined) break;
    scorePriorCache.delete(first);
  }
}

function openRemotePriorDb(): Promise<IDBDatabase | null> {
  if (typeof globalThis.indexedDB === "undefined") return Promise.resolve(null);
  if (idbPromise) return idbPromise;
  idbPromise = new Promise<IDBDatabase | null>((resolve) => {
    try {
      const req = globalThis.indexedDB.open(IDB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(IDB_STORE)) {
          const store = db.createObjectStore(IDB_STORE, { keyPath: "cacheKey" });
          store.createIndex("byScoreKey", "scoreKey", { unique: false });
          store.createIndex("byLastAccessed", "lastAccessedAtMs", { unique: false });
        }
      };
      req.onsuccess = () => {
        const db = req.result;
        db.onversionchange = () => {
          db.close();
          idbPromise = null;
        };
        resolve(db);
      };
      req.onerror = () => {
        idbPromise = null;
        resolve(null);
      };
    } catch {
      idbPromise = null;
      resolve(null);
    }
  });
  return idbPromise;
}

function isRecordCompatible(record: PersistedRemotePriorRecord, base: string): boolean {
  const expectedFp = knownModelFingerprints.get(base);
  if (!expectedFp || !record.modelFingerprint) return true;
  return record.modelFingerprint === expectedFp;
}

async function readPersistedPriorByKey(
  cacheKey: string,
  base: string
): Promise<RemotePredictResponse | null> {
  const db = await openRemotePriorDb();
  if (!db) return null;
  return new Promise<RemotePredictResponse | null>((resolve) => {
    try {
      const tx = db.transaction(IDB_STORE, "readwrite");
      const store = tx.objectStore(IDB_STORE);
      const getReq = store.get(cacheKey);
      getReq.onsuccess = () => {
        const record = getReq.result as PersistedRemotePriorRecord | undefined;
        if (!record || !record.response) {
          resolve(null);
          return;
        }
        if (!isRecordCompatible(record, base)) {
          store.delete(cacheKey);
          resolve(null);
          return;
        }
        record.lastAccessedAtMs = Date.now();
        try {
          store.put(record);
        } catch {
          /* ignore */
        }
        resolve(record.response);
      };
      getReq.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

async function readPersistedPriorByScoreKey(
  scoreKey: string,
  base: string
): Promise<RemotePredictResponse | null> {
  const db = await openRemotePriorDb();
  if (!db) return null;
  return new Promise<RemotePredictResponse | null>((resolve) => {
    try {
      const tx = db.transaction(IDB_STORE, "readonly");
      const index = tx.objectStore(IDB_STORE).index("byScoreKey");
      const getAllReq = index.getAll(scoreKey);
      getAllReq.onsuccess = () => {
        const records = (getAllReq.result as PersistedRemotePriorRecord[] | undefined) ?? [];
        const valid = records
          .filter(r => r && r.response && isRecordCompatible(r, base))
          .sort((a, b) => b.lastAccessedAtMs - a.lastAccessedAtMs);
        resolve(valid[0]?.response ?? null);
      };
      getAllReq.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

async function writePersistedPrior(record: PersistedRemotePriorRecord): Promise<void> {
  const db = await openRemotePriorDb();
  if (!db) return;
  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(IDB_STORE, "readwrite");
      const store = tx.objectStore(IDB_STORE);
      store.put(record);
      const countReq = store.count();
      countReq.onsuccess = () => {
        const overflow = countReq.result - IDB_MAX_ENTRIES;
        if (overflow <= 0) return;
        let toDelete = overflow;
        const cursorReq = store.index("byLastAccessed").openCursor();
        cursorReq.onsuccess = () => {
          const cursor = cursorReq.result;
          if (!cursor || toDelete <= 0) return;
          cursor.delete();
          toDelete -= 1;
          cursor.continue();
        };
      };
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
      tx.onabort = () => resolve();
    } catch {
      resolve();
    }
  });
}

export function clearRemotePriorCache(): void {
  priorCache.clear();
  scorePriorCache.clear();
  knownModelFingerprints.clear();
  if (typeof globalThis.indexedDB !== "undefined") {
    void openRemotePriorDb().then((db) => {
      if (!db) return;
      try {
        const tx = db.transaction(IDB_STORE, "readwrite");
        tx.objectStore(IDB_STORE).clear();
      } catch {
        /* ignore */
      }
    });
  }
}

export async function clearRemotePriorCacheAsync(): Promise<void> {
  priorCache.clear();
  scorePriorCache.clear();
  knownModelFingerprints.clear();
  const db = await openRemotePriorDb();
  if (!db) return;
  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(IDB_STORE, "readwrite");
      tx.objectStore(IDB_STORE).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
      tx.onabort = () => resolve();
    } catch {
      resolve();
    }
  });
}

export async function checkRemoteServiceHealth(
  baseUrl?: string,
  fetchFn?: typeof fetch
): Promise<RemoteServiceHealth> {
  const fetcher = fetchFn ?? globalThis.fetch?.bind(globalThis);
  if (!fetcher) return { ok: false, error: "fetch unavailable" };
  const base = normalizeBaseUrl(baseUrl);
  try {
    const res = await fetcher(`${base}/health`);
    if (!res.ok) {
      return { ok: false, error: `HTTP ${res.status}` };
    }
    const data = (await res.json()) as Record<string, unknown>;
    const modelFingerprint =
      typeof data.model_fingerprint === "string" && data.model_fingerprint
        ? data.model_fingerprint
        : undefined;
    if (modelFingerprint) {
      knownModelFingerprints.set(base, modelFingerprint);
    }
    return {
      ok: Boolean(data.ok),
      mode: typeof data.mode === "string" ? data.mode : undefined,
      device: typeof data.device === "string" ? data.device : undefined,
      baseModels: typeof data.base_models === "number" ? data.base_models : undefined,
      refiners: typeof data.refiners === "number" ? data.refiners : undefined,
      version: typeof data.version === "string" ? data.version : undefined,
      modelFingerprint,
      cacheEntries: typeof data.cache_entries === "number" ? data.cache_entries : undefined,
    };
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) };
  }
}

function createRemotePriorFromResponse(
  payloads: readonly EncodedHandPayload[],
  response: RemotePredictResponse
): FingeringPrior {
  const noteLogProbsByUid: Record<string, Float32Array> = {};
  const unaryLogitsByUid: Record<string, Float32Array> = {};
  const transitionLogitsByPair = new Map<string, Float32Array>();
  const intraChordLogitsByPair = new Map<string, Float32Array>();

  for (const payload of payloads) {
    const hp = response.hands?.[payload.hand];
    if (!hp) continue;
    const n = payload.noteUids.length;
    for (let i = 0; i < n; i++) {
      const uid = payload.noteUids[i];
      if (hp.unary?.[i]) {
        unaryLogitsByUid[uid] = Float32Array.from(hp.unary[i]);
      }
      if (hp.marg_log_probs?.[i]) {
        noteLogProbsByUid[uid] = Float32Array.from(hp.marg_log_probs[i]);
      }
    }
    for (const [u, v, mat] of hp.voice_pairs ?? []) {
      const uidU = payload.noteUids[u];
      const uidV = payload.noteUids[v];
      if (uidU && uidV && Array.isArray(mat) && mat.length >= 25) {
        transitionLogitsByPair.set(`${uidU}->${uidV}`, Float32Array.from(mat));
      }
    }
    for (const [u, v, mat] of hp.intra_pairs ?? []) {
      const uidU = payload.noteUids[u];
      const uidV = payload.noteUids[v];
      if (uidU && uidV && Array.isArray(mat) && mat.length >= 25) {
        intraChordLogitsByPair.set(`${uidU}->${uidV}`, Float32Array.from(mat));
      }
    }
  }

  const swRaw = response.structured_weights ?? {};
  const structuredWeights: StructuredPriorWeights = {
    unary: typeof swRaw.unary === "number" ? swRaw.unary : 1.0,
    transition: typeof swRaw.transition === "number" ? swRaw.transition : 1.0,
    intraChord: typeof swRaw.intraChord === "number" ? swRaw.intraChord : 0.7,
    chordTuple: typeof swRaw.chordTuple === "number" ? swRaw.chordTuple : 0.0,
    ergonomic: typeof swRaw.ergonomic === "number" ? swRaw.ergonomic : 0.4,
  };

  return {
    scoreOnly: true,
    defaultLambda: 1.0,
    logProbs(_hand: Hand, notes: readonly PriorNoteInput[], _history?: Readonly<Record<string, Finger>>): Float32Array {
      const out = new Float32Array(notes.length * 5);
      const uniform = Math.log(0.2);
      for (let i = 0; i < notes.length; i++) {
        const lp = noteLogProbsByUid[notes[i].noteUid];
        if (lp && lp.length >= 5) {
          out.set(lp.subarray(0, 5), i * 5);
        } else {
          out.fill(uniform, i * 5, i * 5 + 5);
        }
      }
      return out;
    },
    buildStructuredTable(_onsetSlices, options): PriorTable {
      const lambda = options?.lambda ?? 1.0;
      return {
        noteLogProbsByUid,
        lambda,
        perNoteCap: DEFAULT_PRIOR_PER_NOTE_CAP,
        unaryLogitsByUid,
        transitionLogitsByPair,
        intraChordLogitsByPair,
        structuredWeights,
      };
    },
  };
}

export async function getCachedRemotePriorForScore(
  onsetSlices: readonly OnsetSlice[],
  options?: {
    ignoreExistingFingerings?: boolean;
    baseUrl?: string;
  }
): Promise<FingeringPrior | null> {
  const ignore = Boolean(options?.ignoreExistingFingerings);
  const payloads: EncodedHandPayload[] = [];
  const rh = encodeHandPayload(onsetSlices, "RH", ignore);
  const lh = encodeHandPayload(onsetSlices, "LH", ignore);
  if (rh) payloads.push(rh);
  if (lh) payloads.push(lh);
  if (payloads.length === 0) return null;

  const base = normalizeBaseUrl(options?.baseUrl);
  const exactKey = buildRequestKey(base, payloads);
  const exactMem = priorCache.get(exactKey);
  if (exactMem) return exactMem;

  const scoreKey = buildScoreKey(base, payloads);
  const scoreMem = scorePriorCache.get(scoreKey);
  if (scoreMem) return scoreMem;

  const persisted = await readPersistedPriorByScoreKey(scoreKey, base);
  if (!persisted) return null;
  const prior = createRemotePriorFromResponse(payloads, persisted);
  rememberPrior(exactKey, scoreKey, prior);
  return prior;
}

export async function fetchStructuredRemotePrior(
  onsetSlices: readonly OnsetSlice[],
  options?: {
    ignoreExistingFingerings?: boolean;
    baseUrl?: string;
    fetchFn?: typeof fetch;
    bypassCache?: boolean;
  }
): Promise<FingeringPrior> {
  const ignore = Boolean(options?.ignoreExistingFingerings);
  const payloads: EncodedHandPayload[] = [];
  const rh = encodeHandPayload(onsetSlices, "RH", ignore);
  const lh = encodeHandPayload(onsetSlices, "LH", ignore);
  if (rh) payloads.push(rh);
  if (lh) payloads.push(lh);

  if (payloads.length === 0) {
    return createRemotePriorFromResponse([], { hands: {} });
  }

  const base = normalizeBaseUrl(options?.baseUrl);
  const cacheKey = buildRequestKey(base, payloads);
  const scoreKey = buildScoreKey(base, payloads);

  if (!options?.bypassCache) {
    const cached = priorCache.get(cacheKey);
    if (cached) return cached;

    const persisted = await readPersistedPriorByKey(cacheKey, base);
    if (persisted) {
      const prior = createRemotePriorFromResponse(payloads, persisted);
      rememberPrior(cacheKey, scoreKey, prior);
      return prior;
    }
  }

  const fetcher = options?.fetchFn ?? globalThis.fetch?.bind(globalThis);
  if (!fetcher) {
    throw new Error("当前运行环境不支持网络请求本地指法服务");
  }

  const otherMap: Record<Hand, Array<[number, number, number]> | null> = {
    RH: lh ? lh.notes : null,
    LH: rh ? rh.notes : null,
  };

  const body = {
    hands: payloads.map(p => ({
      hand: p.hand,
      sec: p.sec,
      notes: p.notes,
      anchors: p.anchors,
      other_hand_notes: otherMap[p.hand],
    })),
    ...(options?.bypassCache ? { bypass_cache: true } : {}),
  };

  const res = await fetcher(`${base}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const detail = await res.text().catch(() => "");
    throw new Error(`高精度指法服务不可用 (${res.status})${detail ? `: ${detail}` : ""}`);
  }
  const data = (await res.json()) as RemotePredictResponse;
  if (typeof data.model_fingerprint === "string" && data.model_fingerprint) {
    knownModelFingerprints.set(base, data.model_fingerprint);
  }
  const prior = createRemotePriorFromResponse(payloads, data);
  rememberPrior(cacheKey, scoreKey, prior);
  await writePersistedPrior({
    cacheKey,
    scoreKey,
    baseUrl: base,
    modelFingerprint: data.model_fingerprint ?? knownModelFingerprints.get(base),
    response: data,
    lastAccessedAtMs: Date.now(),
  });
  return prior;
}
