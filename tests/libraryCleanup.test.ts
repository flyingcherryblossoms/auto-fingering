import { afterEach, describe, expect, it, vi } from "vitest";
import { createInMemoryStorage } from "../src/persistence/inMemoryStorage";
import { deleteLibraryScoreData, planLibraryScoreDeletion } from "../src/persistence/libraryCleanup";
import {
  GLOBAL_WORKSPACE,
  type FingerAnchorDraft,
  type PieceProfile,
  type PracticeEvent,
  type PracticeStoragePort,
  type ScoreBlob,
} from "../src/persistence/storagePort";

const blob = (fingerprint: string, fileName: string): ScoreBlob => ({
  fingerprint,
  fileName,
  bytes: new Uint8Array([1, 2, 3]),
  byteLength: 3,
  sourceFormat: "musicxml",
  lastAccessedAtMs: 1,
});

const profile = (pieceId: string, fingerprints: string[]): PieceProfile => ({
  pieceId,
  title: pieceId,
  fingerprints,
  measureHashesByFingerprint: Object.fromEntries(fingerprints.map((fingerprint) => [fingerprint, [fingerprint]])),
});

const event = (eventId: string, pieceId: string, scoreFingerprint: string): PracticeEvent => ({
  eventId,
  pieceId,
  scoreFingerprint,
} as PracticeEvent);

const draft = (pieceId: string): FingerAnchorDraft => ({
  pieceId,
  anchorsByCoord: {},
  removedRawCoords: [],
  sourceFingeringHash: "hash",
  updatedAtMs: 1,
});

async function seed(storage: PracticeStoragePort) {
  await storage.commit({
    pieceProfiles: [profile("A", ["fp-a", "fp-alias"]), profile("B", ["fp-b"])],
    practiceEvents: [
      event("e1", "A", "fp-a"),
      event("e2", "A", "fp-alias"),
      event("e3", "B", "fp-b"),
    ],
    fingerAnchorDrafts: [draft("A"), draft("B")],
    derivedSnapshots: [
      { pieceId: "A", reducerVersion: 1, state: { stale: true } },
      { pieceId: "B", reducerVersion: 1, state: { keep: true } },
    ],
    workspacePrefs: [
      { scopeKey: "A", scoreFingerprint: "fp-a",
        handSpanProfile: { preset: "M", avoidThumbOnBlack: true, preferStablePosition: false }, updatedAtMs: 1 },
      { scopeKey: "B", scoreFingerprint: "fp-b", repairEdge: {
        direction: "undo",
        otherFingerprint: "fp-a",
        otherDraft: draft("B"),
      }, updatedAtMs: 1 },
      { scopeKey: GLOBAL_WORKSPACE, lastOpenedPieceId: "A", updatedAtMs: 1 },
    ],
    scoreBlobs: [blob("fp-a", "song.mid"), blob("fp-alias", "song.mid"), blob("fp-b", "other.musicxml")],
  });
}

afterEach(() => vi.unstubAllGlobals());

describe("deleting an imported library score", () => {
  it("plans and removes the score's practice data without touching another piece", async () => {
    const storage = createInMemoryStorage();
    await seed(storage);
    const localStorage = new Map([
      ["auto-fingering:resume-position:A", "{}"],
      ["auto-fingering:resume-position:B", "{}"],
    ]);
    vi.stubGlobal("localStorage", {
      getItem: (key: string) => localStorage.get(key) ?? null,
      removeItem: (key: string) => void localStorage.delete(key),
      setItem: (key: string, value: string) => void localStorage.set(key, value),
    });

    const plan = await planLibraryScoreDeletion(storage, "song.mid");
    expect(plan.fingerprints).toEqual(["fp-a", "fp-alias"]);
    expect(plan.pieceIds).toEqual(["A"]);
    expect(plan.practiceEventCount).toBe(2);
    expect(plan.draftCount).toBe(1);
    expect(plan.snapshotCount).toBe(1);
    expect(plan.keys.practiceEvents.sort()).toEqual(["e1", "e2"]);
    expect(plan.keys.scoreBlobs).toEqual(["fp-a", "fp-alias"]);

    const globalPref = plan.updatedWorkspacePrefs.find((pref) => pref.scopeKey === GLOBAL_WORKSPACE);
    expect(globalPref?.lastOpenedPieceId).toBeUndefined();
    const otherPref = plan.updatedWorkspacePrefs.find((pref) => pref.scopeKey === "B");
    expect(otherPref?.repairEdge).toBeUndefined();

    await deleteLibraryScoreData(storage, plan);

    expect((await storage.all("pieceProfiles")).map((row) => row.pieceId)).toEqual(["B"]);
    expect((await storage.all("practiceEvents")).map((row) => row.eventId)).toEqual(["e3"]);
    expect((await storage.all("fingerAnchorDrafts")).map((row) => row.pieceId)).toEqual(["B"]);
    expect((await storage.all("derivedSnapshots")).map((row) => row.pieceId)).toEqual(["B"]);
    expect((await storage.all("workspacePrefs")).map((row) => row.scopeKey).sort()).toEqual([GLOBAL_WORKSPACE, "B"].sort());
    expect((await storage.get("workspacePrefs", GLOBAL_WORKSPACE))?.lastOpenedPieceId).toBeUndefined();
    expect((await storage.get("workspacePrefs", "B"))?.repairEdge).toBeUndefined();
    expect(await storage.get("workspacePrefs", "A")).toBeUndefined();
    expect((await storage.all("scoreBlobs")).map((row) => row.fingerprint)).toEqual(["fp-b"]);
    expect(localStorage.has("auto-fingering:resume-position:A")).toBe(false);
    expect(localStorage.has("auto-fingering:resume-position:B")).toBe(true);
  });

  it("can still find a piece when its cached score blob was evicted, using the fetched file fingerprint", async () => {
    const storage = createInMemoryStorage();
    await storage.commit({
      pieceProfiles: [profile("A", ["fp-a", "fp-alias"])],
      practiceEvents: [event("e1", "A", "fp-a")],
      fingerAnchorDrafts: [draft("A")],
      workspacePrefs: [{ scopeKey: "A", scoreFingerprint: "fp-a", updatedAtMs: 1 }],
    });

    const empty = await planLibraryScoreDeletion(storage, "song.mid");
    expect(empty.pieceIds).toEqual([]);

    const plan = await planLibraryScoreDeletion(storage, "song.mid", ["fp-a"]);
    expect(plan.fingerprints).toEqual(["fp-a", "fp-alias"]);
    await deleteLibraryScoreData(storage, plan);
    expect(await storage.all("pieceProfiles")).toEqual([]);
    expect(await storage.all("practiceEvents")).toEqual([]);
    expect(await storage.all("fingerAnchorDrafts")).toEqual([]);
    expect(await storage.get("workspacePrefs", "A")).toBeUndefined();
  });

  it("is a no-op when nothing matches the deleted file", async () => {
    const storage = createInMemoryStorage();
    await seed(storage);
    const plan = await planLibraryScoreDeletion(storage, "missing.musicxml");
    expect(plan.pieceIds).toEqual([]);
    expect(plan.keys.practiceEvents).toEqual([]);
    await deleteLibraryScoreData(storage, plan);
    expect((await storage.all("pieceProfiles")).map((row) => row.pieceId).sort()).toEqual(["A", "B"]);
    expect(await storage.all("practiceEvents")).toHaveLength(3);
  });
});
