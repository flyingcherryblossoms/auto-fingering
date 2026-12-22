import { clearResumeCheckpoint } from "./resumeCheckpoint";
import {
  GLOBAL_WORKSPACE,
  type PracticeStoragePort,
  type WorkspacePrefs,
} from "./storagePort";

/**
 * Everything that belongs to one imported library score file. Uploaded scores are
 * shared across devices, but practice data lives in this browser, keyed by piece id
 * and canonical score fingerprint instead of by file name.
 */
export interface LibraryScoreDeletionPlan {
  fileName: string;
  fingerprints: string[];
  pieceIds: string[];
  profileCount: number;
  practiceEventCount: number;
  draftCount: number;
  snapshotCount: number;
  keys: {
    pieceProfiles: string[];
    practiceEvents: string[];
    derivedSnapshots: string[];
    fingerAnchorDrafts: string[];
    workspacePrefs: string[];
    scoreBlobs: string[];
  };
  /** Remaining preferences that still referenced a deleted piece or repair snapshot. */
  updatedWorkspacePrefs: WorkspacePrefs[];
}

const unique = (values: Iterable<string>) => [...new Set(values)].sort();

/**
 * Find every local record tied to a library file. `extraFingerprints` lets the
 * caller contribute the fingerprint of the file currently stored on the server,
 * which also covers cached-score eviction or a file replaced under the same name.
 */
export async function planLibraryScoreDeletion(
  storage: PracticeStoragePort,
  fileName: string,
  extraFingerprints: readonly string[] = [],
): Promise<LibraryScoreDeletionPlan> {
  const [blobs, profiles, events, drafts, snapshots, prefs] = await Promise.all([
    storage.all("scoreBlobs"),
    storage.all("pieceProfiles"),
    storage.all("practiceEvents"),
    storage.all("fingerAnchorDrafts"),
    storage.all("derivedSnapshots"),
    storage.all("workspacePrefs"),
  ]);

  const fingerprints = new Set(extraFingerprints);
  for (const blob of blobs) {
    if (blob.fileName === fileName) fingerprints.add(blob.fingerprint);
  }

  const profileIds = new Set<string>();
  const eventIds = new Set<string>();
  let changed = true;
  while (changed) {
    changed = false;
    for (const profile of profiles) {
      if (profileIds.has(profile.pieceId)) continue;
      if (!profile.fingerprints.some((fingerprint) => fingerprints.has(fingerprint))) continue;
      profileIds.add(profile.pieceId);
      for (const fingerprint of profile.fingerprints) fingerprints.add(fingerprint);
      changed = true;
    }
    for (const event of events) {
      if (eventIds.has(event.eventId)) continue;
      if (!profileIds.has(event.pieceId) && !fingerprints.has(event.scoreFingerprint)) continue;
      eventIds.add(event.eventId);
      if (!profileIds.has(event.pieceId)) {
        profileIds.add(event.pieceId);
        changed = true;
      }
    }
  }

  const matchedProfiles = profiles.filter((profile) => profileIds.has(profile.pieceId));
  const profileIdsSorted = unique(profileIds);
  const fingerprintList = unique(fingerprints);
  const eventList = events.filter((event) => eventIds.has(event.eventId));
  const draftList = drafts.filter((draft) => profileIds.has(draft.pieceId));
  const snapshotList = snapshots.filter((snapshot) => profileIds.has(snapshot.pieceId));
  const prefList = prefs.filter((pref) =>
    profileIds.has(pref.scopeKey) ||
    (pref.scopeKey !== GLOBAL_WORKSPACE && pref.scoreFingerprint !== undefined &&
      fingerprints.has(pref.scoreFingerprint)),
  );
  const deletedPrefKeys = new Set(prefList.map((pref) => pref.scopeKey));
  const blobList = blobs.filter((blob) =>
    fingerprints.has(blob.fingerprint) || blob.fileName === fileName,
  );

  const updatedWorkspacePrefs: WorkspacePrefs[] = [];
  for (const pref of prefs) {
    if (deletedPrefKeys.has(pref.scopeKey)) continue;
    let next = pref;
    if (next.lastOpenedPieceId !== undefined && profileIds.has(next.lastOpenedPieceId)) {
      next = { ...next, lastOpenedPieceId: undefined };
    }
    if (next.repairEdge && fingerprints.has(next.repairEdge.otherFingerprint)) {
      next = { ...next, repairEdge: undefined };
    }
    if (next !== pref) updatedWorkspacePrefs.push(next);
  }

  return {
    fileName,
    fingerprints: fingerprintList,
    pieceIds: profileIdsSorted,
    profileCount: matchedProfiles.length,
    practiceEventCount: eventList.length,
    draftCount: draftList.length,
    snapshotCount: snapshotList.length,
    keys: {
      pieceProfiles: unique(profileIds),
      practiceEvents: unique(eventList.map((event) => event.eventId)),
      derivedSnapshots: unique(snapshotList.map((snapshot) => snapshot.pieceId)),
      fingerAnchorDrafts: unique(draftList.map((draft) => draft.pieceId)),
      workspacePrefs: unique(prefList.map((pref) => pref.scopeKey)),
      scoreBlobs: unique(blobList.map((blob) => blob.fingerprint)),
    },
    updatedWorkspacePrefs,
  };
}

/** Permanently remove the planned records and per-piece resume checkpoints. */
export async function deleteLibraryScoreData(
  storage: PracticeStoragePort,
  plan: LibraryScoreDeletionPlan,
): Promise<void> {
  await storage.deleteRecords(plan.keys);
  if (plan.updatedWorkspacePrefs.length > 0) {
    await storage.commit({ workspacePrefs: plan.updatedWorkspacePrefs });
  }
  for (const pieceId of plan.pieceIds) clearResumeCheckpoint(pieceId);
}
