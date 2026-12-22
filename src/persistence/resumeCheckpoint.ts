import type { ResumePractice } from "../practice/resumePractice";
import { isResumePractice } from "./backupMerge";

const key = (pieceId: string) => "auto-fingering:resume-position:" + pieceId;

export function checkpointResume(pieceId: string, state: ResumePractice) {
  try {
    localStorage.setItem(key(pieceId), JSON.stringify({ version: 2, state }));
  } catch { /* The normal IndexedDB write remains active. */ }
}

export function clearResumeCheckpoint(pieceId: string) {
  try {
    localStorage.removeItem(key(pieceId));
  } catch { /* storage may be blocked or unavailable */ }
}

export function recoverResume(pieceId: string, saved: ResumePractice | undefined, fingerprint: string) {
  try {
    const raw = localStorage.getItem(key(pieceId));
    if (!raw) return saved;
    const pending = JSON.parse(raw);
    // Version one checkpointed only the two positions.
    const state = pending?.version === 2 ? pending.state : { ...saved, ...pending, next: pending?.next, last: pending?.last };
    if (isResumePractice(state) && state.fingerprint === fingerprint) {
      if ((state.positionUpdatedAt ?? 0) > (saved?.positionUpdatedAt ?? 0)) return state;
      localStorage.removeItem(key(pieceId));
    }
  } catch { /* Missing or corrupt checkpoints leave the durable record intact. */ }
  return saved;
}
