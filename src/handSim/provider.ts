import {
  HAND_SIM_MAX_OVERLAP_MM,
  type HandSimCacheStats,
  type HandSimFrame,
  type HandSimHandState,
} from "./protocol";

export type HandSimulationStatus = "ready" | "loading" | "unavailable";

export interface HandSimulationProvider {
  readonly status: HandSimulationStatus;
  getFrameAt(scoreSec: number): HandSimFrame | null;
  getPracticeFrame?(onsetSec: number, durationSec: number): HandSimFrame | null;
  setFocusSec?(scoreSec: number): void;
  getCacheStats?(): HandSimCacheStats | null;
}

export function isHandStateInvalid(handState: HandSimHandState): boolean {
  return (
    handState.hidden ||
    handState.timingDeviation ||
    handState.unorderedArpeggio ||
    handState.maxOverlapMm > HAND_SIM_MAX_OVERLAP_MM ||
    handState.reasons.length > 0
  );
}

/**
 * Fallback simulation provider used when no physics backend is reachable.
 * Leaves target key highlights, finger badges, and upcoming cues active without 3D hand poses.
 */
export class NullHandSimulationProvider implements HandSimulationProvider {
  readonly status = "unavailable" as const;

  getFrameAt(_scoreSec: number): HandSimFrame | null {
    return null;
  }

  getPracticeFrame(_onsetSec: number, _durationSec: number): HandSimFrame | null {
    return null;
  }
}

export const NULL_HAND_SIMULATION_PROVIDER = new NullHandSimulationProvider();
