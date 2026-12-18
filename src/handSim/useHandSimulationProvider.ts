import { useEffect, useMemo, useRef, useState } from "react";
import type { PlaybackFrameChannel } from "../audio/playbackEngine";
import { buildHandPostureIndex } from "../components/handPostureModel";
import type { HandSpanProfile, ScoreDocument, SolveResult } from "../domain/types";
import { BackendHandSimulationProvider } from "./backendProvider";
import {
  NULL_HAND_SIMULATION_PROVIDER,
  type HandSimulationProvider,
  type HandSimulationStatus,
} from "./provider";

/**
 * Selects and manages the active `HandSimulationProvider` for `App`:
 * - Uses an explicit override when provided.
 * - Defaults to `NULL_HAND_SIMULATION_PROVIDER` (target-only fallback) in Vitest (`MODE === "test"`).
 * - Uses `BackendHandSimulationProvider` (`/api/physics`) in browser runtime, degrading cleanly to target-only if offline.
 */
export function useHandSimulationProvider(
  overrideProvider: HandSimulationProvider | null | undefined,
  scoreDoc: ScoreDocument | null,
  solveResult: SolveResult | null,
  handSpanProfile: HandSpanProfile,
  focusSec?: number,
  playbackFrameChannel?: PlaybackFrameChannel | null,
  options?: { forceBackend?: boolean }
): HandSimulationProvider {
  const isTestMode =
    !options?.forceBackend &&
    typeof import.meta !== "undefined" &&
    (import.meta as { env?: { MODE?: string } }).env?.MODE === "test";
  const shouldUseBackend = overrideProvider === undefined && !isTestMode;

  const backendRef = useRef<BackendHandSimulationProvider | null>(null);
  if (shouldUseBackend && !backendRef.current) {
    backendRef.current = new BackendHandSimulationProvider({ streaming: true });
  }

  const [, setStatus] = useState<HandSimulationStatus>(
    () => backendRef.current?.status ?? "unavailable"
  );
  useEffect(() => {
    const provider = backendRef.current;
    if (!provider || !shouldUseBackend) return;
    let lastStatus = provider.status;
    // Only re-render App when provider status actually changes; UnifiedPiano88 subscribes directly.
    const unsubscribe = provider.subscribe(() => {
      if (provider.status !== lastStatus) {
        lastStatus = provider.status;
        setStatus(lastStatus);
      }
    });
    return () => {
      unsubscribe();
    };
  }, [shouldUseBackend]);

  useEffect(() => {
    return () => {
      // Abort in-flight requests and clear listeners without nulling backendRef so
      // React StrictMode's synthetic remount re-attaches subscriptions cleanly.
      backendRef.current?.dispose();
    };
  }, []);

  const postureIndex = useMemo(() => {
    if (!shouldUseBackend || !scoreDoc || !solveResult || scoreDoc.onsetSlices.length === 0) {
      return null;
    }
    return buildHandPostureIndex(scoreDoc, solveResult, handSpanProfile);
  }, [shouldUseBackend, scoreDoc, solveResult, handSpanProfile]);

  const initialFocusRef = useRef(focusSec);
  initialFocusRef.current = focusSec;

  useEffect(() => {
    const provider = backendRef.current;
    if (!shouldUseBackend || !provider) return;
    void provider.syncPostureIndex(postureIndex, handSpanProfile.preset, initialFocusRef.current);
  }, [shouldUseBackend, postureIndex, handSpanProfile.preset]);

  useEffect(() => {
    const provider = backendRef.current;
    if (!shouldUseBackend || !provider || focusSec === undefined) return;
    provider.setFocusSec(focusSec);
  }, [shouldUseBackend, focusSec]);

  useEffect(() => {
    const provider = backendRef.current;
    if (!shouldUseBackend || !provider || !playbackFrameChannel) return;
    let lastBucket = Number.NaN;
    return playbackFrameChannel.subscribe(() => {
      const frame = playbackFrameChannel.getSnapshot();
      if (!frame || frame.state !== "playing") {
        lastBucket = Number.NaN;
        return;
      }
      const bucket = Math.floor(frame.scoreSec * 2);
      if (bucket !== lastBucket) {
        lastBucket = bucket;
        provider.setFocusSec(frame.scoreSec);
      }
    });
  }, [shouldUseBackend, playbackFrameChannel]);

  if (overrideProvider !== undefined) {
    return overrideProvider ?? NULL_HAND_SIMULATION_PROVIDER;
  }
  if (!shouldUseBackend) {
    return NULL_HAND_SIMULATION_PROVIDER;
  }
  return backendRef.current ?? NULL_HAND_SIMULATION_PROVIDER;
}
