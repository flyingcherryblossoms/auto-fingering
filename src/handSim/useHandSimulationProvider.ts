import { useEffect, useMemo, useRef, useState } from "react";
import { buildHandPostureIndex } from "../components/handPostureModel";
import type { HandSpanProfile, ScoreDocument, SolveResult } from "../domain/types";
import { BackendHandSimulationProvider } from "./backendProvider";
import { NULL_HAND_SIMULATION_PROVIDER, type HandSimulationProvider } from "./provider";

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
  focusSec?: number
): HandSimulationProvider {
  const isTestMode =
    typeof import.meta !== "undefined" &&
    (import.meta as { env?: { MODE?: string } }).env?.MODE === "test";
  const shouldUseBackend = overrideProvider === undefined && !isTestMode;

  const backendRef = useRef<BackendHandSimulationProvider | null>(null);
  if (shouldUseBackend && !backendRef.current) {
    backendRef.current = new BackendHandSimulationProvider({ streaming: true });
  }

  const [, setRevision] = useState(0);
  useEffect(() => {
    const provider = backendRef.current;
    if (!provider || !shouldUseBackend) return;
    const unsubscribe = provider.subscribe(() => {
      setRevision((v) => v + 1);
    });
    return () => {
      unsubscribe();
    };
  }, [shouldUseBackend]);

  useEffect(() => {
    return () => {
      backendRef.current?.dispose();
      backendRef.current = null;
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

  if (overrideProvider !== undefined) {
    return overrideProvider ?? NULL_HAND_SIMULATION_PROVIDER;
  }
  if (!shouldUseBackend) {
    return NULL_HAND_SIMULATION_PROVIDER;
  }
  return backendRef.current ?? NULL_HAND_SIMULATION_PROVIDER;
}
