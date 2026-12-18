import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { HandSimHandState } from "./protocol";
import {
  canCreateWebGLContext,
  computeOrthographicBounds,
  resolveHandOverlayVisibility,
  type OrthographicBounds,
  type ThreeHandOverlayProps,
} from "./threeHandMath";
import type { ThreeHandRuntimeHandle } from "./threeHandRuntime";

export { HAND_OVERLAY_UNIFIED_OPACITY, type ThreeHandOverlayProps, type ThreeHandSyncFn } from "./threeHandMath";

/**
 * Single orthographic top-down Three.js dual-hand overlay rendered into one offscreen
 * render target and composited once onto a pointer-transparent canvas at 62% opacity.
 * Dynamically loads `three` + `GLTFLoader` only when WebGL is available on mount so
 * Three.js (~650 KB) stays completely out of the initial welcome-page JS bundle.
 */
export function ThreeHandOverlay({
  lhPosture,
  rhPosture,
  lhSim,
  rhSim,
  lhDimmed,
  rhDimmed,
  viewBoxTop,
  viewBoxHeight,
  simulationStatus,
  syncPoseRef,
}: ThreeHandOverlayProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [assetsVersion, setAssetsVersion] = useState(0);
  const runtimeRef = useRef<ThreeHandRuntimeHandle | null>(null);
  const dimmedRef = useRef({ LH: lhDimmed, RH: rhDimmed });
  dimmedRef.current = { LH: lhDimmed, RH: rhDimmed };
  const lastValidHandsRef = useRef<{ LH: HandSimHandState | null; RH: HandSimHandState | null }>({
    LH: null,
    RH: null,
  });
  const lastPropHandsRef = useRef<{ LH: HandSimHandState | null; RH: HandSimHandState | null }>({
    LH: null,
    RH: null,
  });
  const latestRestingRef = useRef({ LH: lhPosture.isResting, RH: rhPosture.isResting });
  if (lhSim !== lastPropHandsRef.current.LH) {
    lastPropHandsRef.current.LH = lhSim;
    if (lhSim) {
      lastValidHandsRef.current.LH = lhSim;
    }
  }
  if (rhSim !== lastPropHandsRef.current.RH) {
    lastPropHandsRef.current.RH = rhSim;
    if (rhSim) {
      lastValidHandsRef.current.RH = rhSim;
    }
  }
  latestRestingRef.current = { LH: lhPosture.isResting, RH: rhPosture.isResting };
  const effectiveLhSim = lastValidHandsRef.current.LH ?? lhSim;
  const effectiveRhSim = lastValidHandsRef.current.RH ?? rhSim;
  const lhVisual = resolveHandOverlayVisibility(effectiveLhSim, lhPosture, lhDimmed);
  const rhVisual = resolveHandOverlayVisibility(effectiveRhSim, rhPosture, rhDimmed);
  const bounds = useMemo(
    () => computeOrthographicBounds(viewBoxTop, viewBoxHeight),
    [viewBoxTop, viewBoxHeight]
  );
  const boundsRef = useRef(bounds);
  boundsRef.current = bounds;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || typeof WebGLRenderingContext === "undefined") return;
    if (!canCreateWebGLContext(canvas)) return;

    let cancelled = false;
    void import("./threeHandRuntime")
      .then(({ createThreeHandRuntime }) => {
        if (cancelled) return;
        const handle = createThreeHandRuntime(canvas, boundsRef.current, () => {
          if (!cancelled) {
            setAssetsVersion((v) => v + 1);
          }
        });
        if (!handle) return;
        runtimeRef.current = handle;
        setAssetsVersion((v) => v + 1);
      })
      .catch(() => {
        // Keep transparent fallback if Three.js chunk fails to load.
      });

    return () => {
      cancelled = true;
      runtimeRef.current?.dispose();
      runtimeRef.current = null;
    };
  }, []);

  const lastRenderedPoseRef = useRef<{
    hasRendered: boolean;
    lh: HandSimHandState | null;
    rh: HandSimHandState | null;
    lhOpacity: number;
    rhOpacity: number;
    assetsVersion: number;
    bounds: OrthographicBounds | null;
  }>({
    hasRendered: false,
    lh: null,
    rh: null,
    lhOpacity: -1,
    rhOpacity: -1,
    assetsVersion: -1,
    bounds: null,
  });

  const renderHandsPose = (
    nextLhSim: HandSimHandState | null,
    nextRhSim: HandSimHandState | null,
    nextLhResting: boolean,
    nextRhResting: boolean,
    forceRender = false
  ) => {
    if (nextLhSim) {
      lastValidHandsRef.current.LH = nextLhSim;
    }
    if (nextRhSim) {
      lastValidHandsRef.current.RH = nextRhSim;
    }
    latestRestingRef.current = { LH: nextLhResting, RH: nextRhResting };

    const effLh = nextLhSim ?? lastValidHandsRef.current.LH;
    const effRh = nextRhSim ?? lastValidHandsRef.current.RH;
    const lhVis = Boolean(effLh);
    const rhVis = Boolean(effRh);
    const lhOpacity = lhVis ? (dimmedRef.current.LH ? 0.5 : nextLhResting ? 0.65 : 1) : 0;
    const rhOpacity = rhVis ? (dimmedRef.current.RH ? 0.5 : nextRhResting ? 0.65 : 1) : 0;

    const canvas = canvasRef.current;
    if (canvas) {
      const lhAttr = lhVis ? "true" : "false";
      const rhAttr = rhVis ? "true" : "false";
      if (canvas.getAttribute("data-lh-visible") !== lhAttr) {
        canvas.setAttribute("data-lh-visible", lhAttr);
      }
      if (canvas.getAttribute("data-rh-visible") !== rhAttr) {
        canvas.setAttribute("data-rh-visible", rhAttr);
      }
    }

    const runtime = runtimeRef.current;
    if (!runtime) return;

    const prev = lastRenderedPoseRef.current;
    if (
      !forceRender &&
      prev.hasRendered &&
      prev.lh === effLh &&
      prev.rh === effRh &&
      prev.lhOpacity === lhOpacity &&
      prev.rhOpacity === rhOpacity &&
      prev.assetsVersion === assetsVersion &&
      prev.bounds === bounds
    ) {
      return;
    }
    prev.hasRendered = true;
    prev.lh = effLh;
    prev.rh = effRh;
    prev.lhOpacity = lhOpacity;
    prev.rhOpacity = rhOpacity;
    prev.assetsVersion = assetsVersion;
    prev.bounds = bounds;

    runtime.applyPoseAndRender(effLh, effRh, lhVis, rhVis, lhOpacity, rhOpacity);
  };

  useLayoutEffect(() => {
    if (!syncPoseRef) return;
    syncPoseRef.current = renderHandsPose;
    return () => {
      if (syncPoseRef.current === renderHandsPose) {
        syncPoseRef.current = null;
      }
    };
  });

  useLayoutEffect(() => {
    const runtime = runtimeRef.current;
    if (!runtime) return;

    const prev = lastRenderedPoseRef.current;
    const cameraOrAssetsChanged =
      !prev.hasRendered || prev.assetsVersion !== assetsVersion || prev.bounds !== bounds;

    if (cameraOrAssetsChanged) {
      runtime.updateBounds(bounds);
    }

    renderHandsPose(
      effectiveLhSim,
      effectiveRhSim,
      latestRestingRef.current.LH,
      latestRestingRef.current.RH,
      cameraOrAssetsChanged
    );
  }, [
    assetsVersion,
    bounds,
    lhVisual.visible,
    lhVisual.opacity,
    rhVisual.visible,
    rhVisual.opacity,
    effectiveLhSim,
    effectiveRhSim,
  ]);

  return (
    <canvas
      ref={canvasRef}
      data-testid="three-hand-canvas"
      data-simulation-status={simulationStatus}
      data-lh-visible={lhVisual.visible ? "true" : "false"}
      data-rh-visible={rhVisual.visible ? "true" : "false"}
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 block h-full w-full"
    />
  );
}
