// @vitest-environment jsdom
import { readFileSync } from "node:fs";
import { JSDOM } from "jsdom";
import { StrictMode, act, createElement } from "react";
import { createRoot } from "react-dom/client";
import { renderToStaticMarkup } from "react-dom/server";
import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import { buildHandPostureIndex, type HandPosture } from "../src/components/handPostureModel";
import { UnifiedPiano88 } from "../src/components/UnifiedPiano88";
import { DEFAULT_HAND_SPAN_PROFILE } from "../src/domain/types";
import { BackendHandSimulationProvider } from "../src/handSim/backendProvider";
import { HandSimClient } from "../src/handSim/client";
import type { HandSimulationProvider, HandSimulationStatus } from "../src/handSim/provider";
import { useHandSimulationProvider } from "../src/handSim/useHandSimulationProvider";
import type { PlaybackFrame, PlaybackFrameChannel } from "../src/audio/playbackEngine";
import {
  HAND_SIM_KEY_COUNT,
  HAND_SIM_PROTOCOL_VERSION,
  M_HAND_JOINT_NAMES,
  PIANO_PX_TO_MM,
  computeKeyContactsHash,
  extractKeyContacts,
  keyXMm,
  type HandSimFrame,
  type HandSimHandState,
  type HandSimResponse,
} from "../src/handSim/protocol";
import {
  HAND_OVERLAY_COLORS,
  HAND_OVERLAY_UNIFIED_OPACITY,
  applyHandSimPoseToBones,
  computeOrthographicBounds,
  createOffscreenCompositeMaterial,
  indexSkeletonBones,
  parseHandManifest,
  resolveHandOverlayVisibility,
} from "../src/handSim/ThreeHandOverlay";
import { parseMusicXml } from "../src/musicxml/parser";
import { solveFingering } from "../src/solver/solveFingering";

function buildTestScore() {
  const xml = `<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <direction><sound tempo="60"/></direction>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><staff>1</staff></note>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>2</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>2</duration><voice>2</voice><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>`;
  const scoreDoc = parseMusicXml(xml, { DOMParser });
  const solveResult = solveFingering(scoreDoc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
  const postureIndex = buildHandPostureIndex(scoreDoc, solveResult, DEFAULT_HAND_SPAN_PROFILE);
  return { scoreDoc, solveResult, postureIndex };
}

function makeHandState(
  xMm: number,
  jointAnglesOverride: Partial<Record<number, number>> = {}
): HandSimHandState {
  const jointAngles = Array.from({ length: M_HAND_JOINT_NAMES.length }, (_, i) => {
    if (i === 0) return xMm;
    if (i === 1) return 210;
    if (i === 2) return 42;
    return jointAnglesOverride[i] ?? 0;
  });
  return {
    jointAngles,
    tipPositionsMm: [
      [xMm - 30, 145, 0],
      [xMm - 10, 125, 0],
      [xMm + 10, 115, 0],
      [xMm + 30, 123, 0],
      [xMm + 50, 138, 0],
    ],
    wristMm: [xMm, 210, 42],
    hidden: false,
    timingDeviation: false,
    unorderedArpeggio: false,
    reasons: [],
    maxOverlapMm: 0,
  };
}

describe("ThreeHandOverlay math, posing, and backend provider", () => {
  it("synchronizes orthographic camera frustum 1:1 with SVG viewBox across panoramic and zoomed modes", () => {
    const panoramic = computeOrthographicBounds(-16, 260);
    expect(panoramic.left).toBe(0);
    expect(panoramic.right).toBeCloseTo(1.222, 6);
    expect(panoramic.top).toBeCloseTo((16 * PIANO_PX_TO_MM) / 1000, 7);
    expect(panoramic.bottom).toBeCloseTo((-244 * PIANO_PX_TO_MM) / 1000, 7);
    expect(panoramic.fadeEndSvgMm).toBeCloseTo(244 * PIANO_PX_TO_MM, 6);

    const overhead = computeOrthographicBounds(-62, 226);
    expect(overhead.top).toBeCloseTo((62 * PIANO_PX_TO_MM) / 1000, 7);
    expect(overhead.bottom).toBeCloseTo((-164 * PIANO_PX_TO_MM) / 1000, 7);

    const zoomed = computeOrthographicBounds(16, 228);
    expect(zoomed.topSvgMm).toBeCloseTo(16 * PIANO_PX_TO_MM, 6);
    expect(zoomed.bottomSvgMm).toBeCloseTo(244 * PIANO_PX_TO_MM, 6);
  });

  it("applies manifest bone axes and jointAngles cleanly and creates offscreen composite shader", () => {
    const lhRoot = new THREE.Group();
    const forearm = new THREE.Bone();
    forearm.name = "lh_forearm";
    const palm = new THREE.Bone();
    palm.name = "lh_palm";
    palm.position.set(0, 0, -0.05);
    const f2pp = new THREE.Bone();
    f2pp.name = "lh_f2_pp";
    forearm.add(palm);
    palm.add(f2pp);
    lhRoot.add(forearm);

    const boneMap = indexSkeletonBones(lhRoot);
    const manifest = parseHandManifest({
      upAxis: "Y",
      composeMode: "post",
      hands: {
        LH: {
          rootBone: "lh_forearm",
          dofs: [
            { index: 0, name: "wrist_tx", bone: "lh_forearm", kind: "translation", gltfAxis: [1, 0, 0], refValueM: 0, composeOrder: 0 },
            { index: 1, name: "wrist_ty", bone: "lh_forearm", kind: "translation", gltfAxis: [0, 0, 1], refValueM: 0, composeOrder: 1 },
            { index: 2, name: "wrist_tz", bone: "lh_forearm", kind: "translation", gltfAxis: [0, 1, 0], refValueM: 0, composeOrder: 2 },
            { index: 3, name: "forearm_roll", bone: "lh_forearm", kind: "rotation", gltfAxis: [0, 0, 1], refValueM: 0, composeOrder: 3 },
            { index: 13, name: "f2_mcp_flex", bone: "lh_f2_pp", kind: "rotation", gltfAxis: [1, 0, 0], refValueM: 0, composeOrder: 0 },
          ],
        },
      },
    });

    const posed = makeHandState(420, { 3: 0.4, 13: 0.8 });
    applyHandSimPoseToBones("LH", posed, boneMap, manifest);

    expect(forearm.position.x).toBeCloseTo(0.42, 6);
    expect(forearm.position.y).toBeCloseTo(0.042, 6);
    expect(forearm.position.z).toBeCloseTo(0.21, 6);
    const forearmEuler = new THREE.Euler().setFromQuaternion(forearm.quaternion);
    expect(forearmEuler.z).toBeCloseTo(0.4, 5);
    const f2Euler = new THREE.Euler().setFromQuaternion(f2pp.quaternion);
    expect(f2Euler.x).toBeCloseTo(0.8, 5);

    // Zero angles restore rest transforms cleanly
    applyHandSimPoseToBones("LH", makeHandState(0), boneMap, manifest);
    expect(f2pp.quaternion.angleTo(new THREE.Quaternion())).toBeCloseTo(0, 6);

    // Real hand-manifest.json parses and poses canonical bones accurately in world space
    const realRaw = JSON.parse(readFileSync("public/assets/hands/hand-manifest.json", "utf8"));
    const realManifest = parseHandManifest(realRaw);
    expect(realManifest.hands.LH.dofs).toHaveLength(28);
    expect(realManifest.hands.RH.dofs).toHaveLength(28);

    const realScene = new THREE.Group();
    const realBones = new Map<string, THREE.Bone>();
    for (const [bname, binfo] of Object.entries(realRaw.hands.LH.bones as Record<string, { parent: string | null; restPosition: [number, number, number]; restQuaternionXYZW: [number, number, number, number] }>)) {
      const b = new THREE.Bone();
      b.name = bname;
      b.position.set(...binfo.restPosition);
      b.quaternion.set(...binfo.restQuaternionXYZW);
      realBones.set(bname, b);
    }
    for (const [bname, binfo] of Object.entries(realRaw.hands.LH.bones as Record<string, { parent: string | null }>)) {
      if (binfo.parent) realBones.get(binfo.parent)!.add(realBones.get(bname)!);
      else realScene.add(realBones.get(bname)!);
    }
    const realMap = indexSkeletonBones(realScene);
    const posedReal = makeHandState(510, { 3: 0.25, 4: 0.15, 13: 0.55 });
    applyHandSimPoseToBones("LH", posedReal, realMap, realManifest);
    realScene.updateMatrixWorld(true);
    const wristWorld = new THREE.Vector3();
    realBones.get("lh_palm")!.getWorldPosition(wristWorld);
    expect(wristWorld.x).toBeCloseTo(0.51, 5);
    expect(wristWorld.y).toBeCloseTo(0.042, 5);
    expect(wristWorld.z).toBeCloseTo(0.21, 5);

    // Offscreen compositor enforces unified 0.62 opacity & NoBlending pass-through
    const mat = createOffscreenCompositeMaterial(null, computeOrthographicBounds(-16, 260));
    expect(mat.uniforms.uUnifiedOpacity.value).toBe(HAND_OVERLAY_UNIFIED_OPACITY);
    expect(HAND_OVERLAY_UNIFIED_OPACITY).toBe(0.62);
    expect(mat.blending).toBe(THREE.NoBlending);
    expect(HAND_OVERLAY_COLORS).toEqual({ LH: "#3b6ee8", RH: "#129c8a" });
    mat.dispose();
  });

  it("interpolates BackendHandSimulationProvider frames, caches by hash, and degrades on 503", async () => {
    const { postureIndex } = buildTestScore();
    const contacts = extractKeyContacts(postureIndex);
    const contactsHash = computeKeyContactsHash(contacts);

    const frame0: HandSimFrame = {
      timeSec: 0,
      hands: { LH: makeHandState(300), RH: makeHandState(600) },
      keyDepthsMm: Array.from({ length: HAND_SIM_KEY_COUNT }, () => 0),
    };
    const frame1: HandSimFrame = {
      timeSec: 0.2,
      hands: { LH: makeHandState(340), RH: makeHandState(640, { 13: 0.6 }) },
      keyDepthsMm: Array.from({ length: HAND_SIM_KEY_COUNT }, (_, i) => (i === 60 - 21 ? 8 : 0)),
    };

    const calls: string[] = [];
    const okResponse: HandSimResponse = {
      protocolVersion: HAND_SIM_PROTOCOL_VERSION,
      contactsHash,
      handModel: "M",
      sampleRateHz: 60,
      windowStartSec: 0,
      windowEndSec: 2,
      frames: [frame0, frame1],
      complete: true,
    };

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      calls.push(url);
      if (url === "/api/physics/health") {
        return new Response(
          JSON.stringify({ status: "ok", protocolVersion: 1, handModel: "M" }),
          { status: 200 }
        );
      }
      if (url === "/api/physics/simulate") {
        return new Response(JSON.stringify(okResponse), { status: 200 });
      }
      return new Response("not found", { status: 404 });
    });

    const provider = new BackendHandSimulationProvider({
      client: new HandSimClient({ fetchFn: fetchMock }),
    });

    await provider.syncPostureIndex(postureIndex, "M");
    expect(provider.status).toBe("ready");
    expect(calls).toEqual(["/api/physics/health", "/api/physics/simulate"]);

    const mid = provider.getFrameAt(0.1)!;
    expect(mid.hands.RH.jointAngles[0]).toBeCloseTo(620, 5);
    expect(mid.hands.RH.jointAngles[13]).toBeCloseTo(0.3, 5);
    expect(mid.keyDepthsMm[60 - 21]).toBeCloseTo(4, 5);

    // Practice frame falls back inside [onsetSec, targetSec] when targetSec itself is invalid
    const practiceProvider = new BackendHandSimulationProvider({
      client: new HandSimClient({
        fetchFn: vi.fn(async (input: RequestInfo | URL) => {
          const url = String(input);
          if (url === "/api/physics/health") {
            return new Response(JSON.stringify({ status: "ok", protocolVersion: 1 }), {
              status: 200,
            });
          }
          return new Response(
            JSON.stringify({
              protocolVersion: 1,
              contactsHash,
              handModel: "M",
              sampleRateHz: 60,
              windowStartSec: 0,
              windowEndSec: 1,
              frames: [
                {
                  timeSec: 0.01,
                  hands: { LH: makeHandState(300), RH: makeHandState(600) },
                  keyDepthsMm: Array.from({ length: HAND_SIM_KEY_COUNT }, () => 7),
                },
                {
                  timeSec: 0.04,
                  hands: {
                    LH: makeHandState(300),
                    RH: { ...makeHandState(600), hidden: true, reasons: ["missing-contact"] },
                  },
                  keyDepthsMm: Array.from({ length: HAND_SIM_KEY_COUNT }, () => 0),
                },
              ],
              complete: true,
            }),
            { status: 200 }
          );
        }),
      }),
    });
    await practiceProvider.syncPostureIndex(postureIndex, "M");
    const practice = practiceProvider.getPracticeFrame(0, 0.5);
    expect(practice?.timeSec).toBeCloseTo(0.01, 5);
    expect(practice?.hands.RH.hidden).toBe(false);
    practiceProvider.dispose();

    // Repeat sync with identical Key Contacts hits in-memory hash cache
    await provider.syncPostureIndex(postureIndex, "M");
    expect(calls).toHaveLength(2);

    // Stale request cancellation aborts prior pending simulation without applying stale frames
    const slowHolder: { resolve?: (res: Response) => void } = {};
    let markSimulateStarted!: () => void;
    const simulateStarted = new Promise<void>((resolve) => {
      markSimulateStarted = resolve;
    });
    const abortedSignals: boolean[] = [];
    const slowFetch = vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === "/api/physics/health") {
        return Promise.resolve(
          new Response(JSON.stringify({ status: "ok", protocolVersion: 1 }), { status: 200 })
        );
      }
      return new Promise<Response>((resolve) => {
        init?.signal?.addEventListener("abort", () => {
          abortedSignals.push(true);
        });
        slowHolder.resolve = resolve;
        markSimulateStarted();
      });
    });
    const staleProvider = new BackendHandSimulationProvider({
      client: new HandSimClient({ fetchFn: slowFetch }),
    });
    const p1 = staleProvider.syncPostureIndex(postureIndex, "M");
    await simulateStarted;
    const p2 = staleProvider.syncPostureIndex(null);
    slowHolder.resolve?.(new Response(JSON.stringify(okResponse), { status: 200 }));
    await Promise.all([p1, p2]);
    expect(abortedSignals.length).toBeGreaterThanOrEqual(1);
    expect(staleProvider.status).toBe("unavailable");
    staleProvider.dispose();

    // Offline 503 response degrades gracefully to status = "unavailable"
    const offlineProvider = new BackendHandSimulationProvider({
      client: new HandSimClient({
        fetchFn: vi.fn(async () => new Response('{"status":"unavailable"}', { status: 503 })),
      }),
    });
    await offlineProvider.syncPostureIndex(postureIndex, "M");
    expect(offlineProvider.status).toBe("unavailable");
    expect(offlineProvider.getFrameAt(0.1)).toBeNull();
    provider.dispose();
    offlineProvider.dispose();
  });

  it("mounts ThreeHandOverlay between clickable SVG keys and FingerLabels, hides on scaffolding, and handles S/L notice", async () => {
    const { scoreDoc, solveResult, postureIndex } = buildTestScore();
    const contactsHash = computeKeyContactsHash(extractKeyContacts(postureIndex));
    const rhX = keyXMm(60);

    const frame: HandSimFrame = {
      timeSec: 0.04,
      hands: {
        LH: makeHandState(keyXMm(48)),
        RH: makeHandState(rhX),
      },
      keyDepthsMm: Array.from({ length: HAND_SIM_KEY_COUNT }, (_, i) => (i === 60 - 21 ? 9 : 0)),
    };

    const provider = new BackendHandSimulationProvider({
      client: new HandSimClient({
        fetchFn: vi.fn(async (input: RequestInfo | URL) => {
          const url = String(input);
          if (url === "/api/physics/health") {
            return new Response(JSON.stringify({ status: "ok", protocolVersion: 1 }), {
              status: 200,
            });
          }
          return new Response(
            JSON.stringify({
              protocolVersion: 1,
              contactsHash,
              handModel: "M",
              sampleRateHz: 60,
              windowStartSec: 0,
              windowEndSec: 2,
              frames: [frame],
              complete: true,
            }),
            { status: 200 }
          );
        }),
      }),
    });
    await provider.syncPostureIndex(postureIndex, "L");

    const auditioned: number[] = [];
    const prevAct = (globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT;
    (globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT = true;
    const container = document.createElement("div");
    document.body.appendChild(container);
    const root = createRoot(container);

    try {
      await act(async () => {
        root.render(
          createElement(UnifiedPiano88, {
            scoreDoc,
            solveResult,
            selectedSliceId: scoreDoc.onsetSlices[0].sliceId,
            handSpanProfile: { ...DEFAULT_HAND_SPAN_PROFILE, preset: "L" },
            simulationProvider: provider,
            onAuditionMidi: (midi) => auditioned.push(midi),
          })
        );
      });

      const canvas = container.querySelector('[data-testid="three-hand-canvas"]')!;
      expect(canvas).not.toBeNull();
      expect(canvas.getAttribute("data-simulation-status")).toBe("ready");
      expect(canvas.className).toContain("pointer-events-none");
      expect(container.querySelector('[data-testid="m-hand-profile-notice"]')?.textContent).toContain(
        "手模按标准 M 手型模拟"
      );
      expect(container.querySelector(".keyboard-toolbar")?.textContent).not.toContain("自然肤色");

      // Layer 3 SVG stays after canvas in DOM order so FingerLabels paint on top
      const stageChildren = [...container.querySelector(".piano-stage")!.children];
      const canvasIdx = stageChildren.findIndex(
        (el) => el.getAttribute("data-testid") === "three-hand-canvas"
      );
      const topSvgIdx = stageChildren.findIndex(
        (el) => el.tagName.toLowerCase() === "svg" && el.querySelector('[data-layer="finger-labels"]')
      );
      expect(canvasIdx).toBeGreaterThan(0);
      expect(topSvgIdx).toBeGreaterThan(canvasIdx);

      // Clicking a key still reaches Layer 1 SVG key handlers
      await act(async () => {
        container
          .querySelector('[data-testid="piano-key-60"]')!
          .dispatchEvent(new MouseEvent("click", { bubbles: true }));
      });
      expect(auditioned).toEqual([60]);

      // Hiding targets unmounts 3D hand canvas and simulation layer
      await act(async () => {
        root.render(
          createElement(UnifiedPiano88, {
            scoreDoc,
            solveResult,
            selectedSliceId: scoreDoc.onsetSlices[0].sliceId,
            handSpanProfile: { ...DEFAULT_HAND_SPAN_PROFILE, preset: "L" },
            simulationProvider: provider,
            scaffoldingHideTargets: true,
          })
        );
      });
      expect(container.querySelector('[data-testid="three-hand-canvas"]')).toBeNull();
      expect(container.querySelector('[data-layer="hand-posture-simulation"]')).toBeNull();

      await act(async () => {
        root.unmount();
      });
    } finally {
      container.remove();
      (globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT = prevAct;
      provider.dispose();
    }

    // M preset does not display the S/L M-hand profile notice
    const mHtml = renderToStaticMarkup(
      createElement(UnifiedPiano88, {
        scoreDoc,
        solveResult,
        selectedSliceId: scoreDoc.onsetSlices[0].sliceId,
        handSpanProfile: DEFAULT_HAND_SPAN_PROFILE,
        simulationProvider: provider,
      })
    );
    expect(new JSDOM(mHtml).window.document.querySelector('[data-testid="m-hand-profile-notice"]')).toBeNull();
  });

  it("keeps resolveHandOverlayVisibility visible across validation failures and resting gaps", () => {
    const activePosture = { isResting: false } as HandPosture;
    const restingPosture = { isResting: true } as HandPosture;

    expect(resolveHandOverlayVisibility(makeHandState(600), activePosture, false)).toEqual({
      visible: true,
      opacity: 1,
    });
    expect(
      resolveHandOverlayVisibility(
        { ...makeHandState(600), hidden: true, reasons: ["missing-contact"] },
        activePosture,
        false
      )
    ).toEqual({
      visible: true,
      opacity: 1,
    });
    expect(
      resolveHandOverlayVisibility(
        { ...makeHandState(600), hidden: true, reasons: ["collision-overlap"] },
        activePosture,
        false
      )
    ).toEqual({
      visible: true,
      opacity: 1,
    });
    expect(resolveHandOverlayVisibility(makeHandState(600), restingPosture, false)).toEqual({
      visible: true,
      opacity: 0.65,
    });
    expect(resolveHandOverlayVisibility(makeHandState(600), activePosture, true)).toEqual({
      visible: true,
      opacity: 0.5,
    });
    expect(resolveHandOverlayVisibility(null, activePosture, false)).toEqual({
      visible: false,
      opacity: 0,
    });
  });

  it("keeps ThreeHandOverlay canvas mounted and hands visible across hidden toggles, resting gaps, and streaming window misses", async () => {
    const { scoreDoc, solveResult } = buildTestScore();
    const zeroDepths = Array.from({ length: HAND_SIM_KEY_COUNT }, () => 0);
    let currentStatus: HandSimulationStatus = "ready";
    let currentFrame: HandSimFrame | null = {
      timeSec: 0.04,
      hands: {
        LH: makeHandState(keyXMm(48)),
        RH: makeHandState(keyXMm(60)),
      },
      keyDepthsMm: zeroDepths,
    };
    const listeners = new Set<() => void>();

    const controllableProvider: HandSimulationProvider & {
      subscribe: (cb: () => void) => () => void;
      emit: () => void;
    } = {
      get status() {
        return currentStatus;
      },
      getFrameAt: () => currentFrame,
      subscribe(cb: () => void) {
        listeners.add(cb);
        return () => listeners.delete(cb);
      },
      emit() {
        for (const cb of listeners) cb();
      },
    };

    const prevAct = (globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT;
    (globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT = true;
    const container = document.createElement("div");
    document.body.appendChild(container);
    const root = createRoot(container);

    const renderPiano = async (props: Partial<Parameters<typeof UnifiedPiano88>[0]> = {}) => {
      await act(async () => {
        root.render(
          createElement(UnifiedPiano88, {
            scoreDoc,
            solveResult,
            selectedSliceId: scoreDoc.onsetSlices[0].sliceId,
            handSpanProfile: DEFAULT_HAND_SPAN_PROFILE,
            simulationProvider: controllableProvider,
            ...props,
          })
        );
      });
    };

    try {
      // 1. Initial valid frame
      await renderPiano();
      const canvas1 = container.querySelector('[data-testid="three-hand-canvas"]');
      expect(canvas1).not.toBeNull();
      expect(canvas1?.getAttribute("data-lh-visible")).toBe("true");
      expect(canvas1?.getAttribute("data-rh-visible")).toBe("true");
      expect(container.querySelector('[data-testid="hand-overlay-RH"]')?.getAttribute("opacity")).not.toBe("0");

      // 2. Validation failure on RH (hidden=true) keeps the exact same canvas & both hands visible, while preserving status badges
      currentFrame = {
        timeSec: 0.08,
        hands: {
          LH: makeHandState(keyXMm(48)),
          RH: { ...makeHandState(keyXMm(60)), hidden: true, reasons: ["missing-contact"] },
        },
        keyDepthsMm: zeroDepths,
      };
      await act(async () => {
        controllableProvider.emit();
      });
      await renderPiano();
      expect(container.querySelector('[data-testid="three-hand-canvas"]')).toBe(canvas1);
      expect(canvas1?.getAttribute("data-lh-visible")).toBe("true");
      expect(canvas1?.getAttribute("data-rh-visible")).toBe("true");
      expect(container.querySelector('[data-testid="hand-overlay-RH"]')?.getAttribute("opacity")).not.toBe("0");
      expect(container.querySelector('[data-testid="simulation-unavailable"]')?.textContent).toContain("右手仅示目标");
      expect(container.querySelector('[data-contact="60"]')?.getAttribute("data-target-only")).toBe("true");

      // 3. Transient streaming window miss (|scoreSec - lastValidTimeSec| <= 0.35s) keeps the exact same canvas mounted
      currentFrame = {
        timeSec: 0.98,
        hands: { LH: makeHandState(keyXMm(48)), RH: makeHandState(keyXMm(60)) },
        keyDepthsMm: zeroDepths,
      };
      await act(async () => {
        controllableProvider.emit();
      });
      await renderPiano({ playbackFrame: { scoreSec: 0.98, totalDurationSec: 6.0, state: "playing" } });

      currentFrame = null;
      currentStatus = "loading";
      await renderPiano({ playbackFrame: { scoreSec: 1.05, totalDurationSec: 6.0, state: "playing" } });
      expect(container.querySelector('[data-testid="three-hand-canvas"]')).toBe(canvas1);
      expect(canvas1?.getAttribute("data-lh-visible")).toBe("true");
      expect(canvas1?.getAttribute("data-rh-visible")).toBe("true");

      // 3b. Large jump while frame is null (|5.0 - 0.98| > 0.35s) must NOT display stale hands from 0.98s
      await renderPiano({ playbackFrame: { scoreSec: 5.0, totalDurationSec: 6.0, state: "playing" } });
      expect(container.querySelector('[data-testid="three-hand-canvas"]')).toBeNull();

      // 3c. Switching solveResult (e.g. toggling high-precision fingering) invalidates cached frame from old solution
      currentStatus = "ready";
      currentFrame = {
        timeSec: 0.98,
        hands: { LH: makeHandState(keyXMm(48)), RH: makeHandState(keyXMm(60)) },
        keyDepthsMm: zeroDepths,
      };
      await act(async () => {
        controllableProvider.emit();
      });
      await renderPiano({ playbackFrame: { scoreSec: 0.98, totalDurationSec: 6.0, state: "playing" } });
      expect(container.querySelector('[data-testid="three-hand-canvas"]')).not.toBeNull();

      const updatedSolveResult = { ...solveResult, warnings: [...solveResult.warnings] };
      currentStatus = "loading";
      currentFrame = null;
      await renderPiano({
        solveResult: updatedSolveResult,
        playbackFrame: { scoreSec: 0.98, totalDurationSec: 6.0, state: "playing" },
      });
      expect(container.querySelector('[data-testid="three-hand-canvas"]')).toBeNull();

      // 4. Resting state far past score end keeps hands visible
      currentStatus = "ready";
      currentFrame = {
        timeSec: 10.0,
        hands: { LH: makeHandState(keyXMm(48)), RH: makeHandState(keyXMm(60)) },
        keyDepthsMm: zeroDepths,
      };
      await act(async () => {
        controllableProvider.emit();
      });
      await renderPiano({
        solveResult,
        playbackFrame: { scoreSec: 10.0, totalDurationSec: 2.0, state: "playing" },
      });
      const canvasAfterReload = container.querySelector('[data-testid="three-hand-canvas"]');
      expect(canvasAfterReload).not.toBeNull();
      expect(canvasAfterReload?.getAttribute("data-lh-visible")).toBe("true");
      expect(canvasAfterReload?.getAttribute("data-rh-visible")).toBe("true");

      // 5. Scaffolding hide still unmounts 3D canvas cleanly
      await renderPiano({ scaffoldingHideTargets: true });
      expect(container.querySelector('[data-testid="three-hand-canvas"]')).toBeNull();

      // 6. Offline status="unavailable" keeps 3D canvas unmounted cleanly
      currentStatus = "unavailable";
      currentFrame = null;
      await renderPiano({ scaffoldingHideTargets: false });
      expect(container.querySelector('[data-testid="three-hand-canvas"]')).toBeNull();

      await act(async () => {
        root.unmount();
      });
    } finally {
      container.remove();
      (globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT = prevAct;
    }
  });

  it("preserves WebGL drawing buffer attributes on ThreeHandOverlay canvas creation", async () => {
    const { scoreDoc, solveResult } = buildTestScore();
    const zeroDepths = Array.from({ length: HAND_SIM_KEY_COUNT }, () => 0);
    const frame: HandSimFrame = {
      timeSec: 0.04,
      hands: {
        LH: makeHandState(keyXMm(48)),
        RH: makeHandState(keyXMm(60)),
      },
      keyDepthsMm: zeroDepths,
    };
    const mockProvider: HandSimulationProvider = {
      status: "ready",
      getFrameAt: () => frame,
    };

    const capturedAttrs: Array<{ contextId: string; options: unknown }> = [];
    const origGetContext = HTMLCanvasElement.prototype.getContext;
    const origWebGL = (globalThis as Record<string, unknown>).WebGLRenderingContext;
    (globalThis as Record<string, unknown>).WebGLRenderingContext = function WebGLRenderingContext() {};
    HTMLCanvasElement.prototype.getContext = function (contextId: string, options?: unknown) {
      capturedAttrs.push({ contextId, options });
      return null;
    } as typeof HTMLCanvasElement.prototype.getContext;

    const prevAct = (globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT;
    (globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT = true;
    const container = document.createElement("div");
    document.body.appendChild(container);
    const root = createRoot(container);

    try {
      await act(async () => {
        root.render(
          createElement(UnifiedPiano88, {
            scoreDoc,
            solveResult,
            selectedSliceId: scoreDoc.onsetSlices[0].sliceId,
            handSpanProfile: DEFAULT_HAND_SPAN_PROFILE,
            simulationProvider: mockProvider,
          })
        );
      });

      const webglCall = capturedAttrs.find((c) => c.contextId === "webgl2" || c.contextId === "webgl");
      expect(webglCall).toBeDefined();
      expect((webglCall?.options as Record<string, unknown>)?.preserveDrawingBuffer).toBe(true);

      await act(async () => {
        root.unmount();
      });
    } finally {
      container.remove();
      HTMLCanvasElement.prototype.getContext = origGetContext;
      (globalThis as Record<string, unknown>).WebGLRenderingContext = origWebGL;
      (globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT = prevAct;
    }
  });

  it("keeps useHandSimulationProvider playbackFrameChannel and status subscriptions alive under React StrictMode", async () => {
    const { scoreDoc, solveResult } = buildTestScore();
    let currentPlayFrame: PlaybackFrame | null = null;
    const playListeners = new Set<() => void>();
    const channel: PlaybackFrameChannel = {
      getSnapshot: () => currentPlayFrame,
      subscribe: (cb) => {
        playListeners.add(cb);
        return () => playListeners.delete(cb);
      },
    };

    const simFocusCalls: number[] = [];
    const origFetch = globalThis.fetch;
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/physics/health")) {
        return new Response(JSON.stringify({ status: "ok", protocolVersion: 1, handModel: "M" }), {
          status: 200,
        });
      }
      if (url.endsWith("/api/physics/simulate-window")) {
        const req = JSON.parse(String(init?.body)) as {
          contactsHash: string;
          focusSec?: number;
        };
        if (typeof req.focusSec === "number") simFocusCalls.push(req.focusSec);
        const w0 = Math.floor(req.focusSec ?? 0);
        const w1 = w0 + 1;
        return new Response(
          JSON.stringify({
            protocolVersion: HAND_SIM_PROTOCOL_VERSION,
            contactsHash: req.contactsHash,
            handModel: "M",
            sampleRateHz: 30,
            windowStartSec: w0,
            windowEndSec: w1,
            frames: [
              {
                timeSec: w0,
                hands: { LH: makeHandState(keyXMm(48)), RH: makeHandState(keyXMm(60)) },
                keyDepthsMm: Array.from({ length: HAND_SIM_KEY_COUNT }, () => 0),
              },
              {
                timeSec: w1,
                hands: { LH: makeHandState(keyXMm(48)), RH: makeHandState(keyXMm(60)) },
                keyDepthsMm: Array.from({ length: HAND_SIM_KEY_COUNT }, () => 0),
              },
            ],
            complete: false,
            readyWindowIndices: [w0],
            totalWindows: 6,
            windowSizeSec: 1,
            scoreStartSec: 0,
            scoreEndSec: 6,
          } satisfies HandSimResponse),
          { status: 200 }
        );
      }
      return new Response("not found", { status: 404 });
    }) as typeof fetch;

    let latestProvider: HandSimulationProvider | null = null;
    function Harness({ active }: { active: boolean }) {
      const provider = useHandSimulationProvider(
        undefined,
        active ? scoreDoc : null,
        active ? solveResult : null,
        DEFAULT_HAND_SPAN_PROFILE,
        0,
        channel,
        { forceBackend: true }
      );
      latestProvider = provider;
      return createElement("div", { "data-status": provider.status });
    }

    const prevAct = (globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT;
    (globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT = true;
    const container = document.createElement("div");
    document.body.appendChild(container);
    const root = createRoot(container);

    try {
      await act(async () => {
        root.render(createElement(StrictMode, null, createElement(Harness, { active: false })));
      });
      // After StrictMode unmount+remount, playbackFrameChannel must remain subscribed!
      expect(playListeners.size).toBe(1);

      await act(async () => {
        root.render(createElement(StrictMode, null, createElement(Harness, { active: true })));
      });
      await vi.waitFor(() => expect(latestProvider?.status).toBe("ready"));
      expect(container.querySelector("div")?.getAttribute("data-status")).toBe("ready");

      // Advancing playbackFrameChannel past loaded window 0 must trigger setFocusSec -> new simulate-window request!
      currentPlayFrame = { scoreSec: 2.2, totalDurationSec: 6.0, state: "playing" };
      for (const cb of playListeners) cb();
      await vi.waitFor(() => expect(simFocusCalls.some((s) => s >= 2.0)).toBe(true));

      await act(async () => {
        root.unmount();
      });
    } finally {
      container.remove();
      globalThis.fetch = origFetch;
      (globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT = prevAct;
    }
  });
});
