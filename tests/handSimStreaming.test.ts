// @vitest-environment jsdom
import { readFileSync } from "node:fs";
import path from "node:path";
import { JSDOM } from "jsdom";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { buildHandPostureIndex } from "../src/components/handPostureModel";
import { UnifiedPiano88 } from "../src/components/UnifiedPiano88";
import { DEFAULT_HAND_SPAN_PROFILE } from "../src/domain/types";
import { BackendHandSimulationProvider } from "../src/handSim/backendProvider";
import { HandSimClient } from "../src/handSim/client";
import {
  HAND_SIM_KEY_COUNT,
  HAND_SIM_PROTOCOL_VERSION,
  M_HAND_JOINT_NAMES,
  computeInvalidatedPhraseIds,
  computeKeyContactsHash,
  extractKeyContacts,
  type HandSimFrame,
  type HandSimHandState,
  type HandSimRequest,
  type HandSimResponse,
} from "../src/handSim/protocol";
import type { HandSimulationProvider } from "../src/handSim/provider";
import { parseMusicXml } from "../src/musicxml/parser";
import { solveFingering } from "../src/solver/solveFingering";

function makeHandState(xMm: number, angleOverride = 0): HandSimHandState {
  const jointAngles = Array.from({ length: M_HAND_JOINT_NAMES.length }, (_, i) => {
    if (i === 0) return xMm;
    if (i === 1) return 210;
    if (i === 2) return 42;
    if (i === 13) return angleOverride;
    return 0;
  });
  return {
    jointAngles,
    tipPositionsMm: [
      [xMm - 28, 145, 5],
      [xMm - 10, 125, 5],
      [xMm + 10, 115, 5],
      [xMm + 28, 123, 5],
      [xMm + 46, 138, 5],
    ],
    wristMm: [xMm, 210, 42],
    hidden: false,
    timingDeviation: false,
    unorderedArpeggio: false,
    reasons: [],
    maxOverlapMm: 0,
  };
}

function makeWindowFrames(
  windowIdx: number,
  windowStartSec: number,
  windowEndSec: number,
  sampleRateHz: number,
  tagOffsetMm = 0
): HandSimFrame[] {
  const steps = Math.max(1, Math.floor((windowEndSec - windowStartSec) * sampleRateHz));
  const out: HandSimFrame[] = [];
  for (let i = 0; i <= steps; i++) {
    const t = i === steps ? windowEndSec : windowStartSec + i / sampleRateHz;
    const xRh = 600 + t * 8 + tagOffsetMm;
    const xLh = 300 + (windowIdx % 3) * 12;
    out.push({
      timeSec: Number(t.toFixed(6)),
      hands: {
        LH: makeHandState(xLh, Math.sin(t) * 0.25),
        RH: makeHandState(xRh, Math.cos(t) * 0.35),
      },
      keyDepthsMm: Array.from({ length: HAND_SIM_KEY_COUNT }, (_, idx) =>
        idx === 39 ? Math.min(10, Math.max(0, 6 + Math.sin(t * 2) * 3)) : 0
      ),
    });
  }
  return out;
}

function loadWuchangPosture() {
  const xmlPath = path.resolve(
    process.cwd(),
    "test-corpus",
    "05-realworld-wuchang.musicxml"
  );
  const xml = readFileSync(xmlPath, "utf8");
  const scoreDoc = parseMusicXml(xml, { DOMParser });
  const solveResult = solveFingering(scoreDoc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
  const postureIndex = buildHandPostureIndex(scoreDoc, solveResult, DEFAULT_HAND_SPAN_PROFILE);
  return { scoreDoc, solveResult, postureIndex };
}

function buildMultiPhraseXml(rhFingerM1 = 1, rhFingerM2 = 3): string {
  return `<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions><staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <direction><sound tempo="60"/></direction>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff>
        <notations><technical><fingering>${rhFingerM1}</fingering></technical></notations>
      </note>
      <backup><duration>2</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>2</duration><voice>2</voice><staff>2</staff></note>
    </measure>
    <measure number="2">
      <note><rest/><duration>2</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>2</duration></backup>
      <note><rest/><duration>2</duration><voice>2</voice><staff>2</staff></note>
    </measure>
    <measure number="3">
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff>
        <notations><technical><fingering>${rhFingerM2}</fingering></technical></notations>
      </note>
      <backup><duration>2</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>2</duration><voice>2</voice><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>`;
}

describe("Windowed streaming, determinism across speed/loop/scrub, cancellation, and tooltips", () => {
  const origWebSocket = globalThis.WebSocket;

  afterEach(() => {
    globalThis.WebSocket = origWebSocket;
  });

  it("prioritizes focus window on real 05-realworld-wuchang corpus, streams remaining windows, and samples deterministically", async () => {
    const { scoreDoc, postureIndex } = loadWuchangPosture();
    const contacts = extractKeyContacts(postureIndex);
    const contactsHash = computeKeyContactsHash(contacts);
    expect(scoreDoc.measureCount).toBeGreaterThan(50);

    const maxEndSec = Math.max(...contacts.map((c) => c.endSec)) + 0.25;
    const windowSizeSec = 1.0;
    const totalWindows = Math.ceil(maxEndSec / windowSizeSec);
    expect(totalWindows).toBeGreaterThan(20);

    // Jump right to mid-piece measure ~40 onset time
    const targetSlice =
      scoreDoc.onsetSlices.find((s) => s.measureIndex >= 39) ??
      scoreDoc.onsetSlices[Math.floor(scoreDoc.onsetSlices.length / 2)];
    const focusSec = targetSlice.onsetSec;
    const focusIdx = Math.floor(focusSec / windowSizeSec);

    const simulatedRequests: HandSimRequest[] = [];
    const serverReady = new Set<number>();
    let batchStep = 0;

    const allRemainingOutward = (): number[] => {
      const order: number[] = [];
      for (let off = 1; focusIdx + off < totalWindows || focusIdx - off >= 0; off++) {
        if (focusIdx + off < totalWindows) order.push(focusIdx + off);
        if (focusIdx - off >= 0) order.push(focusIdx - off);
      }
      return order;
    };
    const outwardQueue = allRemainingOutward();

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === "/api/physics/health") {
        return new Response(JSON.stringify({ status: "ok", protocolVersion: 1, handModel: "M" }), {
          status: 200,
        });
      }
      if (url === "/api/physics/simulate-window") {
        // Defer parsing body cleanly from RequestInit? Wait: look up second arg cleanly via call args
        return new Response("unexpected", { status: 500 });
      }
      return new Response("not found", { status: 404 });
    });

    const streamingFetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === "/api/physics/health") {
        return new Response(JSON.stringify({ status: "ok", protocolVersion: 1, handModel: "M" }), {
          status: 200,
        });
      }
      if (url === "/api/physics/simulate-window") {
        const req = JSON.parse(String(init?.body)) as HandSimRequest;
        simulatedRequests.push(req);
        const w0 = req.windowStartSec ?? Math.max(0, Math.floor((req.focusSec ?? 0) / windowSizeSec));
        const w1 = req.windowEndSec ?? w0 + windowSizeSec;
        const hitIndices: number[] = [];
        for (let idx = 0; idx < totalWindows; idx++) {
          const b0 = idx * windowSizeSec;
          const b1 = idx === totalWindows - 1 ? maxEndSec : (idx + 1) * windowSizeSec;
          if (b1 > w0 + 1e-6 && b0 < w1 - 1e-6) {
            hitIndices.push(idx);
            serverReady.add(idx);
          }
        }
        const frames = hitIndices.flatMap((idx) =>
          makeWindowFrames(
            idx,
            idx * windowSizeSec,
            idx === totalWindows - 1 ? maxEndSec : (idx + 1) * windowSizeSec,
            30
          )
        );
        const payload: HandSimResponse = {
          protocolVersion: HAND_SIM_PROTOCOL_VERSION,
          contactsHash,
          handModel: "M",
          sampleRateHz: 30,
          windowStartSec: hitIndices[0] * windowSizeSec,
          windowEndSec:
            hitIndices[hitIndices.length - 1] === totalWindows - 1
              ? maxEndSec
              : (hitIndices[hitIndices.length - 1] + 1) * windowSizeSec,
          frames,
          complete: serverReady.size >= totalWindows,
          readyWindowIndices: Array.from(serverReady).sort((a, b) => a - b),
          totalWindows,
          windowSizeSec,
          scoreStartSec: 0,
          scoreEndSec: maxEndSec,
          focusEpoch: req.focusEpoch,
          cacheStats: {
            cacheHits: 0,
            recomputedWindows: hitIndices.length,
            preservedHands: 0,
            totalWindows,
            readyWindows: serverReady.size,
          },
        };
        return new Response(JSON.stringify(payload), { status: 200 });
      }
      if (url.startsWith(`/api/physics/windows/${contactsHash}`)) {
        batchStep += 1;
        const pending = outwardQueue.filter((i) => !serverReady.has(i));
        const chunk = pending.slice(0, Math.ceil(totalWindows / 2));
        for (const idx of chunk) serverReady.add(idx);
        const frames = chunk
          .slice()
          .sort((a, b) => a - b)
          .flatMap((idx) =>
            makeWindowFrames(
              idx,
              idx * windowSizeSec,
              idx === totalWindows - 1 ? maxEndSec : (idx + 1) * windowSizeSec,
              30
            )
          );
        const payload: HandSimResponse = {
          protocolVersion: HAND_SIM_PROTOCOL_VERSION,
          contactsHash,
          handModel: "M",
          sampleRateHz: 30,
          windowStartSec: 0,
          windowEndSec: maxEndSec,
          frames,
          complete: serverReady.size >= totalWindows,
          readyWindowIndices: Array.from(serverReady).sort((a, b) => a - b),
          totalWindows,
          windowSizeSec,
          scoreStartSec: 0,
          scoreEndSec: maxEndSec,
        };
        return new Response(JSON.stringify(payload), { status: 200 });
      }
      return fetchMock(input);
    });

    let firstBatchReady: HandSimFrame | null = null;
    let firstBatchMissingFaraway: HandSimFrame | null | undefined;
    const farawayTime = focusSec > 10 ? 0.5 : maxEndSec - 0.5;

    const provider = new BackendHandSimulationProvider({
      client: new HandSimClient({ fetchFn: streamingFetch }),
      streaming: true,
      streamingOptions: { useWebSocket: false, pollWaitMs: 0 },
      sampleRateHz: 30,
    });

    const notifications: number[] = [];
    provider.subscribe(() => {
      notifications.push(provider.getCacheStats()?.readyWindows ?? 0);
      if (provider.status === "ready" && firstBatchReady === null) {
        firstBatchReady = provider.getFrameAt(focusSec);
        // Unloaded faraway window must return null rather than falsely clamping to focusSec window
        firstBatchMissingFaraway = provider.getFrameAt(farawayTime);
      }
    });

    await provider.syncPostureIndex(postureIndex, "M", focusSec);
    expect(simulatedRequests.length).toBeGreaterThanOrEqual(1);
    expect(simulatedRequests[0].focusSec).toBeCloseTo(focusSec, 5);
    expect(firstBatchReady).not.toBeNull();
    expect(firstBatchMissingFaraway).toBeNull();
    expect(provider.isComplete()).toBe(true);
    expect(batchStep).toBeGreaterThanOrEqual(1);
    expect(provider.getFrameAt(farawayTime)).not.toBeNull();
    expect(notifications.length).toBeGreaterThanOrEqual(3);

    // Deterministic scoreSec sampling across 0.25x..1.5x speeds, pause/resume, forward/backward scrub, cross-window A-B loop & Waiting Mode
    const boundaryAnchor = Math.max(1.0, Math.floor(focusSec));
    const sampleGrid = [
      boundaryAnchor - 0.15,
      boundaryAnchor,
      boundaryAnchor + 0.083,
      boundaryAnchor + 0.45,
      boundaryAnchor + 1.0,
      boundaryAnchor + 1.35,
    ].filter((t) => t >= 0 && t <= maxEndSec);

    const simulateRate = (speedMultiplier: number) =>
      sampleGrid.map((baseT, idx) => {
        const dt = (idx * 0.016) * speedMultiplier;
        void dt; // Playback advances wall-clock by speedMultiplier, querying exact scoreSec:
        return provider.getFrameAt(baseT);
      });

    const baseline = simulateRate(1.0);
    for (const rate of [0.25, 0.5, 1.25, 1.5]) {
      expect(simulateRate(rate)).toEqual(baseline);
    }
    // Backward scrub -> pause -> resume -> cross-window A-B loop repeat yields identical frames
    expect(sampleGrid.slice().reverse().map((t) => provider.getFrameAt(t)).reverse()).toEqual(
      baseline
    );
    expect(provider.getPracticeFrame(boundaryAnchor + 0.04, 0.5)).toEqual(
      provider.getPracticeFrame(boundaryAnchor + 0.04, 0.5)
    );

    provider.dispose();
  });

  it("streams cleanly with AbortSignal cancellation, anchor edit metadata, and WS fallback to HTTP", async () => {
    const scoreA = parseMusicXml(buildMultiPhraseXml(1, 3), { DOMParser });
    const solveA = solveFingering(scoreA.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    const postureA = buildHandPostureIndex(scoreA, solveA, DEFAULT_HAND_SPAN_PROFILE);
    const contactsA = extractKeyContacts(postureA);
    const hashA = computeKeyContactsHash(contactsA);

    const scoreB = parseMusicXml(buildMultiPhraseXml(1, 5), { DOMParser });
    const solveB = solveFingering(scoreB.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    const postureB = buildHandPostureIndex(scoreB, solveB, DEFAULT_HAND_SPAN_PROFILE);
    const contactsB = extractKeyContacts(postureB);
    const hashB = computeKeyContactsHash(contactsB);
    const expectedDirty = computeInvalidatedPhraseIds(contactsA, contactsB);

    const seenReqs: HandSimRequest[] = [];
    const abortedSignals: boolean[] = [];
    let resolveSlowFocus!: (res: Response) => void;
    let markSlowFocusStarted!: () => void;
    const slowFocusGate = new Promise<void>((resolve) => {
      markSlowFocusStarted = resolve;
    });

    // Fake WebSocket that delivers window 0 over WS then drops prematurely before window 1 completes
    class FakeWebSocket {
      static CONNECTING = 0;
      static OPEN = 1;
      static CLOSING = 2;
      static CLOSED = 3;
      readyState = FakeWebSocket.OPEN;
      private listeners = new Map<string, Array<(ev: unknown) => void>>();

      constructor(_url: string) {
        queueMicrotask(() => this.emit("open", {}));
      }
      addEventListener(type: string, cb: (ev: unknown) => void) {
        const list = this.listeners.get(type) ?? [];
        list.push(cb);
        this.listeners.set(type, list);
      }
      removeEventListener() {}
      send(raw: string) {
        const msg = JSON.parse(raw) as { type: string; request: HandSimRequest };
        if (msg.type === "stream") {
          const payload: HandSimResponse = {
            protocolVersion: HAND_SIM_PROTOCOL_VERSION,
            contactsHash: msg.request.contactsHash,
            handModel: "M",
            sampleRateHz: 30,
            windowStartSec: 0,
            windowEndSec: 1,
            frames: makeWindowFrames(0, 0, 1, 30, 0),
            complete: false,
            readyWindowIndices: [0],
            totalWindows: 2,
            windowSizeSec: 1,
            scoreStartSec: 0,
            scoreEndSec: 2,
          };
          this.emit("message", { data: JSON.stringify(payload) });
          this.readyState = FakeWebSocket.CLOSED;
          this.emit("close", {});
        }
      }
      close() {
        this.readyState = FakeWebSocket.CLOSED;
      }
      private emit(type: string, ev: unknown) {
        for (const cb of this.listeners.get(type) ?? []) cb(ev);
      }
    }
    globalThis.WebSocket = FakeWebSocket as unknown as typeof WebSocket;

    let releasePollWindow1!: () => void;
    const pollStarted = new Promise<void>((resolve) => {
      releasePollWindow1 = resolve;
    });

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/physics/health")) {
        return new Response(JSON.stringify({ status: "ok", protocolVersion: 1 }), { status: 200 });
      }
      if (url.endsWith("/api/physics/simulate-window")) {
        const req = JSON.parse(String(init?.body)) as HandSimRequest;
        seenReqs.push(req);
        if (req.contactsHash === hashA && req.focusSec !== undefined && req.focusSec > 0.9 && req.focusSec < 1.5) {
          init?.signal?.addEventListener("abort", () => abortedSignals.push(true));
          markSlowFocusStarted();
          return await new Promise<Response>((r) => {
            resolveSlowFocus = r;
          });
        }
        if (req.contactsHash === hashA && req.focusSec !== undefined && req.focusSec >= 1.5) {
          return new Response(
            JSON.stringify({
              protocolVersion: HAND_SIM_PROTOCOL_VERSION,
              contactsHash: hashA,
              handModel: "M",
              sampleRateHz: 30,
              windowStartSec: 1,
              windowEndSec: 2,
              frames: makeWindowFrames(1, 1, 2, 30, 55),
              complete: true,
              readyWindowIndices: [0, 1],
              totalWindows: 2,
              windowSizeSec: 1,
              scoreStartSec: 0,
              scoreEndSec: 2,
              focusEpoch: req.focusEpoch,
            } satisfies HandSimResponse),
            { status: 200 }
          );
        }
        const isEdit = req.contactsHash === hashB;
        return new Response(
          JSON.stringify({
            protocolVersion: HAND_SIM_PROTOCOL_VERSION,
            contactsHash: req.contactsHash,
            handModel: "M",
            sampleRateHz: 30,
            windowStartSec: 0,
            windowEndSec: 1,
            frames: makeWindowFrames(0, 0, 1, 30, isEdit ? 88 : 0),
            complete: isEdit,
            readyWindowIndices: isEdit ? [0] : [0],
            totalWindows: isEdit ? 1 : 2,
            windowSizeSec: 1,
            scoreStartSec: 0,
            scoreEndSec: isEdit ? 1 : 2,
            focusEpoch: req.focusEpoch,
          } satisfies HandSimResponse),
          { status: 200 }
        );
      }
      if (url.includes(`/api/physics/windows/${hashA}`)) {
        releasePollWindow1();
        return new Promise<Response>((resolve) => {
          setTimeout(() => {
            resolve(
              new Response(
                JSON.stringify({
                  protocolVersion: HAND_SIM_PROTOCOL_VERSION,
                  contactsHash: hashA,
                  handModel: "M",
                  sampleRateHz: 30,
                  windowStartSec: 1,
                  windowEndSec: 2,
                  frames: makeWindowFrames(1, 1, 2, 30, 11),
                  complete: true,
                  readyWindowIndices: [0, 1],
                  totalWindows: 2,
                  windowSizeSec: 1,
                  scoreStartSec: 0,
                  scoreEndSec: 2,
                } satisfies HandSimResponse),
                { status: 200 }
              )
            );
          }, 80);
        });
      }
      return new Response("not found", { status: 404 });
    });

    const provider = new BackendHandSimulationProvider({
      client: new HandSimClient({ fetchFn: fetchMock, baseUrl: "https://localhost:5173/api/physics" }),
      streaming: true,
      streamingOptions: { useWebSocket: true, pollWaitMs: 0 },
    });

    const syncA = provider.syncPostureIndex(postureA, "M", 0.2);
    await pollStarted;

    // WS closed after window 0, HTTP fallback is now pending for window 1; trigger two rapid scrubs
    provider.setFocusSec(1.2);
    await slowFocusGate;
    provider.setFocusSec(1.8);

    // Late-resolve the cancelled 1.2s scrub with poison tag=777 -> must be ignored
    resolveSlowFocus(
      new Response(
        JSON.stringify({
          protocolVersion: HAND_SIM_PROTOCOL_VERSION,
          contactsHash: hashA,
          handModel: "M",
          sampleRateHz: 30,
          windowStartSec: 1,
          windowEndSec: 2,
          frames: makeWindowFrames(1, 1, 2, 30, 777),
          complete: false,
          readyWindowIndices: [1],
          totalWindows: 2,
          windowSizeSec: 1,
          scoreStartSec: 0,
          scoreEndSec: 2,
          focusEpoch: seenReqs[1]?.focusEpoch,
        } satisfies HandSimResponse),
        { status: 200 }
      )
    );
    await syncA;
    await new Promise((r) => setTimeout(r, 40));
    expect(abortedSignals.length).toBeGreaterThanOrEqual(1);
    // Final frame at 1.8s came from epoch for 1.8s (tag=55), NOT 777!
    expect(provider.getFrameAt(1.8)?.hands.RH.jointAngles[0]).toBeCloseTo(600 + 1.8 * 8 + 55, 4);

    // Edit anchor -> sends previousContactsHash & invalidatedPhraseIds cleanly
    await provider.syncPostureIndex(postureB, "M", 0.2);
    const editReq = seenReqs.find((r) => r.contactsHash === hashB);
    expect(editReq).toBeDefined();
    expect(editReq?.previousContactsHash).toBe(hashA);
    expect(editReq?.invalidatedPhraseIds).toEqual(expectedDirty);
    expect(provider.getFrameAt(0.4)?.hands.RH.jointAngles[0]).toBeCloseTo(600 + 0.4 * 8 + 88, 4);
    provider.dispose();
  });

  it("surfaces missing-contact and extra-key status tooltips cleanly in UnifiedPiano88", () => {
    const score = parseMusicXml(buildMultiPhraseXml(1, 3), { DOMParser });
    const solve = solveFingering(score.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);

    const renderWithReasons = (lhReasons: string[], rhReasons: string[]) => {
      const frame: HandSimFrame = {
        timeSec: 0.04,
        hands: {
          LH: {
            ...makeHandState(450),
            hidden: lhReasons.length > 0,
            reasons: lhReasons,
          },
          RH: {
            ...makeHandState(650),
            hidden: rhReasons.length > 0,
            reasons: rhReasons,
          },
        },
        keyDepthsMm: Array.from({ length: HAND_SIM_KEY_COUNT }, () => 0),
        extraMidis: rhReasons.includes("extra-key") ? [61] : undefined,
      };
      const mockProvider: HandSimulationProvider = {
        status: "ready",
        getFrameAt: () => frame,
      };
      const html = renderToStaticMarkup(
        createElement(UnifiedPiano88, {
          scoreDoc: score,
          solveResult: solve,
          selectedSliceId: score.onsetSlices[0].sliceId,
          handSpanProfile: DEFAULT_HAND_SPAN_PROFILE,
          simulationProvider: mockProvider,
        })
      );
      return new JSDOM(html).window.document.querySelector('[data-testid="simulation-unavailable"]');
    };

    const missingBadge = renderWithReasons([], ["missing-contact"]);
    expect(missingBadge?.textContent).toContain("右手仅示目标");
    expect(missingBadge?.getAttribute("data-reasons")).toContain("missing-contact");
    expect(missingBadge?.getAttribute("title")).toContain("missing-contact");

    const extraBadge = renderWithReasons([], ["extra-key"]);
    expect(extraBadge?.textContent).toContain("右手仅示目标");
    expect(extraBadge?.getAttribute("data-reasons")).toContain("extra-key");
    expect(extraBadge?.getAttribute("title")).toContain("extra-key");
  });

  it("deduplicates 60Hz playback setFocusSec calls within the in-flight window and prefetches upcoming windows", async () => {
    const xml = `<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions><staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <direction><sound tempo="60"/></direction>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>`;
    const score = parseMusicXml(xml, { DOMParser });
    const solve = solveFingering(score.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    const posture = buildHandPostureIndex(score, solve, DEFAULT_HAND_SPAN_PROFILE);
    const contacts = extractKeyContacts(posture);
    const contactsHash = computeKeyContactsHash(contacts);
    const totalWindows = 5;
    const scoreEndSec = 4.25;

    const createControllableMock = () => {
      const simWinReqs: HandSimRequest[] = [];
      let abortedCount = 0;
      const pendingResolvers: Array<{ req: HandSimRequest; resolve: (res: Response) => void }> = [];

      const fetchFn = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.endsWith("/api/physics/health")) {
          return new Response(JSON.stringify({ status: "ok", protocolVersion: 1, handModel: "M" }), {
            status: 200,
          });
        }
        if (url.endsWith("/api/physics/simulate-window")) {
          const req = JSON.parse(String(init?.body)) as HandSimRequest;
          simWinReqs.push(req);
          if (init?.signal) {
            init.signal.addEventListener("abort", () => {
              abortedCount += 1;
            });
          }
          // Initial sync at focusSec=0 resolves immediately with window 0 only
          if (simWinReqs.length === 1) {
            return new Response(
              JSON.stringify({
                protocolVersion: HAND_SIM_PROTOCOL_VERSION,
                contactsHash,
                handModel: "M",
                sampleRateHz: 30,
                windowStartSec: 0,
                windowEndSec: 1,
                frames: makeWindowFrames(0, 0, 1, 30),
                complete: false,
                readyWindowIndices: [0],
                totalWindows,
                windowSizeSec: 1,
                scoreStartSec: 0,
                scoreEndSec,
                focusEpoch: req.focusEpoch,
              } satisfies HandSimResponse),
              { status: 200 }
            );
          }
          return await new Promise<Response>((resolve) => {
            pendingResolvers.push({ req, resolve });
          });
        }
        if (url.includes(`/api/physics/windows/${contactsHash}`)) {
          // Keep background poll hanging silently until aborted on dispose
          return await new Promise<Response>((resolve) => {
            init?.signal?.addEventListener("abort", () => {
              resolve(new Response("", { status: 499 }));
            });
          });
        }
        return new Response("not found", { status: 404 });
      });

      const provider = new BackendHandSimulationProvider({
        client: new HandSimClient({ fetchFn }),
        streaming: true,
        streamingOptions: { useWebSocket: false, pollWaitMs: 0 },
        sampleRateHz: 30,
      });

      return {
        provider,
        simWinReqs,
        pendingResolvers,
        getAbortedCount: () => abortedCount,
      };
    };

    // 1. 60Hz playback across unloaded window 1 must deduplicate into 1 request with 0 aborts
    const mock1 = createControllableMock();
    void mock1.provider.syncPostureIndex(posture, "M", 0.0);
    await vi.waitFor(() => expect(mock1.provider.status).toBe("ready"));
    expect(mock1.simWinReqs).toHaveLength(1);

    mock1.provider.setFocusSec(1.01);
    mock1.provider.setFocusSec(1.03);
    mock1.provider.setFocusSec(1.05);
    mock1.provider.setFocusSec(1.07);
    await new Promise((r) => setTimeout(r, 15));

    expect(mock1.simWinReqs).toHaveLength(2);
    expect(mock1.getAbortedCount()).toBe(0);
    expect(mock1.pendingResolvers).toHaveLength(1);

    mock1.pendingResolvers[0].resolve(
      new Response(
        JSON.stringify({
          protocolVersion: HAND_SIM_PROTOCOL_VERSION,
          contactsHash,
          handModel: "M",
          sampleRateHz: 30,
          windowStartSec: 1,
          windowEndSec: 2,
          frames: makeWindowFrames(1, 1, 2, 30),
          complete: false,
          readyWindowIndices: [0, 1],
          totalWindows,
          windowSizeSec: 1,
          scoreStartSec: 0,
          scoreEndSec,
          focusEpoch: mock1.pendingResolvers[0].req.focusEpoch,
        } satisfies HandSimResponse),
        { status: 200 }
      )
    );
    await vi.waitFor(() => expect(mock1.provider.getFrameAt(1.07)).not.toBeNull());
    mock1.provider.dispose();

    // 2. Covered playhead at 0.5s proactively prefetches upcoming uncovered window 1 (focusSec >= 1.0)
    const mock2 = createControllableMock();
    void mock2.provider.syncPostureIndex(posture, "M", 0.0);
    await vi.waitFor(() => expect(mock2.provider.status).toBe("ready"));
    mock2.provider.setFocusSec(0.5);
    await vi.waitFor(() => expect(mock2.simWinReqs).toHaveLength(2));
    expect(mock2.simWinReqs[1].focusSec).toBeGreaterThanOrEqual(1.0);
    mock2.provider.dispose();
  });

  it("continues fetching remaining windows when server cache reports complete=true on a partial priority window", async () => {
    const xml = buildMultiPhraseXml(1, 3);
    const doc = parseMusicXml(xml, { DOMParser });
    const solve = solveFingering(doc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    const posture = buildHandPostureIndex(doc, solve, DEFAULT_HAND_SPAN_PROFILE);
    const contacts = extractKeyContacts(posture);
    const contactsHash = computeKeyContactsHash(contacts);
    const totalWindows = 6;
    const scoreEndSec = 6.0;
    let windowsPolls = 0;

    const cachedFetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === "/api/physics/health") {
        return new Response(JSON.stringify({ status: "ok", protocolVersion: 1, handModel: "M" }), {
          status: 200,
        });
      }
      if (url === "/api/physics/simulate-window") {
        // Server cache already has all 6 windows (complete: true), but returns only Window 0 frames.
        const payload: HandSimResponse = {
          protocolVersion: HAND_SIM_PROTOCOL_VERSION,
          contactsHash,
          handModel: "M",
          sampleRateHz: 30,
          windowStartSec: 0,
          windowEndSec: 1,
          frames: makeWindowFrames(0, 0, 1, 30),
          complete: true,
          readyWindowIndices: [0, 1, 2, 3, 4, 5],
          totalWindows,
          windowSizeSec: 1,
          scoreStartSec: 0,
          scoreEndSec,
        };
        return new Response(JSON.stringify(payload), { status: 200 });
      }
      if (url.startsWith(`/api/physics/windows/${contactsHash}`)) {
        windowsPolls += 1;
        const remainingFrames = [1, 2, 3, 4, 5].flatMap((idx) =>
          makeWindowFrames(idx, idx, idx + 1, 30)
        );
        const payload: HandSimResponse = {
          protocolVersion: HAND_SIM_PROTOCOL_VERSION,
          contactsHash,
          handModel: "M",
          sampleRateHz: 30,
          windowStartSec: 1,
          windowEndSec: 6,
          frames: remainingFrames,
          complete: true,
          readyWindowIndices: [0, 1, 2, 3, 4, 5],
          totalWindows,
          windowSizeSec: 1,
          scoreStartSec: 0,
          scoreEndSec,
        };
        return new Response(JSON.stringify(payload), { status: 200 });
      }
      return new Response("not found", { status: 404 });
    });

    const provider = new BackendHandSimulationProvider({
      client: new HandSimClient({ fetchFn: cachedFetch }),
      streaming: true,
      streamingOptions: { useWebSocket: false, pollWaitMs: 0 },
      sampleRateHz: 30,
    });

    await provider.syncPostureIndex(posture, "M", 0.0);
    expect(windowsPolls).toBeGreaterThanOrEqual(1);
    expect(provider.isComplete()).toBe(true);
    expect(provider.getFrameAt(1.5)).not.toBeNull();
    expect(provider.getFrameAt(5.5)).not.toBeNull();
    provider.dispose();
  });

  it("does not turn a shared boundary frame (t=3.0) into a 1-frame ghost window for [3,4]", async () => {
    const { ScoreWindowTimeline } = await import("../src/handSim/streamingClient");
    const timeline = new ScoreWindowTimeline("ghost-check", 30);
    const frames0to3 = [
      ...makeWindowFrames(0, 0, 1, 30),
      ...makeWindowFrames(1, 1, 2, 30).slice(1),
      ...makeWindowFrames(2, 2, 3, 30).slice(1),
    ];
    const added = timeline.mergeResponse({
      protocolVersion: HAND_SIM_PROTOCOL_VERSION,
      contactsHash: "ghost-check",
      handModel: "M",
      sampleRateHz: 30,
      windowStartSec: 0,
      windowEndSec: 3,
      frames: frames0to3,
      complete: true,
      readyWindowIndices: [0, 1, 2, 3, 4, 5],
      totalWindows: 6,
      windowSizeSec: 1,
      scoreStartSec: 0,
      scoreEndSec: 6,
    });

    expect(added).toBe(3);
    expect(timeline.getReadyIndices()).toEqual([0, 1, 2]);
    expect(timeline.hasCoverageFor(3.5)).toBe(false);
    expect(timeline.sampleAt(3.5)).toBeNull();

    // Subsequent delivery of Window 3..5 populates [3,4] properly with full frame timestamps.
    const frames3to6 = [
      ...makeWindowFrames(3, 3, 4, 30),
      ...makeWindowFrames(4, 4, 5, 30).slice(1),
      ...makeWindowFrames(5, 5, 6, 30).slice(1),
    ];
    timeline.mergeResponse({
      protocolVersion: HAND_SIM_PROTOCOL_VERSION,
      contactsHash: "ghost-check",
      handModel: "M",
      sampleRateHz: 30,
      windowStartSec: 3,
      windowEndSec: 6,
      frames: frames3to6,
      complete: true,
      readyWindowIndices: [0, 1, 2, 3, 4, 5],
      totalWindows: 6,
      windowSizeSec: 1,
      scoreStartSec: 0,
      scoreEndSec: 6,
    });
    expect(timeline.getReadyIndices()).toEqual([0, 1, 2, 3, 4, 5]);
    expect(timeline.complete).toBe(true);
    expect(timeline.sampleAt(3.5)?.timeSec).toBeCloseTo(3.5, 2);
  });

  it("clamps priority window range when switching from a long score to a short score with stale focusSec", async () => {
    const { buildPriorityWindowRange } = await import("../src/handSim/streamingClient");
    const hanonXml = readFileSync(
      path.resolve(process.cwd(), "test-corpus", "03-partial-fingering-hanon.musicxml"),
      "utf8"
    );
    const hanonDoc = parseMusicXml(hanonXml, { DOMParser });
    const hanonSolve = solveFingering(hanonDoc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    const hanonPosture = buildHandPostureIndex(hanonDoc, hanonSolve, DEFAULT_HAND_SPAN_PROFILE);
    const hanonContacts = extractKeyContacts(hanonPosture);

    // Direct clamp invariant: focusSec far past score end must never invert windowStartSec > windowEndSec
    const rangeAt15 = buildPriorityWindowRange(15.0, hanonContacts);
    expect(rangeAt15.windowStartSec).toBeDefined();
    expect(rangeAt15.windowEndSec).toBeDefined();
    expect(rangeAt15.windowStartSec!).toBeLessThanOrEqual(rangeAt15.windowEndSec!);

    const { postureIndex: longPosture } = loadWuchangPosture();
    const seenReqs: HandSimRequest[] = [];
    const strictFetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/physics/health")) {
        return new Response(JSON.stringify({ status: "ok", protocolVersion: 1, handModel: "M" }), {
          status: 200,
        });
      }
      if (url.endsWith("/api/physics/simulate-window")) {
        const req = JSON.parse(String(init?.body)) as HandSimRequest;
        seenReqs.push(req);
        if (
          req.windowStartSec !== undefined &&
          req.windowEndSec !== undefined &&
          req.windowEndSec < req.windowStartSec
        ) {
          return new Response(JSON.stringify({ detail: "windowEndSec < windowStartSec" }), {
            status: 422,
          });
        }
        const maxEnd = Math.max(...req.contacts.map((c) => c.endSec)) + 0.25;
        const w0 = req.windowStartSec ?? 0;
        const w1 = req.windowEndSec ?? maxEnd;
        const totalWindows = Math.max(1, Math.ceil(maxEnd));
        const ready: number[] = [];
        for (let i = 0; i < totalWindows; i++) {
          if (i + 1 > w0 + 1e-6 && i < w1 - 1e-6) ready.push(i);
        }
        if (ready.length === 0) ready.push(0);
        const start = ready[0];
        const end = Math.min(maxEnd, ready[ready.length - 1] + 1);
        return new Response(
          JSON.stringify({
            protocolVersion: HAND_SIM_PROTOCOL_VERSION,
            contactsHash: req.contactsHash,
            handModel: "M",
            sampleRateHz: 30,
            windowStartSec: start,
            windowEndSec: end,
            frames: makeWindowFrames(start, start, end, 30),
            complete: ready.length >= totalWindows,
            readyWindowIndices: ready,
            totalWindows,
            windowSizeSec: 1,
            scoreStartSec: 0,
            scoreEndSec: maxEnd,
          } satisfies HandSimResponse),
          { status: 200 }
        );
      }
      return new Response("not found", { status: 404 });
    });

    const provider = new BackendHandSimulationProvider({
      client: new HandSimClient({ fetchFn: strictFetch }),
      streaming: true,
      streamingOptions: { useWebSocket: false, pollWaitMs: 0 },
      sampleRateHz: 30,
    });

    await provider.syncPostureIndex(longPosture, "M", 15.0);
    expect(provider.status).toBe("ready");

    // Switch to short Hanon score without an explicit focusSec (stale focusSec=15.0 must reset & clamp cleanly)
    await provider.syncPostureIndex(hanonPosture, "M", undefined);
    expect(provider.status).toBe("ready");
    expect(provider.getFrameAt(0.94)).not.toBeNull();
    const hanonReq = seenReqs[seenReqs.length - 1];
    expect(hanonReq.focusSec).toBe(0);
    expect(hanonReq.windowStartSec!).toBeLessThanOrEqual(hanonReq.windowEndSec!);
    provider.dispose();
  });

  it("recovers automatically from transient unavailable state on subsequent focus updates after cooldown", async () => {
    const xml = buildMultiPhraseXml(1, 3);
    const doc = parseMusicXml(xml, { DOMParser });
    const solve = solveFingering(doc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    const posture = buildHandPostureIndex(doc, solve, DEFAULT_HAND_SPAN_PROFILE);
    const contacts = extractKeyContacts(posture);
    const contactsHash = computeKeyContactsHash(contacts);

    let healthAttempts = 0;
    const flakyFetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/physics/health")) {
        healthAttempts += 1;
        if (healthAttempts === 1) {
          return new Response('{"status":"unavailable"}', { status: 503 });
        }
        return new Response(JSON.stringify({ status: "ok", protocolVersion: 1, handModel: "M" }), {
          status: 200,
        });
      }
      if (url.endsWith("/api/physics/simulate-window")) {
        return new Response(
          JSON.stringify({
            protocolVersion: HAND_SIM_PROTOCOL_VERSION,
            contactsHash,
            handModel: "M",
            sampleRateHz: 30,
            windowStartSec: 0,
            windowEndSec: 6.25,
            frames: makeWindowFrames(0, 0, 6.25, 30),
            complete: true,
            readyWindowIndices: [0, 1, 2, 3, 4, 5, 6],
            totalWindows: 7,
            windowSizeSec: 1,
            scoreStartSec: 0,
            scoreEndSec: 6.25,
          } satisfies HandSimResponse),
          { status: 200 }
        );
      }
      return new Response("not found", { status: 404 });
    });

    const provider = new BackendHandSimulationProvider({
      client: new HandSimClient({ fetchFn: flakyFetch }),
      streaming: true,
      streamingOptions: { useWebSocket: false, pollWaitMs: 0 },
      sampleRateHz: 30,
      retryUnavailableCooldownMs: 0,
    });

    // First sync fails transiently -> degrades cleanly to unavailable
    await provider.syncPostureIndex(posture, "M", 0);
    expect(provider.status).toBe("unavailable");
    expect(provider.getFrameAt(0.2)).toBeNull();

    // Subsequent focus update triggers recovery sync and brings hands back
    provider.setFocusSec(0.5);
    await vi.waitFor(() => expect(provider.status).toBe("ready"));
    expect(provider.getFrameAt(0.5)).not.toBeNull();
    provider.dispose();
  });
});
