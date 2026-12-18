// @vitest-environment jsdom
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { createElement, act } from "react";
import { createRoot } from "react-dom/client";
import { describe, expect, it, vi } from "vitest";
import App from "../src/App";
import { buildHandPostureIndex } from "../src/components/handPostureModel";
import { DEFAULT_HAND_SPAN_PROFILE } from "../src/domain/types";
import { BackendHandSimulationProvider } from "../src/handSim/backendProvider";
import { HandSimClient } from "../src/handSim/client";
import {
  HAND_SIM_KEY_COUNT,
  HAND_SIM_PROTOCOL_VERSION,
  M_HAND_JOINT_NAMES,
  computeKeyContactsHash,
  extractKeyContacts,
  keyXMm,
  type HandSimFrame,
  type HandSimHandState,
  type HandSimRequest,
  type HandSimResponse,
} from "../src/handSim/protocol";
import { loadScoreInput } from "../src/musicxml/scoreSession";
import { solveFingering } from "../src/solver/solveFingering";
import { useStudioStore } from "../src/store/useStudioStore";

function makeHandState(xMm: number): HandSimHandState {
  const jointAngles = Array.from({ length: M_HAND_JOINT_NAMES.length }, (_, i) => {
    if (i === 0) return xMm;
    if (i === 1) return 210;
    if (i === 2) return 42;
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

function makeWindowFrames(t0: number, t1: number, sr = 60): HandSimFrame[] {
  const steps = Math.max(1, Math.floor((t1 - t0) * sr));
  const out: HandSimFrame[] = [];
  for (let i = 0; i <= steps; i++) {
    const t = i === steps ? t1 : t0 + i / sr;
    out.push({
      timeSec: Number(t.toFixed(6)),
      hands: {
        LH: makeHandState(keyXMm(48)),
        RH: makeHandState(keyXMm(60)),
      },
      keyDepthsMm: Array.from({ length: HAND_SIM_KEY_COUNT }, () => 0),
    });
  }
  return out;
}

describe("Dump contacts & trace real App score switching", () => {
  it("dumps real contacts for zuiweida, wuchang, hanon and checks App lifecycle", async () => {
    const wuchangXml = readFileSync(
      path.resolve(process.cwd(), "test-corpus/05-realworld-wuchang.musicxml"),
      "utf8"
    );
    const hanonXml = readFileSync(
      path.resolve(process.cwd(), "test-corpus/03-partial-fingering-hanon.musicxml"),
      "utf8"
    );
    const zuiweidaBytes = readFileSync(path.resolve(process.cwd(), "zuiweida.mxl"));

    const wSession = await loadScoreInput({ fileName: "wuchang.musicxml", text: wuchangXml });
    const hSession = await loadScoreInput({ fileName: "hanon.musicxml", text: hanonXml });
    const zSession = await loadScoreInput({
      fileName: "zuiweida.mxl",
      bytes: zuiweidaBytes.buffer.slice(
        zuiweidaBytes.byteOffset,
        zuiweidaBytes.byteOffset + zuiweidaBytes.byteLength
      ),
    });

    const wSolve = solveFingering(wSession.scoreDoc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    const hSolve = solveFingering(hSession.scoreDoc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    const zSolve = solveFingering(zSession.scoreDoc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);

    const wPosture = buildHandPostureIndex(wSession.scoreDoc, wSolve, DEFAULT_HAND_SPAN_PROFILE);
    const hPosture = buildHandPostureIndex(hSession.scoreDoc, hSolve, DEFAULT_HAND_SPAN_PROFILE);
    const zPosture = buildHandPostureIndex(zSession.scoreDoc, zSolve, DEFAULT_HAND_SPAN_PROFILE);

    const wContacts = extractKeyContacts(wPosture);
    const hContacts = extractKeyContacts(hPosture);
    const zContacts = extractKeyContacts(zPosture);

    writeFileSync(
      "/root/.gemini/antigravity/brain/2ea029e8-3fe6-43a2-98ab-79959bb4af70/scratch/real_contacts.json",
      JSON.stringify({
        wuchang: { hash: computeKeyContactsHash(wContacts), contacts: wContacts },
        zuiweida: { hash: computeKeyContactsHash(zContacts), contacts: zContacts },
        hanon: { hash: computeKeyContactsHash(hContacts), contacts: hContacts },
      })
    );

    // Now test switching inside REAL App when Score A is at a later measure or paused, then switch to Hanon!
    const seenReqs: HandSimRequest[] = [];
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/scores")) return new Response("[]", { status: 200 });
      if (url.endsWith("/health")) {
        return new Response(JSON.stringify({ status: "ok", protocolVersion: 1, handModel: "M" }), {
          status: 200,
        });
      }
      if (url.endsWith("/simulate-window")) {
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
            sampleRateHz: 60,
            windowStartSec: start,
            windowEndSec: end,
            frames: makeWindowFrames(start, end, 60),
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

    // Check what happens when App runs useHandSimulationProvider with real BackendHandSimulationProvider!
    // Wait: useHandSimulationProvider disables itself when MODE === "test" unless overrideProvider is undefined AND MODE !== "test"!
    // Let's inspect what focusSec App computes during score switch!
    const prevAct = (globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT;
    (globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT = true;
    const container = document.createElement("div");
    document.body.appendChild(container);
    const root = createRoot(container);

    const provider = new BackendHandSimulationProvider({
      client: new HandSimClient({ fetchFn: fetchMock }),
      streaming: true,
      streamingOptions: { useWebSocket: false, pollWaitMs: 0 },
    });

    try {
      await act(async () => {
        root.render(
          createElement(App, {
            practiceStorage: null,
            simulationProvider: provider,
            scoreRendererFactory: () => ({
              load: async () => {},
              render: () => {},
              clear: () => {},
              dispose: () => {},
              getMeasureGeometry: () => [],
            }),
          })
        );
      });

      // Open zuiweida
      await act(async () => {
        useStudioStore.getState().setSolvedScore({
          scoreDoc: zSession.scoreDoc,
          rawXmlText: zSession.rawXmlText,
          fileName: "zuiweida.mxl",
          exportFormat: "mxl",
          solveResult: zSolve,
          resetHistory: true,
        });
      });
      await act(async () => {
        await provider.syncPostureIndex(zPosture, "M", 0);
      });

      // Select slice at t > 10s
      const lateSlice = zSession.scoreDoc.onsetSlices.find((s) => s.onsetSec > 15)!;
      await act(async () => {
        useStudioStore.getState().selectSlice(lateSlice.sliceId);
      });
      console.log("Selected late slice onsetSec:", lateSlice.onsetSec);

      // Switch to Hanon
      await act(async () => {
        useStudioStore.getState().setSolvedScore({
          scoreDoc: hSession.scoreDoc,
          rawXmlText: hSession.rawXmlText,
          fileName: "hanon.musicxml",
          exportFormat: "musicxml",
          solveResult: hSolve,
          resetHistory: true,
        });
      });

      console.log("Store after Hanon:", {
        selectedSliceId: useStudioStore.getState().selectedSliceId,
        firstSliceId: hSession.scoreDoc.onsetSlices[0].sliceId,
      });

      await act(async () => {
        root.unmount();
      });
    } finally {
      container.remove();
      (globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT = prevAct;
      provider.dispose();
    }

    expect(true).toBe(true);
  });
});
