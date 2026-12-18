import { describe, expect, it, vi } from "vitest";
import { JSDOM } from "jsdom";
import { parseMusicXml } from "../src/musicxml/parser";
import { solveFingering } from "../src/solver/solveFingering";
import { DEFAULT_HAND_SPAN_PROFILE } from "../src/domain/types";
import { buildPriorTableForSlices } from "../src/prior/lumikeyAdapter";
import {
  clearRemotePriorCache,
  clearRemotePriorCacheAsync,
  fetchStructuredRemotePrior,
} from "../src/prior/remoteService";
import { IDBFactory } from "fake-indexeddb";
import { handleWorkerRequestAsync } from "../src/workers/fingering.worker";

function makeRemoteTestDoc() {
  const { DOMParser } = new JSDOM("").window;
  const xml = `<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>2</divisions><staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff></note>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>2</duration><voice>5</voice><staff>2</staff></note>
      <note><chord/><pitch><step>G</step><octave>3</octave></pitch><duration>2</duration><voice>5</voice><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>`;
  return parseMusicXml(xml, { DOMParser });
}

describe("remoteService structured prior client", () => {
  it("encodes RH/LH dual-hand payloads, caches identical requests, and feeds structured TS solver", async () => {
    clearRemotePriorCache();
    const doc = makeRemoteTestDoc();
    const [rh0, rh1] = doc.noteEvents.filter(n => n.hand === "RH");
    const [lhLow, lhHigh] = doc.noteEvents.filter(n => n.hand === "LH");

    // Build mock pairwise matrix favoring 2->4 for RH (rh0->rh1) and 5->2 for LH (lhLow->lhHigh)
    const vpRh = new Array(25).fill(-10);
    vpRh[(2 - 1) * 5 + (4 - 1)] = 15;
    const ipLh = new Array(25).fill(-10);
    ipLh[(5 - 1) * 5 + (2 - 1)] = 15;

    const mockFetch = vi.fn(async () => ({
      ok: true,
      json: async () => ({
        hands: {
          RH: {
            unary: [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
            marg_log_probs: [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
            voice_pairs: [[0, 1, vpRh]],
            intra_pairs: [],
          },
          LH: {
            unary: [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
            marg_log_probs: [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
            voice_pairs: [],
            intra_pairs: [[0, 1, ipLh]],
          },
        },
        structured_weights: {
          unary: 1.0,
          transition: 1.0,
          intraChord: 1.0,
          chordTuple: 0.0,
          ergonomic: 0.0,
        },
      }),
    })) as unknown as typeof fetch;

    const prior1 = await fetchStructuredRemotePrior(doc.onsetSlices, {
      fetchFn: mockFetch,
    });
    const prior2 = await fetchStructuredRemotePrior(doc.onsetSlices, {
      fetchFn: mockFetch,
    });
    expect(mockFetch).toHaveBeenCalledTimes(1);
    expect(prior1).toBe(prior2);

    const table = buildPriorTableForSlices(doc.onsetSlices, prior1);
    const solved = solveFingering(doc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE, {
      prior: table,
    });
    expect(solved.priorUsed).toBe(true);
    expect(solved.fingerByNoteUid[rh0.noteUid]).toBe(2);
    expect(solved.fingerByNoteUid[rh1.noteUid]).toBe(4);
    expect(solved.fingerByNoteUid[lhLow.noteUid]).toBe(5);
    expect(solved.fingerByNoteUid[lhHigh.noteUid]).toBe(2);
  });

  it("wires local-service load-prior, solve, local-resolve, and fallback in worker handler", async () => {
    clearRemotePriorCache();
    const doc = makeRemoteTestDoc();
    const [rh0, rh1] = doc.noteEvents.filter(n => n.hand === "RH");
    const [lhLow, lhHigh] = doc.noteEvents.filter(n => n.hand === "LH");
    const predictBodies: Array<{ hands: Array<{ hand: string; anchors?: number[] }> }> = [];

    let healthMode: "ok" | "not_ready" | "503" = "ok";
    let predictMode: "ok" | "503" = "ok";

    const mockFetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === "/api/fingering/health") {
        if (healthMode === "503") {
          return { ok: false, status: 503, json: async () => ({}) } as unknown as Response;
        }
        return {
          ok: true,
          status: 200,
          json: async () => ({ ok: healthMode === "ok" }),
        } as unknown as Response;
      }
      if (url === "/api/fingering/predict") {
        if (predictMode === "503") {
          return {
            ok: false,
            status: 503,
            text: async () => "service unavailable",
          } as unknown as Response;
        }
        const parsed = JSON.parse(String(init?.body ?? "{}")) as {
          hands: Array<{ hand: string; anchors?: number[] }>;
        };
        predictBodies.push(parsed);
        const vpRh = new Array(25).fill(-10);
        // Favor 2->4 unconditionally, and 3->5 when note 0 is pinned to finger 3.
        vpRh[(2 - 1) * 5 + (4 - 1)] = 15;
        vpRh[(3 - 1) * 5 + (5 - 1)] = 15;
        const ipLh = new Array(25).fill(-10);
        ipLh[(5 - 1) * 5 + (2 - 1)] = 15;
        return {
          ok: true,
          status: 200,
          json: async () => ({
            hands: {
              RH: {
                unary: [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
                marg_log_probs: [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
                voice_pairs: [[0, 1, vpRh]],
                intra_pairs: [],
              },
              LH: {
                unary: [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
                marg_log_probs: [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
                voice_pairs: [],
                intra_pairs: [[0, 1, ipLh]],
              },
            },
            structured_weights: {
              unary: 1.0,
              transition: 1.0,
              intraChord: 1.0,
              chordTuple: 0.0,
              ergonomic: 0.0,
            },
          }),
        } as unknown as Response;
      }
      throw new Error(`Unexpected URL: ${url}`);
    });

    vi.stubGlobal("fetch", mockFetch);
    try {
      const loadOk = await handleWorkerRequestAsync({
        type: "load-prior",
        requestId: 1,
        priorMode: "local-service",
        customModelBaseUrl: "http://ignored-for-local-service.example",
        onsetSlices: [],
        profile: DEFAULT_HAND_SPAN_PROFILE,
      });
      expect("ok" in loadOk && loadOk.ok).toBe(true);

      healthMode = "not_ready";
      const loadNotReady = await handleWorkerRequestAsync({
        type: "load-prior",
        requestId: 2,
        priorMode: "local-service",
        onsetSlices: [],
        profile: DEFAULT_HAND_SPAN_PROFILE,
      });
      expect("ok" in loadNotReady && loadNotReady.ok).toBe(false);

      healthMode = "503";
      const load503 = await handleWorkerRequestAsync({
        type: "load-prior",
        requestId: 3,
        priorMode: "local-service",
        onsetSlices: [],
        profile: DEFAULT_HAND_SPAN_PROFILE,
      });
      expect("ok" in load503 && load503.ok).toBe(false);

      const solved = await handleWorkerRequestAsync({
        requestId: 4,
        onsetSlices: doc.onsetSlices,
        profile: DEFAULT_HAND_SPAN_PROFILE,
        priorMode: "local-service",
        lambda: 1.0,
        customModelBaseUrl: "http://ignored-for-local-service.example",
      });
      expect("ok" in solved && solved.ok).toBe(true);
      if ("ok" in solved && solved.ok && "result" in solved) {
        expect(solved.result.priorUsed).toBe(true);
        expect(solved.result.fingerByNoteUid[rh0.noteUid]).toBe(2);
        expect(solved.result.fingerByNoteUid[rh1.noteUid]).toBe(4);
        expect(solved.result.fingerByNoteUid[lhLow.noteUid]).toBe(5);
        expect(solved.result.fingerByNoteUid[lhHigh.noteUid]).toBe(2);
      }

      const predictCountAfterFullSolve = predictBodies.length;
      const localResolved = await handleWorkerRequestAsync({
        type: "local-resolve",
        requestId: 5,
        onsetSlices: doc.onsetSlices,
        profile: DEFAULT_HAND_SPAN_PROFILE,
        priorFingerByNoteUid: "ok" in solved && solved.ok && "result" in solved ? solved.result.fingerByNoteUid : {},
        targetNoteUid: rh0.noteUid,
        override: { finger: 3, mode: "phrase" },
        anchors: { [rh0.noteUid]: { finger: 3, mode: "phrase" } },
        priorMode: "local-service",
        lambda: 1.0,
      });
      expect("ok" in localResolved && localResolved.ok).toBe(true);
      // Local anchor edits reuse the cached score prior without re-invoking backend inference.
      expect(predictBodies.length).toBe(predictCountAfterFullSolve);
      if ("ok" in localResolved && localResolved.ok && "result" in localResolved) {
        expect(localResolved.result.priorUsed).toBe(true);
        expect(localResolved.result.fingerByNoteUid[rh0.noteUid]).toBe(3);
        expect(localResolved.result.fingerByNoteUid[rh1.noteUid]).toBe(5);
      }

      // pinOnly overrides never need backend inference even on a cold cache.
      clearRemotePriorCache();
      const pinOnlyResolved = await handleWorkerRequestAsync({
        type: "local-resolve",
        requestId: 55,
        onsetSlices: doc.onsetSlices,
        profile: DEFAULT_HAND_SPAN_PROFILE,
        priorFingerByNoteUid: "ok" in solved && solved.ok && "result" in solved ? solved.result.fingerByNoteUid : {},
        targetNoteUid: rh0.noteUid,
        override: { finger: 1, mode: "pinOnly" },
        anchors: { [rh0.noteUid]: { finger: 1, mode: "pinOnly" } },
        priorMode: "local-service",
        lambda: 1.0,
      });
      expect("ok" in pinOnlyResolved && pinOnlyResolved.ok).toBe(true);
      expect(predictBodies.length).toBe(predictCountAfterFullSolve);
      if ("ok" in pinOnlyResolved && pinOnlyResolved.ok && "result" in pinOnlyResolved) {
        expect(pinOnlyResolved.result.fingerByNoteUid[rh0.noteUid]).toBe(1);
      }

      clearRemotePriorCache();
      predictMode = "503";
      const fallback = await handleWorkerRequestAsync({
        requestId: 6,
        onsetSlices: doc.onsetSlices,
        profile: DEFAULT_HAND_SPAN_PROFILE,
        priorMode: "local-service",
        lambda: 1.0,
      });
      expect("ok" in fallback && fallback.ok).toBe(true);
      if ("ok" in fallback && fallback.ok && "result" in fallback) {
        expect(fallback.result.priorUsed).toBe(false);
        expect(fallback.result.priorFallbackReason).toBeTruthy();
        expect(fallback.result.fingerByNoteUid[rh0.noteUid]).toBeGreaterThanOrEqual(1);
      }
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("persists remote priors in IndexedDB across module reloads and invalidates on model fingerprint change", async () => {
    const fakeIdb = new IDBFactory();
    vi.stubGlobal("indexedDB", fakeIdb);
    await clearRemotePriorCacheAsync();
    const doc = makeRemoteTestDoc();
    let currentFp = "fp-v1";
    let predictCalls = 0;

    const mockFetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/health")) {
        return {
          ok: true,
          status: 200,
          json: async () => ({ ok: true, mode: "on-demand", model_fingerprint: currentFp }),
        } as unknown as Response;
      }
      predictCalls += 1;
      return {
        ok: true,
        status: 200,
        json: async () => ({
          model_fingerprint: currentFp,
          hands: {
            RH: {
              unary: [[0, 1, 0, 0, 0], [0, 0, 1, 0, 0]],
              marg_log_probs: [[0, 1, 0, 0, 0], [0, 0, 1, 0, 0]],
              voice_pairs: [],
              intra_pairs: [],
            },
            LH: {
              unary: [[0, 0, 0, 0, 1], [1, 0, 0, 0, 0]],
              marg_log_probs: [[0, 0, 0, 0, 1], [1, 0, 0, 0, 0]],
              voice_pairs: [],
              intra_pairs: [],
            },
          },
          structured_weights: { unary: 1, transition: 0, intraChord: 0.25, chordTuple: 0, ergonomic: 0.008 },
        }),
      } as unknown as Response;
    }) as unknown as typeof fetch;

    try {
      await fetchStructuredRemotePrior(doc.onsetSlices, { fetchFn: mockFetch });
      expect(predictCalls).toBe(1);

      // Simulate page refresh by re-importing remoteService with fresh in-memory Maps.
      vi.resetModules();
      const freshMod = await import("../src/prior/remoteService");
      await freshMod.fetchStructuredRemotePrior(doc.onsetSlices, { fetchFn: mockFetch });
      // Served from IndexedDB without calling /predict again.
      expect(predictCalls).toBe(1);

      // Simulate model weights update reported by /health -> cache invalidates and re-fetches.
      currentFp = "fp-v2";
      const health = await freshMod.checkRemoteServiceHealth(undefined, mockFetch);
      expect(health.modelFingerprint).toBe("fp-v2");
      vi.resetModules();
      const afterUpgradeMod = await import("../src/prior/remoteService");
      await afterUpgradeMod.checkRemoteServiceHealth(undefined, mockFetch);
      await afterUpgradeMod.fetchStructuredRemotePrior(doc.onsetSlices, { fetchFn: mockFetch });
      expect(predictCalls).toBe(2);
    } finally {
      await clearRemotePriorCacheAsync();
      vi.unstubAllGlobals();
      vi.resetModules();
    }
  });

  it("defaults DEFAULT_PRIOR_MODE to local-service", async () => {
    vi.resetModules();
    vi.stubEnv("VITE_BUNDLE_PRIOR", "1");
    try {
      const typesMod = await import("../src/prior/types");
      expect(typesMod.isBundledPriorDisabled()).toBe(false);
      expect(typesMod.DEFAULT_PRIOR_MODE).toBe("local-service");
    } finally {
      vi.unstubAllEnvs();
      vi.resetModules();
    }
    vi.stubEnv("VITE_BUNDLE_PRIOR", "0");
    try {
      const typesMod = await import("../src/prior/types");
      expect(typesMod.isBundledPriorDisabled()).toBe(true);
      expect(typesMod.DEFAULT_PRIOR_MODE).toBe("local-service");
    } finally {
      vi.unstubAllEnvs();
      vi.resetModules();
    }
  });
});
