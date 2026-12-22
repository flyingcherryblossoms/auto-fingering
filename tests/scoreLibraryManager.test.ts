// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from "vitest";
import { act, createElement } from "react";
import { createRoot, type Root } from "react-dom/client";
import App from "../src/App";
import { ScoreLibrarySidebar } from "../src/components/ScoreLibrarySidebar";
import { exampleScores } from "../src/musicxml/exampleScores";
import { loadScoreInput } from "../src/musicxml/scoreSession";
import { getScoreIdentity } from "../src/persistence/fingerprint";
import { createInMemoryStorage } from "../src/persistence/inMemoryStorage";
import type { PieceProfile, PracticeEvent, PracticeStoragePort } from "../src/persistence/storagePort";
import { solveFingering } from "../src/solver/solveFingering";
import { useStudioStore } from "../src/store/useStudioStore";

(globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT = true;

let root: Root | null = null;
let container: HTMLElement | null = null;

function mount(element: ReturnType<typeof createElement>): HTMLElement {
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
  act(() => root!.render(element));
  return container;
}

afterEach(() => {
  if (root) {
    act(() => root!.unmount());
    root = null;
  }
  container?.remove();
  container = null;
  vi.unstubAllGlobals();
  window.localStorage.removeItem("auto-fingering:library-sidebar-open");
  useStudioStore.getState().reset();
});

const tick = async () => {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
};

function makeEvent(pieceId: string, scoreFingerprint: string): PracticeEvent {
  return {
    eventId: "event-1",
    pieceId,
    scoreFingerprint,
    timestampMs: Date.UTC(2026, 11, 20, 10, 0, 0),
    localDateKey: "2026-12-20",
    timezoneOffsetMin: 480,
    sessionId: "session-1",
    boutKind: "chunk",
    startCoord: { measureIndex: 0, beatNum: 0, beatDen: 1 },
    endCoord: { measureIndex: 0, beatNum: 2, beatDen: 1 },
    practiceMode: "both",
    speedMultiplier: 0.75,
    durationSec: 30,
    passCount: 1,
    wasColdFirstPass: true,
    scaffoldingLevel: 1,
    autoGrade: 3,
    fluency: {
      pitchAccuracy: 0.98,
      interiorHesitationCount: 0,
      junctionHesitationRatio: 1,
      timingCv: 0.04,
      stallDetected: false,
      dominantHandFaultRatio: { rh: 0.5, lh: 0.5 },
      switchBranchMismatch: false,
      reanchorCount: 0,
    },
    measureFaultCounts: {},
  };
}

function libraryServer(names: string[], files: Record<string, string> = {}) {
  const entries = new Set(names);
  return vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const method = init?.method ?? "GET";
    const name = decodeURIComponent(url.replace(/^\/api\/scores\/?/, ""));
    if (url === "/api/scores" && method === "GET") {
      return { ok: true, status: 200, json: async () => [...entries].map((entry) => ({ name: entry, mtime: 1 })) };
    }
    if (url.startsWith("/api/scores/") && method === "GET") {
      if (!entries.has(name)) return { ok: false, status: 404 };
      const text = files[name] ?? "";
      const bytes = new TextEncoder().encode(text);
      return { ok: true, status: 200, arrayBuffer: async () => bytes.buffer };
    }
    if (url.startsWith("/api/scores/") && method === "DELETE") {
      entries.delete(name);
      return { ok: true, status: 200, json: async () => ({ name }) };
    }
    if (url.startsWith("/api/scores/") && method === "PUT") {
      entries.add(name);
      return { ok: true, status: 200, json: async () => ({ name }) };
    }
    return { ok: false, status: 404 };
  });
}

function encodeVlq(value: number): number[] {
  const bytes: number[] = [];
  let v = value >>> 0;
  bytes.unshift(v & 0x7f);
  while ((v >>>= 7) > 0) bytes.unshift((v & 0x7f) | 0x80);
  return bytes;
}

function oneNoteMidi(): Uint8Array {
  const track = [
    0, 0x90, 60, 96,
    ...encodeVlq(480), 0x80, 60, 0,
    0, 0xff, 0x2f, 0x00,
  ];
  return new Uint8Array([
    0x4d, 0x54, 0x68, 0x64, 0, 0, 0, 6, 0, 1, 0, 1, 1, 0xe0,
    0x4d, 0x54, 0x72, 0x6b, (track.length >>> 24) & 0xff, (track.length >>> 16) & 0xff,
    (track.length >>> 8) & 0xff, track.length & 0xff, ...track,
  ]);
}

describe("ScoreLibrarySidebar", () => {
  it("shows the destructive warning only after asking to delete and can cancel", async () => {
    const onDelete = vi.fn(async () => {});
    const onClose = vi.fn();
    const node = mount(createElement(ScoreLibrarySidebar, {
      library: ["song.mid", "other.musicxml"], onDelete, onClose, onSelect: () => {},
    }));
    await tick();
    expect(node.querySelector('[data-testid="score-library-delete-confirm"]')).toBeNull();
    await act(async () => { node.querySelector<HTMLButtonElement>('button[aria-label="删除 song.mid"]')!.click(); });
    expect(node.querySelector('[data-testid="score-library-delete-confirm"]')?.textContent)
      .toContain("会一起删除练习记录等数据");
    expect(node.textContent).toContain("练习记录、指法草稿、练习进度、练习偏好和缓存");
    expect(onDelete).not.toHaveBeenCalled();
    await act(async () => { node.querySelector<HTMLButtonElement>('[data-testid="score-library-delete-confirm"] button')!.click(); });
    expect(onDelete).toHaveBeenCalledWith("song.mid");
    expect(node.querySelector('[role="status"]')?.textContent).toContain("已删除");
  });

  it("keeps the confirmation open and reports an error when deletion fails", async () => {
    const onDelete = vi.fn(async () => { throw new Error("disk is read-only"); });
    const node = mount(createElement(ScoreLibrarySidebar, {
      library: ["song.mid"], onDelete, onClose: () => {}, onSelect: () => {},
    }));
    await tick();
    await act(async () => { node.querySelector<HTMLButtonElement>('button[aria-label="删除 song.mid"]')!.click(); });
    await act(async () => { node.querySelector<HTMLButtonElement>('[data-testid="score-library-delete-confirm"] button')!.click(); });
    expect(node.querySelector('[role="alert"]')?.textContent).toContain("disk is read-only");
    expect(node.querySelector('[data-testid="score-library-delete-confirm"]')).not.toBeNull();
  });

  it("is an inline left-hand panel that can be closed", async () => {
    const onClose = vi.fn();
    const node = mount(createElement(ScoreLibrarySidebar, {
      library: ["song.mid"], onDelete: async () => {}, onClose, onSelect: () => {},
    }));
    await tick();
    expect(node.querySelector('[data-testid="score-library-sidebar"]')).not.toBeNull();
    expect(node.querySelector('[role="dialog"]')).toBeNull();
    await act(async () => {
      node.querySelector<HTMLButtonElement>('[data-testid="score-library-sidebar"] button[aria-label="隐藏乐谱库列表"]')!.click();
    });
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});

describe("score library management from the studio", () => {
  function appProps(storage: PracticeStoragePort) {
    return {
      practiceStorage: storage,
      solverClientFactory: () => ({
        solve: async (slices: Parameters<typeof solveFingering>[0], profile: Parameters<typeof solveFingering>[1],
          options?: Parameters<typeof solveFingering>[2]) => solveFingering(slices, profile, options),
        dispose() {},
      }),
      scoreRendererFactory: () => ({
        render: vi.fn(async () => ({ measureCount: 2, measureGeometry: [] })),
        setFadingScaffoldingVisual() {}, highlightMeasure() {}, markAnchoredNotes() {}, scrollToMeasure() {}, dispose() {},
      }),
    };
  }

  it("deletes an imported library score together with its local practice records", async () => {
    const storage = createInMemoryStorage();
    const fingerprint = getScoreIdentity((await loadScoreInput({
      fileName: "melody.xml", text: exampleScores[0].xml,
    })).scoreDoc).fingerprint;
    const profile: PieceProfile = {
      pieceId: "song-piece", title: "Song", fingerprints: [fingerprint],
      measureHashesByFingerprint: { [fingerprint]: [] },
    };
    const event = makeEvent("song-piece", fingerprint);
    await storage.commit({
      pieceProfiles: [profile], practiceEvents: [event],
      workspacePrefs: [{ scopeKey: "song-piece", scoreFingerprint: fingerprint, updatedAtMs: 1 }],
    });
    const fetch = libraryServer(["melody.xml"], { "melody.xml": exampleScores[0].xml });
    vi.stubGlobal("fetch", fetch);
    const node = mount(createElement(App, appProps(storage)));
    await tick(); await tick();

    expect(node.querySelector('[data-testid="score-library-sidebar"]')?.textContent).toContain("melody.xml");
    await act(async () => { node.querySelector<HTMLButtonElement>('button[aria-label="删除 melody.xml"]')!.click(); });
    expect(node.querySelector('[data-testid="score-library-delete-confirm"]')?.textContent)
      .toContain("会一起删除练习记录等数据");
    await act(async () => { node.querySelector<HTMLButtonElement>('[data-testid="score-library-delete-confirm"] button')!.click(); });
    await tick(); await tick();

    expect(fetch).toHaveBeenCalledWith("/api/scores/melody.xml", { method: "DELETE" });
    expect(await storage.all("pieceProfiles")).toEqual([]);
    expect(await storage.all("practiceEvents")).toEqual([]);
    expect(await storage.get("workspacePrefs", "song-piece")).toBeUndefined();
    expect(node.querySelector('button[aria-label="删除 melody.xml"]')).toBeNull();
    expect(node.querySelector('[data-testid="score-library-sidebar"]')?.textContent).toContain("还没有导入的乐谱");
    expect(node.querySelector<HTMLButtonElement>('[data-testid="score-library-toggle"]')?.getAttribute("aria-expanded")).toBe("true");
  });

  it("uploads a MIDI file, converts it to a playable score, and keeps the original .mid in the library", async () => {
    const storage = createInMemoryStorage();
    const fetch = libraryServer([]);
    vi.stubGlobal("fetch", fetch);
    const node = mount(createElement(App, appProps(storage)));
    await tick();
    const midi = oneNoteMidi();
    const file = new File([midi.buffer as ArrayBuffer], "study.mid", { type: "audio/midi" });
    await act(async () => {
      const event = new Event("drop", { bubbles: true, cancelable: true });
      Object.defineProperty(event, "dataTransfer", { value: { files: [file] } });
      node.querySelector(".score-import")!.dispatchEvent(event);
    });
    await tick(); await tick();

    expect(useStudioStore.getState().fileName).toBe("study.mid");
    expect(useStudioStore.getState().scoreDoc?.noteEvents.some((note) => note.midi === 60)).toBe(true);
    expect(useStudioStore.getState().exportFormat).toBe("musicxml");
    expect(fetch).toHaveBeenCalledWith("/api/scores/study.mid", { method: "PUT", body: file });
    expect(useStudioStore.getState().errorMsg).toBeNull();

    // The autosaved cached source keeps the original .mid name but stores MXL bytes;
    // reopening after a reload must still restore the converted score.
    for (let i = 0; i < 30 && (await storage.all("scoreBlobs")).length === 0; i++) await tick();
    expect((await storage.all("scoreBlobs"))[0].fileName).toBe("study.mid");
    act(() => root!.unmount());
    root = null;
    node.remove();
    container = null;
    useStudioStore.getState().reset();
    mount(createElement(App, appProps(storage)));
    for (let i = 0; i < 30 && !useStudioStore.getState().scoreDoc; i++) await tick();
    expect(useStudioStore.getState().fileName).toBe("study.mid");
    expect(useStudioStore.getState().scoreDoc?.noteEvents.some((note) => note.midi === 60)).toBe(true);
  });

  it("returns to the welcome screen when the currently open imported score is deleted", async () => {
    const storage = createInMemoryStorage();
    const xml = exampleScores[0].xml;
    const fingerprint = getScoreIdentity((await loadScoreInput({ fileName: "melody.xml", text: xml })).scoreDoc).fingerprint;
    await storage.commit({
      pieceProfiles: [{
        pieceId: "song-piece", title: "Song", fingerprints: [fingerprint],
        measureHashesByFingerprint: { [fingerprint]: [] },
      }],
      practiceEvents: [makeEvent("song-piece", fingerprint)],
    });
    const fetch = libraryServer(["melody.xml"], { "melody.xml": xml });
    vi.stubGlobal("fetch", fetch);
    const node = mount(createElement(App, appProps(storage)));
    await tick();

    const drop = async (file: File) => act(async () => {
      const event = new Event("drop", { bubbles: true, cancelable: true });
      Object.defineProperty(event, "dataTransfer", { value: { files: [file] } });
      node.querySelector(".score-import")!.dispatchEvent(event);
    });
    await drop(new File([xml], "melody.xml", { type: "application/xml" }));
    await tick(); await tick();
    expect(useStudioStore.getState().fileName).toBe("melody.xml");
    expect(useStudioStore.getState().scoreDoc).not.toBeNull();

    await act(async () => { node.querySelector<HTMLButtonElement>('button[aria-label="删除 melody.xml"]')!.click(); });
    await act(async () => { node.querySelector<HTMLButtonElement>('[data-testid="score-library-delete-confirm"] button')!.click(); });
    await tick(); await tick();

    expect(useStudioStore.getState().scoreDoc).toBeNull();
    expect(node.querySelector(".score-import")).not.toBeNull();
    expect(await storage.all("pieceProfiles")).toEqual([]);
    expect(await storage.all("practiceEvents")).toEqual([]);
    expect(await storage.all("scoreBlobs")).toEqual([]);
    expect(await storage.get("workspacePrefs", "song-piece")).toBeUndefined();
  });

  it("hides the left list from its own close button and restores it from the header toggle", async () => {
    const fetch = libraryServer(["melody.xml"], { "melody.xml": exampleScores[0].xml });
    vi.stubGlobal("fetch", fetch);
    const node = mount(createElement(App, appProps(createInMemoryStorage())));
    await tick();
    expect(node.querySelector('[data-testid="score-library-sidebar"]')).not.toBeNull();
    const toggle = () => node.querySelector<HTMLButtonElement>('[data-testid="score-library-toggle"]')!;
    await act(async () => {
      node.querySelector<HTMLButtonElement>('[data-testid="score-library-sidebar"] button[aria-label="隐藏乐谱库列表"]')!.click();
    });
    expect(node.querySelector('[data-testid="score-library-sidebar"]')).toBeNull();
    expect(toggle().getAttribute("aria-expanded")).toBe("false");
    await act(async () => { toggle().click(); });
    expect(node.querySelector('[data-testid="score-library-sidebar"]')).not.toBeNull();
    expect(toggle().getAttribute("aria-expanded")).toBe("true");
    expect(window.localStorage.getItem("auto-fingering:library-sidebar-open")).toBe("1");
    await act(async () => { toggle().click(); });
    expect(node.querySelector('[data-testid="score-library-sidebar"]')).toBeNull();
    expect(window.localStorage.getItem("auto-fingering:library-sidebar-open")).toBe("0");
  });

  it("opens a library score from the left-hand list", async () => {
    const storage = createInMemoryStorage();
    const fetch = libraryServer(["melody.xml"], { "melody.xml": exampleScores[0].xml });
    vi.stubGlobal("fetch", fetch);
    const node = mount(createElement(App, appProps(storage)));
    await tick(); await tick();
    expect(node.querySelector('[data-testid="score-library-sidebar"]')?.textContent).toContain("melody.xml");
    await act(async () => { node.querySelector<HTMLButtonElement>('button[aria-label="打开 melody.xml"]')!.click(); });
    await tick(); await tick();
    expect(useStudioStore.getState().fileName).toBe("melody.xml");
    expect(useStudioStore.getState().scoreDoc?.measureCount).toBeGreaterThan(0);
    expect(useStudioStore.getState().errorMsg).toBeNull();
  });
});
