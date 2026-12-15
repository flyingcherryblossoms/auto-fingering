// @vitest-environment jsdom
import { describe, it, expect, vi, afterEach } from "vitest";
import { createElement, act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { type OnsetSlice, type TransitionCue } from "../src/domain/types";
import {
  MarginRiskGutter,
  buildMeasureRiskSummaries,
  groupMeasuresIntoSystems,
} from "../src/components/MarginRiskGutter";
import { sortWarningsForNavigation } from "../src/components/warningUtils";
import {
  ScoreViewer,
  type AnchorMarkerInfo,
  type ScoreRendererHandle,
} from "../src/components/ScoreViewer";
import App from "../src/App";
import { exampleScores } from "../src/musicxml/exampleScores";
import { solveFingering } from "../src/solver/solveFingering";
import { createSolverClient, type WorkerLike } from "../src/workers/solverClient";
import type { WorkerRequest, WorkerResponse } from "../src/workers/protocol";

(globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT = true;

function makeSlice(
  sliceId: string,
  hand: "RH" | "LH",
  measureIndex: number,
  onsetTick: number,
  midi = 60,
  anchorFinger?: 1 | 2 | 3 | 4 | 5
): OnsetSlice {
  return {
    sliceId,
    hand,
    measureIndex,
    onsetTick,
    onsetSec: onsetTick * 0.25,
    isGrace: false,
    phraseId: 0,
    notes: [
      {
        noteUid: `n-${sliceId}`,
        measureIndex,
        onsetTick,
        durationTick: 1,
        onsetSec: onsetTick * 0.25,
        durationSec: 0.25,
        midi,
        hand,
        voice: "1",
        staff: hand === "RH" ? 1 : 2,
        isGrace: false,
        isTieStop: false,
        isTieStart: false,
        anchorFinger,
      },
    ],
    heldNotes: [],
  };
}

let mountedRoot: Root | null = null;
let mountedContainer: HTMLElement | null = null;

function mount(element: ReturnType<typeof createElement>): HTMLElement {
  mountedContainer = document.createElement("div");
  document.body.appendChild(mountedContainer);
  mountedRoot = createRoot(mountedContainer);
  act(() => {
    mountedRoot!.render(element);
  });
  return mountedContainer;
}

afterEach(() => {
  if (mountedRoot) {
    act(() => {
      mountedRoot!.unmount();
    });
    mountedRoot = null;
  }
  if (mountedContainer) {
    mountedContainer.remove();
    mountedContainer = null;
  }
});

describe("Score import screen", () => {
  afterEach(() => vi.unstubAllGlobals());

  function openStudio() {
    const fetch = vi.fn().mockResolvedValue({ ok: false });
    vi.stubGlobal("fetch", fetch);
    const render = vi.fn(async (_xml: string) => ({ measureCount: 2, measureGeometry: [] }));
    const fade = vi.fn();
    const container = mount(createElement(App, {
      practiceStorage: null,
      solverClientFactory: () => ({
        solve: async (slices, profile, options) => solveFingering(slices, profile, options),
        dispose() {},
      }),
      scoreRendererFactory: () => ({
        render, setFadingScaffoldingVisual: fade,
        highlightMeasure() {}, markAnchoredNotes() {}, scrollToMeasure() {}, dispose() {},
      }),
    }));
    return { container, render, fade, fetch };
  }

  it.each(exampleScores)("opens $title with fingerings without uploading it to the library", async ({ title }) => {
    const { container, render, fetch } = openStudio();
    const button = [...container.querySelectorAll<HTMLButtonElement>("button")]
      .find(item => item.textContent?.includes(title));
    await act(async () => { button!.click(); });

    expect(render.mock.calls[0][0]).toContain(`<work-title>${title}</work-title>`);
    expect(render.mock.calls[0][0]).toContain("<fingering");
    expect(fetch).not.toHaveBeenCalledWith(expect.any(String), expect.objectContaining({ method: "PUT" }));
    expect(container.querySelector(".score-import")).toBeNull();
  });

  it("lets a pianist open a two-octave E-flat study and change studies from the library offline", async () => {
    const { container, render, fade, fetch } = openStudio();
    const click = async (label: string) => {
      const button = Array.from(container.querySelectorAll("button")).find(b => b.textContent?.includes(label));
      expect(button, label).toBeDefined();
      await act(async () => button!.click());
    };
    await click("基本功练习");
    await click("E♭");
    await click("大三和弦琶音");
    await click("两个八度");
    await click("打开练习谱");
    expect(render.mock.calls[0][0]).toContain("<work-title>E♭ 大调琶音 · 2 个八度</work-title>");
    expect(render.mock.calls[0][0]).toContain("<fingering");
    await click("专注读谱");
    expect(container.querySelector(".workspace")?.hasAttribute("data-reading")).toBe(true);
    expect(container.querySelector(".keyboard")).toBeNull();
    expect(container.querySelector('[data-testid="step-position"]')?.textContent).toContain("1/13");
    expect(container.querySelector(".step-note b")).not.toBeNull();
    await click("隐藏指法");
    expect(fade).toHaveBeenLastCalledWith(expect.objectContaining({ level: 3 }));
    expect(container.querySelector(".step-note b, .step-hand em")).toBeNull();
    expect(container.querySelector(".step-note")?.textContent).toContain("E♭");
    await click("显示指法");
    expect(container.querySelector(".step-note b")).not.toBeNull();
    await click("隐藏指法");
    act(() => { window.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight" })); });
    expect(container.querySelector(".step-note b, .step-hand em")).toBeNull();
    act(() => { window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" })); });
    expect(container.querySelector(".keyboard")).not.toBeNull();
    expect(container.querySelector(".step-note b")).not.toBeNull();
    expect(fade).toHaveBeenLastCalledWith(null);
    expect(container.querySelector('[data-testid="step-position"]')?.textContent).toContain("2/13");
    expect(render).toHaveBeenCalledTimes(1);
    const library = container.querySelector<HTMLSelectElement>(".score-library select")!;
    library.value = Array.from(library.options).find(o => o.textContent?.includes("基本功练习"))!.value;
    act(() => { library.dispatchEvent(new Event("change", { bubbles: true })); });
    expect(container.querySelector<HTMLDialogElement>("dialog.study-dialog")?.open).toBe(true);
    await click("取消");
    expect(fetch).not.toHaveBeenCalledWith(expect.any(String), expect.objectContaining({ method: "PUT" }));
  });

  it("rejects other files before upload and opens a dropped MusicXML file through the normal upload path", async () => {
    const { container, render, fetch } = openStudio();
    const drop = (file: File) => act(async () => {
      const event = new Event("drop", { bubbles: true, cancelable: true });
      Object.defineProperty(event, "dataTransfer", { value: { files: [file] } });
      container.querySelector(".score-import")!.dispatchEvent(event);
      expect(event.defaultPrevented).toBe(true);
    });
    await drop(new File([""], "wrong.pdf"));
    expect(container.querySelector('[role="alert"]')?.textContent).toContain(".musicxml");
    expect(fetch).not.toHaveBeenCalledWith(expect.any(String), expect.objectContaining({ method: "PUT" }));
    expect(render).not.toHaveBeenCalled();

    const score = new File([exampleScores[0].xml], "melody.xml");
    await drop(score);
    expect(fetch).toHaveBeenCalledWith("/api/scores/melody.xml", { method: "PUT", body: score });
    expect(render.mock.calls[0][0]).toContain("<fingering");
    expect(container.querySelector('[role="alert"]')).toBeNull();
  });
});

describe("Slice 1: MarginRiskGutter & measure risk aggregation", () => {
  it("keeps measures with high notes and fingerings on the same rendered staff row", () => {
    const rows = groupMeasuresIntoSystems(3, [
      { measureIndex: 0, systemIndex: 0, top: 65, height: 152 },
      { measureIndex: 1, systemIndex: 0, top: 25, height: 176 },
      { measureIndex: 2, systemIndex: 1, top: 284, height: 148 },
    ]);
    expect(rows).toHaveLength(2);
    expect(rows[0]).toMatchObject({ measureIndices: [0, 1], top: 25, height: 192 });
  });

  it("renders per-measure amber/red risk bars by highest cue severity and triggers measure selection on click", () => {
    const slices: OnsetSlice[] = [
      makeSlice("s0", "RH", 0, 0, 60),
      makeSlice("s1", "RH", 1, 4, 64),
      makeSlice("s2", "LH", 1, 6, 40),
      makeSlice("s3", "RH", 2, 8, 72),
    ];

    const warnings: TransitionCue[] = [
      {
        sliceId: "s1",
        hand: "RH",
        measureIndex: 1,
        type: "wide-stretch",
        severity: "warn",
        cost: 0.9,
        label: "Wide stretch",
      },
      {
        sliceId: "s2",
        hand: "LH",
        measureIndex: 1,
        type: "unreachable-span",
        severity: "danger",
        cost: 2.5,
        label: "Unreachable span",
      },
      {
        sliceId: "s3",
        hand: "RH",
        measureIndex: 2,
        type: "position-shift",
        severity: "warn",
        cost: 6.2,
        label: "Fast position shift",
      },
    ];

    const summaries = buildMeasureRiskSummaries(3, slices, warnings);
    expect(summaries).toHaveLength(3);
    expect(summaries[0]).toMatchObject({
      measureIndex: 0,
      highestSeverity: "none",
      warningCount: 0,
      firstWarningSliceId: null,
      firstSliceId: "s0",
    });
    expect(summaries[1]).toMatchObject({
      measureIndex: 1,
      highestSeverity: "danger",
      warningCount: 2,
      firstWarningSliceId: "s2",
    });
    expect(summaries[2]).toMatchObject({
      measureIndex: 2,
      highestSeverity: "warn",
      warningCount: 1,
      firstWarningSliceId: "s3",
    });

    const onSelectMeasure = vi.fn();
    const container = mount(
      createElement(MarginRiskGutter, {
        measures: summaries,
        selectedMeasureIndex: 2,
        onSelectMeasure,
      })
    );

    const bars = Array.from(container.querySelectorAll<HTMLButtonElement>("[data-measure-index]"));
    expect(bars).toHaveLength(3);
    expect(bars[0].dataset.severity).toBe("none");
    expect(bars[1].dataset.severity).toBe("danger");
    expect(bars[1].className).toContain("bg-red");
    expect(bars[2].dataset.severity).toBe("warn");
    expect(bars[2].className).toContain("bg-amber");
    expect(bars[2].getAttribute("aria-pressed")).toBe("true");

    act(() => {
      bars[1].click();
    });
    expect(onSelectMeasure).toHaveBeenCalledTimes(1);
    expect(onSelectMeasure).toHaveBeenCalledWith(1);
  });
});

describe("Slice 2: Warning sorting for compact chronological navigation", () => {
  it("lists warn/danger cues ordered chronologically by measure and onset for < > stepping", () => {
    const slices: OnsetSlice[] = [
      makeSlice("s-lh-early", "LH", 0, 2, 43, 5),
      makeSlice("s-rh-m1", "RH", 0, 4, 76),
      makeSlice("s-rh-m2", "RH", 1, 8, 84),
      makeSlice("s-lh-m2", "LH", 1, 10, 40),
    ];

    const cues: TransitionCue[] = [
      {
        sliceId: "s-rh-m2",
        hand: "RH",
        measureIndex: 1,
        type: "position-shift",
        severity: "warn",
        cost: 7.4,
        label: "Fast position shift",
      },
      {
        sliceId: "s-rh-m1",
        hand: "RH",
        measureIndex: 0,
        type: "wide-stretch",
        severity: "warn",
        cost: 0.92,
        label: "Wide stretch",
      },
      {
        sliceId: "s-lh-early",
        hand: "LH",
        measureIndex: 0,
        type: "anchor-conflict",
        severity: "danger",
        cost: 100,
        label: "Anchor conflict",
      },
      {
        sliceId: "s-lh-m2",
        hand: "LH",
        measureIndex: 1,
        type: "unreachable-span",
        severity: "danger",
        cost: 3.1,
        label: "Unreachable span",
      },
      {
        sliceId: "s-rh-m1",
        hand: "RH",
        measureIndex: 0,
        type: "thumb-under",
        severity: "info",
        cost: 1.5,
        label: "Thumb-under (2→1)",
      },
    ];

    const sorted = sortWarningsForNavigation(cues, slices);
    expect(sorted).toHaveLength(4);
    expect(sorted.map((el) => el.sliceId)).toEqual([
      "s-lh-early", // m.1 tick 2
      "s-rh-m1",    // m.1 tick 4
      "s-rh-m2",    // m.2 tick 8
      "s-lh-m2",    // m.2 tick 10
    ]);
  });
});

describe("Slice 3: ScoreViewer OSMD/scroll seam, anchor indicators & active measure highlight", () => {
  it("renders MarginRiskGutter + anchor indicators and highlights/scrolls on measure selection via OSMD seam", async () => {
    const highlightMeasure = vi.fn();
    const markAnchoredNotes = vi.fn();
    const scrollToMeasure = vi.fn();
    const dispose = vi.fn();

    const fakeRenderer: ScoreRendererHandle = {
      render: vi.fn(async () => ({
        measureCount: 2,
        measureGeometry: [
          { measureIndex: 0, top: 10, height: 120 },
          { measureIndex: 1, top: 140, height: 120 },
        ],
      })),
      highlightMeasure,
      markAnchoredNotes,
      scrollToMeasure,
      dispose,
    };

    const slices: OnsetSlice[] = [
      makeSlice("s0", "RH", 0, 0, 60, 1),
      makeSlice("s1", "RH", 1, 4, 76),
    ];
    const warnings: TransitionCue[] = [
      {
        sliceId: "s1",
        hand: "RH",
        measureIndex: 1,
        type: "wide-stretch",
        severity: "warn",
        cost: 0.9,
        label: "Wide stretch",
      },
    ];
    const measureRisks = buildMeasureRiskSummaries(2, slices, warnings);
    const anchoredNotes: AnchorMarkerInfo[] = [
      {
        noteUid: "n-s0",
        measureIndex: 0,
        midi: 60,
        hand: "RH",
        finger: 1,
        isConflict: false,
      },
    ];
    const onSelectMeasure = vi.fn();

    mountedContainer = document.createElement("div");
    document.body.appendChild(mountedContainer);
    mountedRoot = createRoot(mountedContainer);

    await act(async () => {
      mountedRoot!.render(
        createElement(ScoreViewer, {
          xmlString: "<score-partwise/>",
          measureRisks,
          anchoredNotes,
          selectedMeasureIndex: 1,
          selectedSliceId: "s1",
          onSelectMeasure,
          rendererFactory: () => fakeRenderer,
        })
      );
      await Promise.resolve();
    });

    expect(fakeRenderer.render).toHaveBeenCalledWith("<score-partwise/>", {
      layoutMode: "page",
      zoom: 0.85,
    });
    expect(markAnchoredNotes).toHaveBeenCalledWith(anchoredNotes);
    expect(highlightMeasure).toHaveBeenCalledWith(1);
    expect(scrollToMeasure).toHaveBeenCalledWith(1, expect.any(HTMLElement));

    const anchorStrip = mountedContainer.querySelector('[data-testid="anchor-indicators"]');
    expect(anchorStrip).not.toBeNull();
    expect(anchorStrip!.textContent).toContain("第1小节");
    expect(anchorStrip!.textContent).toContain("1");

    const viewer = mountedContainer.querySelector('[data-testid="score-viewer"]') as HTMLElement;
    expect(viewer.dataset.layoutMode).toBe("page");
    expect(viewer.dataset.activeMeasure).toBe("1");
    expect(viewer.dataset.selectedSlice).toBe("s1");

    const gutter = mountedContainer.querySelector('[data-testid="margin-risk-gutter"]') as HTMLElement;
    expect(gutter.dataset.orientation).toBe("vertical");

    const gutterBar0 = mountedContainer.querySelector('[data-measure-index="0"]') as HTMLButtonElement;
    act(() => {
      gutterBar0.click();
    });
    expect(onSelectMeasure).toHaveBeenCalledWith(0);
  });
});

describe("Slice 4: Top-Bottom Split Studio layout & warning/gutter interaction seam", () => {
  it("renders top scrolling score, bottom 88-key piano, horizontal risk bar, and syncs < > warning & gutter clicks", async () => {
    const inProcessWorkerFactory = (): WorkerLike => {
      const worker: WorkerLike = {
        onmessage: null,
        onerror: null,
        postMessage(msg: unknown) {
          const req = msg as WorkerRequest;
          queueMicrotask(() => {
            const result = solveFingering(req.onsetSlices, req.profile, {
              ignoreExistingFingerings: req.ignoreExistingFingerings,
            });
            const resp: WorkerResponse = { requestId: req.requestId, ok: true, result };
            worker.onmessage?.({ data: resp } as MessageEvent<WorkerResponse>);
          });
        },
        terminate() {},
      };
      return worker;
    };

    const highlightMeasure = vi.fn();
    const markAnchoredNotes = vi.fn();
    const scrollToMeasure = vi.fn();
    const rendererSpy: ScoreRendererHandle = {
      render: vi.fn(async () => ({
        measureCount: 3,
        measureGeometry: [
          { measureIndex: 0, top: 0, height: 100, left: 0, width: 120 },
          { measureIndex: 1, top: 0, height: 100, left: 120, width: 120 },
          { measureIndex: 2, top: 0, height: 100, left: 240, width: 120 },
        ],
      })),
      highlightMeasure,
      markAnchoredNotes,
      scrollToMeasure,
      dispose: vi.fn(),
    };

    mountedContainer = document.createElement("div");
    document.body.appendChild(mountedContainer);
    mountedRoot = createRoot(mountedContainer);

    await act(async () => {
      mountedRoot!.render(
        createElement(App, {
          solverClientFactory: () => createSolverClient(inProcessWorkerFactory),
          scoreRendererFactory: () => rendererSpy,
        })
      );
    });

    expect(mountedContainer.querySelector('[data-testid="top-score-pane"]')).not.toBeNull();
    expect(mountedContainer.querySelector('[data-testid="bottom-piano-pane"]')).not.toBeNull();
    expect(mountedContainer.querySelector('[data-testid="unified-piano-88"]')).not.toBeNull();
    expect(mountedContainer.querySelector('[data-testid="score-viewer"]')).not.toBeNull();
    expect(mountedContainer.querySelector('[data-testid="inspector-panel"]')).toBeNull();

    const multiMeasureXml = `<?xml version="1.0" encoding="UTF-8"?>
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
      <note>
        <pitch><step>E</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><staff>1</staff>
        <notations><technical><fingering placement="above">2</fingering></technical></notations>
      </note>
      <backup><duration>1</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>1</duration><voice>2</voice><staff>2</staff></note>
    </measure>
    <measure number="2">
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><staff>1</staff></note>
      <note><chord/><pitch><step>D</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>1</duration></backup>
      <note><pitch><step>G</step><octave>2</octave></pitch><duration>1</duration><voice>2</voice><staff>2</staff></note>
    </measure>
    <measure number="3">
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>1</duration></backup>
      <note><pitch><step>C</step><octave>2</octave></pitch><duration>1</duration><voice>2</voice><staff>2</staff></note>
      <note><chord/><pitch><step>E</step><octave>3</octave></pitch><duration>1</duration><voice>2</voice><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>`;

    const fileInput = mountedContainer.querySelector('input[type="file"]') as HTMLInputElement;
    const fakeFile = {
      name: "studio-test.musicxml",
      text: async () => multiMeasureXml,
      arrayBuffer: async () => new TextEncoder().encode(multiMeasureXml).buffer,
    };
    Object.defineProperty(fileInput, "files", { value: [fakeFile], configurable: true });

    await act(async () => {
      fileInput.dispatchEvent(new Event("change", { bubbles: true }));
      await new Promise((r) => setTimeout(r, 20));
    });

    // Anchor indicator displayed for m.1 E4 finger 2
    const anchorIndicators = mountedContainer.querySelector('[data-testid="anchor-indicators"]');
    expect(anchorIndicators).not.toBeNull();
    expect(anchorIndicators!.textContent).toContain("第1小节 E4 (右手): 2");
    expect(markAnchoredNotes).toHaveBeenCalledWith([
      expect.objectContaining({ measureIndex: 0, midi: 64, hand: "RH", finger: 2 }),
    ]);

    // Page mode: vertical MarginRiskGutter aggregates the 1 system row; measure-ruler shows 1 system pill with 3 measure cells
    const systemGutterBars = Array.from(
      mountedContainer.querySelectorAll<HTMLButtonElement>("[data-testid='margin-risk-gutter'] [data-system-index]")
    );
    expect(systemGutterBars).toHaveLength(1);
    expect(systemGutterBars[0].dataset.severity).toBe("danger");

    const rulerItems = Array.from(
      mountedContainer.querySelectorAll<HTMLButtonElement>("[data-testid='measure-ruler'] [data-testid^='measure-ruler-item-']")
    );
    expect(rulerItems).toHaveLength(3);
    expect(rulerItems[0].dataset.severity).toBe("none");
    expect(["warn", "danger"]).toContain(rulerItems[1].dataset.severity);
    expect(rulerItems[2].dataset.severity).toBe("danger");

    // Step Prev warning from -1 wraps to last warning (m.3)
    const prevWarnBtn = mountedContainer.querySelector('[data-testid="warning-prev-btn"]') as HTMLButtonElement;
    await act(async () => {
      prevWarnBtn.click();
      await Promise.resolve();
    });

    const viewer = mountedContainer.querySelector('[data-testid="score-viewer"]') as HTMLElement;
    expect(viewer.dataset.activeMeasure).toBe("2");
    expect(systemGutterBars[0].getAttribute("aria-pressed")).toBe("true");
    expect(highlightMeasure).toHaveBeenLastCalledWith(2);
    expect(scrollToMeasure).toHaveBeenLastCalledWith(2, expect.any(HTMLElement));
    expect(mountedContainer.querySelector('[data-testid="active-warning-label"]')?.textContent).toContain("第3小节");
    expect(mountedContainer.querySelector('[data-testid="piano-slice-summary"]')?.textContent).toContain("第3小节");

    // Click ruler item for m.2 -> selects slice in m.2 and scrolls
    await act(async () => {
      rulerItems[1].click();
      await Promise.resolve();
    });
    expect(viewer.dataset.activeMeasure).toBe("1");
    expect(highlightMeasure).toHaveBeenLastCalledWith(1);
    expect(scrollToMeasure).toHaveBeenLastCalledWith(1, expect.any(HTMLElement));

    // Toggle layout mode to Horizontal -> re-renders with layoutMode: "horizontal" and horizontal 3-bar gutter, then back to Multi-line Page
    const horizontalBtn = mountedContainer.querySelector('[data-testid="layout-horizontal-btn"]') as HTMLButtonElement;
    await act(async () => {
      horizontalBtn.click();
      await Promise.resolve();
    });
    expect(viewer.dataset.layoutMode).toBe("horizontal");
    expect(rendererSpy.render).toHaveBeenLastCalledWith(
      expect.any(String),
      { layoutMode: "horizontal", zoom: 0.85 }
    );
    const horizontalGutterBars = Array.from(
      mountedContainer.querySelectorAll<HTMLButtonElement>("[data-testid='margin-risk-gutter'] [data-measure-index]")
    );
    expect(horizontalGutterBars).toHaveLength(3);
    expect(horizontalGutterBars[1].getAttribute("aria-pressed")).toBe("true");

    const pageBtn = mountedContainer.querySelector('[data-testid="layout-page-btn"]') as HTMLButtonElement;
    await act(async () => {
      pageBtn.click();
      await Promise.resolve();
    });
    expect(viewer.dataset.layoutMode).toBe("page");
    expect(rendererSpy.render).toHaveBeenLastCalledWith(
      expect.any(String),
      { layoutMode: "page", zoom: 0.85 }
    );

    // Zoom controls in ScoreViewer update zoom level and re-render
    const zoomOutBtn = mountedContainer.querySelector('[data-testid="score-zoom-out-btn"]') as HTMLButtonElement;
    const zoomLabel = mountedContainer.querySelector('[data-testid="score-zoom-label"]') as HTMLElement;
    expect(zoomLabel.textContent).toBe("85%");
    await act(async () => {
      zoomOutBtn.click();
      await Promise.resolve();
    });
    expect(zoomLabel.textContent).toBe("75%");
    expect(rendererSpy.render).toHaveBeenLastCalledWith(
      expect.any(String),
      { layoutMode: "page", zoom: 0.75 }
    );

    // Piano SVG shows target-only fallback by default and supports zoom & overhead toggles
    const pianoSvg = mountedContainer.querySelector('[data-testid="unified-piano-88"] svg') as SVGSVGElement;
    const hands = pianoSvg.querySelector('[data-layer="hand-posture-simulation"]')!;
    expect(hands.getAttribute("opacity")).toBe("0.46");
    expect(hands.getAttribute("data-simulation-status")).toBe("unavailable");
    expect(hands.getAttribute("pointer-events")).toBe("none");
    expect(hands.querySelector('[data-layer="finger-labels"]')).toBeNull();
    expect(mountedContainer.querySelector('[data-layer="finger-labels"]')).not.toBeNull();
    expect(mountedContainer.querySelector(".keyboard-toolbar")?.textContent).not.toContain("自然肤色");
    const zoom = mountedContainer.querySelector('[data-testid="piano-zoom"]') as HTMLButtonElement;
    await act(async () => { zoom.click(); });
    expect(zoom.getAttribute("aria-pressed")).toBe("true");
    expect(hands.getAttribute("opacity")).toBe("0.46");
    await act(async () => { zoom.click(); });
    expect(pianoSvg.getAttribute("viewBox")).toBe("0 -16 1248 260");
    expect(mountedContainer.querySelector('[data-testid="top-status-warning-bar"]')).not.toBeNull();
    expect(mountedContainer.querySelector('[data-testid="overhead-lane-RH"]')).toBeNull();

    const settingsBtn = mountedContainer.querySelector('[data-testid="practice-settings-btn"]') as HTMLButtonElement;
    await act(async () => {
      settingsBtn.click();
    });
    const statusToggle = mountedContainer.querySelector('[data-testid="show-status-bar-toggle"]') as HTMLInputElement;
    const overheadToggle = mountedContainer.querySelector('[data-testid="show-piano-overhead-toggle"]') as HTMLInputElement;
    const fullPalmToggle = mountedContainer.querySelector('[data-testid="show-full-palm-toggle"]') as HTMLInputElement;
    expect(statusToggle.checked).toBe(true);
    expect(overheadToggle.checked).toBe(false);
    expect(fullPalmToggle.checked).toBe(true);
    expect(mountedContainer.querySelector('[data-layer="hand-posture-simulation"]')).not.toBeNull();

    await act(async () => {
      statusToggle.click();
      overheadToggle.click();
      fullPalmToggle.click();
    });
    expect(mountedContainer.querySelector('[data-testid="top-status-warning-bar"]')).toBeNull();
    expect(mountedContainer.querySelector('[data-testid="overhead-lane-RH"]')).not.toBeNull();
    expect(mountedContainer.querySelector('[data-testid="overhead-lane-LH"]')).not.toBeNull();
    expect(mountedContainer.querySelector('[data-layer="hand-posture-simulation"]')).not.toBeNull();
    expect(pianoSvg.getAttribute("viewBox")).toBe("0 -62 1248 226");

    const studio = mountedContainer;
    const control = (id: string) => studio.querySelector<HTMLElement>(`[data-testid="${id}"]`)!;
    const tap = async (id: string) => act(async () => { control(id).click(); });
    await tap("show-status-bar-toggle");
    await tap("practice-settings-close-btn");
    await tap("waiting-mode-toggle-btn");
    await tap("audio-play-btn");
    await tap("slice-prev-btn");
    expect(control("step-current").textContent).toContain("E4");
    // Jumping to a warning must move the practice cursor as well as the measure highlight.
    await tap("warning-next-btn");
    expect(control("step-position").textContent).toContain("第2小节");
    expect(control("step-current").textContent).toContain("D5");
    expect(control("active-warning-label").textContent).toContain("右手");
    await tap("step-loop");
    await tap("warning-next-btn");
    expect(control("step-position").textContent).toContain("第2小节");
    expect(control("active-warning-label").textContent).toContain("第2小节");
    await tap("practice-mode-lh-only");
    expect(control("warning-next-btn")).toBeNull();
  });

  it("aggregates vertical MarginRiskGutter by system row when measureGeometry is provided and renders system pills in TransportPracticeBar", () => {
    const slices: OnsetSlice[] = [
      makeSlice("s0", "RH", 0, 0, 60, 1),
      makeSlice("s1", "RH", 1, 4, 62),
      makeSlice("s2", "RH", 2, 8, 64),
      makeSlice("s3", "RH", 3, 12, 65),
    ];
    const warnings: TransitionCue[] = [
      {
        sliceId: "s1",
        hand: "RH",
        measureIndex: 1,
        type: "unreachable-span",
        severity: "danger",
        cost: 5,
        label: "Danger in m2",
      },
      {
        sliceId: "s2",
        hand: "RH",
        measureIndex: 2,
        type: "wide-stretch",
        severity: "warn",
        cost: 2,
        label: "Warn in m3",
      },
    ];
    const summaries = buildMeasureRiskSummaries(4, slices, warnings);
    const geometry = [
      { measureIndex: 0, top: 10, height: 110, left: 10, width: 100 },
      { measureIndex: 1, top: 12, height: 110, left: 110, width: 100 },
      { measureIndex: 2, top: 140, height: 110, left: 10, width: 100 },
      { measureIndex: 3, top: 142, height: 110, left: 110, width: 100 },
    ];
    const onSelectMeasure = vi.fn();

    const gutterRoot = mount(
      createElement(MarginRiskGutter, {
        measures: summaries,
        measureGeometry: geometry,
        selectedMeasureIndex: 3,
        onSelectMeasure,
      })
    );

    const sysButtons = Array.from(gutterRoot.querySelectorAll<HTMLButtonElement>("[data-system-index]"));
    expect(sysButtons).toHaveLength(2);
    expect(sysButtons[0].dataset.severity).toBe("danger");
    expect(sysButtons[0].style.height).toBe("110px");
    expect(sysButtons[1].dataset.severity).toBe("warn");
    expect(sysButtons[1].getAttribute("aria-pressed")).toBe("true");

    act(() => {
      sysButtons[0].click();
    });
    expect(onSelectMeasure).toHaveBeenCalledWith(1); // jumps to first danger measure in row 1
  });
});
