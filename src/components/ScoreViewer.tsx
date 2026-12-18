import { useEffect, useMemo, useRef, useState, type MouseEvent as ReactMouseEvent } from "react";
import type { Cursor, OpenSheetMusicDisplay } from "opensheetmusicdisplay";
import type {
  CursorSyncTarget,
  PlaybackClockAnchor,
  PlaybackFrame,
  PlaybackFrameChannel,
} from "../audio/playbackEngine";
import type { MetronomeBeatEvent } from "../audio/metronome";
import type { Finger, Hand, NoteEvent, PracticeStep, ScoreCoord, ScoreDocument } from "../domain/types";
import type {
  EhsActiveLookaheadPreset,
  EhsController,
  EhsFrameSnapshot,
  EhsGhostOpacity,
} from "../guided/ehsController";
import {
  createEhsOsmdOverlayApplier,
  extractEhsOsmdGeometry,
  type EhsExtractedGeometry,
  type EhsVisualInspection,
} from "./ehsOsmdOverlay";
import type {
  ChunkJunction,
  MotorChunk,
  PassageInstance,
  PerformanceCue,
  PerformanceCueKind,
  PerformanceCueOverrideEntry,
  VariantDiffCoord,
} from "../chunking/types";
import type { NoteDiffEntry } from "../store/useStudioStore";
import { StudioIcon } from "./StudioIcon";
import { midiToPitchLabel } from "../solver/keyboard";
import { ChunkCueEditorTrigger, VariantDiffBanner } from "./ChunkCueEditorStrip";
import {
  MarginRiskGutter,
  type MeasureGeometry,
  type MeasureRiskSummary,
} from "./MarginRiskGutter";
import type { PopoverAnchorRect } from "./NoteAnchorPopover";

export type ScoreLayoutMode = "horizontal" | "page";
export type ReadingMode = "normal" | "focused" | "unmarked";

export interface AnchorMarkerInfo {
  noteUid: string;
  measureIndex: number;
  midi: number;
  staff?: number;
  onsetTick?: number;
  hand: Hand;
  finger: Finger;
  isConflict: boolean;
}

export interface OsmdNoteHit {
  measureIndex: number;
  midi: number;
  staffId?: number;
  beatOffsetInMeasure?: number;
  measureDurationWholeNotes?: number;
  isTieContinuation?: boolean;
  isGrace?: boolean;
}

export interface AbLoopHighlightRange {
  startMeasureIndex: number;
  endMeasureIndex: number;
}

export interface ChunkSpotlightRange {
  chunkId: string;
  startMeasureIndex: number;
  endMeasureIndex: number;
}

export interface FadingScaffoldingVisual {
  level: 0 | 1 | 2 | 3;
  peekActive: boolean;
  preservedNoteUids: readonly string[];
  preservedMeasureIndices: readonly number[];
}

const unmarkedScore: FadingScaffoldingVisual = {
  level: 3, peekActive: false, preservedNoteUids: [], preservedMeasureIndices: [],
};

export type { EhsVisualInspection } from "./ehsOsmdOverlay";

export interface EhsScoreViewerRuntime {
  enabled: boolean;
  preset: EhsActiveLookaheadPreset;
  ghostOpacity: EhsGhostOpacity;
  autoStallFlashEnabled: boolean;
  scaffoldingLevel: 0 | 1 | 2 | 3;
  manualPeekActive: boolean;
  peekActiveRef?: { current: boolean };
  controller: EhsController;
  practiceSteps: PracticeStep[];
  speedMultiplier: number;
  isPlaying: boolean;
  clockAnchorRef: { current: PlaybackClockAnchor | null };
  playbackFrameRef: { current: PlaybackFrame | null };
  activeMetronomeBeatRef: { current: MetronomeBeatEvent | null };
  nowMs: () => number;
  requestAnimationFrame?: (cb: FrameRequestCallback) => number;
  cancelAnimationFrame?: (id: number) => void;
}

export type AbPickStep = "idle" | "start" | "end";

export interface ScoreRendererHandle {
  render(
    xmlString: string,
    options?: { layoutMode?: ScoreLayoutMode; zoom?: number }
  ): Promise<{
    measureCount: number;
    measureGeometry: MeasureGeometry[];
  }>;
  reflow?(): MeasureGeometry[];
  setNoteEvents?(noteEvents: NoteEvent[]): void;
  setScoreDoc?(scoreDoc: ScoreDocument | null): void;
  setFadingScaffoldingVisual?(visual: FadingScaffoldingVisual | null): void;
  applyEhsFrame?(
    snapshot: EhsFrameSnapshot | null,
    options?: { layoutMode?: ScoreLayoutMode; scrollContainer?: HTMLElement | null }
  ): EhsVisualInspection;
  getEhsInspection?(): EhsVisualInspection | null;
  highlightMeasure(measureIndex: number | null): void;
  highlightAbLoop?(range: AbLoopHighlightRange | null): void;
  highlightSpotlightRange?(range: ChunkSpotlightRange | null): void;
  markAnchoredNotes(anchors: AnchorMarkerInfo[]): void;
  markDiffNotes?(diffs: NoteDiffEntry[]): void;
  highlightVariantDiffs?(diffs: VariantDiffCoord[] | null): void;
  highlightSelectedNote?(note: NoteEvent | null): void;
  markPracticeNotes?(notes?: NoteEvent[], hits?: ReadonlySet<number>): void;
  hitTestNoteAtClientPoint?(clientX: number, clientY: number): OsmdNoteHit | null;
  hitTestMeasureAtClientPoint?(clientX: number, clientY: number): number | null;
  getCursorOffsetX?(): number | null;
  getCursorElement?(): HTMLElement | null;
  getSelectedNoteRect?(): PopoverAnchorRect | null;
  scrollToMeasure(measureIndex: number, scrollContainer: HTMLElement | null): void;
  syncCursor?: (target: CursorSyncTarget | null) => void;
  dispose(): void;
}

export type ScoreRendererFactory = (container: HTMLElement) => ScoreRendererHandle;

function cursorMatchesTargetMidis(cursor: Cursor, targetMidis: number[]): boolean {
  if (targetMidis.length === 0) return true;
  const notes = cursor.NotesUnderCursor?.() ?? [];
  if (notes.length === 0) return false;
  const targetSet = new Set(targetMidis);
  for (const n of notes) {
    const pitch = n?.Pitch;
    if (!pitch) continue;
    const midi = pitch.getHalfTone() + 12;
    if (targetSet.has(midi)) return true;
  }
  return false;
}

/**
 * Maps an OSMD graphical note hit onto the exact domain NoteEvent by
 * measureIndex, MIDI pitch, tie/grace state, staff, and written beat.
 */
export function matchHitToNoteEvent(
  hit: OsmdNoteHit,
  noteEvents: NoteEvent[]
): NoteEvent | null {
  let candidates = noteEvents.filter(
    (n) => n.measureIndex === hit.measureIndex && n.midi === hit.midi
  );
  if (candidates.length === 0) return null;

  if (hit.isTieContinuation !== undefined) {
    const tieMatched = candidates.filter((n) => n.isTieStop === hit.isTieContinuation);
    if (tieMatched.length > 0) candidates = tieMatched;
  }

  if (hit.staffId !== undefined) {
    const staffMatched = candidates.filter((n) => n.staff === hit.staffId);
    if (staffMatched.length > 0) candidates = staffMatched;
  }

  if (hit.isGrace !== undefined) {
    const graceMatched = candidates.filter((n) => n.isGrace === hit.isGrace);
    if (graceMatched.length > 0) candidates = graceMatched;
  }

  if (candidates.length === 1 || hit.beatOffsetInMeasure === undefined) {
    return candidates[0];
  }

  // OSMD counts whole notes from the barline. A rest before the first note
  // never moves that origin. ScoreCoord measures the same offset in quarters.
  const beat = hit.beatOffsetInMeasure * 4;
  if (candidates.every(n => n.scoreCoord)) {
    const distance = ({ beatNum, beatDen }: ScoreCoord) => Math.abs(beatNum / beatDen - beat);
    return candidates.reduce((best, n) =>
      distance(n.scoreCoord!) < distance(best.scoreCoord!) ? n : best
    );
  }

  // Legacy documents without coordinates only provide a span of sounding ticks.
  const measureEvents = noteEvents.filter((n) => n.measureIndex === hit.measureIndex);
  const minTick = measureEvents.reduce((min, n) => Math.min(min, n.onsetTick), Infinity);
  const maxEndTick = measureEvents.reduce(
    (max, n) => Math.max(max, n.onsetTick + Math.max(1, n.durationTick)),
    minTick + 1
  );
  const measureTickSpan = Math.max(1, maxEndTick - minTick);
  const hitRatio =
    hit.measureDurationWholeNotes && hit.measureDurationWholeNotes > 0
      ? hit.beatOffsetInMeasure / hit.measureDurationWholeNotes
      : hit.beatOffsetInMeasure;

  let best = candidates[0];
  let bestDelta = Infinity;
  for (const cand of candidates) {
    const candRatio = (cand.onsetTick - minTick) / measureTickSpan;
    const delta = Math.abs(candRatio - hitRatio);
    if (delta < bestDelta) {
      bestDelta = delta;
      best = cand;
    }
  }
  return best;
}

export interface MatchableScoreItem {
  noteUid: string;
  measureIndex: number;
  midi: number;
  staff?: number;
  onsetTick?: number;
  isTieStop?: boolean;
}

interface IndexedFingeringNode {
  element: HTMLElement | SVGElement;
  noteUid: string | null;
  measureIndex: number | null;
}

interface GraphicalNoteEntry {
  midi: number;
  staff: number | undefined;
  timestamp: number;
  isTieContinuation: boolean;
  noteSvg: SVGGElement;
  headIndex: number;
  sourceNote: unknown;
  order: number;
}

function isSourceNoteTieContinuation(src: unknown): boolean {
  if (!src || typeof src !== "object") return false;
  const s = src as {
    NoteTies?: Array<{ StartNote?: unknown }>;
    NoteTie?: { StartNote?: unknown };
  };
  return Boolean(
    s.NoteTies?.some((t) => t.StartNote !== src) ||
      (s.NoteTie && s.NoteTie.StartNote !== src)
  );
}

function extractGraphicalNoteStaff(src: unknown, gm: unknown): number | undefined {
  const s = src as
    | {
        ParentStaff?: { Id?: number };
        ParentStaffEntry?: { ParentStaff?: { IdInMusicSystem?: number; Id?: number } };
        ParentVoiceEntry?: { ParentStaff?: { id?: number; Id?: number } };
      }
    | undefined;
  const m = gm as { ParentStaff?: { Id?: number } } | undefined;
  return (
    s?.ParentStaffEntry?.ParentStaff?.IdInMusicSystem ??
    s?.ParentVoiceEntry?.ParentStaff?.id ??
    s?.ParentStaff?.Id ??
    s?.ParentStaffEntry?.ParentStaff?.Id ??
    s?.ParentVoiceEntry?.ParentStaff?.Id ??
    m?.ParentStaff?.Id
  );
}

function collectMeasureGraphicalNotes(row: unknown[]): GraphicalNoteEntry[] {
  const entries: GraphicalNoteEntry[] = [];
  let order = 0;

  for (const gm of row) {
    const gmObj = gm as { staffEntries?: unknown[] } | undefined;
    for (const staffEntry of gmObj?.staffEntries ?? []) {
      const seObj = staffEntry as {
        relInMeasureTimestamp?: { RealValue?: number };
        graphicalVoiceEntries?: unknown[];
      };
      for (const gve of seObj?.graphicalVoiceEntries ?? []) {
        const gveObj = gve as { notes?: unknown[] };
        for (const gNote of gveObj?.notes ?? []) {
          const gn = gNote as {
            sourceNote?: {
              Pitch?: { getHalfTone?: () => number };
              isRest?: () => boolean;
              ParentStaffEntry?: { Timestamp?: { RealValue?: number } };
            };
            getSVGGElement?: () => SVGGElement | undefined;
            vfnoteIndex?: number;
          };
          const src = gn?.sourceNote;
          if (!src || src.isRest?.() || !src.Pitch?.getHalfTone) continue;
          const noteSvg = gn.getSVGGElement?.();
          if (!noteSvg) continue;

          const timestamp =
            seObj.relInMeasureTimestamp?.RealValue ??
            src.ParentStaffEntry?.Timestamp?.RealValue ??
            order;

          entries.push({
            midi: src.Pitch.getHalfTone() + 12,
            staff: extractGraphicalNoteStaff(src, gm),
            timestamp,
            isTieContinuation: isSourceNoteTieContinuation(src),
            noteSvg,
            headIndex: gn.vfnoteIndex ?? 0,
            sourceNote: src,
            order: order++,
          });
        }
      }
    }
  }

  entries.sort(
    (a, b) =>
      a.timestamp - b.timestamp ||
      (a.staff ?? 0) - (b.staff ?? 0) ||
      a.midi - b.midi ||
      a.order - b.order
  );
  return entries;
}

function pickBestGraphicalEntryIndex(
  entries: GraphicalNoteEntry[],
  used: Set<number>,
  midi: number,
  targetStaff: number | undefined,
  targetTieStop: boolean | undefined,
  includeTieStops: boolean
): number {
  const pool: number[] = [];
  for (let i = 0; i < entries.length; i++) {
    if (used.has(i)) continue;
    const entry = entries[i];
    if (!includeTieStops && entry.isTieContinuation) continue;
    if (entry.midi === midi) {
      pool.push(i);
    }
  }
  if (pool.length === 0) return -1;

  let narrowed = pool;
  if (targetTieStop !== undefined) {
    const tieFiltered = narrowed.filter((idx) => entries[idx].isTieContinuation === targetTieStop);
    if (tieFiltered.length > 0) narrowed = tieFiltered;
  }
  if (targetStaff !== undefined) {
    const staffFiltered = narrowed.filter((idx) => entries[idx].staff === targetStaff);
    if (staffFiltered.length > 0) narrowed = staffFiltered;
  }

  return narrowed[0];
}

export interface MatchMeasureNotesCache {
  noteByUid: Map<string, NoteEvent>;
  eventsByMeasure: Map<number, NoteEvent[]>;
  graphicalByMeasure: Map<number, GraphicalNoteEntry[]>;
}

/**
 * Matches score items (anchors, diffs, or selected note) to exact OSMD SVG noteheads
 * using measureIndex, midi, staff, TieContinuation exclusion, and chronological onset ordering.
 */
export function matchMeasureGraphicalNotes<T extends MatchableScoreItem>(
  measureList: unknown[][] | undefined,
  items: T[],
  noteEvents: NoteEvent[],
  includeTieStops: boolean,
  onMatch: (item: T, noteSvg: SVGGElement, headIndex: number) => void,
  cache?: MatchMeasureNotesCache
): void {
  if (!measureList || items.length === 0) return;

  let noteByUid: Map<string, NoteEvent>;
  let eventsByMeasure: Map<number, NoteEvent[]>;
  if (cache) {
    noteByUid = cache.noteByUid;
    eventsByMeasure = cache.eventsByMeasure;
  } else {
    noteByUid = new Map<string, NoteEvent>();
    eventsByMeasure = new Map<number, NoteEvent[]>();
    for (const ev of noteEvents) {
      noteByUid.set(ev.noteUid, ev);
      const list = eventsByMeasure.get(ev.measureIndex) ?? [];
      list.push(ev);
      eventsByMeasure.set(ev.measureIndex, list);
    }
  }

  const itemsByMeasure = new Map<number, T[]>();
  for (const item of items) {
    const list = itemsByMeasure.get(item.measureIndex) ?? [];
    list.push(item);
    itemsByMeasure.set(item.measureIndex, list);
  }

  for (const [mIdx, measureItems] of itemsByMeasure.entries()) {
    const row = measureList[mIdx];
    if (!row) continue;

    let gEntries = cache?.graphicalByMeasure.get(mIdx);
    if (!gEntries) {
      gEntries = collectMeasureGraphicalNotes(row);
      cache?.graphicalByMeasure.set(mIdx, gEntries);
    }
    if (gEntries.length === 0) continue;

    const used = new Set<number>();
    const pendingByUid = new Map<string, T>();
    for (const item of measureItems) {
      const refEvent = noteByUid.get(item.noteUid);
      const isTie = item.isTieStop ?? refEvent?.isTieStop ?? false;
      if (!includeTieStops && isTie) continue;
      pendingByUid.set(item.noteUid, item);
    }

    const measureEvents = eventsByMeasure.get(mIdx);
    if (measureEvents && measureEvents.length > 0) {
      for (const ev of measureEvents) {
        if (!includeTieStops && ev.isTieStop) continue;
        const idx = pickBestGraphicalEntryIndex(
          gEntries,
          used,
          ev.midi,
          ev.staff,
          ev.isTieStop,
          includeTieStops
        );
        if (idx === -1) continue;
        used.add(idx);

        const matchedItem = pendingByUid.get(ev.noteUid);
        if (matchedItem) {
          pendingByUid.delete(ev.noteUid);
          onMatch(matchedItem, gEntries[idx].noteSvg, gEntries[idx].headIndex);
        }
      }
    }

    if (pendingByUid.size > 0) {
      const remaining = Array.from(pendingByUid.values()).sort(
        (a, b) => (a.onsetTick ?? 0) - (b.onsetTick ?? 0) || a.midi - b.midi
      );
      for (const item of remaining) {
        const refEvent = noteByUid.get(item.noteUid);
        const idx = pickBestGraphicalEntryIndex(
          gEntries,
          used,
          item.midi,
          item.staff ?? refEvent?.staff,
          item.isTieStop ?? refEvent?.isTieStop ?? false,
          includeTieStops
        );
        if (idx === -1) continue;
        used.add(idx);
        onMatch(item, gEntries[idx].noteSvg, gEntries[idx].headIndex);
      }
    }
  }
}

/**
 * Default OpenSheetMusicDisplay renderer adapter for measure geometry,
 * SVG measure highlighting, anchor/diff/selection markers, click hit-testing, playback cursor sync, and scrolling.
 */
export function createOsmdScoreRenderer(container: HTMLElement): ScoreRendererHandle {
  let activeLayoutMode: ScoreLayoutMode = "page";
  let generation = 0;
  let library: typeof import("opensheetmusicdisplay");
  let osmd: OpenSheetMusicDisplay;
  const buildOsmd = (mode: ScoreLayoutMode) =>
    new library.OpenSheetMusicDisplay(container, {
      // ScoreViewer also refreshes the risk gutter, ruler and overlays after a reflow.
      autoResize: false,
      backend: "svg",
      drawFingerings: true,
      fingeringPosition: "aboveorbelow",
      followCursor: false, // OSMD scrollIntoView jitters on iPad; scrolling handled by ScoreViewer
      renderSingleHorizontalStaffline: mode === "horizontal",
      drawTitle: mode === "page",
      drawSubtitle: mode === "page",
      drawComposer: mode === "page",
      drawLyricist: mode === "page",
      drawCredits: mode === "page",
    });

  let lastCursorKey: CursorSyncTarget | null = null;
  let lastHighlightedMeasure: number | null | undefined = undefined;
  let lastSelectedNote: NoteEvent | null | undefined = undefined;
  let currentNoteEvents: NoteEvent[] = [];
  let noteLookupCache: MatchMeasureNotesCache = {
    noteByUid: new Map(),
    eventsByMeasure: new Map(),
    graphicalByMeasure: new Map(),
  };
  let bboxCache = new WeakMap<SVGGraphicsElement, DOMRect>();
  const trackedMarkers = new Map<
    string,
    { markers: Element[]; hosts: Array<{ el: Element; attr: string }> }
  >();
  let practiceNotes: NoteEvent[] | undefined;
  const practiceHeads = new Map<SVGGraphicsElement, number>();
  let currentScoreDoc: ScoreDocument | null = null;
  let cachedFingeringNodes: IndexedFingeringNode[] | null = null;
  let cachedEhsGeometry: EhsExtractedGeometry | null = null;
  const ehsApplier = createEhsOsmdOverlayApplier(container);

  const rebuildNoteEventMaps = (events: NoteEvent[]) => {
    const noteByUid = new Map<string, NoteEvent>();
    const eventsByMeasure = new Map<number, NoteEvent[]>();
    for (const ev of events) {
      noteByUid.set(ev.noteUid, ev);
      let list = eventsByMeasure.get(ev.measureIndex);
      if (!list) {
        list = [];
        eventsByMeasure.set(ev.measureIndex, list);
      }
      list.push(ev);
    }
    noteLookupCache = {
      noteByUid,
      eventsByMeasure,
      graphicalByMeasure: noteLookupCache.graphicalByMeasure,
    };
  };

  const getCachedBBox = (el: SVGGraphicsElement): DOMRect | null => {
    const cached = bboxCache.get(el);
    if (cached) return cached;
    if (typeof el.getBBox !== "function") return null;
    try {
      const box = el.getBBox();
      bboxCache.set(el, box);
      return box;
    } catch {
      return null;
    }
  };

  const trackMarker = (markerAttr: string, markerEl: Element) => {
    let bucket = trackedMarkers.get(markerAttr);
    if (!bucket) {
      bucket = { markers: [], hosts: [] };
      trackedMarkers.set(markerAttr, bucket);
    }
    bucket.markers.push(markerEl);
  };

  const trackHostAttr = (markerAttr: string, hostEl: Element, hostAttr: string) => {
    let bucket = trackedMarkers.get(markerAttr);
    if (!bucket) {
      bucket = { markers: [], hosts: [] };
      trackedMarkers.set(markerAttr, bucket);
    }
    bucket.hosts.push({ el: hostEl, attr: hostAttr });
  };

  const buildFingeringNodeIndex = (): IndexedFingeringNode[] => {
    const nodes: IndexedFingeringNode[] = [];
    const seen = new Set<Element>();
    const measureList = osmd.GraphicSheet?.MeasureList as unknown[][] | undefined;

    const eventsByMeasure = new Map<number, NoteEvent[]>();
    for (const ev of currentNoteEvents) {
      const list = eventsByMeasure.get(ev.measureIndex) ?? [];
      list.push(ev);
      eventsByMeasure.set(ev.measureIndex, list);
    }

    if (measureList) {
      for (let m = 0; m < measureList.length; m++) {
        const row = measureList[m];
        if (!row) continue;

        const gEntries = collectMeasureGraphicalNotes(row);
        const measureEvents = eventsByMeasure.get(m) ?? [];
        const sourceNoteToUid = new Map<unknown, string>();
        const used = new Set<number>();

        for (const ev of measureEvents) {
          const idx = pickBestGraphicalEntryIndex(
            gEntries,
            used,
            ev.midi,
            ev.staff,
            ev.isTieStop,
            true,
          );
          if (idx === -1) continue;
          used.add(idx);
          sourceNoteToUid.set(gEntries[idx].sourceNote, ev.noteUid);
        }

        for (const gm of row) {
          const gmObj = gm as { staffEntries?: unknown[] } | undefined;
          for (const staffEntry of gmObj?.staffEntries ?? []) {
            const seObj = staffEntry as {
              FingeringEntries?: Array<{ SVGNode?: Node; sourceNote?: unknown }>;
              graphicalVoiceEntries?: Array<{
                notes?: Array<{
                  sourceNote?: unknown;
                  getModifierSVGs?: () => HTMLElement[];
                }>;
              }>;
            };
            for (const fEntry of seObj?.FingeringEntries ?? []) {
              const svgEl = fEntry?.SVGNode as unknown as HTMLElement | SVGElement | undefined;
              if (!svgEl || seen.has(svgEl)) continue;
              seen.add(svgEl);
              const uid =
                fEntry.sourceNote !== undefined
                  ? (sourceNoteToUid.get(fEntry.sourceNote) ?? null)
                  : null;
              nodes.push({ element: svgEl, noteUid: uid, measureIndex: m });
            }

            for (const gve of seObj?.graphicalVoiceEntries ?? []) {
              for (const gNote of gve?.notes ?? []) {
                let mods: HTMLElement[] = [];
                try {
                  mods = gNote.getModifierSVGs?.() ?? [];
                } catch {
                  mods = [];
                }
                for (const mod of mods) {
                  if (!mod || seen.has(mod)) continue;
                  const isFingeringMod =
                    mod.classList?.contains("osmd-fingering") ||
                    mod.classList?.contains("vf-fingering") ||
                    mod.getAttribute?.("data-osmd-fingering") === "true";
                  if (!isFingeringMod) continue;
                  seen.add(mod);
                  const uid =
                    gNote.sourceNote !== undefined
                      ? (sourceNoteToUid.get(gNote.sourceNote) ?? null)
                      : null;
                  nodes.push({ element: mod, noteUid: uid, measureIndex: m });
                }
              }
            }
          }
        }
      }
    }

    container
      .querySelectorAll<SVGElement | HTMLElement>(".osmd-fingering, [data-osmd-fingering='true']")
      .forEach((el) => {
        if (seen.has(el)) return;
        seen.add(el);
        const measureAttr = el.closest?.("[data-measure-index]")?.getAttribute("data-measure-index");
        const parsedMeasure =
          measureAttr !== null && measureAttr !== undefined && measureAttr !== ""
            ? Number(measureAttr)
            : NaN;
        nodes.push({
          element: el,
          noteUid: null,
          measureIndex: Number.isInteger(parsedMeasure) ? parsedMeasure : null,
        });
      });

    return nodes;
  };

  const getMeasureSvgElements = (measureIndex: number): SVGGElement[] => {
    const row = osmd.GraphicSheet?.MeasureList?.[measureIndex];
    if (!row) return [];
    const elements: SVGGElement[] = [];
    for (const gm of row) {
      const el = gm?.getSVGGElement?.();
      if (el) elements.push(el);
    }
    return elements;
  };

  const clearElementsByAttr = (markerAttr: string, hostAttr?: string) => {
    const bucket = trackedMarkers.get(markerAttr);
    if (bucket) {
      for (let i = 0; i < bucket.markers.length; i++) {
        bucket.markers[i].remove();
      }
      for (let i = 0; i < bucket.hosts.length; i++) {
        bucket.hosts[i].el.removeAttribute(bucket.hosts[i].attr);
      }
      bucket.markers.length = 0;
      bucket.hosts.length = 0;
      return;
    }
    if (hostAttr) {
      trackedMarkers.set(markerAttr, { markers: [], hosts: [] });
    }
  };

  const iterateMeasureGraphicalNotes = <T extends MatchableScoreItem>(
    items: T[],
    includeTieStops: boolean,
    onMatch: (item: T, group: SVGGElement, head: SVGGraphicsElement) => void
  ) => {
    matchMeasureGraphicalNotes(
      osmd.GraphicSheet?.MeasureList,
      items,
      currentNoteEvents,
      includeTieStops,
      (item, group, index) => {
        // VexFlow shares a group between the heads, stem and accidentals of
        // the entire chord. Target the individual head for color and geometry.
        const head = group.querySelectorAll<SVGGraphicsElement>(".vf-notehead")[index];
        onMatch(item, group, head ?? group);
      },
      noteLookupCache
    );
  };

  const extractMeasureGeometry = (): MeasureGeometry[] => {
    const measureList = osmd.GraphicSheet?.MeasureList;
    if (!measureList || measureList.length === 0) return [];
    const containerRect = container.getBoundingClientRect();
    const geometry: MeasureGeometry[] = [];
    const systems = new Map<object, number>();

    for (let m = 0; m < measureList.length; m++) {
      const els = getMeasureSvgElements(m);
      if (els.length === 0) continue;
      let minTop = Infinity;
      let maxBottom = -Infinity;
      let minLeft = Infinity;
      let maxRight = -Infinity;
      for (const el of els) {
        const rect = el.getBoundingClientRect();
        if (rect.height <= 0 && rect.width <= 0) continue;
        const relTop = rect.top - containerRect.top + container.scrollTop;
        const relLeft = rect.left - containerRect.left + container.scrollLeft;
        if (rect.height > 0) {
          minTop = Math.min(minTop, relTop);
          maxBottom = Math.max(maxBottom, relTop + rect.height);
        }
        if (rect.width > 0) {
          minLeft = Math.min(minLeft, relLeft);
          maxRight = Math.max(maxRight, relLeft + rect.width);
        }
      }
      if (Number.isFinite(minTop) && maxBottom > minTop) {
        // Ledger lines and fingerings can put measures in the same system at very different heights.
        const system = measureList[m].find(measure => measure?.ParentMusicSystem)?.ParentMusicSystem;
        if (system && !systems.has(system)) systems.set(system, systems.size);
        geometry.push({
          measureIndex: m,
          systemIndex: system ? systems.get(system) : undefined,
          top: minTop,
          height: maxBottom - minTop,
          left: Number.isFinite(minLeft) ? minLeft : undefined,
          width: Number.isFinite(minLeft) && maxRight > minLeft ? maxRight - minLeft : undefined,
        });
      }
    }
    return geometry;
  };

  const reflow = () => {
    osmd.render();
    practiceNotes = undefined;
    practiceHeads.clear();
    cachedFingeringNodes = null;
    cachedEhsGeometry = null;
    noteLookupCache.graphicalByMeasure.clear();
    bboxCache = new WeakMap<SVGGraphicsElement, DOMRect>();
    trackedMarkers.clear();
    lastHighlightedMeasure = undefined;
    lastSelectedNote = undefined;
    ehsApplier.reset();
    lastCursorKey = null;
    osmd.cursor?.hide();
    return extractMeasureGeometry();
  };

  return {
    reflow,
    async render(xmlString: string, options?: { layoutMode?: ScoreLayoutMode; zoom?: number }) {
      const request = ++generation;
      // Keep the engraver out of the welcome screen and ignore stale loads
      // when the pianist changes score or layout while the module is loading.
      library ??= await import("opensheetmusicdisplay");
      if (request !== generation) return { measureCount: 0, measureGeometry: [] };
      const nextMode = options?.layoutMode ?? activeLayoutMode;
      if (!osmd || nextMode !== activeLayoutMode) {
        activeLayoutMode = nextMode;
        if (osmd) {
          osmd.AutoResizeEnabled = false;
          (osmd as unknown as { dispose?: () => void }).dispose?.();
        }
        container.innerHTML = "";
        osmd = buildOsmd(nextMode);
      }
      if (activeLayoutMode === "horizontal") {
        container.style.width = "max-content";
        container.style.minWidth = "100%";
        osmd.EngravingRules.PageTopMargin = 1;
        osmd.EngravingRules.PageBottomMargin = 1;
        osmd.EngravingRules.PageLeftMargin = 1.5;
        osmd.EngravingRules.PageRightMargin = 1.5;
      } else {
        container.style.width = "";
        container.style.minWidth = "";
        // Keep the title and credits while leaving room for the first grand staff.
        osmd.EngravingRules.PageTopMargin = 1.5;
        osmd.EngravingRules.TitleTopDistance = 1.5;
        osmd.EngravingRules.SheetTitleHeight = 2.8;
        osmd.EngravingRules.PageBottomMargin = 4;
      }
      // Slightly more space and weight for fingering numbers on small screens.
      osmd.EngravingRules.FingeringLabelFontHeight = 1.9;
      osmd.EngravingRules.FingeringTextSize = 1.75;
      if (osmd.GraphicSheet) {
        (osmd as unknown as { clear?: () => void }).clear?.();
      }
      // Strip indentation-only whitespace text nodes before passing to OSMD so its internal
      // XMLDocument does not retain ~80k inert Blink Text nodes on large scores (export XML is untouched).
      const compactOsmdXml = xmlString.replace(/>\s+</g, "><");
      await osmd.load(compactOsmdXml);
      if (request !== generation) return { measureCount: 0, measureGeometry: [] };
      // Let short exercises fill one line without stretching the coda of longer pieces.
      osmd.EngravingRules.StretchLastSystemLine =
        activeLayoutMode === "page" && (osmd.Sheet?.SourceMeasures?.length ?? Infinity) <= 4;
      osmd.Zoom = options?.zoom ?? 0.85;
      const measureGeometry = reflow();
      return { measureCount: osmd.GraphicSheet?.MeasureList?.length ?? 0, measureGeometry };
    },

    setNoteEvents(events: NoteEvent[]) {
      if (events !== currentNoteEvents) {
        currentNoteEvents = events;
        rebuildNoteEventMaps(events);
        cachedFingeringNodes = null;
        cachedEhsGeometry = null;
      }
    },

    setScoreDoc(doc: ScoreDocument | null) {
      if (doc !== currentScoreDoc) {
        currentScoreDoc = doc;
        cachedEhsGeometry = null;
      }
    },

    applyEhsFrame(
      snapshot: EhsFrameSnapshot | null,
      options?: { layoutMode?: ScoreLayoutMode; scrollContainer?: HTMLElement | null }
    ): EhsVisualInspection {
      if (!cachedEhsGeometry) {
        cachedEhsGeometry = extractEhsOsmdGeometry(
          osmd,
          container,
          currentScoreDoc,
          currentNoteEvents,
          options?.layoutMode ?? activeLayoutMode
        );
      }
      return ehsApplier.applyFrame(cachedEhsGeometry, snapshot, {
        layoutMode: options?.layoutMode ?? activeLayoutMode,
        scrollContainer: options?.scrollContainer,
      });
    },

    getEhsInspection() {
      return ehsApplier.getInspection();
    },

    setFadingScaffoldingVisual(visual: FadingScaffoldingVisual | null) {
      if (!cachedFingeringNodes) {
        cachedFingeringNodes = buildFingeringNodeIndex();
      }
      if (cachedFingeringNodes.length === 0) return;

      if (!visual || visual.peekActive || visual.level <= 1) {
        const nextOpacity = visual ? "1" : "";
        for (let i = 0; i < cachedFingeringNodes.length; i++) {
          const node = cachedFingeringNodes[i];
          node.element.style.opacity = nextOpacity;
          node.element.setAttribute("data-scaffolding-opacity", "1");
        }
        return;
      }

      if (visual.level === 3) {
        for (let i = 0; i < cachedFingeringNodes.length; i++) {
          const node = cachedFingeringNodes[i];
          node.element.style.opacity = "0";
          node.element.setAttribute("data-scaffolding-opacity", "0");
        }
        return;
      }

      const preservedUids = new Set(visual.preservedNoteUids);
      const preservedMeasures = new Set(visual.preservedMeasureIndices);
      for (let i = 0; i < cachedFingeringNodes.length; i++) {
        const node = cachedFingeringNodes[i];
        const visible =
          node.noteUid !== null
            ? preservedUids.has(node.noteUid)
            : node.measureIndex !== null && preservedMeasures.has(node.measureIndex);
        node.element.style.opacity = visible ? "1" : "0";
        node.element.setAttribute("data-scaffolding-opacity", visible ? "1" : "0");
      }
    },

    highlightMeasure(measureIndex: number | null) {
      if (measureIndex === lastHighlightedMeasure) return;
      lastHighlightedMeasure = measureIndex;
      clearElementsByAttr("data-studio-highlight", "data-active-measure");
      if (measureIndex === null) return;
      const els = getMeasureSvgElements(measureIndex);
      for (const g of els) {
        g.setAttribute("data-active-measure", "true");
        trackHostAttr("data-studio-highlight", g, "data-active-measure");
        const box = getCachedBBox(g);
        if (box) {
          const svgNs = "http://www.w3.org/2000/svg";
          const rect = container.ownerDocument.createElementNS(svgNs, "rect");
          rect.setAttribute("data-studio-highlight", "true");
          rect.setAttribute("x", String(box.x - 4));
          rect.setAttribute("y", String(box.y - 6));
          rect.setAttribute("width", String(Math.max(12, box.width + 8)));
          rect.setAttribute("height", String(Math.max(24, box.height + 12)));
          rect.setAttribute("rx", "6");
          rect.setAttribute("fill", "rgba(13, 148, 136, 0.075)");
          rect.setAttribute("pointer-events", "none");
          g.insertBefore(rect, g.firstChild);
          trackMarker("data-studio-highlight", rect);
        }
      }
    },

    highlightAbLoop(range: AbLoopHighlightRange | null) {
      clearElementsByAttr("data-studio-ab-loop", "data-ab-loop-measure");
      if (!range) return;
      const start = Math.max(0, Math.min(range.startMeasureIndex, range.endMeasureIndex));
      const end = Math.max(start, Math.max(range.startMeasureIndex, range.endMeasureIndex));
      for (let m = start; m <= end; m++) {
        const els = getMeasureSvgElements(m);
        for (const g of els) {
          g.setAttribute("data-ab-loop-measure", "true");
          trackHostAttr("data-studio-ab-loop", g, "data-ab-loop-measure");
          const box = getCachedBBox(g);
          if (box) {
            const svgNs = "http://www.w3.org/2000/svg";
            const rect = container.ownerDocument.createElementNS(svgNs, "rect");
            rect.setAttribute("data-studio-ab-loop", "true");
            rect.setAttribute("x", String(box.x - 2));
            rect.setAttribute("y", String(box.y - 4));
            rect.setAttribute("width", String(Math.max(10, box.width + 4)));
            rect.setAttribute("height", String(Math.max(20, box.height + 8)));
            rect.setAttribute("rx", "4");
            rect.setAttribute("fill", "rgba(79, 70, 229, 0.10)");
            rect.setAttribute("stroke", "rgba(79, 70, 229, 0.45)");
            rect.setAttribute("stroke-width", "1.2");
            g.insertBefore(rect, g.firstChild);
            trackMarker("data-studio-ab-loop", rect);
          }
        }
      }
    },

    highlightSpotlightRange(range: ChunkSpotlightRange | null) {
      const measureList = osmd.GraphicSheet?.MeasureList ?? [];
      for (let m = 0; m < measureList.length; m++) {
        const els = getMeasureSvgElements(m);
        for (const g of els) {
          if (!range) {
            g.style.opacity = "";
            g.removeAttribute("data-spotlight-dimmed");
            g.removeAttribute("data-spotlight-active");
          } else if (m >= range.startMeasureIndex && m <= range.endMeasureIndex) {
            g.style.opacity = "1";
            g.removeAttribute("data-spotlight-dimmed");
            g.setAttribute("data-spotlight-active", "true");
          } else {
            g.style.opacity = "0.42";
            g.setAttribute("data-spotlight-dimmed", "true");
            g.removeAttribute("data-spotlight-active");
          }
        }
      }
    },

    markAnchoredNotes(anchors: AnchorMarkerInfo[]) {
      clearElementsByAttr("data-studio-anchor-marker", "data-anchor-note");
      iterateMeasureGraphicalNotes(anchors, false, (matched, noteSvg, head) => {
        head.setAttribute("data-anchor-note", matched.noteUid);
        trackHostAttr("data-studio-anchor-marker", head, "data-anchor-note");
        const box = getCachedBBox(head);
        if (box) {
          const svgNs = "http://www.w3.org/2000/svg";
          const dot = container.ownerDocument.createElementNS(svgNs, "circle");
          dot.setAttribute("data-studio-anchor-marker", "true");
          dot.setAttribute("cx", String(box.x + box.width / 2));
          dot.setAttribute("cy", String(box.y - 6));
          dot.setAttribute("r", "4");
          dot.setAttribute("fill", "#dc2626");
          dot.setAttribute("stroke", "#ffffff");
          dot.setAttribute("stroke-width", "1.2");
          noteSvg.appendChild(dot);
          trackMarker("data-studio-anchor-marker", dot);
        }
      });
    },

    markDiffNotes(diffs: NoteDiffEntry[]) {
      clearElementsByAttr("data-studio-diff-marker", "data-diff-note");
      iterateMeasureGraphicalNotes(diffs, false, (matched, noteSvg, head) => {
        head.setAttribute("data-diff-note", matched.noteUid);
        trackHostAttr("data-studio-diff-marker", head, "data-diff-note");
        const box = getCachedBBox(head);
        if (box) {
          const svgNs = "http://www.w3.org/2000/svg";
          const badge = container.ownerDocument.createElementNS(svgNs, "rect");
          badge.setAttribute("data-studio-diff-marker", "true");
          badge.setAttribute("x", String(box.x - 3));
          badge.setAttribute("y", String(box.y - 3));
          badge.setAttribute("width", String(Math.max(14, box.width + 6)));
          badge.setAttribute("height", String(Math.max(14, box.height + 6)));
          badge.setAttribute("rx", "4");
          badge.setAttribute("fill", "rgba(124, 58, 237, 0.14)");
          badge.setAttribute("stroke", "#7c3aed");
          badge.setAttribute("stroke-width", "1.5");
          noteSvg.insertBefore(badge, noteSvg.firstChild);
          trackMarker("data-studio-diff-marker", badge);
        }
      });
    },

    highlightVariantDiffs(diffs: VariantDiffCoord[] | null) {
      clearElementsByAttr("data-studio-variant-diff", "data-variant-diff-measure");
      if (!diffs || diffs.length === 0) return;
      const seenMeasures = new Set<number>();
      for (const diff of diffs) {
        if (seenMeasures.has(diff.measureIndex)) continue;
        seenMeasures.add(diff.measureIndex);
        const els = getMeasureSvgElements(diff.measureIndex);
        for (const g of els) {
          g.setAttribute("data-variant-diff-measure", "true");
          trackHostAttr("data-studio-variant-diff", g, "data-variant-diff-measure");
          const box = getCachedBBox(g);
          if (box) {
            const svgNs = "http://www.w3.org/2000/svg";
            const rect = container.ownerDocument.createElementNS(svgNs, "rect");
            rect.setAttribute("data-studio-variant-diff", "true");
            rect.setAttribute("x", String(box.x - 2));
            rect.setAttribute("y", String(box.y - 4));
            rect.setAttribute("width", String(Math.max(10, box.width + 4)));
            rect.setAttribute("height", String(Math.max(20, box.height + 8)));
            rect.setAttribute("rx", "4");
            rect.setAttribute("fill", "rgba(13, 148, 136, 0.14)");
            rect.setAttribute("stroke", "rgba(13, 148, 136, 0.65)");
            rect.setAttribute("stroke-width", "1.4");
            g.insertBefore(rect, g.firstChild);
            trackMarker("data-studio-variant-diff", rect);
          }
        }
      }
    },

    markPracticeNotes(notes, hits) {
      if (notes !== practiceNotes) {
        for (const head of practiceHeads.keys()) {
          head.removeAttribute("data-practice-hand");
          head.removeAttribute("data-practice-hit");
        }
        practiceHeads.clear();
        practiceNotes = notes;
        if (notes) iterateMeasureGraphicalNotes(notes, true, (note, _group, head) => {
          head.setAttribute("data-practice-hand", note.hand);
          practiceHeads.set(head, note.midi);
        });
      }
      for (const [head, midi] of practiceHeads) {
        head.toggleAttribute("data-practice-hit", hits?.has(midi) ?? false);
      }
    },

    highlightSelectedNote(note: NoteEvent | null) {
      if (note === lastSelectedNote) return;
      lastSelectedNote = note;
      clearElementsByAttr("data-studio-selected-note", "data-selected-note");
      if (!note) return;
      iterateMeasureGraphicalNotes([note], true, (matched, noteSvg, head) => {
        head.setAttribute("data-selected-note", matched.noteUid);
        trackHostAttr("data-studio-selected-note", head, "data-selected-note");
        const box = getCachedBBox(head);
        if (box) {
          const svgNs = "http://www.w3.org/2000/svg";
          const ring = container.ownerDocument.createElementNS(svgNs, "circle");
          ring.setAttribute("data-studio-selected-note", "true");
          ring.setAttribute("cx", String(box.x + box.width / 2));
          ring.setAttribute("cy", String(box.y + box.height / 2));
          ring.setAttribute("r", String(Math.max(10, Math.max(box.width, box.height) * 0.65)));
          ring.setAttribute("fill", "none");
          ring.setAttribute("stroke", matched.hand === "RH" ? "#0d8576" : "#3662d9");
          ring.setAttribute("pointer-events", "none");
          ring.setAttribute("stroke-width", "2");
          noteSvg.appendChild(ring);
          trackMarker("data-studio-selected-note", ring);
        }
      });
    },

    hitTestNoteAtClientPoint(clientX: number, clientY: number): OsmdNoteHit | null {
      const graphicSheet = osmd?.GraphicSheet;
      if (!graphicSheet) return null;
      try {
        const svgPt = graphicSheet.domToSvg(new library.PointF2D(clientX, clientY));
        const osmdPt = graphicSheet.svgToOsmd(svgPt);
        const gNote = graphicSheet.GetNearestNote(osmdPt, new library.PointF2D(10, 10));
        if (!gNote || !gNote.sourceNote || gNote.sourceNote.isRest?.() || !gNote.sourceNote.Pitch) {
          return null;
        }
        const pos = gNote.PositionAndShape?.AbsolutePosition;
        if (pos && Math.hypot(pos.x - osmdPt.x, pos.y - osmdPt.y) > 6) {
          return null;
        }
        const src = gNote.sourceNote;
        const isTieContinuation = Boolean(
          src.NoteTies?.some((t) => t.StartNote !== src) ||
            (src.NoteTie && src.NoteTie.StartNote !== src)
        );
        return {
          measureIndex: src.SourceMeasure?.measureListIndex ?? 0,
          midi: src.Pitch.getHalfTone() + 12,
          staffId: src.ParentStaff?.Id,
          beatOffsetInMeasure: src.ParentStaffEntry?.Timestamp?.RealValue,
          measureDurationWholeNotes: src.SourceMeasure?.Duration?.RealValue,
          isTieContinuation,
          isGrace: src.IsGraceNote ?? src.ParentVoiceEntry?.IsGrace,
        };
      } catch {
        return null;
      }
    },

    hitTestMeasureAtClientPoint(clientX: number, clientY: number): number | null {
      const noteHit = this.hitTestNoteAtClientPoint?.(clientX, clientY);
      if (noteHit) return noteHit.measureIndex;

      const measureList = osmd?.GraphicSheet?.MeasureList;
      if (!measureList || measureList.length === 0) return null;
      for (let m = 0; m < measureList.length; m++) {
        const els = getMeasureSvgElements(m);
        for (const el of els) {
          const rect = el.getBoundingClientRect();
          if (
            rect.width > 0 &&
            rect.height > 0 &&
            clientX >= rect.left - 4 &&
            clientX <= rect.right + 4 &&
            clientY >= rect.top - 8 &&
            clientY <= rect.bottom + 8
          ) {
            return m;
          }
        }
      }
      return null;
    },

    scrollToMeasure(measureIndex: number, scrollContainer: HTMLElement | null) {
      const els = getMeasureSvgElements(measureIndex);
      const target = els[0];
      if (els.length > 0 && scrollContainer && scrollContainer.clientHeight > 0) {
        const containerRect = scrollContainer.getBoundingClientRect();
        if (containerRect.height > 0) {
          let minTop = Infinity;
          let maxBottom = -Infinity;
          let minLeft = Infinity;
          let maxRight = -Infinity;
          for (const el of els) {
            const rect = el.getBoundingClientRect();
            if (rect.width <= 0 && rect.height <= 0) continue;
            minTop = Math.min(minTop, rect.top);
            maxBottom = Math.max(maxBottom, rect.bottom);
            minLeft = Math.min(minLeft, rect.left);
            maxRight = Math.max(maxRight, rect.right);
          }
          if (Number.isFinite(minTop) && maxBottom > minTop) {
            const contentTop = minTop - containerRect.top + scrollContainer.scrollTop;
            const contentBottom = maxBottom - containerRect.top + scrollContainer.scrollTop;
            const contentLeft = minLeft - containerRect.left + scrollContainer.scrollLeft;
            const contentRight = maxRight - containerRect.left + scrollContainer.scrollLeft;
            const topClearance = activeLayoutMode === "horizontal" ? 28 : 8;
            const bottomClearance = 8;
            const visibleTop = scrollContainer.scrollTop + topClearance;
            const visibleBottom =
              scrollContainer.scrollTop + scrollContainer.clientHeight - bottomClearance;

            let nextTop = scrollContainer.scrollTop;
            const measureHeight = contentBottom - contentTop;
            if (measureHeight > scrollContainer.clientHeight - topClearance - bottomClearance) {
              nextTop = Math.max(0, contentTop - topClearance);
            } else if (activeLayoutMode === "page" && measureIndex === 0) {
              // On rotation, show the title if it fits and otherwise center the first staff.
              nextTop = contentBottom <= scrollContainer.clientHeight - bottomClearance
                ? 0
                : Math.max(0, (contentTop + contentBottom - scrollContainer.clientHeight) / 2);
            } else if (contentTop < visibleTop) {
              nextTop = Math.max(0, contentTop - topClearance);
            } else if (contentBottom > visibleBottom) {
              nextTop = Math.max(0, contentBottom - scrollContainer.clientHeight + bottomClearance);
            }

            let nextLeft = scrollContainer.scrollLeft;
            if (scrollContainer.scrollWidth > scrollContainer.clientWidth) {
              const measureCenterX = (contentLeft + contentRight) / 2;
              nextLeft = Math.max(
                0,
                Math.min(
                  scrollContainer.scrollWidth - scrollContainer.clientWidth,
                  measureCenterX - scrollContainer.clientWidth / 2
                )
              );
            }

            if (typeof scrollContainer.scrollTo === "function") {
              scrollContainer.scrollTo({ left: nextLeft, top: nextTop, behavior: "smooth" });
            } else {
              scrollContainer.scrollLeft = nextLeft;
              scrollContainer.scrollTop = nextTop;
            }
            return;
          }
        }
      }
      if (target && typeof target.scrollIntoView === "function") {
        target.scrollIntoView({ behavior: "smooth", block: "nearest", inline: "center" });
        return;
      }
      const fallback = scrollContainer?.querySelector<HTMLElement>(
        `[data-score-measure-anchor="${measureIndex}"]`
      );
      if (fallback && typeof fallback.scrollIntoView === "function") {
        fallback.scrollIntoView({ behavior: "smooth", block: "nearest", inline: "center" });
      }
    },

    getCursorOffsetX() {
      const el = osmd.cursor?.cursorElement;
      if (!el || osmd.cursor?.Hidden) return null;
      const left = el.offsetLeft;
      if (typeof left === "number" && left > 0) return left;
      const containerRect = container.getBoundingClientRect();
      const elRect = el.getBoundingClientRect();
      if (elRect.width <= 0 && elRect.height <= 0) return null;
      return elRect.left - containerRect.left;
    },

    getCursorElement() {
      const el = osmd?.cursor?.cursorElement;
      if (!el || osmd?.cursor?.Hidden) return null;
      return el;
    },

    getSelectedNoteRect() {
      const el = container.querySelector<SVGGElement>("[data-selected-note]");
      if (!el) return null;
      const rect = el.getBoundingClientRect();
      return { left: rect.left + rect.width / 2, top: rect.top, height: Math.max(14, rect.height) };
    },

    syncCursor(target: CursorSyncTarget | null) {
      const cursor = osmd.cursor;
      if (!cursor) return;

      if (!target) {
        cursor.hide();
        lastCursorKey = null;
        return;
      }

      if (
        lastCursorKey &&
        lastCursorKey.sliceId === target.sliceId &&
        lastCursorKey.measureIndex === target.measureIndex &&
        lastCursorKey.onsetTick === target.onsetTick &&
        lastCursorKey.isGrace === target.isGrace &&
        !cursor.Hidden
      ) {
        return;
      }

      if (cursor.Hidden) {
        cursor.show();
      }

      let iter = cursor.iterator;
      if (!iter) return;

      const movedBackwards =
        lastCursorKey === null ||
        target.measureIndex < lastCursorKey.measureIndex ||
        (target.measureIndex === lastCursorKey.measureIndex &&
          target.onsetTick < lastCursorKey.onsetTick) ||
        iter.EndReached ||
        iter.CurrentMeasureIndex > target.measureIndex;

      if (movedBackwards) {
        cursor.reset();
        iter = cursor.iterator;
      }

      if (!iter) return;

      let steps = 0;
      const MAX_STEPS = 4096;
      while (!iter.EndReached && iter.CurrentMeasureIndex < target.measureIndex && steps < MAX_STEPS) {
        cursor.next();
        steps += 1;
      }

      // Repeated pitches and chords sharing notes cannot identify an onset.
      // OSMD timestamps are fractions of a whole note, local to the measure.
      // Grace notes can share their host's iterator stop. The selected note
      // ring still identifies each individual grace note at that stop.
      const startTick = currentScoreDoc?.measureTimelines[target.measureIndex]?.startTick;
      const wholeNoteTicks = (currentScoreDoc?.ticksPerQuarter ?? 0) * 4;
      const atTarget = () => {
        const position = iter.CurrentRelativeInMeasureTimestamp?.RealValue;
        if (startTick !== undefined && wholeNoteTicks && Number.isFinite(position)) {
          return Math.round(position * wholeNoteTicks) >= target.onsetTick - startTick;
        }
        return cursorMatchesTargetMidis(cursor, target.midis);
      };
      while (
        !iter.EndReached && iter.CurrentMeasureIndex === target.measureIndex &&
        steps < MAX_STEPS && !atTarget()
      ) {
        cursor.next();
        steps++;
      }

      // OSMD positions its bar relative to the voice entry, which can be
      // offset by flags or a displaced second. Use the visible chord's center
      // in step practice. Continuous playback keeps its own cursor timing.
      const element = cursor.cursorElement;
      if (element && practiceNotes?.some(n => n.measureIndex === target.measureIndex &&
          n.onsetTick === target.onsetTick && n.isGrace === target.isGrace)) {
        let left = Infinity;
        let right = -Infinity;
        for (const head of practiceHeads.keys()) {
          const box = head.getBoundingClientRect();
          if (!box.width) continue;
          left = Math.min(left, box.left);
          right = Math.max(right, box.right);
        }
        if (right > left) {
          const bar = element.getBoundingClientRect();
          const correction = (left + right - bar.left - bar.right) / 2;
          element.style.left = `${element.offsetLeft + correction}px`;
        }
      }
      lastCursorKey = target;
    },

    dispose() {
      generation++;
      practiceNotes = undefined;
      practiceHeads.clear();
      currentScoreDoc = null;
      currentNoteEvents = [];
      if (!osmd) return;
      osmd.AutoResizeEnabled = false;
      (osmd as unknown as { clear?: () => void }).clear?.();
      (osmd as unknown as { dispose?: () => void }).dispose?.();
      osmd.cursor?.hide();
      lastCursorKey = null;
      lastHighlightedMeasure = undefined;
      lastSelectedNote = undefined;
      cachedFingeringNodes = null;
      cachedEhsGeometry = null;
      noteLookupCache.graphicalByMeasure.clear();
      bboxCache = new WeakMap<SVGGraphicsElement, DOMRect>();
      ehsApplier.reset();
      clearElementsByAttr("data-studio-highlight", "data-active-measure");
      clearElementsByAttr("data-studio-ab-loop", "data-ab-loop-measure");
      clearElementsByAttr("data-studio-anchor-marker", "data-anchor-note");
      clearElementsByAttr("data-studio-diff-marker", "data-diff-note");
      clearElementsByAttr("data-studio-variant-diff", "data-variant-diff-measure");
      clearElementsByAttr("data-studio-selected-note", "data-selected-note");
      trackedMarkers.clear();
      container.innerHTML = "";
    },
  };
}

export interface ScoreViewerProps {
  emptyState?: React.ReactNode;
  xmlString: string | null;
  scoreDoc?: ScoreDocument | null;
  noteEvents?: NoteEvent[];
  measureRisks?: MeasureRiskSummary[];
  anchoredNotes?: AnchorMarkerInfo[];
  diffNotes?: NoteDiffEntry[];
  selectedMeasureIndex?: number | null;
  selectedSliceId?: string | null;
  selectedNoteUid?: string | null;
  practiceStep?: PracticeStep;
  practiceHits?: ReadonlySet<number>;
  cursorTarget?: CursorSyncTarget | null;
  playbackFrame?: PlaybackFrame | null;
  playbackFrameChannel?: PlaybackFrameChannel | null;
  layoutMode?: ScoreLayoutMode;
  readingMode?: ReadingMode;
  onReadingModeChange?: (mode: ReadingMode) => void;
  abLoopRange?: AbLoopHighlightRange | null;
  abPickStep?: AbPickStep;
  spotlightChunk?: ChunkSpotlightRange | null;
  fadingScaffolding?: FadingScaffoldingVisual | null;
  ehsRuntime?: EhsScoreViewerRuntime | null;
  motorChunks?: MotorChunk[];
  chunkJunctions?: ChunkJunction[];
  performanceCues?: PerformanceCue[];
  chunkEditingEnabled?: boolean;
  hasChunkOverrides?: boolean;
  hasCueOverrides?: boolean;
  inspectedClusterInstance?: PassageInstance | null;
  inspectedClusterLabel?: string | null;
  blindCurtainActive?: boolean;
  blindPeeking?: boolean;
  blindProbeLabel?: string | null;
  onTriggerBlindPeek?: () => void;
  onLayoutModeChange?: (mode: ScoreLayoutMode) => void;
  onSelectMeasure?: (measureIndex: number) => void;
  onSelectNote?: (noteUid: string, anchorRect?: PopoverAnchorRect) => void;
  onPickAbMeasure?: (measureIndex: number) => void;
  onMeasureGeometryChange?: (geometry: MeasureGeometry[]) => void;
  onSplitChunkAtMeasure?: (measureIndex: number) => void;
  onMergeChunkBoundary?: (boundaryCoord: ScoreCoord) => void;
  onResetChunkOverrides?: () => void;
  onUpsertCueOverride?: (entry: PerformanceCueOverrideEntry) => void;
  onRemoveCueOverride?: (coord: ScoreCoord, kind?: PerformanceCueKind) => void;
  onResetCueOverrides?: () => void;
  onPolishCueLabel?: (cue: PerformanceCue) => void;
  polishingCueId?: string | null;
  onCloseInspectCluster?: () => void;
  rendererFactory?: ScoreRendererFactory;
}

/**
 * Renders the MusicXML score canvas via OSMD paired with the horizontal/vertical MarginRiskGutter,
 * anchor & purple Diff indicators, OSMD click hit-testing, continuous horizontal auto-scroll with manual pause, and playback cursor sync.
 */
export function ScoreViewer({
  emptyState,
  xmlString,
  scoreDoc = null,
  noteEvents = [],
  measureRisks = [],
  anchoredNotes = [],
  diffNotes = [],
  selectedMeasureIndex = null,
  selectedSliceId = null,
  selectedNoteUid = null,
  practiceStep,
  practiceHits,
  cursorTarget = null,
  playbackFrame = null,
  playbackFrameChannel = null,
  layoutMode = "page",
  readingMode = "normal",
  onReadingModeChange,
  abLoopRange = null,
  abPickStep = "idle",
  spotlightChunk = null,
  fadingScaffolding: guidedScaffolding = null,
  ehsRuntime = null,
  motorChunks = [],
  chunkJunctions = [],
  performanceCues = [],
  chunkEditingEnabled = false,
  hasChunkOverrides = false,
  hasCueOverrides = false,
  inspectedClusterInstance = null,
  inspectedClusterLabel = null,
  blindCurtainActive = false,
  blindPeeking = false,
  blindProbeLabel = null,
  onTriggerBlindPeek,
  onLayoutModeChange,
  onSelectMeasure,
  onSelectNote,
  onPickAbMeasure,
  onMeasureGeometryChange,
  onSplitChunkAtMeasure,
  onMergeChunkBoundary,
  onResetChunkOverrides,
  onUpsertCueOverride,
  onRemoveCueOverride,
  onResetCueOverrides,
  onPolishCueLabel,
  polishingCueId = null,
  onCloseInspectCluster,
  rendererFactory = createOsmdScoreRenderer,
}: ScoreViewerProps) {
  const reading = readingMode !== "normal";
  const hideFingers = readingMode === "unmarked";
  const fadingScaffolding = hideFingers ? unmarkedScore : guidedScaffolding;
  const scrollContainerRef = useRef<HTMLDivElement | null>(null);
  const osmdContainerRef = useRef<HTMLDivElement | null>(null);
  const rendererRef = useRef<ScoreRendererHandle | null>(null);
  const lastScrolledMeasureRef = useRef<number | null>(null);
  const lastSpotlightKeyRef = useRef<string | null>(null);
  const programmaticScrollUntilRef = useRef<number>(0);

  const [renderError, setRenderError] = useState<string | null>(null);
  // A new geometry array also signals that OSMD replaced the SVG and its markers.
  const [measureGeometry, setMeasureGeometry] = useState<MeasureGeometry[]>();
  const [manualScrollPaused, setManualScrollPaused] = useState<boolean>(false);
  const [scoreZoomOverride, setScoreZoom] = useState<number | null>(null);
  const [widePage] = useState(() =>
    typeof matchMedia === "function" ? matchMedia("(min-width: 1280px) and (min-height: 820px)") : null
  );
  const [wide, setWide] = useState(widePage?.matches ?? false);
  useEffect(() => {
    if (!widePage) return;
    const update = () => setWide(widePage.matches);
    widePage.addEventListener("change", update);
    return () => widePage.removeEventListener("change", update);
  }, [widePage]);
  const scoreZoom = scoreZoomOverride ?? (wide ? 1.05 : 0.85);

  // Build per-measure [startSec, endSec] lookup for smooth intra-measure continuous horizontal scrolling
  const measureTimeBounds = useRef<Map<number, { startSec: number; endSec: number }>>(new Map());
  useEffect(() => {
    const map = new Map<number, { startSec: number; endSec: number }>();
    if (scoreDoc) {
      for (const ev of scoreDoc.noteEvents) {
        const end = ev.onsetSec + Math.max(0.05, ev.durationSec);
        const cur = map.get(ev.measureIndex);
        if (!cur) {
          map.set(ev.measureIndex, { startSec: ev.onsetSec, endSec: end });
        } else {
          cur.startSec = Math.min(cur.startSec, ev.onsetSec);
          cur.endSec = Math.max(cur.endSec, end);
        }
      }
    }
    measureTimeBounds.current = map;
  }, [scoreDoc]);

  useEffect(() => {
    if (!playbackFrame || playbackFrame.state === "stopped") {
      setManualScrollPaused(false);
    }
  }, [playbackFrame?.state]);

  useEffect(() => {
    const container = osmdContainerRef.current;
    if (!container || !xmlString) {
      rendererRef.current?.dispose();
      rendererRef.current = null;
      if (container) container.innerHTML = "";
      setMeasureGeometry(undefined);
      onMeasureGeometryChange?.([]);
      lastScrolledMeasureRef.current = null;
      return;
    }

    let cancelled = false;
    setRenderError(null);
    setMeasureGeometry(undefined);
    lastScrolledMeasureRef.current = null;

    const renderScore = async () => {
      try {
        if (!rendererRef.current) {
          rendererRef.current = rendererFactory(container);
        }
        const info = await rendererRef.current.render(xmlString, {
          layoutMode,
          zoom: scoreZoom,
        });
        if (!cancelled) {
          setMeasureGeometry(info.measureGeometry);
          onMeasureGeometryChange?.(info.measureGeometry);
        }
      } catch (err) {
        if (!cancelled) {
          setRenderError(err instanceof Error ? err.message : String(err));
        }
      }
    };

    void renderScore();

    return () => {
      cancelled = true;
    };
  }, [xmlString, layoutMode, scoreZoom, rendererFactory]);

  useEffect(() => {
    const container = osmdContainerRef.current;
    const reflow = rendererRef.current?.reflow;
    if (!measureGeometry || !container || layoutMode !== "page" || !reflow ||
        typeof ResizeObserver === "undefined") return;

    let width = container.clientWidth;
    let timer: number | undefined;
    const observer = new ResizeObserver(() => {
      if (width === container.clientWidth) return;
      window.clearTimeout(timer);
      timer = window.setTimeout(() => {
        if (!container.clientWidth || container.clientWidth === width) return;
        width = container.clientWidth;
        try {
          const geometry = reflow();
          lastScrolledMeasureRef.current = null;
          lastSpotlightKeyRef.current = null;
          setMeasureGeometry(geometry);
          onMeasureGeometryChange?.(geometry);
          setRenderError(null);
        } catch (err) {
          setRenderError(err instanceof Error ? err.message : String(err));
        }
      }, 100);
    });
    observer.observe(container);
    return () => {
      observer.disconnect();
      window.clearTimeout(timer);
    };
  }, [measureGeometry, layoutMode, onMeasureGeometryChange]);

  // Zooming the keyboard can change only the height of the music viewport.
  // Keep both staves in view even while the cursor waits on the same measure.
  const visibleMeasure = cursorTarget?.measureIndex ?? selectedMeasureIndex;
  useEffect(() => {
    const scroller = scrollContainerRef.current;
    if (!measureGeometry || !scroller || layoutMode !== "page" || visibleMeasure == null ||
        typeof ResizeObserver === "undefined") return;
    let height = scroller.clientHeight;
    const observer = new ResizeObserver(() => {
      if (height === scroller.clientHeight) return;
      height = scroller.clientHeight;
      rendererRef.current?.scrollToMeasure(visibleMeasure, scroller);
    });
    observer.observe(scroller);
    return () => observer.disconnect();
  }, [measureGeometry, layoutMode, visibleMeasure]);

  useEffect(() => {
    return () => {
      rendererRef.current?.dispose();
      rendererRef.current = null;
    };
  }, [rendererFactory]);

  useEffect(() => {
    if (!measureGeometry || !rendererRef.current) return;
    rendererRef.current.setNoteEvents?.(noteEvents);
    rendererRef.current.markAnchoredNotes(anchoredNotes);
  }, [measureGeometry, anchoredNotes, noteEvents]);

  useEffect(() => {
    if (!measureGeometry || !rendererRef.current) return;
    rendererRef.current.setNoteEvents?.(noteEvents);
    rendererRef.current.markDiffNotes?.(diffNotes);
  }, [measureGeometry, diffNotes, noteEvents]);

  const noteByUid = useMemo(() => {
    const map = new Map<string, NoteEvent>();
    for (let i = 0; i < noteEvents.length; i++) {
      map.set(noteEvents[i].noteUid, noteEvents[i]);
    }
    return map;
  }, [noteEvents]);

  useEffect(() => {
    if (!measureGeometry || !rendererRef.current) return;
    if (playbackFrame?.state === "playing") {
      rendererRef.current.highlightSelectedNote?.(null);
      return;
    }
    rendererRef.current.setNoteEvents?.(noteEvents);
    const selectedNote = selectedNoteUid !== null ? (noteByUid.get(selectedNoteUid) ?? null) : null;
    rendererRef.current.highlightSelectedNote?.(selectedNote);
  }, [measureGeometry, selectedNoteUid, noteEvents, noteByUid, playbackFrame?.state]);

  useEffect(() => {
    if (!measureGeometry) return;
    rendererRef.current?.markPracticeNotes?.(practiceStep?.expectedNotes, practiceHits);
  }, [measureGeometry, practiceStep, practiceHits]);

  useEffect(() => {
    if (!measureGeometry || !rendererRef.current) return;
    rendererRef.current.highlightMeasure(selectedMeasureIndex);
    if (
      selectedMeasureIndex !== null &&
      lastScrolledMeasureRef.current !== selectedMeasureIndex &&
      playbackFrame?.state !== "playing"
    ) {
      lastScrolledMeasureRef.current = selectedMeasureIndex;
      rendererRef.current.scrollToMeasure(selectedMeasureIndex, scrollContainerRef.current);
    }
  }, [measureGeometry, selectedMeasureIndex, playbackFrame?.state]);

  useEffect(() => {
    if (!measureGeometry || !rendererRef.current) return;
    rendererRef.current.highlightAbLoop?.(abLoopRange ?? null);
  }, [measureGeometry, abLoopRange]);

  useEffect(() => {
    if (!measureGeometry || !rendererRef.current) return;
    rendererRef.current.highlightSpotlightRange?.(spotlightChunk ?? null);
    if (spotlightChunk) {
      const key = `${spotlightChunk.chunkId}:${spotlightChunk.startMeasureIndex}:${spotlightChunk.endMeasureIndex}`;
      if (lastSpotlightKeyRef.current !== key) {
        lastSpotlightKeyRef.current = key;
        rendererRef.current.scrollToMeasure(
          spotlightChunk.startMeasureIndex,
          scrollContainerRef.current,
        );
      }
    } else {
      lastSpotlightKeyRef.current = null;
    }
  }, [measureGeometry, spotlightChunk]);

  useEffect(() => {
    if (!measureGeometry || !rendererRef.current) return;
    const diffs =
      inspectedClusterInstance && inspectedClusterInstance.diffCoords.length > 0
        ? inspectedClusterInstance.diffCoords
        : null;
    rendererRef.current.highlightVariantDiffs?.(diffs);
  }, [measureGeometry, inspectedClusterInstance]);

  useEffect(() => {
    if (!measureGeometry || !rendererRef.current) return;
    rendererRef.current.setNoteEvents?.(noteEvents);
    rendererRef.current.setScoreDoc?.(scoreDoc);
    rendererRef.current.setFadingScaffoldingVisual?.(fadingScaffolding ?? null);
  }, [measureGeometry, fadingScaffolding, noteEvents, scoreDoc]);

  // Imperative EHS Hybrid B+C requestAnimationFrame loop strictly outside React state
  const ehsRuntimeRef = useRef<EhsScoreViewerRuntime | null>(ehsRuntime);
  ehsRuntimeRef.current = ehsRuntime;
  const stepEhsFrameRef = useRef<(() => void) | null>(null);
  const ehsActiveForLoop = Boolean(
    measureGeometry &&
      ehsRuntime &&
      ehsRuntime.enabled &&
      ehsRuntime.scaffoldingLevel >= 1 &&
      ehsRuntime.isPlaying
  );

  useEffect(() => {
    if (!measureGeometry || !rendererRef.current) return;
    const renderer = rendererRef.current;
    renderer.setScoreDoc?.(scoreDoc);
    renderer.setNoteEvents?.(noteEvents);

    if (!ehsActiveForLoop) {
      stepEhsFrameRef.current = null;
      renderer.applyEhsFrame?.(null, {
        layoutMode,
        scrollContainer: scrollContainerRef.current,
      });
      return;
    }

    const reqRaf =
      ehsRuntimeRef.current?.requestAnimationFrame ??
      ((cb: FrameRequestCallback) => globalThis.requestAnimationFrame(cb));
    const cancelRaf =
      ehsRuntimeRef.current?.cancelAnimationFrame ??
      ((id: number) => globalThis.cancelAnimationFrame(id));

    let cancelled = false;
    let rafId = 0;

    const applyCurrentFrame = () => {
      const rt = ehsRuntimeRef.current;
      if (!rt || !rt.enabled || rt.scaffoldingLevel < 1 || !rt.isPlaying) {
        renderer.applyEhsFrame?.(null, {
          layoutMode,
          scrollContainer: scrollContainerRef.current,
        });
        return false;
      }

      const tMs = rt.nowMs();
      const beatEvent = rt.activeMetronomeBeatRef.current;
      const anchor = rt.clockAnchorRef.current;
      const frame = rt.playbackFrameRef.current;
      const isCountIn = Boolean(beatEvent?.isCountIn || (anchor && tMs < anchor.t0PerfMs));

      let scoreSec = frame?.scoreSec ?? anchor?.startScoreSec ?? 0;
      if (!isCountIn && anchor) {
        const anchorSec =
          tMs >= anchor.t0PerfMs
            ? Math.min(
                anchor.endScoreSec,
                anchor.startScoreSec + ((tMs - anchor.t0PerfMs) / 1000) * anchor.speedMultiplier
              )
            : anchor.startScoreSec;
        if (frame && Math.abs(frame.scoreSec - anchorSec) > 0.05) {
          scoreSec = frame.scoreSec;
        } else {
          scoreSec = anchorSec;
        }
      }

      const snapshot = rt.controller.tick({
        nowMs: tMs,
        scoreDoc,
        scoreSec,
        isPlaying: rt.isPlaying,
        isCountIn,
        countdownRemaining: beatEvent?.countdownRemaining ?? 0,
        speedMultiplier: rt.speedMultiplier,
        practiceSteps: rt.practiceSteps,
        config: {
          enabled: rt.enabled,
          preset: rt.preset,
          ghostOpacity: rt.ghostOpacity,
          autoStallFlashEnabled: rt.autoStallFlashEnabled,
        },
        scaffoldingLevel: rt.scaffoldingLevel,
        manualPeekActive: rt.peekActiveRef ? rt.peekActiveRef.current : rt.manualPeekActive,
      });

      renderer.applyEhsFrame?.(snapshot, {
        layoutMode,
        scrollContainer: scrollContainerRef.current,
      });
      return true;
    };

    const stepFrame = () => {
      if (cancelled) return;
      if (!applyCurrentFrame()) return;
      rafId = reqRaf(stepFrame);
    };

    stepEhsFrameRef.current = applyCurrentFrame;
    stepFrame();

    return () => {
      cancelled = true;
      stepEhsFrameRef.current = null;
      if (rafId) cancelRaf(rafId);
      renderer.applyEhsFrame?.(null, {
        layoutMode,
        scrollContainer: scrollContainerRef.current,
      });
    };
  }, [measureGeometry, ehsActiveForLoop, layoutMode, scoreDoc, noteEvents]);

  useEffect(() => {
    if (ehsActiveForLoop) {
      stepEhsFrameRef.current?.();
    }
  }, [ehsActiveForLoop, ehsRuntime?.manualPeekActive]);

  const handleSurfaceClick = (event: ReactMouseEvent<HTMLDivElement>) => {
    if (abPickStep !== "idle" && onPickAbMeasure) {
      const pickedMeasure =
        rendererRef.current?.hitTestMeasureAtClientPoint?.(event.clientX, event.clientY) ??
        rendererRef.current?.hitTestNoteAtClientPoint?.(event.clientX, event.clientY)?.measureIndex ??
        null;
      if (pickedMeasure !== null) {
        onPickAbMeasure(pickedMeasure);
      }
      return;
    }

    if (!onSelectNote || !rendererRef.current?.hitTestNoteAtClientPoint) return;
    const hit = rendererRef.current.hitTestNoteAtClientPoint(event.clientX, event.clientY);
    if (!hit) {
      const measure = rendererRef.current.hitTestMeasureAtClientPoint?.(event.clientX, event.clientY);
      if (measure != null) onSelectMeasure?.(measure);
      return;
    }
    const matched = matchHitToNoteEvent(hit, noteEvents);
    if (matched) {
      onSelectNote(matched.noteUid, {
        left: event.clientX,
        top: event.clientY,
        height: 18,
      });
    }
  };

  useEffect(() => {
    if (!measureGeometry || !rendererRef.current) return;
    rendererRef.current.syncCursor?.(cursorTarget ?? null);
  }, [measureGeometry, cursorTarget]);

  // Continuous smooth horizontal scroll tracking during playback (~30% from left edge)
  useEffect(() => {
    if (!measureGeometry || layoutMode !== "horizontal" || manualScrollPaused) {
      return;
    }
    const scroller = scrollContainerRef.current;
    if (!scroller) return;

    const applyScrollForFrame = (frame: PlaybackFrame | null) => {
      if (!frame || frame.state !== "playing") return;
      let targetX: number | null = rendererRef.current?.getCursorOffsetX?.() ?? null;

      if (cursorTarget) {
        const geo = measureGeometry.find((g) => g.measureIndex === cursorTarget.measureIndex);
        const bounds = measureTimeBounds.current.get(cursorTarget.measureIndex);
        if (geo && geo.left !== undefined && geo.width !== undefined && geo.width > 0 && bounds) {
          const span = Math.max(0.1, bounds.endSec - bounds.startSec);
          const ratio = Math.max(0, Math.min(1, (frame.scoreSec - bounds.startSec) / span));
          const interpX = geo.left + ratio * geo.width;
          targetX = targetX !== null ? targetX * 0.35 + interpX * 0.65 : interpX;
        }
      }

      if (targetX === null) return;
      const desiredScrollLeft = Math.max(0, targetX - scroller.clientWidth * 0.3);
      programmaticScrollUntilRef.current = Date.now() + 80;
      scroller.scrollLeft = desiredScrollLeft;
    };

    applyScrollForFrame(playbackFrameChannel ? playbackFrameChannel.getSnapshot() : playbackFrame);
    if (!playbackFrameChannel) return;
    return playbackFrameChannel.subscribe(() => {
      applyScrollForFrame(playbackFrameChannel.getSnapshot());
    });
  }, [measureGeometry, layoutMode, playbackFrame, playbackFrameChannel, manualScrollPaused, cursorTarget]);

  // Page mode: keep cursor visible with a single vertical scroll only when it leaves the viewport.
  // Defers measurement to rAF so we do not force synchronous layout right after syncCursor() writes styles.
  useEffect(() => {
    if (!measureGeometry || layoutMode !== "page" || playbackFrame?.state !== "playing") return;
    const scroller = scrollContainerRef.current;
    if (!scroller) return;
    const checkScroll = () => {
      const cursorEl =
        rendererRef.current?.getCursorElement?.() ??
        scroller.querySelector<HTMLElement>("img[id^='cursorImg']");
      if (!cursorEl) return;
      const sr = scroller.getBoundingClientRect();
      const cr = cursorEl.getBoundingClientRect();
      if (cr.height <= 0) return;
      if (cr.top < sr.top + 8 || cr.bottom > sr.bottom - 8) {
        programmaticScrollUntilRef.current = Date.now() + 80;
        scroller.scrollTop += cr.top - sr.top - sr.height * 0.25;
      }
    };
    if (typeof requestAnimationFrame === "function") {
      const id = requestAnimationFrame(checkScroll);
      return () => cancelAnimationFrame(id);
    }
    checkScroll();
  }, [measureGeometry, layoutMode, playbackFrame?.state, cursorTarget]);

  const markManualScroll = () => {
    if (layoutMode === "horizontal" && playbackFrame?.state === "playing") {
      setManualScrollPaused(true);
    }
  };

  const handleContainerScroll = () => {
    if (Date.now() <= programmaticScrollUntilRef.current) return;
    markManualScroll();
  };

  if (!xmlString) {
    return (
      <div data-testid="score-viewer" data-layout-mode={layoutMode}>
        {emptyState ?? "请上传 MusicXML 乐谱。"}
      </div>
    );
  }

  return (
    <div
      data-testid="score-viewer"
      data-layout-mode={layoutMode}
      data-active-measure={selectedMeasureIndex !== null ? String(selectedMeasureIndex) : undefined}
      data-selected-slice={selectedSliceId ?? undefined}
      data-selected-note={selectedNoteUid ?? undefined}
      data-spotlight-chunk-id={spotlightChunk?.chunkId ?? undefined}
      data-spotlight-measures={
        spotlightChunk
          ? `${spotlightChunk.startMeasureIndex}-${spotlightChunk.endMeasureIndex}`
          : undefined
      }
      data-scaffolding-level={fadingScaffolding ? `L${fadingScaffolding.level}` : undefined}
      data-scaffolding-peek={fadingScaffolding?.peekActive ? "true" : undefined}
      className="flex min-h-0 flex-1 flex-col overflow-hidden rounded-xl border border-slate-200 bg-white px-2 py-1 shadow-sm"
    >
      <div
        data-testid="score-viewer-header"
        className="mb-1 flex shrink-0 items-center justify-between gap-1.5 border-b border-slate-100 pb-1 text-xs"
      >
        <div className="flex items-center gap-2 text-slate-600">
          <span className="score-heading shrink-0 whitespace-nowrap font-semibold text-slate-800">乐谱画布</span>
          <ChunkCueEditorTrigger
            motorChunks={motorChunks}
            chunkJunctions={chunkJunctions}
            performanceCues={performanceCues}
            selectedMeasureIndex={selectedMeasureIndex}
            measureCount={scoreDoc?.measureCount ?? measureRisks.length}
            chunkEditingEnabled={chunkEditingEnabled}
            hasChunkOverrides={hasChunkOverrides}
            hasCueOverrides={hasCueOverrides}
            onSplitChunkAtMeasure={onSplitChunkAtMeasure}
            onMergeChunkBoundary={onMergeChunkBoundary}
            onResetChunkOverrides={onResetChunkOverrides}
            onUpsertCueOverride={onUpsertCueOverride}
            onRemoveCueOverride={onRemoveCueOverride}
            onResetCueOverrides={onResetCueOverrides}
            onPolishCueLabel={onPolishCueLabel}
            polishingCueId={polishingCueId}
          />
          <span className="hidden shrink-0 items-center gap-1 px-1 py-0.5 text-[11px] text-amber-800 xl:inline-flex">
            <span className="h-2 w-2 rounded-full bg-amber-400" />
            警告
          </span>
          <span className="hidden shrink-0 items-center gap-1 px-1 py-0.5 text-[11px] text-red-700 xl:inline-flex">
            <span className="h-2 w-2 rounded-full bg-red-500" />
            高风险
          </span>
          <span className="hidden shrink-0 items-center gap-1 px-1 py-0.5 text-[11px] text-violet-700 xl:inline-flex">
            <span className="h-2 w-2 rounded-full bg-violet-600" />
            变更
          </span>
          <span className="hidden shrink-0 truncate text-[11px] text-slate-500 2xl:inline">
            {hideFingers ? "点击音符跳到对应位置" : "点击任意音符可编辑指法"}
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          {manualScrollPaused && playbackFrame?.state === "playing" && (
            <button
              type="button"
              data-testid="recenter-cursor-btn"
              onClick={() => setManualScrollPaused(false)}
              className="shrink-0 whitespace-nowrap rounded-full border border-blue-300 bg-blue-600 px-2.5 py-0.5 text-[11px] font-semibold text-white shadow-xs hover:bg-blue-700"
            >
              回到游标
            </button>
          )}

          <div
            className="inline-flex shrink-0 items-center rounded-md border border-slate-200 bg-slate-50 p-0.5 text-xs font-medium"
            role="group"
            aria-label="乐谱缩放"
          >
            <button
              type="button"
              data-testid="score-zoom-out-btn"
              aria-label="缩小乐谱"
              disabled={scoreZoom <= 0.5}
              onClick={() =>
                setScoreZoom(Math.max(0.5, Math.round((scoreZoom - 0.1) * 100) / 100))
              }
              className="rounded px-1.5 py-0.5 text-slate-700 hover:bg-white disabled:cursor-not-allowed disabled:opacity-40"
            >
              -
            </button>
            <button
              type="button"
              data-testid="score-zoom-label"
              title="恢复自动缩放"
              aria-label={`乐谱缩放 ${Math.round(scoreZoom * 100)}%，恢复自动缩放`}
              onClick={() => setScoreZoom(null)}
              className="min-w-[34px] rounded py-0.5 text-center text-[11px] text-slate-700 hover:bg-white"
            >
              {Math.round(scoreZoom * 100)}%
            </button>
            <button
              type="button"
              data-testid="score-zoom-in-btn"
              aria-label="放大乐谱"
              disabled={scoreZoom >= 1.4}
              onClick={() =>
                setScoreZoom(Math.min(1.4, Math.round((scoreZoom + 0.1) * 100) / 100))
              }
              className="rounded px-1.5 py-0.5 text-slate-700 hover:bg-white disabled:cursor-not-allowed disabled:opacity-40"
            >
              +
            </button>
          </div>

          {onLayoutModeChange && (
            <div
              className="inline-flex shrink-0 rounded-md border border-slate-200 bg-slate-50 p-0.5 text-xs font-medium"
              role="group"
              aria-label="乐谱排版模式"
            >
              <button
                type="button"
                data-testid="layout-horizontal-btn"
                aria-pressed={layoutMode === "horizontal"}
                onClick={() => onLayoutModeChange("horizontal")}
                className={`whitespace-nowrap rounded px-1.5 py-0.5 transition ${
                  layoutMode === "horizontal"
                    ? "bg-white text-slate-900 shadow-xs"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                横向卷轴
              </button>
              <button
                type="button"
                data-testid="layout-page-btn"
                aria-pressed={layoutMode === "page"}
                onClick={() => onLayoutModeChange("page")}
                className={`whitespace-nowrap rounded px-1.5 py-0.5 transition ${
                  layoutMode === "page"
                    ? "bg-white text-slate-900 shadow-xs"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                多行分页
              </button>
            </div>
          )}

          {reading && onReadingModeChange && (
            <button type="button" data-testid="reading-fingers" className="reading-mode"
              title="在谱面和练习提示中一同切换指法，不会修改乐谱"
              onClick={() => onReadingModeChange(hideFingers ? "focused" : "unmarked")}>
              {hideFingers ? "显示指法" : "隐藏指法"}
            </button>
          )}
          {onReadingModeChange && (
            <button type="button" data-testid="reading-mode" className="reading-mode"
              aria-label={reading ? "退出专注读谱" : "专注读谱"}
              aria-pressed={reading} onClick={() => onReadingModeChange(reading ? "normal" : "focused")}
              title={reading ? "退出专注读谱（Esc）" : "收起键盘和工具栏，扩大读谱区域"}>
              <StudioIcon name={reading ? "collapse" : "expand"} size={15} />
              <span>{reading ? "退出专注" : "专注读谱"}</span>
            </button>
          )}
          {selectedMeasureIndex !== null && (
            <span
              data-testid="active-measure-badge"
              className="shrink-0 whitespace-nowrap rounded-md bg-blue-50 px-1.5 py-1 text-xs font-semibold text-blue-700"
            >
              <span className="hidden lg:inline">当前: </span>第 {selectedMeasureIndex + 1} 小节
            </span>
          )}
        </div>
      </div>

      <VariantDiffBanner
        inspectedClusterInstance={inspectedClusterInstance}
        inspectedClusterLabel={inspectedClusterLabel}
        onCloseInspectCluster={onCloseInspectCluster}
      />

      {!hideFingers && anchoredNotes.length > 0 && (
        <div
          data-testid="anchor-indicators"
          className="mb-1 flex shrink-0 items-center gap-1.5 overflow-x-auto rounded-lg border border-red-100 bg-red-50/50 px-2.5 py-0.5 text-xs"
        >
          <span className="shrink-0 font-semibold text-red-700">
            锚点 ({anchoredNotes.length}):
          </span>
          {anchoredNotes.map((anchor) => (
            <button
              key={anchor.noteUid}
              type="button"
              data-anchor-note-uid={anchor.noteUid}
              onClick={() => {
                if (onSelectNote) {
                  onSelectNote(anchor.noteUid);
                } else {
                  onSelectMeasure?.(anchor.measureIndex);
                }
              }}
              className={`inline-flex shrink-0 items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium transition ${
                anchor.isConflict
                  ? "border-red-400 bg-red-100 text-red-800"
                  : "border-red-200 bg-white text-red-700 hover:bg-red-50"
              }`}
              title={`第 ${anchor.measureIndex + 1} 小节 ${midiToPitchLabel(anchor.midi)} 指法锚点: ${anchor.finger}`}
            >
              <span className="h-1.5 w-1.5 rounded-full bg-red-600" />
              <span>
                第{anchor.measureIndex + 1}小节 {midiToPitchLabel(anchor.midi)} ({anchor.hand === "RH" ? "右手" : "左手"}): {anchor.finger}
              </span>
            </button>
          ))}
        </div>
      )}

      {renderError && (
        <div className="mb-2 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700">
          渲染错误: {renderError}
        </div>
      )}

      <div className="flex min-h-0 flex-1 items-stretch gap-2">
        <div
          ref={scrollContainerRef}
          data-testid="score-scroll-container"
          aria-busy={!measureGeometry && !renderError}
          onWheel={markManualScroll}
          onPointerDown={markManualScroll}
          onScroll={handleContainerScroll}
          className={`relative min-h-0 min-w-0 flex-1 rounded-lg border border-slate-100 ${
            layoutMode === "horizontal"
              ? playbackFrame?.state === "playing"
                ? "overflow-x-auto overflow-y-hidden"
                : "overflow-x-auto overflow-y-auto"
              : "flex items-start overflow-auto"
          }`}
          style={{ overscrollBehavior: "contain" }}
        >
          {layoutMode === "page" && measureRisks.length > 0 && (
            <div className="sticky left-0 z-10 shrink-0 bg-white px-1">
              <MarginRiskGutter
                measures={measureRisks}
                selectedMeasureIndex={selectedMeasureIndex}
                measureGeometry={measureGeometry}
                orientation="vertical"
                onSelectMeasure={(m) => onSelectMeasure?.(m)}
              />
            </div>
          )}

          {layoutMode === "horizontal" && measureRisks.length > 0 && (
            <div className="sticky top-0 z-10 border-b border-slate-100 bg-white/90 px-1.5 py-0.5 backdrop-blur-xs">
              <MarginRiskGutter
                measures={measureRisks}
                selectedMeasureIndex={selectedMeasureIndex}
                measureGeometry={measureGeometry}
                orientation="horizontal"
                onSelectMeasure={(m) => onSelectMeasure?.(m)}
              />
            </div>
          )}

          <div
            ref={osmdContainerRef}
            data-testid="osmd-canvas-surface"
            onClick={handleSurfaceClick}
            className={layoutMode === "horizontal" ? "min-w-full cursor-pointer" : "min-w-0 flex-1 cursor-pointer"}
          />
          {!measureGeometry && !renderError && (
            <div className="absolute inset-x-0 top-12 text-center text-sm text-teal-800" role="status">
              正在排版乐谱…
            </div>
          )}

          {blindCurtainActive && !blindPeeking && (
            <div
              data-testid="cold-probe-blind-curtain"
              className="absolute inset-0 z-20 flex flex-col items-center justify-center gap-3 rounded-lg bg-slate-900/95 p-6 text-center text-white backdrop-blur-xs"
            >
              <span className="rounded-full border border-teal-400/50 bg-teal-500/20 px-3 py-0.5 text-xs font-semibold text-teal-200">
                Chaffin 盲考冷启动检索 · 乐谱已隐藏
              </span>
              <div className="text-sm font-semibold text-white">
                {blindProbeLabel || "按 1 小节 Count-In 零助跑直接起弹"}
              </div>
              <p className="max-w-md text-xs text-slate-300">
                随时按 B0 / F 键或下方按钮瞬时偷看 1.5s 乐谱与指法（不计入错音）。
              </p>
              {onTriggerBlindPeek && (
                <button
                  type="button"
                  data-testid="cold-probe-peek-btn"
                  onClick={onTriggerBlindPeek}
                  className="min-h-[44px] min-w-[44px] rounded-lg border border-teal-300 bg-teal-600 px-4 py-2 text-xs font-semibold text-white hover:bg-teal-500"
                >
                  瞬时偷看乐谱与指法 1.5s (B0 / F)
                </button>
              )}
            </div>
          )}

          {blindCurtainActive && blindPeeking && (
            <div
              data-testid="cold-probe-peek-active-badge"
              className="pointer-events-none absolute top-2 right-2 z-20 rounded-full border border-amber-300 bg-amber-50/95 px-3 py-1 text-xs font-semibold text-amber-900 shadow-xs"
            >
              瞬时偷看中 · 1.5s（B0 / F 不计入错音）
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
