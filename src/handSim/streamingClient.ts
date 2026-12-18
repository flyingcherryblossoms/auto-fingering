import type { Hand } from "../domain/types";
import type { HandSimClient } from "./client";
import type {
  HandSimCacheStats,
  HandSimFrame,
  HandSimHandState,
  HandSimRequest,
  HandSimResponse,
  Vec3Mm,
} from "./protocol";

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function lerpVec3(a: Vec3Mm, b: Vec3Mm, t: number): Vec3Mm {
  return [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];
}

function lerpTips(
  a: [Vec3Mm, Vec3Mm, Vec3Mm, Vec3Mm, Vec3Mm],
  b: [Vec3Mm, Vec3Mm, Vec3Mm, Vec3Mm, Vec3Mm],
  t: number
): [Vec3Mm, Vec3Mm, Vec3Mm, Vec3Mm, Vec3Mm] {
  return [
    lerpVec3(a[0], b[0], t),
    lerpVec3(a[1], b[1], t),
    lerpVec3(a[2], b[2], t),
    lerpVec3(a[3], b[3], t),
    lerpVec3(a[4], b[4], t),
  ];
}

function interpolateHandState(
  a: HandSimHandState,
  b: HandSimHandState,
  t: number
): HandSimHandState {
  const nearest = t < 0.5 ? a : b;
  const distalJointPositionsMm =
    a.distalJointPositionsMm && b.distalJointPositionsMm
      ? lerpTips(a.distalJointPositionsMm, b.distalJointPositionsMm, t)
      : nearest.distalJointPositionsMm;

  return {
    jointAngles: a.jointAngles.map((val, idx) => lerp(val, b.jointAngles[idx] ?? val, t)),
    tipPositionsMm: lerpTips(a.tipPositionsMm, b.tipPositionsMm, t),
    wristMm: lerpVec3(a.wristMm, b.wristMm, t),
    hidden: nearest.hidden,
    timingDeviation: nearest.timingDeviation,
    unorderedArpeggio: nearest.unorderedArpeggio,
    reasons: [...nearest.reasons],
    maxOverlapMm: Math.max(a.maxOverlapMm, b.maxOverlapMm),
    ...(distalJointPositionsMm ? { distalJointPositionsMm } : {}),
  };
}

export function interpolateHandSimFrames(
  a: HandSimFrame,
  b: HandSimFrame,
  timeSec: number
): HandSimFrame {
  const span = b.timeSec - a.timeSec;
  if (span <= 1e-9 || timeSec <= a.timeSec) return a;
  if (timeSec >= b.timeSec) return b;
  const t = Math.max(0, Math.min(1, (timeSec - a.timeSec) / span));
  const nearest = t < 0.5 ? a : b;

  return {
    timeSec,
    hands: {
      LH: interpolateHandState(a.hands.LH, b.hands.LH, t),
      RH: interpolateHandState(a.hands.RH, b.hands.RH, t),
    },
    keyDepthsMm: a.keyDepthsMm.map((d, idx) => lerp(d, b.keyDepthsMm[idx] ?? d, t)),
    ...(nearest.extraMidis ? { extraMidis: [...nearest.extraMidis] } : {}),
  };
}

export function sampleFramesAt(
  frames: readonly HandSimFrame[],
  scoreSec: number
): HandSimFrame | null {
  if (frames.length === 0) return null;
  if (scoreSec <= frames[0].timeSec) return frames[0];
  if (scoreSec >= frames[frames.length - 1].timeSec) return frames[frames.length - 1];

  let lo = 0;
  let hi = frames.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].timeSec <= scoreSec) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const a = frames[lo];
  const b = frames[hi];
  if (Math.abs(a.timeSec - scoreSec) <= 1e-7) return a;
  if (Math.abs(b.timeSec - scoreSec) <= 1e-7) return b;
  return interpolateHandSimFrames(a, b, scoreSec);
}

export interface WindowSlice {
  index: number;
  windowStartSec: number;
  windowEndSec: number;
  frames: HandSimFrame[];
}

/**
 * Stores streamed simulation windows independently by index so unloaded gaps never
 * produce cross-window false interpolation while ready windows sample deterministically.
 */
export class ScoreWindowTimeline {
  readonly contactsHash: string;
  sampleRateHz: number;
  windowSizeSec: number;
  scoreStartSec: number;
  scoreEndSec: number;
  totalWindows: number;
  complete = false;
  lastCacheStats: HandSimCacheStats | null = null;

  private readonly windows = new Map<number, WindowSlice>();

  constructor(contactsHash: string, sampleRateHz = 60) {
    this.contactsHash = contactsHash;
    this.sampleRateHz = sampleRateHz;
    this.windowSizeSec = 1.0;
    this.scoreStartSec = 0;
    this.scoreEndSec = 0;
    this.totalWindows = 1;
  }

  get readyCount(): number {
    return this.windows.size;
  }

  getReadyIndices(): number[] {
    return Array.from(this.windows.keys()).sort((a, b) => a - b);
  }

  private windowBounds(idx: number): [number, number] {
    const t0 = this.scoreStartSec + idx * this.windowSizeSec;
    const t1 =
      idx >= this.totalWindows - 1
        ? this.scoreEndSec
        : Math.min(this.scoreEndSec, t0 + this.windowSizeSec);
    return [t0, Math.max(t0, t1)];
  }

  mergeResponse(response: HandSimResponse): number {
    if (response.contactsHash !== this.contactsHash) return 0;

    this.sampleRateHz = response.sampleRateHz;
    if (response.windowSizeSec !== undefined) {
      this.windowSizeSec = response.windowSizeSec;
    }
    if (response.scoreStartSec !== undefined) {
      this.scoreStartSec = response.scoreStartSec;
    }
    if (response.scoreEndSec !== undefined) {
      this.scoreEndSec = response.scoreEndSec;
    }
    if (response.totalWindows !== undefined) {
      this.totalWindows = Math.max(1, response.totalWindows);
    }
    if (response.cacheStats !== undefined) {
      this.lastCacheStats = response.cacheStats;
    }

    const sortedFrames = response.frames.slice().sort((a, b) => a.timeSec - b.timeSec);
    let newlyAdded = 0;

    if (response.readyWindowIndices && response.totalWindows !== undefined) {
      if (this.scoreEndSec <= this.scoreStartSec && sortedFrames.length > 0) {
        this.scoreStartSec = Math.min(0, response.windowStartSec);
        this.scoreEndSec = Math.max(
          response.windowEndSec,
          sortedFrames[sortedFrames.length - 1].timeSec
        );
      }

      const respHasSpan = response.windowEndSec - response.windowStartSec > 1e-6;
      const neededIndices = response.readyWindowIndices.filter((idx) => {
        if (this.windows.has(idx)) return false;
        if (!respHasSpan) return true;
        const [w0, w1] = this.windowBounds(idx);
        // Only populate windows whose interior actually overlaps this response's frame range;
        // prevents a single shared boundary frame (e.g. t=3.000 from [0,3]) from creating a
        // 1-frame ghost window for [3,4] that permanently freezes playback across that second.
        return w1 > response.windowStartSec + 1e-6 && w0 < response.windowEndSec - 1e-6;
      });
      if (neededIndices.length > 0 && sortedFrames.length > 0) {
        const neededSet = new Set(neededIndices);
        const buckets = new Map<number, HandSimFrame[]>();
        const step = Math.max(1e-6, this.windowSizeSec);
        const maxIdx = this.totalWindows - 1;
        for (let i = 0; i < sortedFrames.length; i++) {
          const f = sortedFrames[i];
          const rawIdx = Math.floor((f.timeSec - this.scoreStartSec) / step);
          const clampedIdx = Math.max(0, Math.min(maxIdx, rawIdx));
          // Assign frame to its primary window and also adjacent boundary window if within 1e-6.
          for (let cand = Math.max(0, clampedIdx - 1); cand <= Math.min(maxIdx, clampedIdx + 1); cand++) {
            if (!neededSet.has(cand)) continue;
            const [w0, w1] = this.windowBounds(cand);
            if (f.timeSec >= w0 - 1e-6 && f.timeSec <= w1 + 1e-6) {
              let list = buckets.get(cand);
              if (!list) {
                list = [];
                buckets.set(cand, list);
              }
              list.push(f);
            }
          }
        }
        for (const idx of neededIndices) {
          const sliceFrames = buckets.get(idx);
          if (!sliceFrames || sliceFrames.length === 0) continue;
          const [w0, w1] = this.windowBounds(idx);
          const expectedSpan = w1 - w0;
          const actualSpan = sliceFrames[sliceFrames.length - 1].timeSec - sliceFrames[0].timeSec;
          if (expectedSpan > 0.05 && (sliceFrames.length < 2 || actualSpan < 1e-4)) {
            continue;
          }
          this.windows.set(idx, {
            index: idx,
            windowStartSec: w0,
            windowEndSec: w1,
            frames: sliceFrames,
          });
          newlyAdded += 1;
        }
      }

      // Single-batch fallback if custom window bounds had trailing frames outside standard grid
      if (newlyAdded === 0 && sortedFrames.length > 0 && this.windows.size === 0) {
        const idx = response.readyWindowIndices[0] ?? 0;
        this.windows.set(idx, {
          index: idx,
          windowStartSec: response.windowStartSec,
          windowEndSec: response.windowEndSec,
          frames: sortedFrames,
        });
        newlyAdded = 1;
      }

      this.complete = response.complete && this.windows.size >= this.totalWindows;
    } else if (!this.windows.has(0) && sortedFrames.length > 0) {
      this.scoreStartSec = response.windowStartSec;
      this.scoreEndSec = response.windowEndSec;
      this.totalWindows = 1;
      this.windows.set(0, {
        index: 0,
        windowStartSec: response.windowStartSec,
        windowEndSec: response.windowEndSec,
        frames: sortedFrames,
      });
      this.complete = response.complete;
      newlyAdded = 1;
    } else if (response.complete && this.windows.size >= this.totalWindows) {
      this.complete = true;
    }

    return newlyAdded;
  }

  private findWindowForTime(scoreSec: number): WindowSlice | null {
    if (this.windows.size === 0) return null;

    const step = Math.max(1e-6, this.windowSizeSec);
    const maxIdx = Math.max(0, this.totalWindows - 1);
    const rawIdx = Math.floor((scoreSec - this.scoreStartSec) / step);
    const estIdx = Math.max(0, Math.min(maxIdx, rawIdx));

    // O(1) direct neighborhood probe before any fallback.
    let boundaryFallback: WindowSlice | null = null;
    for (let idx = Math.max(0, estIdx - 1); idx <= Math.min(maxIdx, estIdx + 1); idx++) {
      const win = this.windows.get(idx);
      if (!win) continue;
      if (scoreSec >= win.windowStartSec - 1e-6 && scoreSec <= win.windowEndSec + 1e-6) {
        if (scoreSec < win.windowEndSec - 1e-6 || win.index === maxIdx) {
          return win;
        }
        boundaryFallback = win;
      }
    }
    if (boundaryFallback) return boundaryFallback;

    const first = this.windows.get(0);
    if (first && scoreSec < first.windowStartSec) {
      return first;
    }
    const last = this.windows.get(maxIdx);
    if (last && scoreSec > last.windowEndSec) {
      return last;
    }

    // Fallback for non-uniform custom window bounds
    for (const win of this.windows.values()) {
      if (scoreSec >= win.windowStartSec - 1e-6 && scoreSec <= win.windowEndSec + 1e-6) {
        return win;
      }
    }
    return null;
  }

  hasCoverageFor(scoreSec: number): boolean {
    return this.findWindowForTime(scoreSec) !== null;
  }

  sampleAt(scoreSec: number): HandSimFrame | null {
    const win = this.findWindowForTime(scoreSec);
    if (!win) return null;
    return sampleFramesAt(win.frames, scoreSec);
  }

  getFramesNear(minSec: number, maxSec: number): HandSimFrame[] {
    if (this.windows.size === 0) return [];
    const out: HandSimFrame[] = [];
    const step = Math.max(1e-6, this.windowSizeSec);
    const maxIdx = Math.max(0, this.totalWindows - 1);
    const loIdx = Math.max(0, Math.floor((minSec - this.scoreStartSec) / step) - 1);
    const hiIdx = Math.min(maxIdx, Math.ceil((maxSec - this.scoreStartSec) / step) + 1);
    for (let idx = loIdx; idx <= hiIdx; idx++) {
      const win = this.windows.get(idx);
      if (!win) continue;
      if (win.windowEndSec < minSec - 1e-6 || win.windowStartSec > maxSec + 1e-6) continue;
      for (const fr of win.frames) {
        if (fr.timeSec < minSec - 1e-6 || fr.timeSec > maxSec + 1e-6) continue;
        if (out.length > 0 && fr.timeSec <= out[out.length - 1].timeSec + 1e-6) continue;
        out.push(fr);
      }
    }
    return out;
  }
}

export function buildPriorityWindowRange(
  focusSec: number | undefined,
  contacts: readonly { startSec: number; endSec: number }[]
): { windowStartSec?: number; windowEndSec?: number } {
  if (focusSec === undefined || contacts.length === 0) return {};
  const minStart = Math.min(0, ...contacts.map((c) => c.startSec));
  const maxEnd = Math.max(...contacts.map((c) => c.endSec)) + 0.25;
  if (maxEnd - minStart <= 1.25) return {};
  const wStart = Math.max(minStart, focusSec - 0.5);
  const wEnd = Math.min(maxEnd, Math.max(wStart + 3.0, focusSec + 2.5));
  return { windowStartSec: wStart, windowEndSec: wEnd };
}

export interface StreamingHandlers {
  onUpdate: (timeline: ScoreWindowTimeline, response: HandSimResponse) => void;
  onUnavailable: () => void;
  isCurrent: () => boolean;
}

export interface StreamingClientOptions {
  useWebSocket?: boolean;
  pollWaitMs?: number;
  maxEmptyPolls?: number;
}

function linkAbortSignal(parent: AbortSignal | undefined): AbortController {
  const child = new AbortController();
  if (parent) {
    if (parent.aborted) {
      child.abort(parent.reason);
    } else {
      parent.addEventListener("abort", () => child.abort(parent.reason), { once: true });
    }
  }
  return child;
}

/**
 * Coordinates priority window loading, progressive WS/HTTP background streaming,
 * and AbortSignal cancellation on rapid scrub or anchor edits.
 */
export class StreamingHandSimClient {
  private readonly client: HandSimClient;
  private readonly useWebSocket: boolean;
  private readonly pollWaitMs: number;
  private readonly maxEmptyPolls: number;
  private focusAbortController: AbortController | null = null;

  constructor(client: HandSimClient, options: StreamingClientOptions = {}) {
    this.client = client;
    this.useWebSocket =
      options.useWebSocket ?? (!client.usesCustomFetch && typeof WebSocket !== "undefined");
    this.pollWaitMs = options.pollWaitMs ?? 200;
    this.maxEmptyPolls = options.maxEmptyPolls ?? 40;
  }

  abortFocus(): void {
    if (this.focusAbortController) {
      this.focusAbortController.abort();
      this.focusAbortController = null;
    }
  }

  async runStream(
    request: HandSimRequest,
    timeline: ScoreWindowTimeline,
    signal: AbortSignal,
    handlers: StreamingHandlers
  ): Promise<void> {
    if (signal.aborted || !handlers.isCurrent()) return;

    const firstRes = await this.client.simulateWindow(request, signal);
    if (signal.aborted || !handlers.isCurrent()) return;
    if (!firstRes || firstRes.contactsHash !== request.contactsHash) {
      handlers.onUnavailable();
      return;
    }

    timeline.mergeResponse(firstRes);
    handlers.onUpdate(timeline, firstRes);
    if (timeline.complete) {
      return;
    }

    if (this.useWebSocket && this.client.getWebSocketUrl()) {
      const wsCompleted = await this.streamViaWebSocket(request, timeline, signal, handlers);
      if (wsCompleted || signal.aborted || !handlers.isCurrent()) {
        return;
      }
    }

    await this.pollRemainingWindows(request.contactsHash, request.sampleRateHz, timeline, signal, handlers);
  }

  async prioritizeFocus(
    request: HandSimRequest,
    timeline: ScoreWindowTimeline,
    sessionSignal: AbortSignal,
    handlers: Pick<StreamingHandlers, "onUpdate" | "isCurrent">,
    expectedEpoch: number,
    getLatestEpoch: () => number
  ): Promise<void> {
    this.abortFocus();
    if (sessionSignal.aborted || !handlers.isCurrent()) return;
    if (request.focusSec !== undefined && timeline.hasCoverageFor(request.focusSec)) {
      return;
    }

    const focusController = linkAbortSignal(sessionSignal);
    this.focusAbortController = focusController;

    const response = await this.client.simulateWindow(request, focusController.signal);
    if (this.focusAbortController === focusController) {
      this.focusAbortController = null;
    }

    if (
      focusController.signal.aborted ||
      sessionSignal.aborted ||
      !handlers.isCurrent() ||
      expectedEpoch !== getLatestEpoch() ||
      !response ||
      response.contactsHash !== timeline.contactsHash
    ) {
      return;
    }

    timeline.mergeResponse(response);
    handlers.onUpdate(timeline, response);
  }

  private async pollRemainingWindows(
    contactsHash: string,
    sampleRateHz: number | undefined,
    timeline: ScoreWindowTimeline,
    signal: AbortSignal,
    handlers: Pick<StreamingHandlers, "onUpdate" | "isCurrent">
  ): Promise<void> {
    let emptyPolls = 0;
    while (!timeline.complete && !signal.aborted && handlers.isCurrent()) {
      const excludeIndices = timeline.getReadyIndices();
      const batch = await this.client.fetchWindows(
        contactsHash,
        {
          excludeIndices,
          sampleRateHz,
          waitMs: this.pollWaitMs,
        },
        signal
      );
      if (signal.aborted || !handlers.isCurrent() || !batch) return;
      if (batch.contactsHash !== timeline.contactsHash) return;

      const added = timeline.mergeResponse(batch);
      if (added > 0 || batch.complete) {
        emptyPolls = 0;
        handlers.onUpdate(timeline, batch);
      } else {
        emptyPolls += 1;
        if (emptyPolls >= this.maxEmptyPolls) return;
      }

      if (timeline.complete || (batch.complete && added === 0)) return;
    }
  }

  private streamViaWebSocket(
    request: HandSimRequest,
    timeline: ScoreWindowTimeline,
    signal: AbortSignal,
    handlers: Pick<StreamingHandlers, "onUpdate" | "isCurrent">
  ): Promise<boolean> {
    const wsUrl = this.client.getWebSocketUrl();
    if (!wsUrl || typeof WebSocket === "undefined") {
      return Promise.resolve(false);
    }

    return new Promise<boolean>((resolve) => {
      let settled = false;
      const ws = new WebSocket(wsUrl);

      const finish = (completed: boolean) => {
        if (settled) return;
        settled = true;
        signal.removeEventListener("abort", onAbort);
        if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
          ws.close();
        }
        resolve(completed);
      };

      const onAbort = () => finish(true);
      if (signal.aborted) {
        finish(true);
        return;
      }
      signal.addEventListener("abort", onAbort, { once: true });

      ws.addEventListener("open", () => {
        if (settled || signal.aborted || !handlers.isCurrent()) {
          finish(true);
          return;
        }
        ws.send(
          JSON.stringify({
            type: "stream",
            request,
            excludeIndices: timeline.getReadyIndices(),
          })
        );
      });

      ws.addEventListener("message", (event) => {
        if (settled || signal.aborted || !handlers.isCurrent()) {
          finish(true);
          return;
        }
        try {
          const parsed = JSON.parse(String(event.data)) as HandSimResponse | { status?: string };
          if (!parsed || typeof parsed !== "object" || !("frames" in parsed)) {
            finish(false);
            return;
          }
          if (parsed.contactsHash !== timeline.contactsHash) {
            finish(false);
            return;
          }
          const added = timeline.mergeResponse(parsed);
          if (added > 0 || parsed.complete) {
            handlers.onUpdate(timeline, parsed);
          }
          if (timeline.complete) {
            finish(true);
          } else if (parsed.complete && added === 0 && parsed.frames.length === 0) {
            // Server finished streaming with no further frames to send.
            finish(true);
          }
        } catch {
          finish(false);
        }
      });

      ws.addEventListener("error", () => finish(false));
      ws.addEventListener("close", () => finish(timeline.complete));
    });
  }
}

export function isHandInvalidForPractice(state: HandSimHandState, maxOverlapMm: number): boolean {
  return (
    state.hidden ||
    state.timingDeviation ||
    state.unorderedArpeggio ||
    state.maxOverlapMm > maxOverlapMm ||
    state.reasons.length > 0
  );
}

export function isFullFrameValid(frame: HandSimFrame, maxOverlapMm: number): boolean {
  return (["LH", "RH"] as Hand[]).every(
    (hand) => !isHandInvalidForPractice(frame.hands[hand], maxOverlapMm)
  );
}
