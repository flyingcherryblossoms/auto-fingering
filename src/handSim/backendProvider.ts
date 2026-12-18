import type { HandPostureIndex } from "../components/handPostureModel";
import type { SpanPreset } from "../domain/types";
import { HandSimClient, type HandSimClientOptions } from "./client";
import {
  HAND_SIM_MAX_OVERLAP_MM,
  computeInvalidatedPhraseIds,
  computeKeyContactsHash,
  createHandSimRequest,
  extractKeyContacts,
  type HandSimCacheStats,
  type HandSimFrame,
  type KeyContactInput,
} from "./protocol";
import {
  type HandSimulationProvider,
  type HandSimulationStatus,
} from "./provider";
import {
  ScoreWindowTimeline,
  StreamingHandSimClient,
  buildPriorityWindowRange,
  interpolateHandSimFrames,
  isFullFrameValid,
  type StreamingClientOptions,
} from "./streamingClient";

export { interpolateHandSimFrames };

export interface BackendHandSimulationProviderOptions {
  client?: HandSimClient;
  clientOptions?: HandSimClientOptions;
  streaming?: boolean;
  streamingOptions?: StreamingClientOptions;
  sampleRateHz?: number;
  maxCachedScores?: number;
  sessionId?: string;
  retryUnavailableCooldownMs?: number;
}

function generateSessionId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `sim-${Math.random().toString(36).slice(2, 11)}`;
}

/**
 * Asynchronous MuJoCo backend simulation provider communicating with `/api/physics`.
 * Supports windowed priority streaming, content-hash LRU caching, phrase-scoped
 * invalidation, and clean degradation to target-only (`status = "unavailable"`).
 */
export class BackendHandSimulationProvider implements HandSimulationProvider {
  private readonly client: HandSimClient;
  private readonly streamingClient: StreamingHandSimClient;
  private readonly streamingEnabled: boolean;
  private readonly sampleRateHz: number;
  private readonly maxCachedScores: number;
  private readonly sessionId: string;
  private readonly retryUnavailableCooldownMs: number;

  private readonly timelines = new Map<string, ScoreWindowTimeline>();
  private readonly contactsByHash = new Map<string, KeyContactInput[]>();
  private readonly listeners = new Set<() => void>();

  private currentStatus: HandSimulationStatus = "unavailable";
  private currentHash: string | null = null;
  private lastSyncedHash: string | null = null;
  private currentContacts: KeyContactInput[] = [];
  private currentHandSpanProfile: SpanPreset | undefined;
  private lastPostureIndex: HandPostureIndex | null = null;
  private lastUnavailableAtMs = 0;
  private activeTimeline: ScoreWindowTimeline | null = null;
  private focusSec: number | undefined;
  private focusEpoch = 0;
  private requestSeq = 0;
  private inflightController: AbortController | null = null;
  private inflightFocus: {
    hash: string;
    epoch: number;
    startSec: number;
    endSec: number;
    lastSec: number;
  } | null = null;

  constructor(options: BackendHandSimulationProviderOptions = {}) {
    this.client = options.client ?? new HandSimClient(options.clientOptions);
    this.streamingClient = new StreamingHandSimClient(this.client, options.streamingOptions);
    this.streamingEnabled = options.streaming ?? !this.client.usesCustomFetch;
    this.sampleRateHz = options.sampleRateHz ?? 60;
    this.maxCachedScores = options.maxCachedScores ?? 2;
    this.sessionId = options.sessionId ?? generateSessionId();
    this.retryUnavailableCooldownMs = options.retryUnavailableCooldownMs ?? 4000;
  }

  get status(): HandSimulationStatus {
    return this.currentStatus;
  }

  subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private notify(): void {
    for (const listener of this.listeners) {
      listener();
    }
  }

  private cancelInflight(): void {
    this.inflightFocus = null;
    this.streamingClient.abortFocus();
    if (this.inflightController) {
      this.inflightController.abort();
      this.inflightController = null;
    }
  }

  dispose(): void {
    this.requestSeq += 1;
    this.focusEpoch += 1;
    this.cancelInflight();
    this.currentHash = null;
    this.activeTimeline = null;
    this.currentStatus = "unavailable";
    this.listeners.clear();
  }

  getCacheStats(): HandSimCacheStats | null {
    return this.activeTimeline?.lastCacheStats ?? null;
  }

  hasCoverageFor(scoreSec: number): boolean {
    return this.activeTimeline?.hasCoverageFor(scoreSec) ?? false;
  }

  isComplete(): boolean {
    return this.activeTimeline?.complete ?? false;
  }

  private storeTimelineLru(hash: string, timeline: ScoreWindowTimeline, contacts: KeyContactInput[]): void {
    this.timelines.delete(hash);
    this.timelines.set(hash, timeline);
    this.contactsByHash.delete(hash);
    this.contactsByHash.set(hash, contacts);
    while (this.timelines.size > this.maxCachedScores) {
      const oldestKey = this.timelines.keys().next().value;
      if (oldestKey === undefined) break;
      this.timelines.delete(oldestKey);
      this.contactsByHash.delete(oldestKey);
    }
  }

  setFocusSec(scoreSec: number): void {
    if (!Number.isFinite(scoreSec)) return;
    this.focusSec = scoreSec;

    if (
      this.currentStatus === "unavailable" &&
      this.lastPostureIndex &&
      !this.inflightController &&
      Date.now() - this.lastUnavailableAtMs >= this.retryUnavailableCooldownMs
    ) {
      void this.syncPostureIndex(this.lastPostureIndex, this.currentHandSpanProfile, scoreSec);
      return;
    }

    if (
      !this.streamingEnabled ||
      !this.activeTimeline ||
      !this.currentHash ||
      this.currentStatus === "unavailable" ||
      this.activeTimeline.complete
    ) {
      return;
    }

    let requestSec: number | null = null;
    if (!this.activeTimeline.hasCoverageFor(scoreSec)) {
      requestSec = scoreSec;
    } else if (!(this.inflightFocus && this.inflightFocus.hash === this.currentHash)) {
      const maxProbe = this.activeTimeline.scoreEndSec - 0.05;
      for (const offset of [0.5, 1.5, 2.5]) {
        const probeSec = Math.min(maxProbe, scoreSec + offset);
        if (probeSec > scoreSec && !this.activeTimeline.hasCoverageFor(probeSec)) {
          requestSec = probeSec;
          break;
        }
      }
    }
    if (requestSec === null) {
      return;
    }

    if (
      this.inflightFocus &&
      this.inflightFocus.hash === this.currentHash &&
      requestSec >= this.inflightFocus.startSec - 1e-6 &&
      requestSec <= this.inflightFocus.endSec + 1e-6 &&
      Math.abs(requestSec - this.inflightFocus.lastSec) < 0.35
    ) {
      this.inflightFocus.lastSec = requestSec;
      return;
    }

    const epoch = ++this.focusEpoch;
    const seq = this.requestSeq;
    const hash = this.currentHash;
    const timeline = this.activeTimeline;
    const contacts = this.currentContacts;
    const controller = this.inflightController ?? new AbortController();
    if (!this.inflightController) {
      this.inflightController = controller;
    }

    const priorityRange = buildPriorityWindowRange(requestSec, contacts);
    const rangeStart = priorityRange.windowStartSec ?? Math.max(0, requestSec - 0.5);
    const rangeEnd = priorityRange.windowEndSec ?? requestSec + 1.0;
    this.inflightFocus = {
      hash,
      epoch,
      startSec: rangeStart,
      endSec: rangeEnd,
      lastSec: requestSec,
    };

    const request = createHandSimRequest(contacts, {
      contactsHash: hash,
      sampleRateHz: this.sampleRateHz,
      handSpanProfile: this.currentHandSpanProfile,
      focusSec: requestSec,
      sessionId: this.sessionId,
      focusEpoch: epoch,
      ...priorityRange,
    });

    void this.streamingClient
      .prioritizeFocus(
        request,
        timeline,
        controller.signal,
        {
          isCurrent: () => seq === this.requestSeq && this.currentHash === hash,
          onUpdate: (updatedTimeline) => {
            if (seq !== this.requestSeq || this.currentHash !== hash) return;
            this.activeTimeline = updatedTimeline;
            this.currentStatus = "ready";
            this.notify();
          },
        },
        epoch,
        () => this.focusEpoch
      )
      .finally(() => {
        if (this.inflightFocus?.epoch === epoch) {
          this.inflightFocus = null;
        }
      });
  }

  async syncPostureIndex(
    postureIndex: HandPostureIndex | null,
    handSpanProfile?: SpanPreset,
    focusSec?: number
  ): Promise<void> {
    this.currentHandSpanProfile = handSpanProfile;
    this.lastPostureIndex = postureIndex;

    if (!postureIndex) {
      this.requestSeq += 1;
      this.focusEpoch += 1;
      this.cancelInflight();
      this.currentHash = null;
      this.activeTimeline = null;
      this.currentContacts = [];
      this.focusSec = undefined;
      if (this.currentStatus !== "unavailable") {
        this.currentStatus = "unavailable";
        this.notify();
      }
      return;
    }

    const contacts = extractKeyContacts(postureIndex);
    const contactsHash = computeKeyContactsHash(contacts);
    if (focusSec !== undefined && Number.isFinite(focusSec)) {
      this.focusSec = focusSec;
    } else if (this.currentHash !== contactsHash) {
      // Never carry over a previous score's playhead/focusSec into a newly switched score.
      this.focusSec = 0;
    }
    const cached = this.timelines.get(contactsHash);

    if (cached && cached.complete) {
      this.requestSeq += 1;
      this.cancelInflight();
      this.storeTimelineLru(contactsHash, cached, contacts);
      this.currentHash = contactsHash;
      this.lastSyncedHash = contactsHash;
      this.currentContacts = contacts;
      this.activeTimeline = cached;
      this.currentStatus = "ready";
      this.notify();
      return;
    }

    if (
      this.currentHash === contactsHash &&
      ((this.currentStatus === "loading" && this.inflightController !== null) ||
        (this.currentStatus === "ready" && cached))
    ) {
      if (this.focusSec !== undefined && cached && !cached.hasCoverageFor(this.focusSec)) {
        this.setFocusSec(this.focusSec);
      }
      return;
    }

    const prevHash =
      this.lastSyncedHash && this.lastSyncedHash !== contactsHash ? this.lastSyncedHash : undefined;
    const prevContacts = prevHash ? this.contactsByHash.get(prevHash) : undefined;
    const invalidatedPhraseIds =
      prevHash && prevContacts ? computeInvalidatedPhraseIds(prevContacts, contacts) : undefined;

    this.cancelInflight();
    const seq = ++this.requestSeq;
    const epoch = ++this.focusEpoch;
    const controller = new AbortController();
    this.inflightController = controller;
    this.currentHash = contactsHash;
    this.currentContacts = contacts;
    this.activeTimeline = cached ?? null;
    this.currentStatus = cached && cached.readyCount > 0 ? "ready" : "loading";
    this.notify();

    const health = await this.client.checkHealth(controller.signal);
    if (seq !== this.requestSeq || controller.signal.aborted) return;
    if (!health) {
      this.activeTimeline = null;
      this.currentStatus = "unavailable";
      this.lastUnavailableAtMs = Date.now();
      this.inflightController = null;
      this.notify();
      return;
    }

    if (!this.streamingEnabled) {
      const request = createHandSimRequest(contacts, {
        contactsHash,
        sampleRateHz: this.sampleRateHz,
        handSpanProfile,
      });
      const response = await this.client.simulate(request, controller.signal);
      if (seq !== this.requestSeq || controller.signal.aborted) return;

      this.inflightController = null;
      if (!response || response.contactsHash !== contactsHash) {
        this.activeTimeline = null;
        this.currentStatus = "unavailable";
        this.lastUnavailableAtMs = Date.now();
        this.notify();
        return;
      }

      const timeline = new ScoreWindowTimeline(contactsHash, response.sampleRateHz);
      timeline.mergeResponse(response);
      this.storeTimelineLru(contactsHash, timeline, contacts);
      this.lastSyncedHash = contactsHash;
      this.activeTimeline = timeline;
      this.currentStatus = "ready";
      this.notify();
      return;
    }

    const timeline = cached ?? new ScoreWindowTimeline(contactsHash, this.sampleRateHz);
    this.storeTimelineLru(contactsHash, timeline, contacts);

    const initialFocusSec = this.focusSec ?? 0;
    const priorityRange = buildPriorityWindowRange(initialFocusSec, contacts);
    const request = createHandSimRequest(contacts, {
      contactsHash,
      sampleRateHz: this.sampleRateHz,
      handSpanProfile,
      focusSec: this.focusSec ?? initialFocusSec,
      previousContactsHash: prevHash,
      invalidatedPhraseIds:
        invalidatedPhraseIds && invalidatedPhraseIds.length > 0 ? invalidatedPhraseIds : undefined,
      sessionId: this.sessionId,
      focusEpoch: epoch,
      ...priorityRange,
    });

    await this.streamingClient.runStream(request, timeline, controller.signal, {
      isCurrent: () => seq === this.requestSeq && this.currentHash === contactsHash,
      onUpdate: (updatedTimeline) => {
        if (seq !== this.requestSeq || this.currentHash !== contactsHash) return;
        this.lastSyncedHash = contactsHash;
        this.activeTimeline = updatedTimeline;
        this.currentStatus = "ready";
        this.notify();
      },
      onUnavailable: () => {
        if (seq !== this.requestSeq || this.currentHash !== contactsHash) return;
        if (timeline.readyCount === 0) {
          this.timelines.delete(contactsHash);
        }
        this.activeTimeline = null;
        this.currentStatus = "unavailable";
        this.lastUnavailableAtMs = Date.now();
        this.notify();
      },
    });

    if (this.inflightController === controller) {
      this.inflightController = null;
    }
  }

  getFrameAt(scoreSec: number): HandSimFrame | null {
    if (this.currentStatus !== "ready" || !this.activeTimeline) return null;
    return this.activeTimeline.sampleAt(scoreSec);
  }

  getPracticeFrame(onsetSec: number, durationSec: number): HandSimFrame | null {
    if (this.currentStatus !== "ready" || !this.activeTimeline) return null;
    const targetSec =
      durationSec > 0 ? onsetSec + Math.min(0.04, durationSec / 2) : onsetSec;
    const initial = this.activeTimeline.sampleAt(targetSec);
    if (!initial) return null;

    if (isFullFrameValid(initial, HAND_SIM_MAX_OVERLAP_MM)) return initial;

    const forwardLimit =
      durationSec > 0 ? onsetSec + Math.min(0.12, durationSec * 0.8) : onsetSec + 0.12;
    const candidates = this.activeTimeline.getFramesNear(onsetSec - 1e-6, forwardLimit);
    for (let i = candidates.length - 1; i >= 0; i--) {
      const candidate = candidates[i];
      if (candidate.timeSec > targetSec) continue;
      if (candidate.timeSec < onsetSec - 1e-6) break;
      if (isFullFrameValid(candidate, HAND_SIM_MAX_OVERLAP_MM)) return candidate;
    }
    for (let i = 0; i < candidates.length; i++) {
      const candidate = candidates[i];
      if (candidate.timeSec <= targetSec) continue;
      if (candidate.timeSec > forwardLimit) break;
      if (isFullFrameValid(candidate, HAND_SIM_MAX_OVERLAP_MM)) return candidate;
    }
    return initial;
  }
}
