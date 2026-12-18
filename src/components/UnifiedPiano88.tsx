import { usePianoKeys } from "../hooks/usePianoKeys";
import type { TypingRange } from "../hooks/useStudioKeyboardShortcuts";
import {
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type ReactNode,
} from "react";
import type { PlaybackFrame, PlaybackFrameChannel } from "../audio/playbackEngine";
import {
  DEFAULT_HAND_SPAN_PROFILE,
  type Hand,
  type HandSpanProfile,
  type PracticeMode,
  type PracticeStep,
  type ScoreDocument,
  type SolveResult,
  type TransitionCue,
  type WaitingResetReason,
} from "../domain/types";
import type { BridgeHandPositionPreview } from "../guided/bridgeWindow";
import { QWERTY_TO_MIDI } from "../midi/webMidi";
import { isBlackKey, midiToPitchLabel } from "../solver/keyboard";
import { whiteKeyIndexToMidi } from "./dualTrackModel";
import {
  PIANO_MAX_MIDI,
  PIANO_MIN_MIDI,
  PIANO_WHITE_KEY_COUNT,
  buildHandPostureIndex,
  computeDualHandPostureFrameAtTime,
  graceNoteFrame,
  midiToWhiteUnitX,
  type HandPosture,
  type HandPostureIndex,
} from "./handPostureModel";

import {
  PIANO_BLACK_KEY_H,
  PIANO_BLACK_KEY_W,
  PIANO_KEYBED_BOTTOM_Y,
  PIANO_KEYS_Y,
  PIANO_SVG_H,
  PIANO_WHITE_KEY_H,
  PIANO_WHITE_KEY_W,
} from "../solver/handKinematics";
import { StudioIcon } from "./StudioIcon";
import { HAND_SIM_MAX_OVERLAP_MM, type HandSimFrame } from "../handSim/protocol";
import {
  NULL_HAND_SIMULATION_PROVIDER,
  isHandStateInvalid,
  type HandSimulationProvider,
} from "../handSim/provider";
import {
  HAND_OVERLAY_UNIFIED_OPACITY,
  ThreeHandOverlay,
  type ThreeHandSyncFn,
} from "../handSim/ThreeHandOverlayCanvas";
import { HandOverlay, FingerLabels, UpcomingMarkers, contactBadges } from "./PianoHands";

export interface PianoCommandBadge {
  label: string;
  disabled?: boolean;
  title?: string;
}

export interface UnifiedPiano88Props {
  scoreDoc: ScoreDocument | null;
  solveResult: SolveResult | null;
  selectedSliceId: string | null;
  handSpanProfile?: HandSpanProfile;
  playbackFrame?: PlaybackFrame | null;
  playbackFrameChannel?: PlaybackFrameChannel | null;
  practiceMode?: PracticeMode;
  practiceGuide?: ReactNode;
  practiceStep?: PracticeStep;
  typingRange?: TypingRange;
  waitingSound?: boolean;
  onToggleWaitingSound?: () => void;
  showOverhead?: boolean;
  showFullPalm?: boolean;
  /** When true (L2/L3 or hide-keyboard-early), hides target highlights, hand skeleton, and overhead lanes, keeping calm key-press echo only. */
  scaffoldingHideTargets?: boolean;
  wrongMidis?: ReadonlySet<number>;
  hitMidis?: ReadonlySet<number>;
  pressedMidis?: ReadonlySet<number>;
  sustainPedalPressed?: boolean;
  waitingTainted?: boolean;
  waitingResetReason?: WaitingResetReason;
  waitingIsHolding?: boolean;
  waitingHoldProgress?: number;
  commandKeyBadges?: Partial<Record<21 | 22 | 23 | 108, PianoCommandBadge>>;
  bridgeHandPreview?: BridgeHandPositionPreview | null;
  /** Optional external hand simulation provider; defaults to NullHandSimulationProvider (target-only fallback). */
  simulationProvider?: HandSimulationProvider | null;
  onSelectSlice?: (sliceId: string) => void;
  onAuditionMidi?: (midi: number) => void;
  onVirtualNoteOn?: (midi: number, velocity?: number) => void;
  onVirtualNoteOff?: (midi: number) => void;
}

const WHITE_KEY_W = PIANO_WHITE_KEY_W;
const WHITE_KEY_H = PIANO_WHITE_KEY_H;
const BLACK_KEY_W = PIANO_BLACK_KEY_W;
const BLACK_KEY_H = PIANO_BLACK_KEY_H;
const SVG_W = PIANO_WHITE_KEY_COUNT * WHITE_KEY_W; // 1248

const RH_LANE_Y = 6;
const LH_LANE_Y = 25;
const FALLBOARD_Y = PIANO_KEYS_Y - 4;
const ZOOM_OVERHEAD_TOP = FALLBOARD_Y - LH_LANE_Y - 21;
const KEYS_Y = PIANO_KEYS_Y;
const SVG_BOTTOM_Y = PIANO_KEYBED_BOTTOM_Y + 2;

const MAX_TRANSIENT_SIM_FRAME_DRIFT_SEC = 0.35;

interface SimStatusSummary {
  invalidHands: Set<Hand>;
  hiddenHands: Set<Hand>;
  unorderedHands: Set<Hand>;
  reasons: Set<string>;
  maxOverlapMm: number;
}

function buildSimStatusSummary(simFrame: HandSimFrame | null): SimStatusSummary | null {
  if (!simFrame) return null;
  const invalidHands = new Set<Hand>();
  const hiddenHands = new Set<Hand>();
  const unorderedHands = new Set<Hand>();
  const reasons = new Set<string>();
  let maxOverlapMm = 0;
  for (const hand of ["LH", "RH"] as const) {
    const state = simFrame.hands[hand];
    maxOverlapMm = Math.max(maxOverlapMm, state.maxOverlapMm);
    if (state.hidden) hiddenHands.add(hand);
    if (state.unorderedArpeggio) unorderedHands.add(hand);
    for (const reason of state.reasons) {
      reasons.add(reason);
    }
    if (isHandStateInvalid(state)) invalidHands.add(hand);
  }
  return { invalidHands, hiddenHands, unorderedHands, reasons, maxOverlapMm };
}

function simStatusSignature(summary: SimStatusSummary | null): string {
  if (!summary || summary.invalidHands.size === 0) return "";
  const inv = [...summary.invalidHands].sort().join(",");
  const hid = [...summary.hiddenHands].sort().join(",");
  const uno = [...summary.unorderedHands].sort().join(",");
  const rsn = [...summary.reasons].sort().join(",");
  const ov = summary.maxOverlapMm > HAND_SIM_MAX_OVERLAP_MM ? "1" : "0";
  return `${inv}|${hid}|${uno}|${rsn}|${ov}`;
}

function handPostureSignature(p: HandPosture): string {
  const hp = p.handPosition ? `${p.handPosition.thumbKey}-${p.handPosition.pinkyKey}` : "";
  const cue = p.transitionCues[0];
  const cueKey = cue ? `${cue.fromMidi}-${cue.toMidi}:${cue.cue.severity}:${cue.cue.label}` : "";
  const contactsKey = (p.contacts ?? [])
    .map((c) => `${c.targetMidi}:${c.finger}:${c.isHeld ? 1 : 0}:${c.isRepairedAnchor ? 1 : 0}`)
    .join(",");
  return `${p.isResting ? 1 : 0}|${hp}|${cueKey}|${contactsKey}`;
}

function computeDiscretePianoSignature(
  frame: ReturnType<typeof computeDualHandPostureFrameAtTime>,
  playbackState: string,
  simSummary: SimStatusSummary | null,
  hasRenderSimFrame: boolean
): string {
  const activeEntries: string[] = [];
  for (const [midi, info] of frame.activeKeyHighlights) {
    activeEntries.push(
      `${midi}:${info.rh ?? ""}:${info.lh ?? ""}:${info.rhPedalSustained ? 1 : 0}:${info.lhPedalSustained ? 1 : 0}:${info.isRepairedAnchor ? 1 : 0}`
    );
  }
  activeEntries.sort();
  return [
    playbackState,
    hasRenderSimFrame ? "1" : "0",
    simStatusSignature(simSummary),
    activeEntries.join(";"),
    handPostureSignature(frame.lh),
    handPostureSignature(frame.rh),
  ].join("#");
}

function quantizeKeyDepthMm(raw: number | undefined): number {
  if (!raw || raw < 0.25) return 0;
  return Math.round(raw * 4) / 4;
}

function cueColors(severity: TransitionCue["severity"]): { stroke: string; bg: string } {
  if (severity === "danger") return { stroke: "#dc2626", bg: "#fee2e2" };
  if (severity === "warn") return { stroke: "#d97706", bg: "#fef3c7" };
  return { stroke: "#2563eb", bg: "#eff6ff" };
}

function handPalette(hand: Hand) {
  return hand === "RH"
    ? { stroke: "#0d8576", posBg: "rgba(20,184,166,.15)" }
    : { stroke: "#2b54c4", posBg: "rgba(59,130,246,.14)" };
}

function OverheadHandLane({
  posture,
  laneY,
  dimmed = false,
  showUpcoming = false,
}: {
  posture: HandPosture;
  laneY: number;
  dimmed?: boolean;
  showUpcoming?: boolean;
}) {
  const pal = handPalette(posture.hand);
  const hp = posture.handPosition;
  const primaryCue = posture.transitionCues[0] ?? null;
  const upcoming = showUpcoming ? (posture.upcomingShift ?? null) : null;

  const hpSpan = useMemo(() => {
    if (!hp) return null;
    const loMidi = whiteKeyIndexToMidi(Math.min(hp.thumbKey, hp.pinkyKey));
    const hiMidi = whiteKeyIndexToMidi(Math.max(hp.thumbKey, hp.pinkyKey));
    const x1 = (midiToWhiteUnitX(loMidi) - 0.5) * WHITE_KEY_W + 2;
    const x2 = (midiToWhiteUnitX(hiMidi) + 0.5) * WHITE_KEY_W - 2;
    return {
      x1,
      x2,
      label: `${midiToPitchLabel(loMidi)}–${midiToPitchLabel(hiMidi)}`,
    };
  }, [hp]);

  const nextHpSpan = useMemo(() => {
    const nextHp = upcoming?.nextHandPosition;
    if (!nextHp) return null;
    if (hp && nextHp.thumbKey === hp.thumbKey && nextHp.pinkyKey === hp.pinkyKey) return null;
    const loMidi = whiteKeyIndexToMidi(Math.min(nextHp.thumbKey, nextHp.pinkyKey));
    const hiMidi = whiteKeyIndexToMidi(Math.max(nextHp.thumbKey, nextHp.pinkyKey));
    const x1 = (midiToWhiteUnitX(loMidi) - 0.5) * WHITE_KEY_W + 2;
    const x2 = (midiToWhiteUnitX(hiMidi) + 0.5) * WHITE_KEY_W - 2;
    return { x1, x2 };
  }, [upcoming, hp]);

  return (
    <g
      data-testid={`overhead-lane-${posture.hand}`}
      data-dimmed={dimmed ? "true" : "false"}
      opacity={dimmed ? 0.3 : 1}
    >
      {nextHpSpan && (
        <rect
          data-testid={`upcoming-hand-span-${posture.hand}`}
          x={nextHpSpan.x1}
          y={laneY + 1}
          width={Math.max(WHITE_KEY_W, nextHpSpan.x2 - nextHpSpan.x1)}
          height={14}
          rx={4}
          fill="none"
          stroke={pal.stroke}
          strokeWidth={1}
          strokeOpacity={0.45}
          strokeDasharray="2,2"
        />
      )}

      {hpSpan && (
        <g>
          <rect
            x={hpSpan.x1}
            y={laneY}
            width={Math.max(WHITE_KEY_W, hpSpan.x2 - hpSpan.x1)}
            height={16}
            rx={4}
            fill={pal.posBg}
            stroke={pal.stroke}
            strokeWidth={1}
            strokeDasharray="3,2"
          />
          <text
            x={(hpSpan.x1 + hpSpan.x2) / 2}
            y={laneY + 11}
            textAnchor="middle"
            fontSize={9}
            fontWeight={600}
            fill={pal.stroke}
          >
            {posture.hand} [{hpSpan.label}]
          </text>
        </g>
      )}

      {primaryCue &&
        (() => {
          const fromX = midiToWhiteUnitX(primaryCue.fromMidi) * WHITE_KEY_W;
          const toX = midiToWhiteUnitX(primaryCue.toMidi) * WHITE_KEY_W;
          const midX = (fromX + toX) / 2;
          const colors = cueColors(primaryCue.cue.severity);
          return (
            <g data-testid={`transition-cue-${posture.hand}`}>
              {Math.abs(toX - fromX) > 4 && (
                <path
                  d={`M ${fromX} ${laneY + 14} Q ${midX} ${Math.max(2, laneY - 3)} ${toX} ${laneY + 14}`}
                  fill="none"
                  stroke={colors.stroke}
                  strokeWidth={1.6}
                  strokeDasharray={primaryCue.isSequential ? undefined : "4,2"}
                />
              )}
              <rect
                x={Math.max(4, Math.min(SVG_W - 110, midX - 48))}
                y={laneY}
                width={96}
                height={15}
                rx={7}
                fill={colors.bg}
                stroke={colors.stroke}
                strokeWidth={0.8}
              />
              <text
                x={Math.max(52, Math.min(SVG_W - 62, midX))}
                y={laneY + 10.5}
                textAnchor="middle"
                fontSize={8.5}
                fontWeight={700}
                fill={colors.stroke}
              >
                {primaryCue.cue.label}
              </text>
            </g>
          );
        })()}

      {upcoming &&
        (() => {
          const fromX = midiToWhiteUnitX(upcoming.fromMidi) * WHITE_KEY_W;
          const toX = midiToWhiteUnitX(upcoming.toMidi) * WHITE_KEY_W;
          const midX = (fromX + toX) / 2;
          const colors = cueColors(upcoming.severity);
          const pillW = 104;
          const rawPillX = primaryCue ? toX - pillW / 2 : midX - pillW / 2;
          const pillX = Math.max(4, Math.min(SVG_W - pillW - 4, rawPillX));
          return (
            <g data-testid={`upcoming-shift-cue-${posture.hand}`}>
              {Math.abs(toX - fromX) > 4 && (
                <path
                  d={`M ${fromX} ${laneY + 14} Q ${midX} ${Math.max(2, laneY - 2)} ${toX} ${laneY + 13}`}
                  fill="none"
                  stroke={colors.stroke}
                  strokeWidth={1.5}
                  strokeDasharray="3.5,2.5"
                  markerEnd={`url(#upcoming-arrow-${upcoming.severity})`}
                />
              )}
              <rect
                x={pillX}
                y={laneY}
                width={pillW}
                height={15}
                rx={7}
                fill={colors.bg}
                fillOpacity={0.94}
                stroke={colors.stroke}
                strokeWidth={0.9}
                strokeDasharray="3,2"
              />
              <text
                x={pillX + pillW / 2}
                y={laneY + 10.5}
                textAnchor="middle"
                fontSize={8.2}
                fontWeight={700}
                fill={colors.stroke}
              >
                → 即将: {upcoming.label}
              </text>
            </g>
          );
        })()}
    </g>
  );
}

/** The score drives target cues. Only validated simulated hands overlay the keys. */
export function UnifiedPiano88({
  scoreDoc,
  solveResult,
  selectedSliceId,
  handSpanProfile = DEFAULT_HAND_SPAN_PROFILE,
  playbackFrame = null,
  playbackFrameChannel = null,
  practiceMode = "both",
  practiceGuide,
  practiceStep,
  typingRange,
  waitingSound,
  onToggleWaitingSound,
  showOverhead = true,
  showFullPalm = true,
  scaffoldingHideTargets = false,
  wrongMidis,
  hitMidis,
  pressedMidis,
  sustainPedalPressed = false,
  waitingTainted = false,
  waitingResetReason = null,
  waitingIsHolding = false,
  waitingHoldProgress = 0,
  commandKeyBadges,
  bridgeHandPreview = null,
  simulationProvider,
  onSelectSlice,
  onAuditionMidi,
  onVirtualNoteOn,
  onVirtualNoteOff,
}: UnifiedPiano88Props) {
  const dimRh = practiceMode === "lh-only";
  const dimLh = practiceMode === "rh-only";
  const keys = usePianoKeys({ onVirtualNoteOn, onVirtualNoteOff, onAuditionMidi });

  const postureIndex = useMemo(() => {
    if (!scoreDoc || !solveResult || scoreDoc.onsetSlices.length === 0) return null;
    return buildHandPostureIndex(scoreDoc, solveResult, handSpanProfile);
  }, [scoreDoc, solveResult, handSpanProfile]);

  const [zoom, setZoom] = useState(false);
  const [showTypingKeys, setShowTypingKeys] = useState(false);
  const showLayout = showTypingKeys && !scaffoldingHideTargets && (!scoreDoc || Boolean(typingRange && practiceGuide));
  const transpose = typingRange?.transpose ?? 0;
  const typingKeys = useMemo(() => {
    const labels = new Map<number, string>();
    if (showLayout) {
      for (const [letter, base] of Object.entries(QWERTY_TO_MIDI)) {
        const midi = base + transpose;
        if (midi >= PIANO_MIN_MIDI && midi <= PIANO_MAX_MIDI) labels.set(midi, letter.toUpperCase());
      }
    }
    return labels;
  }, [showLayout, transpose]);
  const typingToggle = {
    "data-testid": "typing-labels",
    "aria-pressed": showTypingKeys,
    "aria-label": "显示电脑键位",
    title: "在琴键上显示对应的电脑键位",
    onClick: () => setShowTypingKeys(value => !value),
  };
  const enlarged = zoom && scoreDoc !== null && !scaffoldingHideTargets;
  const scroll = useRef<HTMLDivElement>(null);
  const pianoSvgRef = useRef<SVGSVGElement>(null);
  const threeSyncRef = useRef<ThreeHandSyncFn | null>(null);
  const keyRectIndexRef = useRef<
    Map<number, { rect: SVGRectElement; baseH: number; scale: number; lastH: number }>
  >(new Map());
  const lastDepressedMidisRef = useRef<Set<number>>(new Set());
  const activeProvider: HandSimulationProvider =
    simulationProvider ?? NULL_HAND_SIMULATION_PROVIDER;

  const [channelPlaybackFrame, setChannelPlaybackFrame] = useState<PlaybackFrame | null>(() =>
    playbackFrameChannel ? playbackFrameChannel.getSnapshot() : null
  );
  const activePlaybackFrame = playbackFrameChannel ? channelPlaybackFrame : playbackFrame;

  const [providerTick, setProviderTick] = useState(0);
  const lastDiscreteSigRef = useRef<string>("");
  const lastSimFrameRef = useRef<{
    postureIndex: HandPostureIndex | null;
    frame: HandSimFrame | null;
  }>({
    postureIndex: null,
    frame: null,
  });

  const liveContextRef = useRef({
    postureIndex,
    handSpanPreset: handSpanProfile.preset,
    scaffoldingHideTargets,
    practiceStep,
    activeProvider,
    pressedMidis,
    wrongMidis,
    hitMidis,
  });
  liveContextRef.current = {
    postureIndex,
    handSpanPreset: handSpanProfile.preset,
    scaffoldingHideTargets,
    practiceStep,
    activeProvider,
    pressedMidis,
    wrongMidis,
    hitMidis,
  };

  useLayoutEffect(() => {
    const svg = pianoSvgRef.current;
    const nextMap = new Map<
      number,
      { rect: SVGRectElement; baseH: number; scale: number; lastH: number }
    >();
    if (svg) {
      const groups = svg.querySelectorAll<SVGGElement>("g[data-midi]");
      groups.forEach((g) => {
        const midi = Number(g.getAttribute("data-midi"));
        const rect = g.firstElementChild;
        if (Number.isFinite(midi) && rect && rect.tagName.toLowerCase() === "rect") {
          const black = isBlackKey(midi);
          const baseH = black ? BLACK_KEY_H : WHITE_KEY_H;
          nextMap.set(midi, {
            rect: rect as SVGRectElement,
            baseH,
            scale: black ? 0.25 : 0.2,
            lastH: Number(rect.getAttribute("height")) || baseH,
          });
        }
      });
    }
    keyRectIndexRef.current = nextMap;
    lastDepressedMidisRef.current.clear();
  }, [Boolean(scoreDoc)]);

  const syncKeyDepthDom = (liveSimFrame: HandSimFrame | null) => {
    const map = keyRectIndexRef.current;
    if (map.size === 0) return;
    const { pressedMidis: pMidis, wrongMidis: wMidis, hitMidis: hMidis } = liveContextRef.current;
    const nextDepressed = new Set<number>();

    if (liveSimFrame) {
      const extra = liveSimFrame.extraMidis;
      const depths = liveSimFrame.keyDepthsMm;
      for (let i = 0; i < depths.length; i++) {
        const d = quantizeKeyDepthMm(depths[i]);
        if (d <= 0) continue;
        const midi = PIANO_MIN_MIDI + i;
        if (extra && extra.includes(midi)) continue;
        if (pMidis?.has(midi) || wMidis?.has(midi) || hMidis?.has(midi)) continue;
        const entry = map.get(midi);
        if (!entry) continue;
        const nextH = entry.baseH + d * entry.scale;
        if (entry.lastH !== nextH) {
          entry.lastH = nextH;
          entry.rect.setAttribute("height", String(nextH));
        }
        nextDepressed.add(midi);
      }
    }

    for (const prevMidi of lastDepressedMidisRef.current) {
      if (nextDepressed.has(prevMidi)) continue;
      if (pMidis?.has(prevMidi) || wMidis?.has(prevMidi) || hMidis?.has(prevMidi)) continue;
      const entry = map.get(prevMidi);
      if (entry && entry.lastH !== entry.baseH) {
        entry.lastH = entry.baseH;
        entry.rect.setAttribute("height", String(entry.baseH));
      }
    }
    lastDepressedMidisRef.current = nextDepressed;
  };

  const resolveRenderSimFrameForTime = (
    liveSimFrame: HandSimFrame | null,
    timeSec: number,
    idx: HandPostureIndex | null,
    hideTargets: boolean,
    providerStatus: string
  ): HandSimFrame | null => {
    if (
      lastSimFrameRef.current.postureIndex !== idx ||
      hideTargets ||
      providerStatus === "unavailable"
    ) {
      lastSimFrameRef.current = { postureIndex: idx, frame: null };
    }
    if (liveSimFrame) {
      lastSimFrameRef.current = { postureIndex: idx, frame: liveSimFrame };
    }
    const cached = lastSimFrameRef.current.frame;
    const canReuse =
      cached !== null && Math.abs(cached.timeSec - timeSec) <= MAX_TRANSIENT_SIM_FRAME_DRIFT_SEC;
    return !hideTargets && providerStatus !== "unavailable"
      ? (liveSimFrame ?? (canReuse ? cached : null))
      : null;
  };

  useEffect(() => {
    if (!playbackFrameChannel) {
      setChannelPlaybackFrame(null);
      return;
    }
    setChannelPlaybackFrame(playbackFrameChannel.getSnapshot());
    return playbackFrameChannel.subscribe(() => {
      const nextFrame = playbackFrameChannel.getSnapshot();
      const ctx = liveContextRef.current;

      if (
        nextFrame &&
        nextFrame.state === "playing" &&
        !ctx.scaffoldingHideTargets &&
        ctx.postureIndex &&
        !ctx.practiceStep
      ) {
        const nextDisplayFrame = computeDualHandPostureFrameAtTime(
          ctx.postureIndex,
          nextFrame.scoreSec,
          ctx.handSpanPreset
        );
        const nextSimFrame =
          ctx.activeProvider.status === "ready"
            ? ctx.activeProvider.getFrameAt(nextFrame.scoreSec)
            : null;
        const nextRenderSimFrame = resolveRenderSimFrameForTime(
          nextSimFrame,
          nextFrame.scoreSec,
          ctx.postureIndex,
          ctx.scaffoldingHideTargets,
          ctx.activeProvider.status
        );

        if (nextRenderSimFrame) {
          threeSyncRef.current?.(
            nextRenderSimFrame.hands.LH,
            nextRenderSimFrame.hands.RH,
            nextDisplayFrame.lh.isResting,
            nextDisplayFrame.rh.isResting
          );
        }
        syncKeyDepthDom(nextSimFrame);

        const nextSig = computeDiscretePianoSignature(
          nextDisplayFrame,
          nextFrame.state,
          buildSimStatusSummary(nextSimFrame),
          Boolean(nextRenderSimFrame)
        );
        if (nextSig !== lastDiscreteSigRef.current) {
          lastDiscreteSigRef.current = nextSig;
          setChannelPlaybackFrame(nextFrame);
        }
        return;
      }

      lastDiscreteSigRef.current = "";
      setChannelPlaybackFrame(nextFrame);
    });
  }, [playbackFrameChannel]);

  const providerRenderStateRef = useRef<{
    status: string;
    simFrame: HandSimFrame | null;
    hasRenderSimFrame: boolean;
    simStatusSig: string;
    focusTimeSec: number;
    hasPracticeStep: boolean;
  }>({
    status: activeProvider.status,
    simFrame: null,
    hasRenderSimFrame: false,
    simStatusSig: "",
    focusTimeSec: 0,
    hasPracticeStep: false,
  });
  useEffect(() => {
    const sub = (activeProvider as { subscribe?: (cb: () => void) => () => void }).subscribe;
    if (typeof sub !== "function") return;
    return sub.call(activeProvider, () => {
      const prev = providerRenderStateRef.current;
      const livePlayFrame = playbackFrameChannel?.getSnapshot();
      const ctx = liveContextRef.current;

      if (
        livePlayFrame &&
        livePlayFrame.state === "playing" &&
        !ctx.scaffoldingHideTargets &&
        ctx.postureIndex &&
        !ctx.practiceStep
      ) {
        const liveSim =
          activeProvider.status === "ready"
            ? activeProvider.getFrameAt(livePlayFrame.scoreSec)
            : null;
        const liveRenderSim = resolveRenderSimFrameForTime(
          liveSim,
          livePlayFrame.scoreSec,
          ctx.postureIndex,
          ctx.scaffoldingHideTargets,
          activeProvider.status
        );
        if (liveRenderSim) {
          const liveDisplay = computeDualHandPostureFrameAtTime(
            ctx.postureIndex,
            livePlayFrame.scoreSec,
            ctx.handSpanPreset
          );
          threeSyncRef.current?.(
            liveRenderSim.hands.LH,
            liveRenderSim.hands.RH,
            liveDisplay.lh.isResting,
            liveDisplay.rh.isResting
          );
        }
        syncKeyDepthDom(liveSim);

        const nextStatusSig = simStatusSignature(buildSimStatusSummary(liveSim));
        if (
          activeProvider.status !== prev.status ||
          Boolean(liveRenderSim) !== prev.hasRenderSimFrame ||
          nextStatusSig !== prev.simStatusSig
        ) {
          setProviderTick((t) => t + 1);
        }
        return;
      }

      if (activeProvider.status !== prev.status || !prev.simFrame || prev.hasPracticeStep) {
        setProviderTick((t) => t + 1);
        return;
      }
      const next = activeProvider.status === "ready" ? activeProvider.getFrameAt(prev.focusTimeSec) : null;
      const same =
        next !== null &&
        Math.abs(next.timeSec - prev.simFrame.timeSec) <= 1e-6 &&
        next.hands.LH.hidden === prev.simFrame.hands.LH.hidden &&
        next.hands.RH.hidden === prev.simFrame.hands.RH.hidden &&
        next.hands.LH.reasons.length === prev.simFrame.hands.LH.reasons.length &&
        next.hands.RH.reasons.length === prev.simFrame.hands.RH.reasons.length &&
        next.hands.LH.wristMm[0] === prev.simFrame.hands.LH.wristMm[0] &&
        next.hands.RH.wristMm[0] === prev.simFrame.hands.RH.wristMm[0];
      if (!same) {
        setProviderTick((t) => t + 1);
      }
    });
  }, [activeProvider, playbackFrameChannel]);

  const { displayFrame, simFrame, focusTimeSec } = useMemo(() => {
    const canSample = !scaffoldingHideTargets && activeProvider.status === "ready";
    if (practiceStep && postureIndex) {
      if (practiceStep.isGrace) {
        return {
          displayFrame: graceNoteFrame(postureIndex, practiceStep),
          simFrame: null as HandSimFrame | null,
          focusTimeSec: practiceStep.onsetSec,
        };
      }
      const duration = Math.min(
        practiceStep.expectedDurationSec,
        ...practiceStep.expectedNotes.map((n) => n.durationSec)
      );
      const sampled = canSample
        ? activeProvider.getPracticeFrame
          ? activeProvider.getPracticeFrame(practiceStep.onsetSec, duration)
          : activeProvider.getFrameAt(practiceStep.onsetSec)
        : null;
      const fallbackTime =
        duration > 0
          ? practiceStep.onsetSec + Math.min(0.04, duration / 2)
          : practiceStep.onsetSec;
      return {
        displayFrame: computeDualHandPostureFrameAtTime(
          postureIndex,
          sampled?.timeSec ?? fallbackTime
        ),
        simFrame: sampled,
        focusTimeSec: practiceStep.onsetSec,
      };
    }
    const slice =
      postureIndex?.scoreDoc.onsetSlices[postureIndex.sliceIndexById.get(selectedSliceId ?? "") ?? 0];
    const time =
      activePlaybackFrame?.scoreSec ??
      (slice
        ? slice.onsetSec + Math.min(0.04, ...slice.notes.map((n) => n.durationSec / 2))
        : 0);
    const displayFrame = computeDualHandPostureFrameAtTime(
      postureIndex,
      time,
      handSpanProfile.preset
    );
    const sampled = canSample ? activeProvider.getFrameAt(time) : null;
    return {
      displayFrame,
      simFrame: sampled,
      focusTimeSec: time,
    };
  }, [
    practiceStep,
    activePlaybackFrame?.scoreSec,
    postureIndex,
    selectedSliceId,
    handSpanProfile.preset,
    scaffoldingHideTargets,
    activeProvider,
    activeProvider.status,
    providerTick,
  ]);
  const renderSimFrame = resolveRenderSimFrameForTime(
    simFrame,
    focusTimeSec,
    postureIndex,
    scaffoldingHideTargets,
    activeProvider.status
  );

  const simStatusSummary = useMemo(() => buildSimStatusSummary(simFrame), [simFrame]);

  providerRenderStateRef.current = {
    status: activeProvider.status,
    simFrame,
    hasRenderSimFrame: Boolean(renderSimFrame),
    simStatusSig: simStatusSignature(simStatusSummary),
    focusTimeSec,
    hasPracticeStep: Boolean(practiceStep),
  };
  if (activePlaybackFrame?.state === "playing" && !scaffoldingHideTargets && !practiceStep) {
    lastDiscreteSigRef.current = computeDiscretePianoSignature(
      displayFrame,
      activePlaybackFrame.state,
      simStatusSummary,
      Boolean(renderSimFrame)
    );
  }

  useEffect(() => {
    if (scaffoldingHideTargets || !postureIndex) return;
    if (playbackFrameChannel && activePlaybackFrame?.state === "playing") return;
    activeProvider.setFocusSec?.(focusTimeSec);
  }, [
    activeProvider,
    focusTimeSec,
    postureIndex,
    scaffoldingHideTargets,
    playbackFrameChannel,
    activePlaybackFrame?.state,
  ]);

  const badges = contactBadges(
    displayFrame,
    simFrame,
    simStatusSummary?.invalidHands
  );
  const dim = { LH: dimLh, RH: dimRh };
  const keyDepth = (midi: number) => {
    if (!simFrame || simFrame.extraMidis?.includes(midi)) return 0;
    return quantizeKeyDepthMm(simFrame.keyDepthsMm[midi - PIANO_MIN_MIDI]);
  };
  // Recenter on zoom or resize, then follow only when an expected key leaves view.
  const targetXs = (practiceStep?.expectedMidis ?? Array.from(displayFrame.activeKeyHighlights.keys()))
    .map(midi => midiToWhiteUnitX(midi) / PIANO_WHITE_KEY_COUNT);
  const left = targetXs.length ? Math.min(...targetXs) : 0.5;
  const right = targetXs.length ? Math.max(...targetXs) : 0.5;
  const targetCenter = useRef(0.5);
  targetCenter.current = (left + right) / 2;
  useLayoutEffect(() => {
    const box = scroll.current;
    if (!box || !enlarged) return;
    const center = () => { box.scrollLeft = box.scrollWidth * targetCenter.current - box.clientWidth / 2; };
    center();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(center);
    observer.observe(box);
    return () => observer.disconnect();
  }, [enlarged, scoreDoc]);
  useLayoutEffect(() => {
    const box = scroll.current;
    if (!box || !enlarged || !targetXs.length) return;
    if (left * box.scrollWidth < box.scrollLeft + 24 ||
        right * box.scrollWidth > box.scrollLeft + box.clientWidth - 24) {
      box.scrollLeft = box.scrollWidth * targetCenter.current - box.clientWidth / 2;
    }
  }, [enlarged, left, right, targetXs.length]);

  // Precompute fixed physical 88-key layout (52 white + 36 black)
  const keysLayout = useMemo(() => {
    const whites: Array<{ midi: number; x: number; label: string | null }> = [];
    const blacks: Array<{ midi: number; x: number }> = [];

    for (let m = PIANO_MIN_MIDI; m <= PIANO_MAX_MIDI; m++) {
      const unitX = midiToWhiteUnitX(m);
      if (!isBlackKey(m)) {
        const x = (unitX - 0.5) * WHITE_KEY_W;
        const pc = ((m % 12) + 12) % 12;
        const label = pc === 0 || m === PIANO_MIN_MIDI ? midiToPitchLabel(m) : null;
        whites.push({ midi: m, x, label });
      } else {
        const x = unitX * WHITE_KEY_W - BLACK_KEY_W / 2;
        blacks.push({ midi: m, x });
      }
    }
    return { whites, blacks };
  }, []);

  const slices = scoreDoc?.onsetSlices ?? [];
  const currentIdx = useMemo(() => {
    if (!selectedSliceId) return slices.length > 0 ? 0 : -1;
    const indexed = postureIndex?.sliceIndexById.get(selectedSliceId);
    if (indexed !== undefined) return indexed;
    const idx = slices.findIndex((s) => s.sliceId === selectedSliceId);
    return idx >= 0 ? idx : slices.length > 0 ? 0 : -1;
  }, [slices, postureIndex, selectedSliceId]);
  const selectedSlice = currentIdx >= 0 ? slices[currentIdx] : null;
  const rhHandPos = displayFrame.rh.handPosition;
  const lhHandPos = displayFrame.lh.handPosition;

  const overheadTop = enlarged ? ZOOM_OVERHEAD_TOP : -62;
  const viewBoxTop = !scoreDoc || scaffoldingHideTargets ? FALLBOARD_Y : showOverhead ? overheadTop : enlarged ? FALLBOARD_Y : -16;
  const viewBoxBottom = scoreDoc && showFullPalm && !scaffoldingHideTargets ? PIANO_SVG_H : SVG_BOTTOM_Y;
  const viewBoxHeight = viewBoxBottom - viewBoxTop;
  const showUpcomingPreview = !activePlaybackFrame && !scaffoldingHideTargets;

  const overlayLabels = (
    <>
      <g pointerEvents="none" fontSize={scoreDoc ? 8 : 10} fill="#42556a" textAnchor="middle">
        {keysLayout.whites.map(
          ({ midi, x, label }) =>
            label &&
            !typingKeys.has(midi) &&
            (scaffoldingHideTargets || !displayFrame.activeKeyHighlights.has(midi)) && (
              <text key={midi} x={x + WHITE_KEY_W / 2} y={KEYS_Y + WHITE_KEY_H - 6}>
                {label}
              </text>
            )
        )}
      </g>
      {showLayout && (
        <g data-layer="typing-keys" pointerEvents="none" textAnchor="middle" fontWeight="600" aria-hidden="true">
          {Array.from(typingKeys, ([midi, letter]) => {
            const black = isBlackKey(midi);
            return (
              <text
                key={midi}
                data-testid={`typing-key-${midi}`}
                x={midiToWhiteUnitX(midi) * WHITE_KEY_W}
                y={KEYS_Y + (black ? 22 : WHITE_KEY_H - 8)}
                fill={black ? "#fff" : "#152d36"}
                fontSize={black ? 12 : 14}
                paintOrder="stroke"
                stroke={black ? "#16282d" : "#fff"}
                strokeWidth={2}
              >
                {letter}
              </text>
            );
          })}
        </g>
      )}
      {showUpcomingPreview && <UpcomingMarkers frame={displayFrame} dim={dim} />}
      {!scaffoldingHideTargets && <FingerLabels badges={badges} dim={dim} />}
      {bridgeHandPreview && !scaffoldingHideTargets && (
        <g data-layer="bridge-hand-preview">
          {(
            [
              {
                side: "before",
                hand: "RH",
                span: bridgeHandPreview.beforeRange.rh,
                color: "#99f6e4",
                y: KEYS_Y - 12,
              },
              {
                side: "after",
                hand: "RH",
                span: bridgeHandPreview.afterRange.rh,
                color: "#0d8576",
                y: KEYS_Y - 6,
              },
              {
                side: "before",
                hand: "LH",
                span: bridgeHandPreview.beforeRange.lh,
                color: "#93c5fd",
                y: KEYS_Y - 12,
              },
              {
                side: "after",
                hand: "LH",
                span: bridgeHandPreview.afterRange.lh,
                color: "#3662d9",
                y: KEYS_Y - 6,
              },
            ] as const
          ).map(({ side, hand, span, color, y }) => {
            if (!span) return null;
            const x1 = (midiToWhiteUnitX(span.thumbMidi) - 0.45) * WHITE_KEY_W;
            const x2 = (midiToWhiteUnitX(span.pinkyMidi) + 0.45) * WHITE_KEY_W;
            const w = Math.max(WHITE_KEY_W, x2 - x1);
            return (
              <g
                key={`${side}-${hand}`}
                data-testid={`bridge-preview-${side}-marker`}
                data-hand={hand}
              >
                <rect
                  x={x1}
                  y={y}
                  width={w}
                  height={4}
                  rx={2}
                  fill={color}
                  opacity={side === "before" ? 0.65 : 0.95}
                />
              </g>
            );
          })}
        </g>
      )}
    </>
  );

  return (
    <section
      data-testid="unified-piano-88"
      data-scaffolding-hidden={scaffoldingHideTargets ? "true" : "false"}
      aria-label="88键双手钢琴键盘"
      className={`keyboard bg-white px-3.5 pt-1 ${
        showFullPalm && !scaffoldingHideTargets ? "pb-1" : "pb-0"
      }`}
    >
      <div className="mx-auto max-w-[1600px]" data-step-guide={Boolean(practiceGuide) || undefined}>
        {!scoreDoc ? (
          <div className="keyboard-intro">
            <h2 className="welcome-heading">
              <StudioIcon name="piano" size={21} />虚拟钢琴 <small>88 键</small>
            </h2>
            <p>
              点击琴键或按 <kbd>Z–M</kbd> / <kbd>Q–I</kbd> 试听
              <button type="button" className="typing-labels" {...typingToggle}>
                {showTypingKeys ? "隐藏键位" : "显示键位"}
              </button>
            </p>
            {sustainPedalPressed && (
              <span data-testid="midi-sustain-indicator" className="text-xs text-amber-800">延音踏板</span>
            )}
          </div>
        ) : (
          <div className="keyboard-toolbar mb-0.5 flex flex-nowrap items-center justify-between gap-1.5 overflow-x-auto text-xs">
            <div className="flex shrink-0 items-center gap-1.5">
              <span className="shrink-0 whitespace-nowrap font-semibold text-slate-900">
                <span className="hidden xl:inline">88 键钢琴与双手实时模拟</span>
                <span className="xl:hidden">88 键</span>
              </span>
              {!scaffoldingHideTargets && slices.length > 0 && (
                <>
                  <button
                    type="button"
                    data-testid="piano-zoom"
                    onClick={() => setZoom(!enlarged)}
                    aria-pressed={enlarged}
                    className="shrink-0 rounded border border-slate-300 bg-white px-2 py-0.5 text-[11px] font-medium text-slate-700 hover:bg-slate-100"
                  >
                    {enlarged ? "88 键全景" : "放大键盘"}
                  </button>
                  {activeProvider.status === "ready" &&
                    handSpanProfile.preset !== "M" && (
                      <span
                        data-testid="m-hand-profile-notice"
                        className="shrink-0 rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 text-[11px] text-slate-600"
                      >
                        手模按标准 M 手型模拟
                      </span>
                    )}
                  {onToggleWaitingSound && (
                    <button type="button" className="waiting-sound" data-testid="waiting-sound"
                      aria-pressed={waitingSound} onClick={onToggleWaitingSound}
                      title="等待模式下，用浏览器为虚拟键盘、电脑键盘和 MIDI 按键发声">
                      按键发声{waitingSound ? "开" : "关"}
                    </button>
                  )}
                  {simStatusSummary && simStatusSummary.invalidHands.size > 0 && (
                    <span
                      data-testid="simulation-unavailable"
                      data-hidden-hands={[...simStatusSummary.hiddenHands].join(" ")}
                      data-reasons={[...simStatusSummary.reasons].join(" ")}
                      title={
                        simStatusSummary.maxOverlapMm > HAND_SIM_MAX_OVERLAP_MM ||
                        simStatusSummary.reasons.has("collision-overlap")
                          ? "双手物理位置重叠，当前仅显示目标键位与指号"
                          : simStatusSummary.unorderedHands.size > 0 ||
                              simStatusSummary.reasons.has("unordered-arpeggio")
                            ? "琶音演奏顺序未定，当前仅显示目标键位与指号"
                            : simStatusSummary.reasons.has("extra-key") &&
                                simStatusSummary.reasons.has("missing-contact")
                              ? "检测到手指误触额外琴键（extra-key）且目标键未达有效触键（missing-contact），当前仅显示目标键位与指号"
                              : simStatusSummary.reasons.has("extra-key")
                                ? "检测到手指误触非目标琴键（extra-key），当前仅显示目标键位与指号"
                                : simStatusSummary.reasons.has("missing-contact")
                                  ? "物理触键未达有效下键深度或力度（missing-contact），当前仅显示目标键位与指号"
                                  : "当前处于移位或触键过渡瞬间，触键时序为近似显示"
                      }
                      className="shrink-0 text-[11px] text-amber-800"
                    >
                      手型模拟 · {[...simStatusSummary.invalidHands]
                        .map(
                          (hand) =>
                            (hand === "LH" ? "左手" : "右手") +
                            (simStatusSummary.unorderedHands.has(hand)
                              ? "琶音顺序未定"
                              : simStatusSummary.hiddenHands.has(hand)
                                ? "仅示目标"
                                : "触键时序近似")
                        )
                        .join("、")}
                    </span>
                  )}
                </>
              )}
            </div>
            <div className="flex shrink-0 items-center gap-1.5 whitespace-nowrap">
              {scaffoldingHideTargets ? (
                <span
                  data-testid="piano-scaffolding-hidden-badge"
                  className="shrink-0 whitespace-nowrap rounded-full border border-slate-200 bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600"
                >
                  撤拐态 · 仅保留平静按键回显（按 B0 / F 瞬时查看指法）
                </span>
              ) : (
                <>
                  <span className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-full bg-blue-50 px-1.5 py-0.5 text-[11px] font-medium text-blue-700">
                    <span className="h-2 w-2 rounded-full bg-[#3662d9]" />
                    左手{" "}
                    {lhHandPos
                      ? `${midiToPitchLabel(whiteKeyIndexToMidi(Math.min(lhHandPos.thumbKey, lhHandPos.pinkyKey)))}–${midiToPitchLabel(whiteKeyIndexToMidi(Math.max(lhHandPos.thumbKey, lhHandPos.pinkyKey)))}`
                      : "休止"}
                  </span>
                  <span className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-full bg-teal-50 px-1.5 py-0.5 text-[11px] font-medium text-teal-800">
                    <span className="h-2 w-2 rounded-full bg-[#0d8576]" />
                    右手{" "}
                    {rhHandPos
                      ? `${midiToPitchLabel(whiteKeyIndexToMidi(Math.min(rhHandPos.thumbKey, rhHandPos.pinkyKey)))}–${midiToPitchLabel(whiteKeyIndexToMidi(Math.max(rhHandPos.thumbKey, rhHandPos.pinkyKey)))}`
                      : "休止"}
                  </span>
                  {typingRange && practiceGuide && (
                    <div className="typing-range" title="电脑键盘 Z–M / Q–I 弹奏，按 [ 或 ] 切换八度">
                      <button type="button" aria-label="电脑键盘降低八度" aria-keyshortcuts="[" data-testid="typing-down"
                        disabled={typingRange.lowMidi === PIANO_MIN_MIDI} onClick={() => typingRange.shift(-1)}>−</button>
                      <button className="typing-labels" type="button" {...typingToggle}>
                        电脑键位<br/>
                        <span aria-live="polite">{midiToPitchLabel(typingRange.lowMidi)}–{midiToPitchLabel(typingRange.highMidi)}</span>
                      </button>
                      <button type="button" aria-label="电脑键盘升高八度" aria-keyshortcuts="]" data-testid="typing-up"
                        disabled={typingRange.highMidi === PIANO_MAX_MIDI} onClick={() => typingRange.shift(1)}>+</button>
                    </div>
                  )}
                  {selectedSlice && !practiceGuide && (
                    <span
                      data-testid="piano-slice-summary"
                      className="max-w-[180px] truncate text-[11px] text-slate-500 lg:max-w-[280px]"
                    >
                      第{selectedSlice.measureIndex + 1}小节 ·{" "}
                      {selectedSlice.hand === "RH" ? "右手" : "左手"} ·{" "}
                      {selectedSlice.notes.map((n) => midiToPitchLabel(n.midi)).join("+")}
                    </span>
                  )}
                </>
              )}
              {waitingIsHolding && (
                <span
                  data-testid="waiting-hold-progress-badge"
                  data-hold-progress={Math.round(waitingHoldProgress * 100)}
                  className="inline-flex items-center gap-1.5 rounded-full border border-emerald-300 bg-emerald-50 px-2 py-0.5 text-[11px] font-semibold text-emerald-800"
                >
                  <span>保持时值 {Math.round(waitingHoldProgress * 100)}%</span>
                  <span className="h-1.5 w-12 overflow-hidden rounded-full bg-emerald-200">
                    <span
                      className="block h-full bg-emerald-600 transition-all"
                      style={{ width: `${Math.min(100, Math.round(waitingHoldProgress * 100))}%` }}
                    />
                  </span>
                </span>
              )}
              {(waitingTainted || waitingResetReason) && (
                <span
                  data-testid="waiting-strict-fault-badge"
                  data-fault-reason={waitingResetReason ?? "tainted"}
                  className="rounded-full border border-red-300 bg-red-50 px-2 py-0.5 text-[11px] font-semibold text-red-700"
                >
                  {waitingResetReason === "early-release"
                    ? waitingTainted
                      ? "时值不足 · 请松开所有键重弹"
                      : "时值不足 · 请按住直到时值达标"
                    : waitingTainted
                      ? "存在误触 · 请松开所有键重弹"
                      : "误触已重置 · 请重新弹奏"}
                </span>
              )}
              {sustainPedalPressed && (
                <span
                  data-testid="midi-sustain-indicator"
                  className="rounded-full border border-amber-300 bg-amber-50 px-2 py-0.5 text-[11px] font-semibold text-amber-800"
                >
                  延音踏板
                </span>
              )}
              <span className="hidden whitespace-nowrap text-[11px] text-slate-400 2xl:inline">
                点击琴键或按 Z–M / Q–I 键试听
              </span>
              {slices.length > 0 && !practiceGuide && (
                <>
                  <span className="ml-1 text-[11px] text-slate-500">
                    切片 {currentIdx + 1}/{slices.length}
                  </span>
                  {onSelectSlice && <>
                  <button
                    type="button"
                    data-testid="slice-prev-btn"
                    disabled={currentIdx <= 0}
                    onClick={() => {
                      if (currentIdx > 0 && onSelectSlice) {
                        onSelectSlice(slices[currentIdx - 1].sliceId);
                      }
                    }}
                    className="rounded border border-slate-300 bg-white px-2 py-0.5 text-[11px] font-medium text-slate-700 hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    上一步
                  </button>
                  <button
                    type="button"
                    data-testid="slice-next-btn"
                    disabled={currentIdx < 0 || currentIdx >= slices.length - 1}
                    onClick={() => {
                      if (currentIdx >= 0 && currentIdx < slices.length - 1 && onSelectSlice) {
                        onSelectSlice(slices[currentIdx + 1].sliceId);
                      }
                    }}
                    className="rounded border border-slate-300 bg-white px-2 py-0.5 text-[11px] font-medium text-slate-700 hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    下一步
                  </button>
                  </>}
                </>
              )}
            </div>
          </div>
        )}
        <div ref={scroll} className="keyboard-scroll overflow-x-auto" data-enlarged={enlarged || undefined}>
          {bridgeHandPreview && !scaffoldingHideTargets && (
            <div
              data-testid="bridge-hand-position-preview"
              className="mb-1 flex flex-wrap items-center justify-between gap-2 rounded-md border border-amber-200 bg-amber-50/90 px-2.5 py-1 text-[11px] text-amber-950"
            >
              <div className="flex flex-wrap items-center gap-2">
                <span className="rounded bg-amber-600 px-1.5 py-0.5 text-[10px] font-semibold text-white">
                  Bridge 手位预览
                </span>
                <span className="font-medium">{bridgeHandPreview.prepCueLabel}</span>
                <span className="text-amber-800">{bridgeHandPreview.shiftSummary}</span>
              </div>
              <div className="flex flex-wrap items-center gap-2 text-[10px] text-amber-900">
                {bridgeHandPreview.beforeRange.rh && (
                  <span>接缝前 RH {bridgeHandPreview.beforeRange.rh.label}</span>
                )}
                {bridgeHandPreview.afterRange.rh && (
                  <span className="font-semibold text-teal-800">
                    → 接缝后 RH {bridgeHandPreview.afterRange.rh.label}
                  </span>
                )}
                {bridgeHandPreview.beforeRange.lh && (
                  <span>接缝前 LH {bridgeHandPreview.beforeRange.lh.label}</span>
                )}
                {bridgeHandPreview.afterRange.lh && (
                  <span className="font-semibold text-blue-700">
                    → 接缝后 LH {bridgeHandPreview.afterRange.lh.label}
                  </span>
                )}
              </div>
            </div>
          )}
          <div
            className={`piano-stage relative mx-auto ${enlarged ? "max-w-none" : ""}`}
            data-stage-size={
              !scoreDoc || enlarged
                ? undefined
                : showOverhead && !scaffoldingHideTargets
                  ? "overhead"
                  : showFullPalm && !scaffoldingHideTargets
                    ? "palm"
                    : "compact"
            }
            style={
              {
                aspectRatio: `${SVG_W} / ${viewBoxHeight}`,
                "--piano-aspect": `${SVG_W / viewBoxHeight}`,
                ...(enlarged
                  ? { width: `min(1800px, 180dvh, ${(31 * SVG_W) / viewBoxHeight}dvh)` }
                  : {}),
              } as CSSProperties
            }
          >
            <svg
              ref={pianoSvgRef}
              width={SVG_W}
              height={viewBoxHeight}
              viewBox={`0 ${viewBoxTop} ${SVG_W} ${viewBoxHeight}`}
              preserveAspectRatio="xMidYMid meet"
              className="block h-full w-full select-none"
            >
              <defs>
                <linearGradient id="key-black" x2="0" y2="1">
                  <stop stopColor="#142326" />
                  <stop offset="1" stopColor="#283638" />
                </linearGradient>
                <linearGradient id="key-ivory" x2="0" y2="1">
                  <stop stopColor="#e4eae9" />
                  <stop offset=".84" stopColor="#ffffff" />
                  <stop offset="1" stopColor="#f6f7f7" />
                </linearGradient>
                <linearGradient id="piano-dual-overlap" x1="0" y1="0" x2="1" y2="1">
                  <stop offset="0%" stopColor="#60a5fa" />
                  <stop offset="50%" stopColor="#60a5fa" />
                  <stop offset="50%" stopColor="#2dd4bf" />
                  <stop offset="100%" stopColor="#2dd4bf" />
                </linearGradient>
                {(["info", "warn", "danger"] as const).map((sev) => {
                  const c = cueColors(sev).stroke;
                  return (
                    <marker
                      key={sev}
                      id={`upcoming-arrow-${sev}`}
                      viewBox="0 0 8 8"
                      refX="6"
                      refY="4"
                      markerWidth="5.5"
                      markerHeight="5.5"
                      orient="auto"
                    >
                      <path d="M 1 1.5 L 7 4 L 1 6.5 z" fill={c} />
                    </marker>
                  );
                })}
              </defs>

              {/* Overhead Dual Lanes: RH Top, LH Bottom */}
              {showOverhead && !scaffoldingHideTargets && (
                <g transform={`translate(0 ${overheadTop})`}>
                  <OverheadHandLane
                    posture={displayFrame.rh}
                    laneY={RH_LANE_Y}
                    dimmed={dimRh}
                    showUpcoming={showUpcomingPreview}
                  />
                  <OverheadHandLane
                    posture={displayFrame.lh}
                    laneY={LH_LANE_Y}
                    dimmed={dimLh}
                    showUpcoming={showUpcomingPreview}
                  />
                </g>
              )}

              {/* Fallboard Divider */}
              <rect x={0} y={FALLBOARD_Y} width={SVG_W} height={4} fill="#213333" rx={1} />

              {/* 52 White Keys */}
              <g data-layer="white-keys">
                {keysLayout.whites.map(({ midi, x }) => {
                  const info = scaffoldingHideTargets
                    ? undefined
                    : displayFrame.activeKeyHighlights.get(midi);
                  const isPressed = Boolean(pressedMidis?.has(midi));
                  const isAudition = keys.sounding.has(midi) || isPressed;
                  const isWrong = wrongMidis?.has(midi) ?? false;
                  const isHit = scaffoldingHideTargets ? false : (hitMidis?.has(midi) ?? false);
                  const isAccompanimentOnly = Boolean(
                    (dimLh && info?.lh && !info?.rh) || (dimRh && info?.rh && !info?.lh)
                  );
                  const isBoth = Boolean(info?.rh && info?.lh);
                  const isPedalSustained = Boolean(info?.lhPedalSustained || info?.rhPedalSustained);
                  const isPedalOnly = Boolean(
                    !isBoth &&
                      ((info?.rh === "held" && info?.rhPedalSustained) ||
                        (info?.lh === "held" && info?.lhPedalSustained))
                  );
                  let fill = "url(#key-ivory)";
                  if (isWrong) {
                    fill = "#ef4444";
                  } else if (isHit) {
                    fill = "#86efac";
                  } else if (isPressed) {
                    fill = scaffoldingHideTargets ? "#cbd5e1" : "#fde68a";
                  } else if (isBoth) {
                    fill = "url(#piano-dual-overlap)";
                  } else if (info?.rh === "active") {
                    fill = dimRh ? "#a7f3e7" : "#62e3cf";
                  } else if (info?.rh === "held") {
                    fill = info?.rhPedalSustained || dimRh ? "#d2faf3" : "#b5f5ea";
                  } else if (info?.lh === "active") {
                    fill = dimLh ? "#bdd8fe" : "#7cb3fc";
                  } else if (info?.lh === "held") {
                    fill = info?.lhPedalSustained || dimLh ? "#d6e6ff" : "#bdd8fe";
                  } else if (isAudition) {
                    fill = "#fde68a";
                  }

                  const hasPressed = Boolean(info || isAudition || isWrong || isHit);
                  const pressShift = isPressed || isWrong || isHit ? 2 : keyDepth(midi) * 0.2;

                  return (
                    <g
                      key={midi}
                      data-testid={`piano-key-${midi}`}
                      data-midi={midi}
                      data-key-rh={info?.rh}
                      data-key-lh={info?.lh}
                      data-pedal-sustained={isPedalSustained ? "true" : undefined}
                      data-wrong-note={isWrong ? "true" : undefined}
                      data-hit-note={isHit ? "true" : undefined}
                      data-accompaniment-dimmed={isAccompanimentOnly ? "true" : undefined}
                      data-key-pressed={isPressed ? "true" : undefined}
                      {...keys.handlers(midi)}
                      className="cursor-pointer"
                    >
                      <rect
                        x={x}
                        y={KEYS_Y}
                        width={WHITE_KEY_W}
                        height={WHITE_KEY_H + pressShift}
                        fill={fill}
                        stroke={isWrong ? "#991b1b" : info?.isRepairedAnchor ? "#dc2626" : "#98a8a9"}
                        strokeWidth={isWrong || info?.isRepairedAnchor ? 1.8 : 0.9}
                        strokeDasharray={
                          isPedalOnly && !isWrong && !info?.isRepairedAnchor ? "3,2" : undefined
                        }
                        rx={2}
                      />
                      {hasPressed && (
                        <rect
                          x={x + 1}
                          y={KEYS_Y + WHITE_KEY_H - 4}
                          width={WHITE_KEY_W - 2}
                          height={5}
                          fill={
                            isWrong
                              ? "#991b1b"
                              : isHit
                                ? "#15803d"
                                : info?.rh
                                  ? "#0d8576"
                                  : info?.lh
                                    ? "#2b54c4"
                                    : "#d97706"
                          }
                          opacity={isAccompanimentOnly ? 0.3 : isPedalOnly ? 0.45 : 0.75}
                        />
                      )}
                      {(() => {
                        const badge =
                          midi === 21 || midi === 23 || midi === 108
                            ? commandKeyBadges?.[midi]
                            : undefined;
                        if (!badge) return null;
                        const badgeY = KEYS_Y + BLACK_KEY_H + 8;
                        return (
                          <g
                            data-testid={`piano-command-badge-${midi}`}
                            data-command-disabled={badge.disabled ? "true" : "false"}
                            opacity={badge.disabled ? 0.55 : 1}
                          >
                            {badge.title && <title>{badge.title}</title>}
                            <rect
                              x={x + 1.5}
                              y={badgeY}
                              width={WHITE_KEY_W - 3}
                              height={15}
                              rx={3}
                              fill={badge.disabled ? "#e2e8f0" : "#0f766e"}
                            />
                            <text
                              x={x + WHITE_KEY_W / 2}
                              y={badgeY + 10.5}
                              textAnchor="middle"
                              fontSize={6.5}
                              fontWeight={700}
                              fill={badge.disabled ? "#475569" : "#ffffff"}
                            >
                              {badge.label}
                            </text>
                          </g>
                        );
                      })()}
                    </g>
                  );
                })}
              </g>

              {/* 36 Black Keys */}
              <g data-layer="black-keys">
                {keysLayout.blacks.map(({ midi, x }) => {
                  const info = scaffoldingHideTargets
                    ? undefined
                    : displayFrame.activeKeyHighlights.get(midi);
                  const isPressed = Boolean(pressedMidis?.has(midi));
                  const isAudition = keys.sounding.has(midi) || isPressed;
                  const isWrong = wrongMidis?.has(midi) ?? false;
                  const isHit = scaffoldingHideTargets ? false : (hitMidis?.has(midi) ?? false);
                  const isAccompanimentOnly = Boolean(
                    (dimLh && info?.lh && !info?.rh) || (dimRh && info?.rh && !info?.lh)
                  );
                  const isBoth = Boolean(info?.rh && info?.lh);
                  const isPedalSustained = Boolean(info?.lhPedalSustained || info?.rhPedalSustained);
                  const isPedalOnly = Boolean(
                    !isBoth &&
                      ((info?.rh === "held" && info?.rhPedalSustained) ||
                        (info?.lh === "held" && info?.lhPedalSustained))
                  );
                  let fill = "url(#key-black)";
                  if (isWrong) {
                    fill = "#dc2626";
                  } else if (isHit) {
                    fill = "#16a34a";
                  } else if (isPressed) {
                    fill = scaffoldingHideTargets ? "#475569" : "#f59e0b";
                  } else if (isBoth) {
                    fill = "url(#piano-dual-overlap)";
                  } else if (info?.rh === "active") {
                    fill = dimRh ? "#5eead4" : "#109988";
                  } else if (info?.rh === "held") {
                    fill = dimRh ? "#99f6e4" : "#0d6b5f";
                  } else if (info?.lh === "active") {
                    fill = dimLh ? "#7aa8f8" : "#3563e0";
                  } else if (info?.lh === "held") {
                    fill = dimLh ? "#9ec1fa" : info?.lhPedalSustained ? "#2e54bd" : "#2446a8";
                  } else if (isAudition) {
                    fill = "#d97706";
                  }

                  return (
                    <g
                      key={midi}
                      data-testid={`piano-key-${midi}`}
                      data-midi={midi}
                      data-key-rh={info?.rh}
                      data-key-lh={info?.lh}
                      data-pedal-sustained={isPedalSustained ? "true" : undefined}
                      data-wrong-note={isWrong ? "true" : undefined}
                      data-hit-note={isHit ? "true" : undefined}
                      data-accompaniment-dimmed={isAccompanimentOnly ? "true" : undefined}
                      data-key-pressed={isPressed ? "true" : undefined}
                      {...keys.handlers(midi)}
                      className="cursor-pointer"
                    >
                      <rect
                        x={x}
                        y={KEYS_Y}
                        width={BLACK_KEY_W}
                        height={
                          BLACK_KEY_H + (isPressed || isWrong || isHit ? 2 : keyDepth(midi) * 0.25)
                        }
                        rx={2}
                        fill={fill}
                        stroke={isWrong ? "#991b1b" : info?.isRepairedAnchor ? "#f87171" : "#334155"}
                        strokeWidth={isWrong || info?.isRepairedAnchor ? 1.5 : 0.8}
                        strokeDasharray={
                          isPedalOnly && !isWrong && !info?.isRepairedAnchor ? "2,1.5" : undefined
                        }
                      />
                      <path
                        d={`M${x + 2} ${KEYS_Y + 3}v${BLACK_KEY_H - 9}h${BLACK_KEY_W - 4}`}
                        fill="none"
                        stroke="white"
                        opacity=".19"
                        strokeWidth=".85"
                        pointerEvents="none"
                      />
                      {midi === 22 && commandKeyBadges?.[22] && (
                        <g
                          data-testid="piano-command-badge-22"
                          data-command-disabled={commandKeyBadges[22].disabled ? "true" : "false"}
                          opacity={commandKeyBadges[22].disabled ? 0.55 : 1}
                        >
                          {commandKeyBadges[22].title && <title>{commandKeyBadges[22].title}</title>}
                          <rect
                            x={x + 0.5}
                            y={KEYS_Y + 6}
                            width={BLACK_KEY_W - 1}
                            height={14}
                            rx={2}
                            fill={commandKeyBadges[22].disabled ? "#64748b" : "#0f766e"}
                          />
                          <text
                            x={x + BLACK_KEY_W / 2}
                            y={KEYS_Y + 15.5}
                            textAnchor="middle"
                            fontSize={5.5}
                            fontWeight={700}
                            fill="#ffffff"
                          >
                            {commandKeyBadges[22].label}
                          </text>
                        </g>
                      )}
                    </g>
                  );
                })}
              </g>

              {!scaffoldingHideTargets && (
                <g
                  data-layer="hand-posture-simulation"
                  data-simulation-status={activeProvider.status}
                  opacity={HAND_OVERLAY_UNIFIED_OPACITY}
                  pointerEvents="none"
                >
                  {renderSimFrame &&
                    [displayFrame.lh, displayFrame.rh]
                      .sort((a, b) => {
                        const dz =
                          renderSimFrame.hands[a.hand].wristMm[2] -
                          renderSimFrame.hands[b.hand].wristMm[2];
                        return Math.abs(dz) < 1 ? 0 : dz;
                      })
                      .map((p) => (
                        <HandOverlay
                          key={p.hand}
                          posture={p}
                          simHand={renderSimFrame.hands[p.hand]}
                          dimmed={dim[p.hand]}
                          visible={true}
                        />
                      ))}
                </g>
              )}
            </svg>

            {!scaffoldingHideTargets && activeProvider.status !== "unavailable" && renderSimFrame && (
              <ThreeHandOverlay
                lhPosture={displayFrame.lh}
                rhPosture={displayFrame.rh}
                lhSim={renderSimFrame.hands.LH}
                rhSim={renderSimFrame.hands.RH}
                lhDimmed={dimLh}
                rhDimmed={dimRh}
                viewBoxTop={viewBoxTop}
                viewBoxHeight={viewBoxHeight}
                simulationStatus={activeProvider.status}
                syncPoseRef={threeSyncRef}
              />
            )}

            <svg
              width={SVG_W}
              height={viewBoxHeight}
              viewBox={`0 ${viewBoxTop} ${SVG_W} ${viewBoxHeight}`}
              preserveAspectRatio="xMidYMid meet"
              pointerEvents="none"
              className="pointer-events-none absolute inset-0 block h-full w-full select-none"
            >
              {overlayLabels}
            </svg>
          </div>
        </div>
        {practiceGuide}
      </div>
    </section>
  );
}
