import { observedMeasures, type ResumePass } from "../practice/resumePractice";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  buildMetronomeBeats,
  clampMetronomeVolume,
  type MetronomeBeatEvent,
} from "../audio/metronome";
import {
  createPianoAudioEngine,
  DEFAULT_PIANO_TIMBRE,
  isValidPianoTimbreId,
  type AudioEngineStatus,
  type PianoAudioDeps,
  type PianoAudioEngine,
  type PianoTimbreId,
} from "../audio/pianoAudio";
import {
  createPlaybackEngine,
  type CursorSyncTarget,
  type PlaybackEngine,
  type PlaybackFrame,
  type PlaybackFrameChannel,
  type PlaybackState,
  type SpeedMultiplier,
} from "../audio/playbackEngine";
import type { AbPickStep } from "../components/ScoreViewer";
import {
  createDefaultAbLoopBounds,
  normalizeAbLoopBounds,
  type AbLoopBounds,
  type PracticeMode,
  type PracticeStep,
  type ScoreDocument,
} from "../domain/types";
import {
  analyzeContinuousPerformanceWindow,
  type AcousticProfileResult,
} from "../guided/acousticProfile";
import { createMidiSessionCapture } from "../midi/midiSessionCapture";
import { createSimulatedMidiHarness } from "../midi/simulatedMidiHarness";
import {
  createWebMidiController,
  getDefaultRequestMIDIAccess,
  type MIDIAccessLike,
  type MidiConnectionState,
  type MidiInputEvent,
  type WebMidiController,
} from "../midi/webMidi";
import { useGuidedSessionStore } from "../store/useGuidedSessionStore";
import { useStudioStore } from "../store/useStudioStore";

const PIANO_TIMBRE_STORAGE_KEY = "auto-fingering:piano-timbre";

function readStoredPianoTimbre(): PianoTimbreId {
  try {
    const raw = globalThis.localStorage?.getItem(PIANO_TIMBRE_STORAGE_KEY);
    if (isValidPianoTimbreId(raw)) return raw;
  } catch {
    // ignore storage access errors
  }
  return DEFAULT_PIANO_TIMBRE;
}

function writeStoredPianoTimbre(timbre: PianoTimbreId): void {
  try {
    globalThis.localStorage?.setItem(PIANO_TIMBRE_STORAGE_KEY, timbre);
  } catch {
    // ignore storage access errors
  }
}

export interface FreeAcousticState {
  profile: AcousticProfileResult;
  startMeasureIndex: number;
  endMeasureIndex: number;
  passCount: number;
}

export interface PlaybackAudioDeps extends PianoAudioDeps {
  requestAnimationFrame?: (cb: FrameRequestCallback) => number;
  cancelAnimationFrame?: (id: number) => void;
}

export interface PlaybackMidiDeps {
  requestMIDIAccess?: () => Promise<MIDIAccessLike>;
}

export interface UsePlaybackAndMidiOptions {
  scoreDoc: ScoreDocument | null;
  audioDeps?: PlaybackAudioDeps;
  midiDeps?: PlaybackMidiDeps;
  nowMs: () => number;
  closePopover: () => void;
}

export function usePlaybackAndMidi({
  scoreDoc,
  audioDeps,
  midiDeps,
  nowMs,
  closePopover,
}: UsePlaybackAndMidiOptions) {
  const audioEngineRef = useRef<PianoAudioEngine | null>(null);
  const playbackEngineRef = useRef<PlaybackEngine | null>(null);
  const midiControllerRef = useRef<WebMidiController | null>(null);
  const midiCaptureRef = useRef<ReturnType<typeof createMidiSessionCapture> | null>(null);
  const midiCapture = (midiCaptureRef.current ??= createMidiSessionCapture());

  const simulatedMidiEnabled =
    new URLSearchParams(globalThis.location?.search).get("simMidi") === "1";
  const simulatedMidi = useMemo(
    () => (simulatedMidiEnabled ? createSimulatedMidiHarness() : null),
    [simulatedMidiEnabled],
  );
  const resetMidiCapture = useCallback(() => {
    midiCapture.setTransport("stopped", false);
    simulatedMidi?.stop();
  }, [midiCapture, simulatedMidi]);

  const [playbackState, setPlaybackState] = useState<PlaybackState>("stopped");
  const updatePlaybackState = useCallback(
    (state: PlaybackState) => {
      if (state === "stopped") {
        const g = useGuidedSessionStore.getState();
        if (g.studioMode === "guided" && g.sessionPhase === "playing") {
          // Keep recorded continuous MIDI intact until onSegmentComplete slices the window.
          midiCapture.setTransport("paused", useStudioStore.getState().scoreDoc !== null);
        } else {
          resetMidiCapture();
        }
      } else {
        midiCapture.setTransport(state, useStudioStore.getState().scoreDoc !== null);
      }
      setPlaybackState(state);
    },
    [midiCapture, resetMidiCapture],
  );

  const [playbackSpeed, setPlaybackSpeed] = useState<SpeedMultiplier>(1.0);
  const [metronomeEnabled, setMetronomeEnabled] = useState<boolean>(false);
  const [metronomeVolume, setMetronomeVolume] = useState<number>(0.7);
  const [countInEnabled, setCountInEnabled] = useState<boolean>(false);
  const [activeMetronomeBeat, setActiveMetronomeBeat] = useState<MetronomeBeatEvent | null>(null);
  const activeMetronomeBeatRef = useRef<MetronomeBeatEvent | null>(null);
  const [freeAcousticState, setFreeAcousticState] = useState<FreeAcousticState | null>(null);
  const [freeAcousticOpen, setFreeAcousticOpen] = useState<boolean>(false);
  const resumeLoop = useRef<{ paused: AbLoopBounds; saved: AbLoopBounds } | null>(null);
  const [abLoop, setAbLoop] = useState<AbLoopBounds>(() => createDefaultAbLoopBounds(0));
  const [audioStatus, setAudioStatus] = useState<AudioEngineStatus>("idle");
  const [pianoTimbre, setPianoTimbre] = useState<PianoTimbreId>(() =>
    audioDeps?.timbre && isValidPianoTimbreId(audioDeps.timbre)
      ? audioDeps.timbre
      : readStoredPianoTimbre(),
  );
  const pianoTimbreRef = useRef<PianoTimbreId>(pianoTimbre);
  pianoTimbreRef.current = pianoTimbre;
  const [cursorTarget, setCursorTarget] = useState<CursorSyncTarget | null>(null);
  const [playbackFrame, setPlaybackFrame] = useState<PlaybackFrame | null>(null);
  const playbackFrameRef = useRef<PlaybackFrame | null>(null);
  const playbackFrameListenersRef = useRef<Set<() => void>>(new Set());
  const playbackFrameChannel = useMemo<PlaybackFrameChannel>(
    () => ({
      getSnapshot: () => playbackFrameRef.current,
      subscribe: (listener: () => void) => {
        playbackFrameListenersRef.current.add(listener);
        return () => {
          playbackFrameListenersRef.current.delete(listener);
        };
      },
    }),
    [],
  );
  const [abPickStep, setAbPickStep] = useState<AbPickStep>("idle");
  const [abPickStartMeasure, setAbPickStartMeasure] = useState<number | null>(null);

  const [midiLocalSound, setMidiLocalSound] = useState<boolean>(false);
  const [midiState, setMidiState] = useState<MidiConnectionState>({
    status: "unsupported",
    devices: [],
    selectedDeviceId: null,
    errorMessage: null,
  });
  const [pressedMidis, setPressedMidis] = useState<Set<number>>(() => new Set());
  const [sustainPedalPressed, setSustainPedalPressed] = useState<boolean>(false);
  const midiLocalSoundRef = useRef<boolean>(midiLocalSound);
  midiLocalSoundRef.current = midiLocalSound;

  const guidedControllerRef = useRef<{
    studioMode: "free" | "guided";
    sessionPhase: string;
    routeGuidedMidiEvent: (event: MidiInputEvent) => { intercepted: boolean };
    routeGuidedKeyboardEvent: (event: KeyboardEvent) => boolean;
    handleStage0WrongNote: (midi: number) => void;
    handleStage0StepCompleted: (stepIdx: number) => void;
    activeChunkSteps: PracticeStep[];
  } | null>(null);

  const resumeStrikeRef = useRef<((midi: number) => void) | null>(null);
  const resumePassRef = useRef<((pass: ResumePass) => void) | null>(null);
  const freeLoopContextRef = useRef<{
    waitingModeEnabled: boolean;
    practiceSteps: PracticeStep[];
    effectivePracticeMode: PracticeMode;
    deviceNames: string[];
    nowMs: () => number;
  }>({
    waitingModeEnabled: false,
    practiceSteps: [],
    effectivePracticeMode: "both",
    deviceNames: [],
    nowMs,
  });

  const waitingHandlersRef = useRef<{
    waitingModeEnabled: boolean;
    processWaitingNoteOn: (midi: number) => void;
    processWaitingNoteOff: (midi: number) => void;
  }>({
    waitingModeEnabled: false,
    processWaitingNoteOn: () => {},
    processWaitingNoteOff: () => {},
  });

  // Close the old capture synchronously on score replacement, before another MIDI packet can arrive.
  useEffect(() => {
    const unsubscribe = useStudioStore.subscribe((state, previous) => {
      if (state.scoreDoc !== previous.scoreDoc) {
        resetMidiCapture();
        setFreeAcousticState(null);
        setFreeAcousticOpen(false);
      }
    });
    return () => {
      unsubscribe();
      resetMidiCapture();
    };
  }, [resetMidiCapture]);

  useEffect(() => {
    const audioEngine = createPianoAudioEngine({
      timbre: audioDeps?.timbre ?? pianoTimbreRef.current,
      getAudioContext: audioDeps?.getAudioContext,
      loadSmplrPiano: audioDeps?.loadSmplrPiano,
      onStatusChange: (nextStatus) => {
        setAudioStatus(nextStatus);
        audioDeps?.onStatusChange?.(nextStatus);
      },
    });
    audioEngineRef.current = audioEngine;
    const engine = createPlaybackEngine({
      audioEngine,
      requestAnimationFrame: audioDeps?.requestAnimationFrame,
      cancelAnimationFrame: audioDeps?.cancelAnimationFrame,
      onStateChange: updatePlaybackState,
      onSliceChange: (slice) => {
        useStudioStore.getState().selectSlice(slice.sliceId);
      },
      onCursorSync: setCursorTarget,
      onFrame: (frame) => {
        const prev = playbackFrameRef.current;
        playbackFrameRef.current = frame;
        for (const listener of playbackFrameListenersRef.current) {
          listener();
        }
        // Only trigger top-level App React re-render on playback state transitions
        // (playing/paused/stopped) instead of 60 FPS continuous frames.
        if (
          frame === null ||
          prev === null ||
          frame.state !== prev.state ||
          frame.state !== "playing"
        ) {
          setPlaybackFrame(frame);
        }
      },
      onMetronomeBeat: (beat) => {
        activeMetronomeBeatRef.current = beat;
        setActiveMetronomeBeat(beat);
      },
      onAbLoopIterationComplete: ({
        anchor,
        startMeasureIndex,
        endMeasureIndex,
        completedAtPerfMs,
      }) => {
        const ctx = freeLoopContextRef.current;
        if (guidedControllerRef.current?.studioMode !== "free" || ctx.waitingModeEnabled) return;
        const activeDoc = useStudioStore.getState().scoreDoc;
        if (!activeDoc) return;
        const loopSteps = ctx.practiceSteps.filter(
          (s) => s.measureIndex >= startMeasureIndex && s.measureIndex <= endMeasureIndex,
        );
        const analyzed = analyzeContinuousPerformanceWindow({
          clockAnchor: anchor,
          expectedSteps: loopSteps,
          scoreDoc: activeDoc,
          practiceMode: ctx.effectivePracticeMode,
          sliceContinuousMidiWindow: (fromMs, toMs) =>
            midiCapture.sliceWindow(fromMs, toMs, { mode: "continuous", transport: "playing" }),
          endClockMs: Math.max(completedAtPerfMs, ctx.nowMs()),
          deviceNames: ctx.deviceNames,
        });
        if (!analyzed) return;
        resumePassRef.current?.({ covered: observedMeasures(ctx.practiceSteps, loopSteps, analyzed.attribution),
          mode: ctx.effectivePracticeMode, tempoMultiplier: anchor.speedMultiplier, at: ctx.nowMs() });
        setFreeAcousticState((prev) => ({
          profile: analyzed.acousticProfile,
          startMeasureIndex,
          endMeasureIndex,
          passCount: (prev?.passCount ?? 0) + 1,
        }));
      },
    });
    playbackEngineRef.current = engine;
    return () => {
      engine.dispose();
      playbackEngineRef.current = null;
      audioEngineRef.current = null;
    };
  }, [audioDeps, updatePlaybackState, midiCapture]);

  const handleMidiInputEvent = (event: MidiInputEvent) => {
    midiCapture.record(event);
    const guidedState = guidedControllerRef.current;
    const waitingState = waitingHandlersRef.current;
    const isGuidedStage0 =
      guidedState?.studioMode === "guided" && guidedState.sessionPhase === "stage0";
    const waitingActive =
      guidedState?.studioMode === "guided" ? isGuidedStage0 : waitingState.waitingModeEnabled;

    if (event.type === "noteon") {
      setPressedMidis((prev) => {
        if (prev.has(event.midi)) return prev;
        const next = new Set(prev);
        next.add(event.midi);
        return next;
      });
      if (guidedState?.studioMode === "guided") {
        const routed = guidedState.routeGuidedMidiEvent(event);
        if (routed.intercepted) {
          return;
        }
      }
      if (guidedState?.studioMode !== "guided" && event.source === "midi" && event.velocity > 0) {
        resumeStrikeRef.current?.(event.midi);
      }
      const shouldPlayLocalAudio = waitingActive
        ? midiLocalSoundRef.current
        : event.source !== "midi" || midiLocalSoundRef.current;
      if (shouldPlayLocalAudio) {
        const audio = audioEngineRef.current;
        if (audio) {
          void audio.prepare().then(() => {
            const ctx = audio.getAudioContext();
            audio.triggerNote({
              midi: event.midi,
              time: ctx.currentTime,
              duration: 0.35,
              velocity: event.velocity,
            });
          });
        }
      }
      if (waitingActive) {
        waitingState.processWaitingNoteOn(event.midi);
      }
      return;
    }

    if (event.type === "noteoff") {
      setPressedMidis((prev) => {
        if (!prev.has(event.midi)) return prev;
        const next = new Set(prev);
        next.delete(event.midi);
        return next;
      });
      if (guidedState?.studioMode === "guided") {
        guidedState.routeGuidedMidiEvent(event);
      }
      if (waitingActive) {
        waitingState.processWaitingNoteOff(event.midi);
      }
      return;
    }

    if (event.type === "sustain") {
      setSustainPedalPressed(event.pressed);
      if (guidedState?.studioMode === "guided") {
        guidedState.routeGuidedMidiEvent(event);
      }
    }
  };

  const handleMidiInputEventRef = useRef(handleMidiInputEvent);
  handleMidiInputEventRef.current = handleMidiInputEvent;

  useEffect(() => {
    const requestMIDIAccess =
      simulatedMidi?.requestMIDIAccess ??
      (midiDeps ? midiDeps.requestMIDIAccess : getDefaultRequestMIDIAccess());

    const controller = createWebMidiController({
      requestMIDIAccess,
      onStateChange: setMidiState,
      onMidiEvent: (event) => handleMidiInputEventRef.current(event),
    });
    midiControllerRef.current = controller;
    void controller.connect();

    return () => {
      controller.dispose();
      simulatedMidi?.stop();
      midiControllerRef.current = null;
    };
  }, [midiDeps, simulatedMidi]);

  const midiDeviceNames = useMemo(
    () => midiState.devices.map((d) => d.name),
    [midiState.devices],
  );

  const sliceContinuousMidiWindow = useCallback(
    (fromMs: number, toMs: number) =>
      midiCapture.sliceWindow(fromMs, toMs, { mode: "continuous", transport: "playing" }),
    [midiCapture],
  );

  const scoreMetronomeBeats = useMemo(
    () => (scoreDoc ? buildMetronomeBeats(scoreDoc) : []),
    [scoreDoc],
  );

  const totalScoreDurationSec = useMemo(() => {
    if (!scoreDoc) return 0;
    let maxEnd = 0;
    for (const ev of scoreDoc.noteEvents) {
      maxEnd = Math.max(maxEnd, ev.onsetSec + ev.durationSec);
    }
    return maxEnd;
  }, [scoreDoc]);

  const syncToPracticeStep = (step: PracticeStep | null, frameState: PlaybackState) => {
    if (!step) {
      setCursorTarget(null);
      setPlaybackFrame(null);
      return;
    }
    if (step.primarySliceId) {
      useStudioStore.getState().selectSlice(step.primarySliceId);
    }
    setCursorTarget({
      sliceId: step.primarySliceId ?? `step-${step.stepIndex}`,
      measureIndex: step.measureIndex,
      onsetTick: step.onsetTick,
      isGrace: step.isGrace,
      midis: step.expectedMidis,
    });
    setPlaybackFrame({
      scoreSec: step.onsetSec,
      totalDurationSec: totalScoreDurationSec,
      state: frameState,
    });
  };

  const measureCount = scoreDoc?.measureCount ?? 0;

  const suspendLoopForResume = () => {
    if (!abLoop.enabled) return;
    const paused = { ...abLoop, enabled: false };
    resumeLoop.current = { paused, saved: abLoop };
    setAbLoop(paused);
    playbackEngineRef.current?.setAbLoop(paused);
  };

  const updateAbLoop = (next: AbLoopBounds) => {
    const normalized = normalizeAbLoopBounds(next, measureCount);
    setAbLoop(normalized);
    playbackEngineRef.current?.setAbLoop(normalized);
  };

  const handleToggleAbLoop = () => {
    if (abLoop.enabled) {
      updateAbLoop({ ...abLoop, enabled: false });
      setAbPickStep("idle");
      setAbPickStartMeasure(null);
      return;
    }
    if (abPickStep !== "idle") {
      setAbPickStep("idle");
      setAbPickStartMeasure(null);
      return;
    }
    closePopover();
    setAbPickStartMeasure(null);
    setAbPickStep("start");
  };

  const handlePickAbMeasure = (measureIndex: number) => {
    if (abPickStep === "start") {
      setAbPickStartMeasure(measureIndex);
      setAbPickStep("end");
      return;
    }
    if (abPickStep === "end") {
      const start = abPickStartMeasure ?? abLoop.startMeasureIndex;
      updateAbLoop({
        ...abLoop,
        startMeasureIndex: start,
        endMeasureIndex: measureIndex,
        enabled: true,
      });
      setAbPickStep("idle");
      setAbPickStartMeasure(null);
    }
  };

  const handleChangeAbLoopBounds = (bounds: AbLoopBounds) => {
    updateAbLoop(bounds);
  };

  const handleClearAbLoop = () => {
    setAbPickStep("idle");
    setAbPickStartMeasure(null);
    updateAbLoop({
      ...createDefaultAbLoopBounds(measureCount),
      loopGap: abLoop.loopGap,
    });
  };

  const handleToggleLoopGap = () => {
    updateAbLoop({ ...abLoop, loopGap: !abLoop.loopGap });
  };

  const handleSpeedChange = (nextSpeed: SpeedMultiplier) => {
    setPlaybackSpeed(nextSpeed);
    playbackEngineRef.current?.setSpeed(nextSpeed);
  };

  const handleToggleMetronome = () => {
    setMetronomeEnabled((prev) => {
      const next = !prev;
      playbackEngineRef.current?.setMetronomeEnabled(next);
      return next;
    });
  };

  const handleChangeMetronomeVolume = (volume: number) => {
    const clamped = clampMetronomeVolume(volume);
    setMetronomeVolume(clamped);
    playbackEngineRef.current?.setMetronomeVolume(clamped);
  };

  const handleToggleCountIn = () => {
    setCountInEnabled((prev) => {
      const next = !prev;
      playbackEngineRef.current?.setCountInEnabled(next);
      return next;
    });
  };

  const handleChangePianoTimbre = (nextTimbre: PianoTimbreId) => {
    setPianoTimbre(nextTimbre);
    writeStoredPianoTimbre(nextTimbre);
    if (playbackEngineRef.current?.getState() === "playing") {
      playbackEngineRef.current.stop();
    }
    const reload = audioEngineRef.current?.setTimbre(nextTimbre);
    if (!reload) {
      setAudioStatus(audioEngineRef.current?.getStatus() ?? "idle");
    }
  };

  const handlePreviewTimbre = () => {
    const audio = audioEngineRef.current;
    if (!audio) return;
    void audio.prepare().then(() => {
      const ctx = audio.getAudioContext();
      const t = ctx.currentTime;
      [60, 64, 67, 71].forEach((midi, idx) => {
        audio.triggerNote({
          midi,
          time: t + idx * 0.08,
          duration: 0.9,
          velocity: 84,
        });
      });
    });
  };

  return {
    audioEngineRef,
    playbackEngineRef,
    midiControllerRef,
    midiCapture,
    simulatedMidi,
    resetMidiCapture,
    playbackState,
    updatePlaybackState,
    playbackSpeed,
    setPlaybackSpeed,
    metronomeEnabled,
    setMetronomeEnabled,
    metronomeVolume,
    countInEnabled,
    activeMetronomeBeat,
    setActiveMetronomeBeat,
    activeMetronomeBeatRef,
    freeAcousticState,
    freeAcousticOpen,
    setFreeAcousticOpen,
    abLoop,
    savedAbLoop: resumeLoop.current?.paused === abLoop ? resumeLoop.current.saved : abLoop,
    suspendLoopForResume,
    setAbLoop,
    audioStatus,
    pianoTimbre,
    cursorTarget,
    playbackFrame,
    playbackFrameRef,
    playbackFrameChannel,
    abPickStep,
    setAbPickStep,
    abPickStartMeasure,
    setAbPickStartMeasure,
    midiLocalSound,
    setMidiLocalSound,
    midiState,
    midiDeviceNames,
    resumeStrikeRef,
    resumePassRef,
    pressedMidis,
    sustainPedalPressed,
    guidedControllerRef,
    freeLoopContextRef,
    waitingHandlersRef,
    handleMidiInputEvent,
    handleMidiInputEventRef,
    sliceContinuousMidiWindow,
    scoreMetronomeBeats,
    syncToPracticeStep,
    handleToggleAbLoop,
    handlePickAbMeasure,
    handleChangeAbLoopBounds,
    handleClearAbLoop,
    handleToggleLoopGap,
    handleSpeedChange,
    handleToggleMetronome,
    handleChangeMetronomeVolume,
    handleToggleCountIn,
    handleChangePianoTimbre,
    handlePreviewTimbre,
  };
}
