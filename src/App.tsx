import { useResumePractice } from "./hooks/useResumePractice";
import { warningsInPracticeRange } from "./components/warningUtils";
import { ResumePracticeCard } from "./components/ResumePracticeCard";
import { resumeTarget } from "./practice/resumePractice";
import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import {
  createDefaultAbLoopBounds,
  normalizeAbLoopBounds,
} from "./domain/types";
import { timestampToUtcDateKey } from "./guided/motorFsrs";
import { createLocalMidiNoteEvent } from "./midi/webMidi";
import type { PianoAudioDeps } from "./audio/pianoAudio";
import { clampSpeedMultiplier } from "./audio/playbackEngine";
import type { MIDIAccessLike } from "./midi/webMidi";
import type { PracticeStoragePort } from "./persistence/storagePort";
import { useStudioStore } from "./store/useStudioStore";
import { useGuidedSessionStore } from "./store/useGuidedSessionStore";
import type { SolverClient } from "./workers/solverClient";
import type { ChunkingClient } from "./workers/chunkingClient";
import { usePracticePersistence } from "./hooks/usePracticePersistence";
import { useWorkspaceScoreLifecycle } from "./hooks/useWorkspaceScoreLifecycle";
import { useGuidedSessionController } from "./hooks/useGuidedSessionController";
import { useChunkingAnalysis } from "./hooks/useChunkingAnalysis";
import { useExternalFocusCoach } from "./hooks/useExternalFocusCoach";
import { usePlaybackAndMidi } from "./hooks/usePlaybackAndMidi";
import { useStudioScoreController } from "./hooks/useStudioScoreController";
import { useWaitingModePractice } from "./hooks/useWaitingModePractice";
import { SCORE_FILE_ACCEPT, useScoreFileActions } from "./hooks/useScoreFileActions";
import { useStudioKeyboardShortcuts } from "./hooks/useStudioKeyboardShortcuts";
import { GuidedSessionLaunchCard } from "./components/GuidedSessionLaunchCard";
import { GuidedSessionHeader } from "./components/GuidedSessionHeader";
import { GuidedControlStrip } from "./components/GuidedControlStrip";
import { ScoreWelcome } from "./components/ScoreWelcome";
import { ScoreLibrarySidebar } from "./components/ScoreLibrarySidebar";
import { TechniqueStudyDialog } from "./components/TechniqueStudyDialog";
import { PracticeStepGuide } from "./components/PracticeStepGuide";
import { StudioIcon } from "./components/StudioIcon";
import { FreeStudioHeader } from "./components/FreeStudioHeader";
import { StudioStatusBar } from "./components/StudioStatusBar";
import { GuidedBottomSlot } from "./components/GuidedBottomSlot";
import { EarlyMacroRestVeil } from "./components/EarlyMacroRestVeil";
import { MicroRestVeil } from "./components/MicroRestVeil";
import { PracticeBackupPanel, ScoreOpenChoice } from "./components/PracticeBackupPanel";
import type { MeasureGeometry } from "./components/MarginRiskGutter";
import { NoteAnchorPopover, type PopoverAnchorRect } from "./components/NoteAnchorPopover";
import { UnifiedPiano88 } from "./components/UnifiedPiano88";
import type { HandSimulationProvider } from "./handSim/provider";
import { useHandSimulationProvider } from "./handSim/useHandSimulationProvider";
import { SimulatedMidiDebugBar } from "./components/SimulatedMidiDebugBar";
import {
  ScoreViewer,
  type EhsScoreViewerRuntime,
  type ReadingMode,
  type ScoreLayoutMode,
  type ScoreRendererFactory,
} from "./components/ScoreViewer";
import { TransportPracticeBar } from "./components/TransportPracticeBar";
import {
  PracticeSettingsModal,
  formatMidiStatusLabel,
} from "./components/PracticeSettingsModal";

export interface AppAudioDeps extends PianoAudioDeps {
  requestAnimationFrame?: (cb: FrameRequestCallback) => number;
  cancelAnimationFrame?: (id: number) => void;
}

export interface AppMidiDeps {
  requestMIDIAccess?: () => Promise<MIDIAccessLike>;
}

export interface AppClockDeps {
  nowMs?: () => number;
  getTimezoneOffsetMin?: () => number;
}

export interface AppProps {
  solverClientFactory?: () => SolverClient;
  chunkingClientFactory?: () => ChunkingClient;
  scoreRendererFactory?: ScoreRendererFactory;
  audioDeps?: AppAudioDeps;
  midiDeps?: AppMidiDeps;
  practiceStorage?: PracticeStoragePort | null;
  clockDeps?: AppClockDeps;
  coachFetch?: typeof fetch;
  simulationProvider?: HandSimulationProvider | null;
}

const LIBRARY_SIDEBAR_STORAGE_KEY = "auto-fingering:library-sidebar-open";

function initialLibrarySidebarOpen(): boolean {
  try {
    const saved = globalThis.localStorage?.getItem(LIBRARY_SIDEBAR_STORAGE_KEY);
    if (saved === "0" || saved === "1") return saved === "1";
  } catch { /* browser storage may be blocked */ }
  return true;
}

export default function App({
  solverClientFactory,
  chunkingClientFactory,
  scoreRendererFactory,
  audioDeps,
  midiDeps,
  practiceStorage,
  clockDeps,
  coachFetch,
  simulationProvider: simulationProviderProp,
}: AppProps) {
  const nowMs = useCallback(() => clockDeps?.nowMs?.() ?? Date.now(), [clockDeps]);

  const [layoutMode, setLayoutMode] = useState<ScoreLayoutMode>("page");
  const [measureGeometry, setMeasureGeometry] = useState<MeasureGeometry[]>([]);
  const [popoverOpen, setPopoverOpen] = useState<boolean>(false);
  const [popoverAnchorRect, setPopoverAnchorRect] = useState<PopoverAnchorRect | null>(null);
  const [diffDropdownOpen, setDiffDropdownOpen] = useState<boolean>(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const optionsId = useId();
  const browse = () => fileInput.current?.click();
  const [settingsOpen, setSettingsOpen] = useState<boolean>(false);
  const [studyOpen, setStudyOpen] = useState(false);
  const [reading, setReading] = useState<ReadingMode>("normal");
  const [backupOpen, setBackupOpen] = useState<boolean>(false);
  const [librarySidebarOpen, setLibrarySidebarOpen] = useState<boolean>(initialLibrarySidebarOpen);
  const [showStatusBar, setShowStatusBar] = useState<boolean>(true);
  const [showPianoOverhead, setShowPianoOverhead] = useState<boolean>(false);
  const [showFullPalm, setShowFullPalm] = useState(true);

  useEffect(() => {
    try {
      globalThis.localStorage?.setItem(LIBRARY_SIDEBAR_STORAGE_KEY, librarySidebarOpen ? "1" : "0");
    } catch { /* the toggle still works for this page view */ }
  }, [librarySidebarOpen]);

  const fileName = useStudioStore((s) => s.fileName);
  const scoreTitle = useStudioStore((s) => s.scoreTitle);
  const mxlContainer = useStudioStore((s) => s.mxlContainer);
  const exportFormat = useStudioStore((s) => s.exportFormat);
  const isSingleStaff = useStudioStore((s) => s.isSingleStaff);
  const singleStaffHand = useStudioStore((s) => s.singleStaffHand);
  const handSpanProfile = useStudioStore((s) => s.handSpanProfile);
  const ignoreExistingFingerings = useStudioStore((s) => s.ignoreExistingFingerings);
  const priorMode = useStudioStore((s) => s.priorMode);
  const priorLambda = useStudioStore((s) => s.priorLambda);
  const customModelBaseUrl = useStudioStore((s) => s.customModelBaseUrl);
  const scoreDoc = useStudioStore((s) => s.scoreDoc);
  const resume = useResumePractice(scoreDoc, nowMs);
  const renderedXml = useStudioStore((s) => s.renderedXml);
  const solveResult = useStudioStore((s) => s.solveResult);
  const fingerByNoteUid = useStudioStore((s) => s.fingerByNoteUid);
  const anchors = useStudioStore((s) => s.anchors);
  const removedRawAnchorUids = useStudioStore((s) => s.removedRawAnchorUids);
  const lastDiff = useStudioStore((s) => s.lastDiff);
  const history = useStudioStore((s) => s.history);
  const selectedNoteUid = useStudioStore((s) => s.selectedNoteUid);
  const selectedSliceId = useStudioStore((s) => s.selectedSliceId);
  const selectedMeasureIndex = useStudioStore((s) => s.selectedMeasureIndex);
  const status = useStudioStore((s) => s.status);
  const errorMsg = useStudioStore((s) => s.errorMsg);

  const cc64CommandEnabled = useGuidedSessionStore((s) => s.cc64CommandEnabled);
  const microRestDurationSec = useGuidedSessionStore((s) => s.microRestDurationSec);
  const audiationPreviewMode = useGuidedSessionStore((s) => s.audiationPreviewMode);
  const audiationImageryTimerEnabled = useGuidedSessionStore(
    (s) => s.audiationImageryTimerEnabled,
  );
  const overspeedProbeEnabled = useGuidedSessionStore((s) => s.overspeedProbeEnabled);
  const scaffoldingPreference = useGuidedSessionStore((s) => s.scaffoldingPreference);
  const l3SilentBeatEnabled = useGuidedSessionStore((s) => s.l3SilentBeatEnabled);
  const ehsEnabled = useGuidedSessionStore((s) => s.ehsEnabled);
  const ehsLookaheadPreset = useGuidedSessionStore((s) => s.ehsLookaheadPreset);
  const ehsGhostOpacity = useGuidedSessionStore((s) => s.ehsGhostOpacity);
  const ehsAutoStallFlashEnabled = useGuidedSessionStore((s) => s.ehsAutoStallFlashEnabled);
  const performanceDateKey = useGuidedSessionStore((s) => s.performanceDateKey);

  useEffect(() => {
    return () => {
      useStudioStore.getState().reset();
    };
  }, []);

  useEffect(() => {
    if (lastDiff.length === 0) {
      setDiffDropdownOpen(false);
    }
  }, [lastDiff]);

  const closePopover = useCallback(() => setPopoverOpen(false), []);

  const playback = usePlaybackAndMidi({
    scoreDoc,
    audioDeps,
    midiDeps,
    nowMs,
    closePopover,
  });

  const scoreCtrl = useStudioScoreController({
    solverClientFactory,
    playbackEngineRef: playback.playbackEngineRef,
    closePopover,
  });

  const waiting = useWaitingModePractice({
    scoreDoc,
    solveResult,
    isSingleStaff,
    singleStaffHand,
    onsetSlices: scoreCtrl.onsetSlices,
    noteEvents: scoreCtrl.noteEvents,
    measureCount: scoreCtrl.measureCount,
    measureRisks: scoreCtrl.measureRisks,
    selectedSliceId,
    selectedMeasureIndex,
    cursorMeasureIndex: playback.cursorTarget?.measureIndex,
    playbackState: playback.playbackState,
    updatePlaybackState: playback.updatePlaybackState,
    playbackSpeed: playback.playbackSpeed,
    setPlaybackSpeed: playback.setPlaybackSpeed,
    metronomeEnabled: playback.metronomeEnabled,
    setMetronomeEnabled: playback.setMetronomeEnabled,
    setActiveMetronomeBeat: playback.setActiveMetronomeBeat,
    abLoop: playback.abLoop,
    setAbLoop: playback.setAbLoop,
    setAbPickStep: playback.setAbPickStep,
    setAbPickStartMeasure: playback.setAbPickStartMeasure,
    sustainPedalPressed: playback.sustainPedalPressed,
    setMidiLocalSound: playback.setMidiLocalSound,
    audioEngineRef: playback.audioEngineRef,
    playbackEngineRef: playback.playbackEngineRef,
    midiCapture: playback.midiCapture,
    simulatedMidi: playback.simulatedMidi,
    resetMidiCapture: playback.resetMidiCapture,
    scoreMetronomeBeats: playback.scoreMetronomeBeats,
    syncToPracticeStep: playback.syncToPracticeStep,
    guidedControllerRef: playback.guidedControllerRef,
    waitingHandlersRef: playback.waitingHandlersRef,
    setPopoverOpen,
    setPopoverAnchorRect,
    requestAnimationFrame: audioDeps?.requestAnimationFrame,
    cancelAnimationFrame: audioDeps?.cancelAnimationFrame,
  });

  playback.freeLoopContextRef.current = {
    waitingModeEnabled: waiting.waitingModeEnabled,
    practiceSteps: waiting.practiceSteps,
    effectivePracticeMode: waiting.effectivePracticeMode,
    deviceNames: playback.midiDeviceNames,
    nowMs,
  };

  playback.resumeStrikeRef.current = (midi) => {
    const step = waiting.waitingModeEnabled && playback.playbackState !== "stopped" ? waiting.getWaitingStep() : undefined;
    resume.onStrike(midi, useStudioStore.getState().selectedMeasureIndex, waiting.practiceSteps, step,
      !waiting.waitingModeEnabled && playback.playbackState === "stopped", waiting.effectivePracticeMode, playback.playbackSpeed);
  };
  playback.resumePassRef.current = resume.onPass;
  const selectPracticeMeasure = (measure: number, fromResumeCard = false) => {
    const step = waiting.stepForMeasure(measure, fromResumeCard);
    if (fromResumeCard) {
      if (!step) return false;
      playback.suspendLoopForResume();
      waiting.handleStop();
    }
    const start = (fromResumeCard || waiting.waitingModeEnabled) && step ? step.measureIndex : measure;
    waiting.handleSelectMeasure(start);
    const waitForKey = waiting.waitingModeEnabled && (fromResumeCard || playback.playbackState === "stopped");
    if (step && (fromResumeCard || waitForKey)) {
      waiting.resetWaitingCursor(step.stepIndex);
      playback.syncToPracticeStep(step, waitForKey ? "paused" : "stopped");
      if (waitForKey) playback.updatePlaybackState("paused");
    }
    resume.arm(start, waiting.practiceSteps, waiting.effectivePracticeMode, playback.playbackSpeed);
    return true;
  };
  const selectPracticeNote = (noteUid: string, anchorRect?: PopoverAnchorRect) => {
    waiting.handleSelectNote(noteUid, anchorRect, hideFingers);
    const selected = useStudioStore.getState().selectedMeasureIndex;
    if (selected !== null) resume.arm(selected, waiting.practiceSteps, waiting.effectivePracticeMode, playback.playbackSpeed, noteUid);
  };
  const suggestedStart = useMemo(
    () => resumeTarget(resume.state, waiting.effectivePracticeMode, playback.playbackSpeed, scoreDoc?.measureCount ?? 0, resume.measureBpms, resume.evidence),
    [resume.state, resume.evidence, resume.measureBpms, waiting.effectivePracticeMode, playback.playbackSpeed, scoreDoc?.measureCount],
  );
  const durablePrefs = useMemo(
    () => ({
      ...(resume.state.fingerprint ? { resumePractice: resume.state } : {}),
      handSpanProfile,
      speedMultiplier: playback.playbackSpeed,
      abLoop: playback.savedAbLoop,
      practiceMode: waiting.effectivePracticeMode,
      singleStaffHand,
      ignoreExistingFingerings,
      absoluteStrictnessEnabled: waiting.absoluteStrictnessEnabled,
      strictHoldDurationEnabled: waiting.strictHoldDurationEnabled,
      cc64CommandEnabled,
      microRestDurationSec,
      audiationPreviewMode,
      audiationImageryTimerEnabled,
      overspeedProbeEnabled,
      scaffoldingPreference,
      l3SilentBeatEnabled,
      ehsEnabled,
      ehsLookaheadPreset,
      ehsGhostOpacity,
      ehsAutoStallFlashEnabled,
      ...(performanceDateKey ? { performanceDateKey } : {}),
    }),
    [
      resume.state,
      handSpanProfile,
      playback.playbackSpeed,
      playback.savedAbLoop,
      waiting.effectivePracticeMode,
      singleStaffHand,
      ignoreExistingFingerings,
      waiting.absoluteStrictnessEnabled,
      waiting.strictHoldDurationEnabled,
      cc64CommandEnabled,
      microRestDurationSec,
      audiationPreviewMode,
      audiationImageryTimerEnabled,
      overspeedProbeEnabled,
      scaffoldingPreference,
      l3SilentBeatEnabled,
      ehsEnabled,
      ehsLookaheadPreset,
      ehsGhostOpacity,
      ehsAutoStallFlashEnabled,
      performanceDateKey,
    ],
  );

  const persistence = usePracticePersistence(
    practiceStorage,
    durablePrefs,
    playback.playbackState === "playing",
  );

  const chunking = useChunkingAnalysis({
    chunkingClientFactory,
    scoreDoc,
    solveResult,
    practiceMode: waiting.effectivePracticeMode,
    updatePieceProfileOverrides: persistence.updatePieceProfileOverrides,
  });

  const resetAllPracticeProgress = () => {
    waiting.resetPracticeProgress();
    chunking.resetAllOverrides();
  };

  const workspaceScores = useWorkspaceScoreLifecycle({
    persistence,
    durablePrefs,
    solveScore: scoreCtrl.solveScore,
    resetPracticeProgress: resetAllPracticeProgress,
    restorePreferences(score, saved, profile, events) {
      resume.restore(score, saved?.resumePractice, profile, events);
      const loop = saved?.abLoop
        ? normalizeAbLoopBounds(saved.abLoop, score.measureCount)
        : createDefaultAbLoopBounds(score.measureCount);
      if (saved?.speedMultiplier !== undefined) {
        const speed = clampSpeedMultiplier(saved.speedMultiplier);
        playback.setPlaybackSpeed(speed);
        playback.playbackEngineRef.current?.setSpeed(speed);
      }
      if (saved?.practiceMode) waiting.setPracticeMode(saved.practiceMode);
      if (saved?.absoluteStrictnessEnabled !== undefined) {
        waiting.setAbsoluteStrictnessEnabled(saved.absoluteStrictnessEnabled);
      }
      if (saved?.strictHoldDurationEnabled !== undefined) {
        waiting.setStrictHoldDurationEnabled(saved.strictHoldDurationEnabled);
      }
      const guidedStore = useGuidedSessionStore.getState();
      if (saved?.cc64CommandEnabled !== undefined) {
        guidedStore.setCc64CommandEnabled(saved.cc64CommandEnabled);
      }
      if (saved?.microRestDurationSec !== undefined) {
        guidedStore.setMicroRestDurationSec(saved.microRestDurationSec);
      }
      if (saved?.audiationPreviewMode !== undefined) {
        guidedStore.setAudiationPreviewMode(saved.audiationPreviewMode);
      }
      if (saved?.audiationImageryTimerEnabled !== undefined) {
        guidedStore.setAudiationImageryTimerEnabled(saved.audiationImageryTimerEnabled);
      }
      if (saved?.overspeedProbeEnabled !== undefined) {
        guidedStore.setOverspeedProbeEnabled(saved.overspeedProbeEnabled);
      }
      if (saved?.scaffoldingPreference !== undefined) {
        guidedStore.setScaffoldingPreference(saved.scaffoldingPreference);
      }
      if (saved?.l3SilentBeatEnabled !== undefined) {
        guidedStore.setL3SilentBeatEnabled(saved.l3SilentBeatEnabled);
      }
      if (saved?.ehsEnabled !== undefined) {
        guidedStore.setEhsEnabled(saved.ehsEnabled);
      }
      if (saved?.ehsLookaheadPreset !== undefined) {
        guidedStore.setEhsLookaheadPreset(saved.ehsLookaheadPreset);
      }
      if (saved?.ehsGhostOpacity !== undefined) {
        guidedStore.setEhsGhostOpacity(saved.ehsGhostOpacity);
      }
      if (saved?.ehsAutoStallFlashEnabled !== undefined) {
        guidedStore.setEhsAutoStallFlashEnabled(saved.ehsAutoStallFlashEnabled);
      }
      // Always reset per-piece performanceDateKey when switching scores so prior piece dates never leak
      guidedStore.setPerformanceDateKey(saved?.performanceDateKey ?? null);
      playback.setAbLoop(loop);
      playback.setAbPickStep("idle");
      playback.setAbPickStartMeasure(null);
      resetAllPracticeProgress();
      chunking.restoreProfileOverrides(profile);
      playback.playbackEngineRef.current?.setAbLoop(loop);
    },
    stopPlayback() {
      playback.playbackEngineRef.current?.stop();
    },
  });

  const fileActions = useScoreFileActions({
    solverClientRef: scoreCtrl.solverClientRef,
    playbackEngineRef: playback.playbackEngineRef,
    beginScoreOpen: workspaceScores.beginScoreOpen,
    isCurrent: workspaceScores.isCurrent,
    openScoreSession: workspaceScores.openScoreSession,
    renderedXml,
    fileName,
    exportFormat,
    mxlContainer,
    practiceStorage: persistence.storage,
    beforeLibraryDelete: async (name) => {
      const state = useStudioStore.getState();
      if (!state.scoreDoc || state.fileName !== name) return false;
      workspaceScores.beginScoreOpen();
      playback.playbackEngineRef.current?.stop();
      useGuidedSessionStore.getState().endSession();
      useGuidedSessionStore.getState().setPiecePracticeState(null);
      await persistence.deactivate();
      return true;
    },
    afterLibraryDelete: (wasActive) => {
      if (!wasActive) return;
      resetAllPracticeProgress();
      useStudioStore.getState().reset();
      setPopoverOpen(false);
      setDiffDropdownOpen(false);
    },
  });

  const guided = useGuidedSessionController({
    onResumeEvent: resume.onGuidedEvent,
    scoreDoc,
    solveResult,
    anchors,
    removedRawAnchorUids,
    practiceSteps: waiting.practiceSteps,
    motorChunks: chunking.motorChunks,
    macroSections: chunking.macroSections,
    chunkJunctions: chunking.chunkJunctions,
    passageClusters: chunking.passageClusters,
    performanceCues: chunking.performanceCues,
    effectivePracticeMode: waiting.effectivePracticeMode,
    playbackSpeed: playback.playbackSpeed,
    playbackEngineRef: playback.playbackEngineRef,
    playbackFrameRef: playback.playbackFrameRef,
    audioEngineRef: playback.audioEngineRef,
    countInEnabled: playback.countInEnabled,
    practiceStorage: persistence.storage,
    activePieceProfile: persistence.getActive()?.profile ?? null,
    getTimezoneOffsetMin: clockDeps?.getTimezoneOffsetMin,
    onChangePlaybackSpeed: (speed) => playback.setPlaybackSpeed(speed),
    setMidiCaptureMode: (mode) => playback.midiCapture.setMode(mode),
    resetMidiCapture: playback.resetMidiCapture,
    sliceContinuousMidiWindow: playback.sliceContinuousMidiWindow,
    deviceNames: playback.midiDeviceNames,
    syncWaitingToStep: playback.syncToPracticeStep,
    resetWaitingCursor: waiting.resetWaitingCursor,
    nowMs,
  });
  playback.guidedControllerRef.current = guided;

  const ehsRuntime = useMemo<EhsScoreViewerRuntime | null>(() => {
    if (!guided.ehsActive) return null;
    return {
      enabled: guided.ehsEnabled,
      preset: guided.ehsLookaheadPreset,
      ghostOpacity: guided.ehsGhostOpacity,
      autoStallFlashEnabled: guided.ehsAutoStallFlashEnabled,
      scaffoldingLevel: guided.scaffoldingLevel,
      manualPeekActive: guided.peekActive,
      peekActiveRef: guided.peekActiveRef,
      controller: guided.ehsController,
      practiceSteps: guided.activeChunkSteps,
      speedMultiplier: playback.playbackSpeed,
      isPlaying: playback.playbackState === "playing",
      clockAnchorRef: guided.clockAnchorRef,
      playbackFrameRef: playback.playbackFrameRef,
      activeMetronomeBeatRef: playback.activeMetronomeBeatRef,
      nowMs,
      requestAnimationFrame: audioDeps?.requestAnimationFrame,
      cancelAnimationFrame: audioDeps?.cancelAnimationFrame,
    };
  }, [
    guided.ehsActive,
    guided.ehsEnabled,
    guided.ehsLookaheadPreset,
    guided.ehsGhostOpacity,
    guided.ehsAutoStallFlashEnabled,
    guided.scaffoldingLevel,
    guided.peekActive,
    guided.ehsController,
    guided.activeChunkSteps,
    guided.clockAnchorRef,
    playback.playbackSpeed,
    playback.playbackState,
    nowMs,
    audioDeps,
  ]);

  const coach = useExternalFocusCoach({
    coachFetch,
    scoreDoc,
    solveResult,
    scoreTitle,
    effectivePracticeMode: waiting.effectivePracticeMode,
    studioMode: guided.studioMode,
    sessionPhase: guided.sessionPhase,
    lastBoutSummary: guided.lastBoutSummary,
    lastBoutEventId: guided.lastPersistedEvent?.eventId ?? null,
    onPersistCoachTakeaway: guided.persistCoachTakeaway,
    onUpsertCueOverride: chunking.handleUpsertCueOverride,
  });

  const triggerCoachAction = () => {
    const g = useGuidedSessionStore.getState();
    if (
      g.studioMode !== "guided" ||
      g.sessionPhase === "idle" ||
      g.sessionPhase === "suspended" ||
      g.sessionPhase === "stage0" ||
      g.sessionPhase === "playing" ||
      g.sessionPhase === "micro-rest" ||
      g.sessionPhase === "macro-rest" ||
      !g.lastBoutSummary?.acousticProfile
    ) {
      return false;
    }
    if (g.bottomSlotView !== "feedback") {
      g.setBottomSlotView("feedback");
    }
    coach.triggerCoach();
    return true;
  };

  const freeAcousticCoachTip = useMemo(
    () => coach.buildFreeOfflineTip(playback.freeAcousticState),
    [coach.buildFreeOfflineTip, playback.freeAcousticState],
  );

  const readingOnly = reading !== "normal" && scoreDoc !== null && guided.studioMode === "free";
  const showLibrarySidebar = librarySidebarOpen && guided.studioMode === "free" && !readingOnly;
  const hideFingers = readingOnly && reading === "unmarked";
  const closeAllModals = () => {
    if (readingOnly && !popoverOpen && !settingsOpen && !studyOpen && !backupOpen) setReading("normal");
    setPopoverOpen(false);
    setDiffDropdownOpen(false);
    scoreCtrl.setRepairPanelOpen(false);
    waiting.setPracticeReportOpen(false);
    setSettingsOpen(false);
    setStudyOpen(false);
  };

  const showStepGuide = guided.studioMode === "free" &&
    (waiting.waitingModeEnabled || playback.playbackState !== "playing");
  const activePracticeStep = showStepGuide && !waiting.completed ? waiting.currentStep : undefined;
  const practiceWarnings = useMemo(() => {
    if (!waiting.waitingModeEnabled || guided.studioMode !== "free") return scoreCtrl.sortedWarnings;
    return warningsInPracticeRange(scoreCtrl.sortedWarnings, scoreCtrl.onsetSlices,
      waiting.practiceSteps, waiting.firstStep, waiting.lastStep);
  }, [waiting.waitingModeEnabled, guided.studioMode, scoreCtrl.sortedWarnings, scoreCtrl.onsetSlices,
    waiting.practiceSteps, waiting.firstStep, waiting.lastStep]);
  const loopingMeasure = playback.abLoop.enabled &&
    playback.abLoop.startMeasureIndex === playback.abLoop.endMeasureIndex &&
    playback.abLoop.startMeasureIndex === waiting.currentStep?.measureIndex;
  const typingRange = useStudioKeyboardShortcuts({
    allowOctaveShift: guided.studioMode === "free" && Boolean(scoreDoc),
    popoverOpen,
    selectedNote: scoreCtrl.selectedNote,
    anchors,
    handleSetAnchor: scoreCtrl.handleSetAnchor,
    closeAllModals,
    routeGuidedKeyboardEvent: guided.routeGuidedKeyboardEvent,
    triggerCoachAction,
    togglePlayPause: waiting.togglePlayPause,
    onStep: showStepGuide && !settingsOpen && !studyOpen && !backupOpen && !scoreCtrl.repairPanelOpen &&
      playback.abPickStep === "idle" && scoreDoc ? waiting.movePracticeStep : undefined,
    handleMidiInputEventRef: playback.handleMidiInputEventRef,
  });

  const canUndo = history.past.length > 0;
  const canRedo = history.future.length > 0;

  const activeSimulationFocusSec = useMemo(() => {
    if (playback.playbackFrame) return playback.playbackFrame.scoreSec;
    if (activePracticeStep && !activePracticeStep.isGrace) return activePracticeStep.onsetSec;
    if (selectedSliceId) {
      const selected = scoreCtrl.onsetSlices.find((s) => s.sliceId === selectedSliceId);
      if (selected) return selected.onsetSec;
    }
    return scoreCtrl.onsetSlices[0]?.onsetSec;
  }, [playback.playbackFrame, activePracticeStep, selectedSliceId, scoreCtrl.onsetSlices]);

  const activeSimulationProvider = useHandSimulationProvider(
    simulationProviderProp,
    scoreDoc,
    solveResult,
    handSpanProfile,
    activeSimulationFocusSec,
    playback.playbackFrameChannel
  );

  const practiceGuide = showStepGuide && solveResult && (
    <PracticeStepGuide
      current={waiting.currentStep}
      next={waiting.nextStep}
      firstIndex={waiting.firstStep}
      lastIndex={waiting.lastStep}
      solution={solveResult}
      hideFingers={hideFingers}
      slices={scoreCtrl.onsetSlices}
      waiting={waiting.waitingModeEnabled ? waiting.waitingState : undefined}
      playbackState={playback.playbackState}
      lastWrong={waiting.lastWrongMidi}
      completed={waiting.completed}
      lastPass={waiting.practiceAnalytics.lastPass}
      loopingMeasure={loopingMeasure}
      onMove={waiting.movePracticeStep}
      onPreview={waiting.previewStep}
      previewState={waiting.previewState}
      onLoopMeasure={index => {
        if (loopingMeasure) playback.handleClearAbLoop();
        else waiting.handleAdvanceProgressionMeasures(index, index);
      }}
      onReplay={waiting.handlePlay}
    />
  );

  const transport = (
    <TransportPracticeBar
      hasScore={Boolean(scoreDoc && scoreCtrl.onsetSlices.length > 0)}
      hasSelectedSlice={Boolean(selectedSliceId)}
      playbackState={playback.playbackState}
      speedMultiplier={playback.playbackSpeed}
      baseBpm={scoreDoc?.tempoPoints[0]?.bpm ?? 100}
      audioStatus={playback.audioStatus}
      pianoTimbre={playback.pianoTimbre}
      measureCount={scoreCtrl.measureCount}
      measureTimelines={scoreDoc?.measureTimelines ?? []}
      measureRisks={scoreCtrl.measureRisks}
      measureErrorsByIndex={waiting.measureErrorsByIndex}
      measureGeometry={measureGeometry}
      layoutMode={layoutMode}
      activeMeasureIndex={playback.cursorTarget?.measureIndex ?? selectedMeasureIndex}
      midiStatusLabel={formatMidiStatusLabel(playback.midiState)}
      onOpenSettings={() => {
        document.getElementById(optionsId)?.hidePopover?.();
        setSettingsOpen(true);
      }}
      metronomeEnabled={playback.metronomeEnabled}
      metronomePaused={waiting.waitingModeEnabled && playback.playbackState === "playing"}
      activeMetronomeBeat={playback.activeMetronomeBeat}
      waitingModeEnabled={waiting.waitingModeEnabled}
      abLoop={playback.abLoop}
      abPickStep={playback.abPickStep}
      abPickStartMeasure={playback.abPickStartMeasure}
      passageClusters={chunking.passageClusters}
      inspectedClusterInstanceId={chunking.inspectedClusterInstanceId}
      onToggleInspectClusterInstance={chunking.toggleInspectClusterInstance}
      onPlay={waiting.handlePlay}
      onPlayFromSlice={waiting.handlePlayFromSlice}
      onPause={waiting.handlePause}
      onStop={waiting.handleStop}
      onJumpToStart={waiting.handleJumpToStart}
      onJumpToMeasure={selectPracticeMeasure}
      onChangeSpeed={playback.handleSpeedChange}
      onToggleMetronome={playback.handleToggleMetronome}
      onToggleWaitingMode={waiting.handleToggleWaitingMode}
      onToggleAbLoop={playback.handleToggleAbLoop}
      onPickAbMeasure={playback.handlePickAbMeasure}
      onChangeAbLoopBounds={playback.handleChangeAbLoopBounds}
      onClearAbLoop={playback.handleClearAbLoop}
    />
  );

  return (
    <div className={scoreDoc ? "workspace" : "start-page"} data-reading={readingOnly || undefined}>
      <input
        type="file"
        ref={fileInput}
        accept={SCORE_FILE_ACCEPT}
        className="hidden"
        onChange={fileActions.handleFileChange}
      />
      {playback.simulatedMidi && (
        <SimulatedMidiDebugBar
          harness={playback.simulatedMidi}
          onPlay={waiting.handlePlaySimulatedMidi}
        />
      )}
      {guided.studioMode === "guided" ? (
        <GuidedSessionHeader
          pieceTitle={scoreTitle || fileName}
          sessionPhase={guided.sessionPhase}
          activeChunk={guided.activeChunk}
          queueIndex={guided.currentQueueIndex}
          queueLength={guided.chunkQueue.length}
          isDynamicPoolLoop={
            guided.sessionMode === "standard" &&
            !guided.closingPhaseStarted &&
            guided.sessionPhase !== "summary"
          }
          poolRoundNumber={guided.schedulerRoundNumber}
          canEnterSummaryEarly={
            guided.completedBoutCount > 0 &&
            guided.sessionPhase !== "launch" &&
            guided.sessionPhase !== "summary" &&
            guided.sessionPhase !== "idle"
          }
          timeBoxMinutes={guided.timeBoxMinutes}
          remainingMinutes={guided.remainingMinutes}
          effectivePracticeMode={waiting.effectivePracticeMode}
          isSingleStaff={isSingleStaff}
          midiState={playback.midiState}
          onChangePracticeMode={waiting.handlePracticeModeChange}
          onSuspendForFingering={guided.handleSuspendForFingering}
          onEndSession={guided.handleEndSession}
          onOpenSettings={() => setSettingsOpen(true)}
        />
      ) : (
        <FreeStudioHeader
          hasScore={Boolean(scoreDoc)}
          sessionPhase={guided.sessionPhase}
          suspendedSnapshot={guided.suspendedSnapshot}
          remainingMinutes={guided.remainingMinutes}
          hasPersistenceStorage={Boolean(persistence.storage)}
          library={fileActions.library}
          effectivePracticeMode={waiting.effectivePracticeMode}
          isSingleStaff={isSingleStaff}
          singleStaffHand={singleStaffHand}
          ignoreExistingFingerings={ignoreExistingFingerings}
          canUndo={canUndo}
          canRedo={canRedo}
          exportFormat={exportFormat}
          renderedXml={renderedXml}
          midiState={playback.midiState}
          onResumeSuspendedSession={guided.handleResumeSuspendedSession}
          onEndSession={guided.handleEndSession}
          onEnterGuidedLaunch={guided.enterGuidedLaunch}
          optionsId={optionsId}
          onBrowse={browse}
          onExample={fileActions.handleExample}
          onOpenStudy={() => setStudyOpen(true)}
          onOpenBackup={() => {
            setBackupOpen(true);
            persistence.dismissReminder();
          }}
          onLibrarySelect={(name) => void fileActions.handleLibrarySelect(name)}
          librarySidebarOpen={librarySidebarOpen}
          onToggleLibrarySidebar={() => setLibrarySidebarOpen((open) => !open)}
          onChangePracticeMode={waiting.handlePracticeModeChange}
          onSingleStaffHandToggle={(hand) => void scoreCtrl.handleSingleStaffHandToggle(hand)}
          onIgnoreExistingToggle={scoreCtrl.handleIgnoreExistingToggle}
          onUndo={() => useStudioStore.getState().undo()}
          onRedo={() => useStudioStore.getState().redo()}
          onChangeExportFormat={(fmt) => useStudioStore.getState().setExportFormat(fmt)}
          onDownload={() => void fileActions.handleDownload()}
          onOpenSettings={() => setSettingsOpen(true)}
        >
          {!scoreDoc && transport}
        </FreeStudioHeader>
      )}

      <div className="studio-body">
        {showLibrarySidebar && (
          <ScoreLibrarySidebar
            library={fileActions.library}
            onClose={() => setLibrarySidebarOpen(false)}
            onSelect={(name) => void fileActions.handleLibrarySelect(name)}
            onDelete={fileActions.handleLibraryDelete}
          />
        )}
        <div className="studio-content">
      <main className={scoreDoc ? "workspace-main" : "welcome-main"}>
        {guided.studioMode === "guided" && guided.sessionPhase === "launch" && (
          <GuidedSessionLaunchCard
            pieceTitle={scoreTitle || fileName}
            macroSections={chunking.macroSections}
            motorChunks={chunking.motorChunks}
            passageClusters={chunking.passageClusters}
            chunkJunctions={chunking.chunkJunctions}
            sessionPlan={guided.sessionPlan}
            timeBoxMinutes={guided.timeBoxMinutes}
            selectedMacroSectionId={guided.selectedMacroSectionId}
            blindColdProbeEnabled={guided.blindColdProbeEnabled}
            performanceDateKey={guided.performanceDateKey}
            currentLocalDateKey={timestampToUtcDateKey(
              nowMs(),
              clockDeps?.getTimezoneOffsetMin?.() ?? new Date(nowMs()).getTimezoneOffset(),
            )}
            onSelectTimeBox={guided.setTimeBoxMinutes}
            onSelectMacroSection={guided.setSelectedMacroSectionId}
            onToggleBlindColdProbe={() =>
              guided.setBlindColdProbeEnabled(!guided.blindColdProbeEnabled)
            }
            onStartSession={guided.handleStartSession}
            onStartQuickTriage={guided.handleStartQuickTriage}
            onStartColdProbeDrill={guided.handleStartColdProbeDrill}
            onFocusChunkEditor={() => {
              const btn = document.querySelector<HTMLButtonElement>(
                '[data-testid="chunk-cue-editor-toggle"]',
              );
              btn?.click();
              btn?.scrollIntoView?.({ block: "center" });
            }}
            onBackToFreeStudio={guided.returnToFreeStudio}
          />
        )}

        {guided.studioMode === "guided" &&
          guided.sessionPhase !== "launch" &&
          guided.sessionPhase !== "idle" &&
          guided.sessionPhase !== "suspended" && (
            <GuidedControlStrip
              sessionPhase={guided.sessionPhase}
              activeMetronomeBeat={playback.activeMetronomeBeat}
              bridgeWindowState={guided.bridgeWindowState}
              scaffoldingLevel={guided.scaffoldingLevel}
              scaffoldingSteppedDown={guided.scaffoldingPolicy.steppedDown}
              l3SilentBeatEnabled={guided.l3SilentBeatEnabled}
              ehsEnabled={guided.ehsEnabled}
              ehsLookaheadPreset={guided.ehsLookaheadPreset}
              ehsGhostOpacity={guided.ehsGhostOpacity}
              ehsProgressionPrompt={guided.ehsProgressionPrompt}
              dualPitchDisabled={guided.dualPitchDisabled}
              b0PeekDisabled={guided.b0PeekDisabled}
              commandNotice={guided.commandNotice}
              stage0State={guided.stage0State}
              cuesObscured={guided.scaffoldingPolicy.cuesObscured}
              peekActive={guided.peekActive}
              bottomSlotView={guided.bottomSlotView}
              onToggleL3SilentBeat={guided.setL3SilentBeatEnabled}
              onToggleEhs={guided.setEhsEnabled}
              onChangePreset={guided.setEhsLookaheadPreset}
              onChangeGhostOpacity={guided.setEhsGhostOpacity}
              onAcceptProgression={guided.acceptEhsProgressionPrompt}
              onDismissProgression={guided.dismissEhsProgressionPrompt}
              onSkipBridgeWindow={guided.handleSkipBridgeWindow}
              onTriggerScaffoldingPeek={() => guided.triggerScaffoldingPeek()}
              onExecuteCommandAction={guided.executeCommandAction}
            />
          )}

        {persistence.saveError && (
          <p role="status" className="shrink-0 rounded-md bg-amber-50 px-3 py-1 text-xs text-amber-900">
            无法写入本地练习数据，请检查浏览器存储设置或备份已有记录。
          </p>
        )}
        {backupOpen && persistence.storage && (
          <PracticeBackupPanel
            storage={persistence.storage}
            onClose={() => setBackupOpen(false)}
            flush={persistence.persistCurrent}
            onImport={workspaceScores.handleBackupImport}
            onArchive={
              scoreDoc && persistence.getActive() ? workspaceScores.handleArchivePiece : undefined
            }
          />
        )}
        {workspaceScores.openChoice && (
          <ScoreOpenChoice
            choice={workspaceScores.openChoice}
            onAnswer={workspaceScores.answerOpenChoice}
          />
        )}

        {scoreDoc && errorMsg && (
          <div
            role="alert"
            className="shrink-0 rounded-lg border border-red-200 bg-red-50 px-4 py-2 text-xs text-red-700"
          >
            <strong>无法加载乐谱:</strong> {errorMsg}
          </div>
        )}

        <div className="practice-overview">
          {scoreDoc && showStatusBar && (guided.studioMode === "free" || guided.sessionPhase === "launch") && (
            <StudioStatusBar
              scoreTitle={scoreTitle}
              isResolving={scoreCtrl.isResolving}
              status={status}
              solveResult={solveResult}
              priorMode={priorMode}
              priorLambda={priorLambda}
              priorFallbackReason={scoreCtrl.priorFallbackReason}
              sortedWarnings={practiceWarnings}
              onSelectWarning={cue => {
                const note = scoreCtrl.onsetSlices.find(s => s.sliceId === cue.sliceId)?.notes[0];
                if (note && (waiting.waitingModeEnabled || playback.playbackState !== "stopped")) {
                  selectPracticeNote(note.noteUid);
                } else {
                  scoreCtrl.handleSelectWarning(cue);
                }
              }}
              visibleRepairSuggestions={scoreCtrl.visibleRepairSuggestions}
              hasHighRiskRepair={scoreCtrl.hasHighRiskRepair}
              repairPanelOpen={scoreCtrl.repairPanelOpen}
              setRepairPanelOpen={scoreCtrl.setRepairPanelOpen}
              isApplyingRepair={scoreCtrl.isApplyingRepair}
              onLocateRepairSuggestion={scoreCtrl.handleLocateRepairSuggestion}
              onApplyRepairOption={(s, opt) => void scoreCtrl.handleApplyRepairOption(s, opt)}
              onApplyAllRepairs={(items) => void scoreCtrl.handleApplyAllRepairs(items)}
              onDismissRepair={scoreCtrl.handleDismissRepair}
              isFreeMode={guided.studioMode === "free"}
              freeAcousticState={playback.freeAcousticState}
              freeAcousticOpen={playback.freeAcousticOpen}
              setFreeAcousticOpen={playback.setFreeAcousticOpen}
              freeAcousticCoachTip={freeAcousticCoachTip}
              onSelectMeasure={selectPracticeMeasure}
              totalPracticeFaults={waiting.totalPracticeFaults}
              practiceAnalytics={waiting.practiceAnalytics}
              handsRejoinSpeed={waiting.handsRejoinSpeed}
              practiceReportOpen={waiting.practiceReportOpen}
              setPracticeReportOpen={waiting.setPracticeReportOpen}
              practiceProgression={waiting.practiceProgression}
              repeatRecommendations={waiting.repeatRecommendations}
              onResetPracticeAnalytics={waiting.handleResetPracticeAnalytics}
              onStepUpProgressionHand={waiting.handleStepUpProgressionHand}
              onStepUpProgressionSpeed={waiting.handleStepUpProgressionSpeed}
              onAdvanceProgressionMeasures={waiting.handleAdvanceProgressionMeasures}
              onApplyRepeatRecommendation={waiting.handleApplyRepeatRecommendation}
              lastDiff={lastDiff}
              diffDropdownOpen={diffDropdownOpen}
              setDiffDropdownOpen={setDiffDropdownOpen}
              onSelectNote={selectPracticeNote}
            />
          )}

          {scoreDoc && guided.studioMode === "free" && scoreDoc.measureCount > 0 && (
            <ResumePracticeCard
              key={resume.visit + ":" + resume.state.fingerprint}
              state={resume.state}
              target={suggestedStart}
              count={scoreDoc.measureCount}
              selected={selectedMeasureIndex ?? 0}
              playingStarted={resume.started}
              onUpdate={change => resume.update(change, true)}
              onDismiss={resume.dismiss}
              onBegin={index => selectPracticeMeasure(index, true)}
            />
          )}
        </div>
        {/* Top Pane: Continuous Scrolling Score Canvas + Inline Note Anchor Popover */}
        <div
          data-testid="top-score-pane"
          className={scoreDoc ? "relative flex min-h-0 flex-1 flex-col overflow-hidden" : undefined}
        >
          <ScoreViewer
            emptyState={
              <ScoreWelcome
                optionsId={optionsId}
                status={status}
                error={errorMsg}
                onBrowse={browse}
                onUpload={fileActions.handleUpload}
                onExample={fileActions.handleExample}
                onOpenStudy={() => setStudyOpen(true)}
              />
            }
            xmlString={renderedXml}
            scoreDoc={scoreDoc}
            noteEvents={scoreCtrl.noteEvents}
            measureRisks={scoreCtrl.measureRisks}
            anchoredNotes={scoreCtrl.anchoredNotes}
            diffNotes={lastDiff}
            selectedMeasureIndex={selectedMeasureIndex}
            selectedSliceId={selectedSliceId}
            selectedNoteUid={selectedNoteUid}
            practiceStep={activePracticeStep}
            practiceHits={waiting.waitingModeEnabled ? waiting.waitingState.hitMidis : undefined}
            cursorTarget={playback.cursorTarget}
            playbackFrame={playback.playbackFrame}
            playbackFrameChannel={playback.playbackFrameChannel}
            layoutMode={layoutMode}
            readingMode={readingOnly ? reading : "normal"}
            onReadingModeChange={guided.studioMode === "free" ? mode => {
              setPopoverOpen(false);
              setReading(mode);
            } : undefined}
            abLoopRange={
              playback.abLoop.enabled
                ? {
                    startMeasureIndex: playback.abLoop.startMeasureIndex,
                    endMeasureIndex: playback.abLoop.endMeasureIndex,
                  }
                : null
            }
            abPickStep={playback.abPickStep}
            spotlightChunk={guided.spotlightChunk}
            fadingScaffolding={guided.fadingScaffoldingVisual}
            ehsRuntime={ehsRuntime}
            motorChunks={chunking.motorChunks}
            chunkJunctions={chunking.chunkJunctions}
            performanceCues={chunking.performanceCues}
            chunkEditingEnabled={
              playback.playbackState !== "playing" &&
              (guided.studioMode === "free" || guided.sessionPhase === "launch")
            }
            hasChunkOverrides={chunking.hasChunkOverrides}
            hasCueOverrides={chunking.hasCueOverrides}
            inspectedClusterInstance={
              playback.playbackState === "playing" ? null : chunking.inspectedClusterInstance
            }
            inspectedClusterLabel={chunking.inspectedClusterLabel}
            blindCurtainActive={guided.blindCurtainActive}
            blindPeeking={guided.blindPeeking}
            blindProbeLabel={guided.blindProbeLabel}
            onTriggerBlindPeek={guided.triggerBlindPeek}
            onLayoutModeChange={setLayoutMode}
            onSelectMeasure={selectPracticeMeasure}
            onSelectNote={selectPracticeNote}
            onPickAbMeasure={playback.handlePickAbMeasure}
            onMeasureGeometryChange={setMeasureGeometry}
            onSplitChunkAtMeasure={chunking.handleSplitChunkAtMeasure}
            onMergeChunkBoundary={chunking.handleMergeChunkBoundary}
            onResetChunkOverrides={chunking.handleResetChunkOverrides}
            onUpsertCueOverride={chunking.handleUpsertCueOverride}
            onRemoveCueOverride={chunking.handleRemoveCueOverride}
            onResetCueOverrides={chunking.handleResetCueOverrides}
            onPolishCueLabel={coach.polishCueLabel}
            polishingCueId={coach.polishingCueId}
            onCloseInspectCluster={chunking.closeInspectCluster}
            rendererFactory={scoreRendererFactory}
          />

          {popoverOpen && scoreCtrl.selectedNote && (
            <NoteAnchorPopover
              note={scoreCtrl.selectedNote}
              fingerByNoteUid={fingerByNoteUid}
              anchors={anchors}
              removedRawAnchorUids={removedRawAnchorUids}
              repairedAnchorUids={solveResult?.repairedAnchorUids ?? []}
              ignoreExistingFingerings={ignoreExistingFingerings}
              isResolving={scoreCtrl.isResolving}
              anchorRect={popoverAnchorRect}
              onSetAnchor={scoreCtrl.handleSetAnchor}
              onRemoveAnchor={scoreCtrl.handleRemoveAnchor}
              onPlayFromHere={waiting.handlePlayFromSlice}
              onClose={() => setPopoverOpen(false)}
            />
          )}

          {guided.studioMode === "guided" && guided.sessionPhase === "micro-rest" && (
            <MicroRestVeil
              remainingSec={guided.microRestTick.remainingSec}
              progress={guided.microRestTick.progress}
              reminderMessage={guided.microRestState?.reminderMessage ?? guided.microRestReminder}
              reminderPulseToken={guided.microRestState?.reminderPulseToken ?? 0}
              onSkip={() => guided.executeCommandAction("continue-next")}
            />
          )}

          {guided.studioMode === "guided" && guided.sessionPhase === "macro-rest" && (
            <EarlyMacroRestVeil
              remainingSec={guided.macroRestRemainingSec}
              onSkip={() => guided.executeCommandAction("continue-next")}
            />
          )}
        </div>
      </main>

      {/* Middle Pane: Dedicated Transport & Practice Bar */}
      {scoreDoc && (guided.studioMode === "free" || guided.sessionPhase === "launch") && transport}

      {/* Bottom Pane: Full-Width 88-Key Physical Piano & Dual-Hand Posture Simulation */}
      <div data-testid="bottom-piano-pane" className="piano-pane shrink-0">
        {readingOnly ? practiceGuide : guided.studioMode === "guided" &&
        guided.sessionPhase !== "micro-rest" &&
        guided.sessionPhase !== "macro-rest" &&
        guided.bottomSlotView === "feedback" ? (
          <GuidedBottomSlot
            sessionPhase={guided.sessionPhase}
            lastBoutSummary={guided.lastBoutSummary}
            lastProbeResult={guided.lastProbeResult}
            audiationCue={guided.audiationCue}
            audiationState={guided.audiationState}
            imageryRemainingSec={
              guided.audiationImageryTick.active ? guided.audiationImageryTick.remainingSec : null
            }
            coachResult={coach.coachResult}
            coachLoading={coach.coachLoading}
            coachRemoteConfigured={coach.remoteConfigured}
            onTriggerCoach={coach.triggerCoach}
            onTriggerPreview={guided.triggerAudiationPreview}
            onStopPreview={() => guided.stopAudiationPreview("manual-stop")}
            onShowFingerings={() => guided.setBottomSlotView("piano")}
            onContinueNext={() => guided.executeCommandAction("continue-next")}
            onReplayCurrent={() => guided.executeCommandAction("replay-chunk")}
            onSelectTroubleMeasure={(measureIndex) => {
              selectPracticeMeasure(measureIndex);
              guided.setBottomSlotView("piano");
            }}
            onMarkHard={() => void guided.handleMarkLastBoutHard()}
          />
        ) : (
          <UnifiedPiano88
            typingRange={typingRange}
            scoreDoc={scoreDoc}
            solveResult={solveResult}
            selectedSliceId={selectedSliceId}
            handSpanProfile={handSpanProfile}
            playbackFrame={playback.playbackFrame}
            playbackFrameChannel={playback.playbackFrameChannel}
            practiceMode={waiting.effectivePracticeMode}
            practiceGuide={practiceGuide}
            practiceStep={activePracticeStep}
            waitingSound={playback.midiLocalSound}
            onToggleWaitingSound={showStepGuide && waiting.waitingModeEnabled
              ? () => playback.setMidiLocalSound(enabled => !enabled) : undefined}
            showOverhead={showPianoOverhead}
            showFullPalm={showFullPalm}
            scaffoldingHideTargets={guided.hideKeyboardTargets}
            wrongMidis={
              guided.studioMode === "guided" && guided.sessionPhase === "playing"
                ? undefined
                : (guided.studioMode === "guided" && guided.sessionPhase === "stage0") ||
                    (waiting.waitingModeEnabled && !waiting.absoluteStrictnessEnabled)
                  ? waiting.flashedWrongMidis.size > 0
                    ? new Set([...waiting.waitingState.wrongMidis, ...waiting.flashedWrongMidis])
                    : waiting.waitingState.wrongMidis
                  : waiting.waitingState.wrongMidis
            }
            hitMidis={
              guided.studioMode === "guided" && guided.sessionPhase === "playing"
                ? undefined
                : waiting.waitingState.hitMidis
            }
            pressedMidis={playback.pressedMidis}
            sustainPedalPressed={playback.sustainPedalPressed}
            waitingTainted={
              guided.studioMode === "guided" && guided.sessionPhase === "playing"
                ? false
                : waiting.waitingState.tainted
            }
            waitingResetReason={
              guided.studioMode === "guided" && guided.sessionPhase === "playing"
                ? null
                : waiting.waitingState.lastResetReason
            }
            waitingIsHolding={
              guided.studioMode === "guided" && guided.sessionPhase === "playing"
                ? false
                : waiting.waitingState.isHolding
            }
            waitingHoldProgress={
              guided.studioMode === "guided" && guided.sessionPhase === "playing"
                ? 0
                : waiting.waitingState.holdProgress
            }
            commandKeyBadges={guided.commandKeyBadges}
            bridgeHandPreview={guided.bridgeHandPreview}
            simulationProvider={activeSimulationProvider}
            onVirtualNoteOn={(midi, velocity = 96) =>
              playback.handleMidiInputEvent(createLocalMidiNoteEvent("virtual", midi, velocity))
            }
            onVirtualNoteOff={(midi) =>
              playback.handleMidiInputEvent(createLocalMidiNoteEvent("virtual", midi, 0))
            }
          />
        )}
      </div>
        </div>
      </div>

      {persistence.backupReminder && (
        <aside data-testid="practice-backup-reminder" className="backup-reminder">
          <StudioIcon name="info" size={15} />
          <span>浏览器可能会清理本地数据，建议定期备份练习记录。</span>
          <button
            type="button"
            className="font-medium text-teal-800 hover:underline"
            onClick={() => {
              setBackupOpen(true);
              persistence.dismissReminder();
            }}
          >
            备份
          </button>
          <button type="button" aria-label="稍后" title="稍后" onClick={persistence.dismissReminder}>
            <StudioIcon name="close" size={15} />
          </button>
        </aside>
      )}

      {studyOpen && (
        <TechniqueStudyDialog
          onClose={() => setStudyOpen(false)}
          onOpen={fileActions.handleExample}
        />
      )}
      <PracticeSettingsModal
        open={settingsOpen}
        midiState={playback.midiState}
        midiLocalSound={playback.midiLocalSound}
        audioStatus={playback.audioStatus}
        pianoTimbre={playback.pianoTimbre}
        speedMultiplier={playback.playbackSpeed}
        baseBpm={scoreDoc?.tempoPoints[0]?.bpm ?? 100}
        countInEnabled={playback.countInEnabled}
        loopGapEnabled={playback.abLoop.loopGap}
        metronomeVolume={playback.metronomeVolume}
        skipGraceNotes={waiting.skipGraceNotes}
        absoluteStrictnessEnabled={waiting.absoluteStrictnessEnabled}
        strictHoldDurationEnabled={waiting.strictHoldDurationEnabled}
        cc64CommandEnabled={guided.cc64CommandEnabled}
        microRestDurationSec={guided.microRestDurationSec}
        audiationPreviewMode={guided.audiationPreviewMode}
        audiationImageryTimerEnabled={guided.audiationImageryTimerEnabled}
        overspeedProbeEnabled={guided.overspeedProbeEnabled}
        scaffoldingPreference={guided.scaffoldingPreference}
        l3SilentBeatEnabled={guided.l3SilentBeatEnabled}
        ehsEnabled={guided.ehsEnabled}
        ehsLookaheadPreset={guided.ehsLookaheadPreset}
        ehsGhostOpacity={guided.ehsGhostOpacity}
        ehsAutoStallFlashEnabled={guided.ehsAutoStallFlashEnabled}
        ehsDisabledInL0={
          guided.studioMode === "guided" &&
          guided.sessionPhase !== "launch" &&
          guided.sessionPhase !== "idle" &&
          guided.scaffoldingLevel === 0
        }
        performanceDateKey={guided.performanceDateKey}
        currentLocalDateKey={timestampToUtcDateKey(
          nowMs(),
          clockDeps?.getTimezoneOffsetMin?.() ?? new Date(nowMs()).getTimezoneOffset(),
        )}
        showStatusBar={showStatusBar}
        showPianoOverhead={showPianoOverhead}
        showFullPalm={showFullPalm}
        handSpanProfile={handSpanProfile}
        priorMode={priorMode}
        priorLambda={priorLambda}
        priorLoading={scoreCtrl.priorLoading}
        priorProgress={scoreCtrl.priorProgress}
        priorFallbackReason={scoreCtrl.priorFallbackReason}
        customModelBaseUrl={customModelBaseUrl}
        onSelectDevice={(deviceId) => playback.midiControllerRef.current?.setSelectedDeviceId(deviceId)}
        onToggleLocalSound={playback.setMidiLocalSound}
        onChangePianoTimbre={playback.handleChangePianoTimbre}
        onPreviewTimbre={playback.handlePreviewTimbre}
        onToggleCountIn={playback.handleToggleCountIn}
        onToggleLoopGap={playback.handleToggleLoopGap}
        onChangeMetronomeVolume={playback.handleChangeMetronomeVolume}
        onToggleSkipGraceNotes={waiting.handleToggleSkipGraceNotes}
        onToggleAbsoluteStrictness={waiting.handleToggleAbsoluteStrictness}
        onToggleStrictHoldDuration={waiting.handleToggleStrictHoldDuration}
        onToggleCc64Command={() => guided.setCc64CommandEnabled(!guided.cc64CommandEnabled)}
        onChangeMicroRestDurationSec={guided.setMicroRestDurationSec}
        onChangeAudiationPreviewMode={guided.setAudiationPreviewMode}
        onToggleAudiationImageryTimer={() =>
          guided.setAudiationImageryTimerEnabled(!guided.audiationImageryTimerEnabled)
        }
        onToggleOverspeedProbe={() =>
          guided.setOverspeedProbeEnabled(!guided.overspeedProbeEnabled)
        }
        onChangeScaffoldingPreference={guided.setScaffoldingPreference}
        onToggleL3SilentBeat={() =>
          guided.setL3SilentBeatEnabled(!guided.l3SilentBeatEnabled)
        }
        onToggleEhsEnabled={() => guided.setEhsEnabled(!guided.ehsEnabled)}
        onChangeEhsLookaheadPreset={guided.setEhsLookaheadPreset}
        onChangeEhsGhostOpacity={guided.setEhsGhostOpacity}
        onToggleEhsAutoStallFlash={() =>
          guided.setEhsAutoStallFlashEnabled(!guided.ehsAutoStallFlashEnabled)
        }
        onChangePerformanceDateKey={guided.setPerformanceDateKey}
        onToggleShowStatusBar={() => setShowStatusBar((v) => !v)}
        onToggleShowPianoOverhead={() => setShowPianoOverhead((v) => !v)}
        onToggleShowFullPalm={() => setShowFullPalm((v) => !v)}
        onChangeHandSpanProfile={scoreCtrl.handleProfileChange}
        onChangePriorMode={scoreCtrl.handlePriorModeChange}
        onChangePriorLambda={scoreCtrl.handlePriorLambdaChange}
        onChangeCustomModelBaseUrl={scoreCtrl.handleCustomModelBaseUrlChange}
        coachSettingsProps={coach.coachSettingsProps}
        onClose={() => setSettingsOpen(false)}
      />
    </div>
  );
}
