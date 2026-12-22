import type { ReactNode } from "react";
import { exampleScores, type ExampleScore } from "../musicxml/exampleScores";
import { StudioIcon } from "./StudioIcon";
import type { Hand, PracticeMode } from "../domain/types";
import type { MidiConnectionState } from "../midi/webMidi";
import type { ExportFormat } from "../musicxml/scoreSession";
import type { SuspendedGuidedSessionSnapshot } from "../store/useGuidedSessionStore";
import { GuidedResumePill } from "./GuidedSessionHeader";
import { PracticeModeSelector, StudioSettingsButton } from "./StudioHeaderControls";

export interface FreeStudioHeaderProps {
  hasScore: boolean;
  sessionPhase: string;
  suspendedSnapshot: SuspendedGuidedSessionSnapshot | null;
  remainingMinutes: number;
  hasPersistenceStorage: boolean;
  library: string[];
  effectivePracticeMode: PracticeMode;
  isSingleStaff: boolean;
  singleStaffHand: Hand;
  ignoreExistingFingerings: boolean;
  canUndo: boolean;
  canRedo: boolean;
  exportFormat: ExportFormat;
  renderedXml: string | null;
  midiState: MidiConnectionState;
  onResumeSuspendedSession: () => void;
  onEndSession: () => void;
  onEnterGuidedLaunch: () => void;
  onBrowse: () => void;
  onExample: (score: ExampleScore) => void;
  onOpenStudy: () => void;
  optionsId: string;
  children?: ReactNode;
  onOpenBackup: () => void;
  onLibrarySelect: (name: string) => void;
  librarySidebarOpen: boolean;
  onToggleLibrarySidebar: () => void;
  onChangePracticeMode: (mode: PracticeMode) => void;
  onSingleStaffHandToggle: (hand: Hand) => void;
  onIgnoreExistingToggle: (checked: boolean) => void;
  onUndo: () => void;
  onRedo: () => void;
  onChangeExportFormat: (format: ExportFormat) => void;
  onDownload: () => void;
  onOpenSettings: () => void;
}

export function FreeStudioHeader({
  hasScore,
  sessionPhase,
  suspendedSnapshot,
  remainingMinutes,
  hasPersistenceStorage,
  library,
  effectivePracticeMode,
  isSingleStaff,
  singleStaffHand,
  ignoreExistingFingerings,
  canUndo,
  canRedo,
  exportFormat,
  renderedXml,
  midiState,
  onResumeSuspendedSession,
  onEndSession,
  onEnterGuidedLaunch,
  onBrowse,
  onExample,
  onOpenStudy,
  optionsId,
  children,
  onOpenBackup,
  onLibrarySelect,
  librarySidebarOpen,
  onToggleLibrarySidebar,
  onChangePracticeMode,
  onSingleStaffHandToggle,
  onIgnoreExistingToggle,
  onUndo,
  onRedo,
  onChangeExportFormat,
  onDownload,
  onOpenSettings,
}: FreeStudioHeaderProps) {
  return (
    <header className="studio-header">
      <div className="studio-nav">
        <h1 className="studio-brand">
          <img width="36" height="36" src="/piano.svg" alt="" />
          <span>钢琴自动指法</span>
        </h1>

        <div className="file-tools">
          {hasScore && (
            <button className="nav-action" type="button" onClick={onBrowse} title="上传乐谱" aria-label="上传乐谱">
              <StudioIcon name="upload" /><span>上传</span>
            </button>
          )}
          <label className="nav-action score-library">
            <StudioIcon name="folder" size={18} />
            <span>乐谱库</span>
            <StudioIcon name="down" size={14} />
            <select
              aria-label={library.length ? "已上传乐谱" : "乐谱库"}
              value=""
              onChange={event => {
                const value = event.target.value;
                const example = exampleScores.find(score => score.title === value);
                if (value === "study") {
                  onOpenStudy();
                } else if (example) {
                  onExample(example);
                } else if (value) {
                  onLibrarySelect(value);
                }
              }}
            >
              <option value="" disabled>乐谱库</option>
              <option value="study">基本功练习 · 音阶与琶音</option>
              {library.length > 0 && (
                <optgroup label="已上传乐谱">
                  {library.map(name => <option key={name} value={name}>{name}</option>)}
                </optgroup>
              )}
              <optgroup label="示例乐谱">
                {exampleScores.map(score => (
                  <option key={score.title} value={score.title}>{score.title}</option>
                ))}
              </optgroup>
            </select>
          </label>
          <button
            type="button"
            data-testid="score-library-toggle"
            className="nav-action"
            aria-label={librarySidebarOpen ? "隐藏乐谱库列表" : "显示乐谱库列表"}
            title={librarySidebarOpen ? "隐藏乐谱库列表" : "显示乐谱库列表"}
            aria-expanded={librarySidebarOpen}
            aria-controls="score-library-sidebar"
            onClick={onToggleLibrarySidebar}
          >
            <StudioIcon name="sidebar" size={16} /><span>曲库列表</span>
          </button>
          {hasPersistenceStorage && (
            <button
              type="button"
              data-testid="practice-backup-open"
              className="nav-action"
              aria-label="练习备份"
              title="练习备份"
              onClick={onOpenBackup}
            >
              <StudioIcon name="backup" /><span>练习备份</span>
            </button>
          )}
        </div>

        <div
          key={hasScore ? "editing" : "import"}
          popover={hasScore ? undefined : "auto"}
          id={hasScore ? undefined : optionsId}
          role={hasScore ? undefined : "dialog"}
          aria-label={hasScore ? undefined : "导入与练习选项"}
          className={hasScore ? "edit-tools" : "import-options"}
          data-single-staff={isSingleStaff || undefined}
        >
          {!hasScore && (
            <div className="mb-4 flex items-center justify-between">
              <h2 className="text-base font-semibold">导入与练习选项</h2>
              <button type="button" popoverTarget={optionsId} popoverTargetAction="hide" aria-label="关闭导入选项" className="nav-action">
                <StudioIcon name="close" />
              </button>
            </div>
          )}
          <PracticeModeSelector
            mode={effectivePracticeMode}
            singleStaff={isSingleStaff}
            onChange={onChangePracticeMode}
          />
          {isSingleStaff && (
            <div className="hand-selector" role="group" aria-label="单谱表声部手别">
              {(["RH", "LH"] as const).map(hand => (
                <button key={hand} type="button" aria-pressed={singleStaffHand === hand} onClick={() => onSingleStaffHandToggle(hand)}>
                  {hand === "RH" ? "右手" : "左手"}
                </button>
              ))}
            </div>
          )}
          <label title="忽略原谱已有指法" className="ignore-fingering">
            <input
              type="checkbox"
              aria-label="忽略原谱已有指法"
              checked={ignoreExistingFingerings}
              onChange={e => onIgnoreExistingToggle(e.target.checked)}
            />
            <span>忽略原<span className={hasScore ? "hidden 2xl:inline" : ""}>谱已有</span>指法</span>
          </label>

          {hasScore && (
            <div className="flex">
              <button
                type="button"
                data-testid="undo-btn"
                disabled={!canUndo}
                onClick={onUndo}
                className="nav-action"
                aria-label="撤销"
                title="撤销"
              >
                <StudioIcon name="undo" />
              </button>
              <button
                type="button"
                data-testid="redo-btn"
                disabled={!canRedo}
                onClick={onRedo}
                className="nav-action"
                aria-label="重做"
                title="重做"
              >
                <StudioIcon name="redo" />
              </button>
            </div>
          )}
          <div className="export-tools" hidden={!hasScore}>
            <select
              aria-label="导出格式"
              value={exportFormat}
              onChange={e => onChangeExportFormat(e.target.value as ExportFormat)}
              disabled={!renderedXml}
            >
              <option value="musicxml">.musicxml</option>
              <option value="mxl">.mxl</option>
            </select>
            <button
              className="nav-action"
              type="button"
              disabled={!renderedXml}
              title={`下载 .${exportFormat}`}
              aria-label="下载"
              onClick={onDownload}
            >
              <StudioIcon name="download" /><span className="hidden xl:inline">下载</span>
            </button>
          </div>
          {children}
        </div>

        {sessionPhase === "suspended" && suspendedSnapshot ? (
          <GuidedResumePill
            remainingMinutes={remainingMinutes}
            queueIndex={suspendedSnapshot.currentQueueIndex}
            queueLength={suspendedSnapshot.chunkQueue.length}
            onResume={onResumeSuspendedSession}
            onEndSession={onEndSession}
          />
        ) : hasScore ? (
          <div data-testid="guided-launch-strip" className="flex shrink-0 items-center">
            <span data-testid="free-studio-mode-label" className="sr-only">Free Studio</span>
            <button
              type="button"
              data-testid="enter-guided-session-btn"
              onClick={onEnterGuidedLaunch}
              className="guided-launch"
            >
              <StudioIcon name="music" size={15} />科学练琴
            </button>
          </div>
        ) : null}

        <StudioSettingsButton midiState={midiState} onClick={onOpenSettings} />
      </div>
    </header>
  );
}
