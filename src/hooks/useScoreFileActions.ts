import { useEffect, useState, type ChangeEvent } from "react";
import type { PlaybackEngine } from "../audio/playbackEngine";
import type { MxlContainer } from "../musicxml/mxl";
import type { ExampleScore } from "../musicxml/exampleScores";
import { exportScoreOutput, loadScoreInput, type ExportFormat, type LoadedScoreSession } from "../musicxml/scoreSession";
import { getScoreIdentity } from "../persistence/fingerprint";
import { deleteLibraryScoreData, planLibraryScoreDeletion } from "../persistence/libraryCleanup";
import type { PracticeStoragePort } from "../persistence/storagePort";
import { useGuidedSessionStore } from "../store/useGuidedSessionStore";
import { useStudioStore } from "../store/useStudioStore";
import { SolverCancelledError, type SolverClient } from "../workers/solverClient";

export const SCORE_FILE_ACCEPT = ".musicxml,.xml,.mxl,.mid,.midi";
export const SCORE_FILE_PATTERN = /\.(musicxml|xml|mxl|mid|midi)$/i;

export interface UseScoreFileActionsOptions {
  solverClientRef: React.RefObject<SolverClient | null>;
  playbackEngineRef: React.RefObject<PlaybackEngine | null>;
  beginScoreOpen: () => number;
  isCurrent: (generation: number) => boolean;
  openScoreSession: (session: LoadedScoreSession, name: string, generation: number) => Promise<void>;
  renderedXml: string | null;
  fileName: string;
  exportFormat: ExportFormat;
  mxlContainer: MxlContainer | undefined;
  practiceStorage?: PracticeStoragePort | null;
  /** Stop autosave for the open score when it is the one being deleted. Returns whether it was open. */
  beforeLibraryDelete?: (name: string) => Promise<boolean>;
  afterLibraryDelete?: (wasActive: boolean) => void;
}

export function useScoreFileActions({
  solverClientRef,
  playbackEngineRef,
  beginScoreOpen,
  isCurrent,
  openScoreSession,
  renderedXml,
  fileName,
  exportFormat,
  mxlContainer,
  practiceStorage,
  beforeLibraryDelete,
  afterLibraryDelete,
}: UseScoreFileActionsOptions) {
  const [library, setLibrary] = useState<string[]>([]);

  const refreshLibrary = async () => {
    try {
      const res = await fetch("/api/scores");
      if (!res.ok) return;
      const items = (await res.json()) as { name: string }[];
      setLibrary(items.map((i) => i.name));
    } catch {
      /* library API unavailable (e.g. static hosting/tests) */
    }
  };

  useEffect(() => {
    void refreshLibrary();
  }, []);

  const loadFile = async (file: File, saveToLibrary: boolean) => {
    if (!solverClientRef.current) return;
    const generation = beginScoreOpen();
    if (saveToLibrary) {
      void fetch(`/api/scores/${encodeURIComponent(file.name)}`, { method: "PUT", body: file })
        .then(() => refreshLibrary())
        .catch(() => undefined);
    }

    playbackEngineRef.current?.stop();
    useGuidedSessionStore.getState().endSession();
    const store = useStudioStore.getState();
    store.setErrorMsg(null);
    const isMidi = /\.(mid|midi)$/i.test(file.name);
    store.setStatus(isMidi ? "正在解析 MIDI 乐谱..." : "正在解析 MusicXML...");

    try {
      const isBinary = isMidi || file.name.toLowerCase().endsWith(".mxl");
      const session = isBinary
        ? await loadScoreInput({ fileName: file.name, bytes: await file.arrayBuffer() })
        : await loadScoreInput({ fileName: file.name, text: await file.text() });

      await openScoreSession(session, file.name, generation);
    } catch (err) {
      if (err instanceof SolverCancelledError || !isCurrent(generation)) {
        return;
      }
      store.clearScoreErrorState(err instanceof Error ? err.message : String(err));
    }
  };

  const handleLibrarySelect = async (name: string) => {
    if (!name) return;
    try {
      const res = await fetch(`/api/scores/${encodeURIComponent(name)}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const file = new File([await res.arrayBuffer()], name);
      await loadFile(file, false);
    } catch (err) {
      useStudioStore.getState().clearScoreErrorState(err instanceof Error ? err.message : String(err));
    }
  };

  const handleUpload = (file: File) => {
    if (!SCORE_FILE_PATTERN.test(file.name)) {
      useStudioStore.getState().setErrorMsg("请选择 .musicxml、.xml、.mxl、.mid 或 .midi 格式的乐谱。");
      return;
    }
    return loadFile(file, true);
  };

  const handleLibraryDelete = async (name: string) => {
    const storage = practiceStorage ?? null;
    const fingerprints = new Set<string>();
    if (storage) {
      const initial = await planLibraryScoreDeletion(storage, name);
      for (const fingerprint of initial.fingerprints) fingerprints.add(fingerprint);
      // Cached blobs normally map a library name to its piece. Reading the current
      // server file as well covers evicted cache entries and a replaced file.
      try {
        const res = await fetch(`/api/scores/${encodeURIComponent(name)}`);
        if (res.ok) {
          const session = await loadScoreInput({ fileName: name, bytes: await res.arrayBuffer() });
          fingerprints.add(getScoreIdentity(session.scoreDoc).fingerprint);
        }
      } catch {
        /* Local records can still be matched by file name and existing blobs. */
      }
    }

    const res = await fetch(`/api/scores/${encodeURIComponent(name)}`, { method: "DELETE" });
    if (!res.ok && res.status !== 404) throw new Error(`删除曲库文件失败（HTTP ${res.status}）`);

    let wasActive = false;
    try {
      wasActive = (await beforeLibraryDelete?.(name)) ?? false;
      if (storage) {
        const plan = await planLibraryScoreDeletion(storage, name, [...fingerprints]);
        await deleteLibraryScoreData(storage, plan);
      }
    } finally {
      afterLibraryDelete?.(wasActive);
      await refreshLibrary();
    }
  };

  const handleExample = ({ title, xml }: ExampleScore) => {
    // Give the built-in studies short titles on the printed score, too.
    const score = xml.replace(/<work-title>.*?<\/work-title>/, `<work-title>${title}</work-title>`);
    return loadFile(new File([score], `${title}.musicxml`, { type: "application/xml" }), false);
  };

  const handleFileChange = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (file) await handleUpload(file);
  };

  const handleDownload = async () => {
    if (!renderedXml) return;
    const baseName = fileName.replace(/\.(musicxml|xml|mxl|mid|midi)$/i, "") || "score";
    const output = await exportScoreOutput(renderedXml, exportFormat, mxlContainer);
    const blobPart: BlobPart = output.bytes
      ? new Uint8Array(output.bytes)
      : output.text ?? renderedXml;
    const blob = new Blob([blobPart], { type: output.mimeType });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `${baseName}-fingered.${output.extension}`;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    URL.revokeObjectURL(url);
  };

  return {
    library,
    handleUpload,
    handleExample,
    handleLibrarySelect,
    handleLibraryDelete,
    handleFileChange,
    handleDownload,
  };
}
