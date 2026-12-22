import { useEffect, useState } from "react";
import { StudioIcon } from "./StudioIcon";

interface ScoreLibraryManagerProps {
  library: readonly string[];
  onClose: () => void;
  onDelete: (name: string) => Promise<void>;
}

const button = "rounded-md border border-slate-300 px-2.5 py-1.5 hover:bg-slate-50 disabled:opacity-50";

/** Manage imported scores. Practice records are browser-local, so the warning names both sides. */
export function ScoreLibraryManager({ library, onClose, onDelete }: ScoreLibraryManagerProps) {
  const [pending, setPending] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || busy) return;
      event.stopPropagation();
      onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [busy, onClose]);

  const confirmDelete = async () => {
    if (!pending || busy) return;
    const name = pending;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      await onDelete(name);
      setPending(null);
      setNotice(`已删除「${name}」及其相关练习数据。`);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/30 p-4"
      data-testid="score-library-manager"
    >
      <section
        role="dialog"
        aria-modal="true"
        aria-labelledby="score-library-manager-title"
        className="w-full max-w-lg max-h-[90vh] overflow-y-auto space-y-3 rounded-xl border border-slate-200 bg-white p-4 text-sm text-slate-800 shadow-xl"
      >
        <header className="flex items-center justify-between gap-3">
          <h2 id="score-library-manager-title" className="text-base font-semibold">曲库管理</h2>
          <button
            type="button"
            className={button}
            aria-label="关闭曲库管理"
            disabled={busy}
            onClick={onClose}
          >
            <StudioIcon name="close" />
          </button>
        </header>
        <p className="text-xs text-slate-500">导入的乐谱保存在共享曲库中，局域网内所有设备都能看到。</p>

        {error && (
          <p role="alert" className="rounded-md bg-red-50 px-3 py-2 text-red-800">删除失败：{error}</p>
        )}
        {notice && (
          <p role="status" className="rounded-md bg-teal-50 px-3 py-2 text-teal-900">{notice}</p>
        )}

        {pending ? (
          <section
            role="alertdialog"
            aria-modal="true"
            aria-labelledby="score-library-delete-title"
            aria-describedby="score-library-delete-warning"
            data-testid="score-library-delete-confirm"
            className="space-y-3 rounded-lg border border-red-200 bg-red-50 p-3"
          >
            <h3 id="score-library-delete-title" className="font-semibold text-red-900 break-all">
              删除「{pending}」？
            </h3>
            <p id="score-library-delete-warning" className="text-red-900">
              会一起删除练习记录等数据：该乐谱会从共享曲库中移除，同时永久删除本浏览器中与它关联的
              练习记录、指法草稿、练习进度、练习偏好和缓存。此操作无法撤销。
            </p>
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                className="rounded-md bg-red-700 px-3 py-1.5 text-white hover:bg-red-800 disabled:opacity-50"
                disabled={busy}
                onClick={() => void confirmDelete()}
              >
                {busy ? "正在删除…" : "确认删除"}
              </button>
              <button type="button" className={button} disabled={busy} autoFocus onClick={() => setPending(null)}>
                取消
              </button>
            </div>
          </section>
        ) : library.length === 0 ? (
          <p className="rounded-md bg-slate-50 px-3 py-4 text-slate-500">曲库中还没有导入的乐谱。</p>
        ) : (
          <ul className="space-y-2" aria-label="已导入的乐谱">
            {library.map((name) => (
              <li
                key={name}
                className="flex items-center gap-2 rounded-md border border-slate-200 px-3 py-2"
              >
                <StudioIcon name="music" />
                <span className="min-w-0 flex-1 break-all">{name}</span>
                <button
                  type="button"
                  className="rounded-md border border-red-200 px-2.5 py-1.5 text-red-700 hover:bg-red-50 disabled:opacity-50"
                  disabled={busy}
                  aria-label={`删除 ${name}`}
                  onClick={() => {
                    setPending(name);
                    setError(null);
                    setNotice(null);
                  }}
                >
                  删除
                </button>
              </li>
            ))}
          </ul>
        )}

        <footer className="flex justify-end">
          <button type="button" className={button} disabled={busy} onClick={onClose}>关闭</button>
        </footer>
      </section>
    </div>
  );
}
