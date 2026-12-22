import { useEffect, useState } from "react";
import { StudioIcon } from "./StudioIcon";

interface ScoreLibrarySidebarProps {
  library: readonly string[];
  onClose: () => void;
  onSelect: (name: string) => void;
  onDelete: (name: string) => Promise<void>;
}

/**
 * Left-hand score library list. Unlike the temporary manager dialog this stays
 * beside the score and can be collapsed, so deleting an uploaded score does not
 * interrupt the current practice view or steal the keyboard focus.
 */
export function ScoreLibrarySidebar({ library, onClose, onSelect, onDelete }: ScoreLibrarySidebarProps) {
  const [pending, setPending] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  useEffect(() => {
    if (pending && !library.includes(pending)) setPending(null);
  }, [library, pending]);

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
    <aside
      id="score-library-sidebar"
      className="library-sidebar"
      aria-label="乐谱库列表管理"
      data-testid="score-library-sidebar"
    >
      <header className="library-sidebar-header">
        <h2 className="library-sidebar-title">
          <StudioIcon name="music" size={17} />
          <span>乐谱库</span>
          <span className="library-count" aria-label={`${library.length} 首导入乐谱`}>{library.length}</span>
        </h2>
        <button
          type="button"
          className="library-icon-btn"
          aria-label="隐藏乐谱库列表"
          title="隐藏乐谱库列表"
          disabled={busy}
          onClick={onClose}
        >
          <StudioIcon name="left" size={16} />
        </button>
      </header>

      {error && (
        <p role="alert" className="library-message library-message-error">删除失败：{error}</p>
      )}
      {notice && (
        <p role="status" className="library-message library-message-ok">{notice}</p>
      )}

      {pending ? (
        <section
          role="alertdialog"
          aria-labelledby="score-library-delete-title"
          aria-describedby="score-library-delete-warning"
          data-testid="score-library-delete-confirm"
          className="library-delete-confirm"
        >
          <h3 id="score-library-delete-title">删除「{pending}」？</h3>
          <p id="score-library-delete-warning">
            会一起删除练习记录等数据：该乐谱会从共享曲库中移除，同时永久删除本浏览器中与它关联的
            练习记录、指法草稿、练习进度、练习偏好和缓存。此操作无法撤销。
          </p>
          <div className="library-confirm-actions">
            <button
              type="button"
              className="library-confirm-delete"
              disabled={busy}
              onClick={() => void confirmDelete()}
            >
              {busy ? "正在删除…" : "确认删除"}
            </button>
            <button
              type="button"
              className="library-confirm-cancel"
              disabled={busy}
              autoFocus
              onClick={() => setPending(null)}
            >
              取消
            </button>
          </div>
        </section>
      ) : library.length === 0 ? (
        <p className="library-empty">
          还没有导入的乐谱。<br />上传的 MusicXML、MXL、MIDI 乐谱会显示在这里。
        </p>
      ) : (
        <ul className="library-list" aria-label="已导入的乐谱">
          {library.map((name) => (
            <li key={name} className="library-item">
              <button
                type="button"
                className="library-open-btn"
                aria-label={`打开 ${name}`}
                title={`打开 ${name}`}
                disabled={busy}
                onClick={() => onSelect(name)}
              >
                <StudioIcon name="music" size={15} />
                <span className="library-file-name">{name}</span>
              </button>
              <button
                type="button"
                className="library-delete-btn"
                aria-label={`删除 ${name}`}
                title={`删除 ${name}`}
                disabled={busy}
                onClick={() => {
                  setPending(name);
                  setError(null);
                  setNotice(null);
                }}
              >
                <StudioIcon name="trash" size={15} />
              </button>
            </li>
          ))}
        </ul>
      )}

      <footer className="library-sidebar-footer">
        <p>删除导入的乐谱会同时清理本浏览器中对应的练习记录等数据。</p>
      </footer>
    </aside>
  );
}
