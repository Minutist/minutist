/**
 * The themed find bar, searching the notes editor and the transcript together.
 *
 * Always mounted by the shell so it owns the find shortcuts: Ctrl/Cmd+F, F3 and
 * Ctrl/Cmd+G are cancelled everywhere, which keeps the webview's native find bar
 * closed. They open the bar only while `enabled` (a meeting is on screen).
 */
import { useEffect, useRef } from "react";
import { currentPosition, useFindStore } from "../state/find";
import "./FindBar.css";

export function FindBar({ enabled }: { enabled: boolean }) {
  const open = useFindStore((s) => s.open);
  const openNonce = useFindStore((s) => s.openNonce);
  const query = useFindStore((s) => s.query);
  const caseSensitive = useFindStore((s) => s.caseSensitive);
  const total = useFindStore((s) => s.notesCount + s.transcriptCount);
  const position = useFindStore(currentPosition);
  const setQuery = useFindStore((s) => s.setQuery);
  const toggleCaseSensitive = useFindStore((s) => s.toggleCaseSensitive);
  const step = useFindStore((s) => s.step);
  const closeFind = useFindStore((s) => s.closeFind);

  const barRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    function onShortcut(e: KeyboardEvent) {
      const mod = (e.ctrlKey || e.metaKey) && !e.altKey;
      const key = e.key.toLowerCase();
      const isFind = mod && key === "f" && !e.shiftKey;
      const isStep = e.key === "F3" || (mod && key === "g");
      if (!isFind && !isStep) return;
      e.preventDefault();
      if (!enabled) return;
      const store = useFindStore.getState();
      if (isStep && store.open) store.step(e.shiftKey ? -1 : 1);
      else store.openFind();
    }

    // Escape closes from the bar, the workspace panes, or an unfocused page.
    // Dialogs and menus elsewhere, and form fields inside the panes, keep their
    // own Escape. `defaultPrevented` cannot tell these apart: the notes editor
    // cancels every Escape.
    function onEscape(e: KeyboardEvent) {
      if (e.key !== "Escape") return;
      const target = e.target as Element;
      if (
        target === document.body ||
        barRef.current?.contains(target) ||
        (target.closest(".main-window__panes") !== null &&
          target.closest("input, textarea, select") === null)
      ) {
        useFindStore.getState().closeFind();
      }
    }

    document.addEventListener("keydown", onShortcut, true);
    document.addEventListener("keydown", onEscape);
    return () => {
      document.removeEventListener("keydown", onShortcut, true);
      document.removeEventListener("keydown", onEscape);
    };
  }, [enabled]);

  useEffect(() => {
    if (!enabled) closeFind();
  }, [enabled, closeFind]);

  useEffect(() => {
    inputRef.current?.focus();
    inputRef.current?.select();
  }, [open, openNonce]);

  if (!open) return null;

  return (
    <div className="find-bar__anchor">
      <div className="find-bar" role="search" ref={barRef}>
        <input
          ref={inputRef}
          className="find-bar__input"
          type="text"
          aria-label="Find in meeting"
          placeholder="Find in meeting"
          spellCheck={false}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key !== "Enter") return;
            e.preventDefault();
            step(e.shiftKey ? -1 : 1);
          }}
        />
        <span className="find-bar__count tnum" role="status">
          {query === ""
            ? ""
            : total === 0
              ? "No results"
              : `${position + 1} of ${total}`}
        </span>
        <button
          type="button"
          className="find-bar__btn"
          aria-label="Match case"
          title="Match case"
          aria-pressed={caseSensitive}
          onClick={toggleCaseSensitive}
        >
          Aa
        </button>
        <button
          type="button"
          className="find-bar__btn"
          aria-label="Previous match"
          title="Previous match (Shift+Enter)"
          disabled={total === 0}
          onClick={() => step(-1)}
        >
          ↑
        </button>
        <button
          type="button"
          className="find-bar__btn"
          aria-label="Next match"
          title="Next match (Enter)"
          disabled={total === 0}
          onClick={() => step(1)}
        >
          ↓
        </button>
        <button
          type="button"
          className="find-bar__btn"
          aria-label="Close find"
          title="Close (Escape)"
          onClick={closeFind}
        >
          ×
        </button>
      </div>
    </div>
  );
}
