/**
 * Notes editor — the primary view (FR-15/16/17/18/19/20).
 *
 * A Tiptap v3 WYSIWYG editor with:
 *   - markdown-shortcut input rules (StarterKit + Typography) that transform
 *     while typing,
 *   - links, tables, and markdown round-tripping,
 *   - the ParagraphAnchor extension stamping `data-anchor-ms` from the store's
 *     `recordingClockMs` (the pause-excluding capture clock) on first keystroke
 *     while recording,
 *   - a per-meeting local Yjs document (via `@tiptap/extension-collaboration`)
 *     that the content flows through: hydrated from `load_notes_ydoc` on open and
 *     persisted by debounced (autosave cadence + on-blur) `apply_notes_update`
 *     calls — local-only, no network (B6 WU7). The legacy `save_notes` JSON path
 *     remains as the single writer only when no collaboration doc is bound,
 *   - copy that writes an HTML clipboard payload so paste into Word retains
 *     formatting,
 *   - a themed right-click context menu (issue #0034) for cut/copy/paste and
 *     the common formatting toggles, replacing the native WebView2 menu.
 */
import { useEffect, useRef, useState } from "react";
import { useEditor, EditorContent } from "@tiptap/react";
import type { Editor as TiptapEditor } from "@tiptap/core";
import { useRecordingStore } from "../state/recording";
import { useMeetingsStore } from "../state/meetings";
import { useCrossRefStore } from "../state/cross-ref";
import { activeTranscript } from "../state/active-transcript";
import { buildEditorExtensions } from "./extensions";
import { useAutosave, activeMeetingId } from "./useAutosave";
import { useNotesCollab } from "./useNotesCollab";
import { buildClipboardPayload } from "./clipboard";
import { handleSegmentDrop } from "./transcript-dnd";
import { handleAttachmentPaste, handleAttachmentDrop } from "./attachment-drop";
import { scrollToNearestAnchor } from "./scroll-to-anchor";
import { shouldUseDevShim } from "../ipc/dev-shim-guard";
import { loadNotes } from "../ipc/notes";
import { openAttachmentById } from "../ipc/attachments";
import { errorMessage } from "../lib/errors";
import { readNotesPaperRules } from "../state/notes-paper-settings";
import { ContextMenu } from "../shell/ContextMenu";
import { buildEditorMenuEntries } from "./editor-context-menu";
import { currentIndexIn, useFindPattern, useFindStore } from "../state/find";
import { findMatchCount, setFindHighlight } from "./find-highlight";
import "./Editor.css";

/**
 * Read the autosave interval from the settings snapshot.
 *
 * `autosave_interval_secs` is a Phase 3 settings field that Stream S3 adds to
 * the backend `Settings` struct + regenerates into `bindings.ts`. Until then it
 * is read defensively from the (untyped-for-this-field) snapshot, falling back
 * to the default inside `useAutosave`.
 */
function readAutosaveInterval(settings: unknown): number | null {
  if (settings && typeof settings === "object") {
    const value = (settings as Record<string, unknown>)["autosave_interval_secs"];
    if (typeof value === "number") return value;
  }
  return null;
}

/**
 * Resolve the editor's current meeting id from the live stores, read
 * non-reactively (so it is always the latest value at paste/drop/render time).
 *
 * Notes belong to a meeting: it is either the in-flight recording's meeting
 * (`recording` / `paused` / `stopping` / `finalising`) OR the open saved
 * meeting being viewed. Returns `null` when neither is present (the live entry
 * surface with no meeting), in which case there is nowhere to store an image.
 */
function currentMeetingId(): string | null {
  const recording = activeMeetingId(useRecordingStore.getState().state);
  if (recording !== null) return recording;
  const open = useMeetingsStore.getState().openMeetingId;
  return open ?? null;
}

export function Editor() {
  const recordingState = useRecordingStore((s) => s.state);
  const settings = useRecordingStore((s) => s.settings);
  // FR-22/23 cross-reference: hover maps the hovered paragraph's anchor span to
  // the transcript RANGE; click publishes a scroll request. The active
  // transcript (live vs. saved-meeting) is read non-reactively at hover time.
  const hoverNotesAnchor = useCrossRefStore((s) => s.hoverNotesAnchor);
  const scrollRequest = useCrossRefStore((s) => s.scrollRequest);

  // U1: the restored notes of the open saved meeting (null while recording or on
  // the live entry surface). Hydrated into the editor by a production effect.
  const openMeetingState = useMeetingsStore((s) => s.openMeetingState);
  // The open saved meeting's id — autosave targets it when no recording is
  // active so edits to a finished/opened meeting persist (#0012). Reactive so
  // the autosave interval re-binds when the open meeting changes.
  const openMeetingId = useMeetingsStore((s) => s.openMeetingId);

  // The themed right-click menu's position, or `null` when closed (#0034).
  // Entries are computed at render time from the live editor, so a toggle's
  // checked state (e.g. Bold) always reflects the selection under the cursor
  // when the menu opened.
  const [menuPos, setMenuPos] = useState<{ x: number; y: number } | null>(null);

  // A failed note attach or open, shown under the notes until dismissed.
  const [attachError, setAttachError] = useState<string | null>(null);
  const reportAttachError = (err: unknown) => setAttachError(errorMessage(err));

  // Holds the live editor instance for DOM-event handlers wired at construction
  // time (the `drop` handler), which cannot close over `editor` before it is
  // assigned. Populated by the effect below once `useEditor` returns.
  const editorRef = useRef<TiptapEditor | null>(null);

  const intervalSecs = readAutosaveInterval(settings);

  // The meeting whose notes are open, computed REACTIVELY (recording takes
  // precedence, else the open saved meeting) so the collaboration binding
  // re-creates its Y.Doc when the meeting changes. `currentMeetingId()` (read
  // non-reactively below) stays for paste/drop handlers that need the latest
  // value without re-rendering.
  const collabMeetingId = activeMeetingId(recordingState) ?? openMeetingId ?? null;

  // B6 WU7: bind the editor to a per-meeting local Y.Doc. The hook hydrates it
  // from the stored notes.ydoc (`load_notes_ydoc`) and debounces local edits to
  // `apply_notes_update`. The markdown is rendered lazily from the live editor
  // for the `notes.md` projection. No network — the IPC save seam is the only
  // transport.
  const collabMarkdownRef = useRef<() => string>(() => "");
  const { doc: collabDoc, flush: flushCollab } = useNotesCollab({
    meetingId: collabMeetingId,
    intervalSecs,
    getMarkdown: () => collabMarkdownRef.current(),
  });

  const editor = useEditor(
    {
    extensions: buildEditorExtensions({
      // Per-meeting Yjs document the content flows through (B6 WU7). When
      // present, Collaboration owns undo/redo and StarterKit history is off.
      collabDoc: collabDoc ?? undefined,
      // Read the recording clock lazily on each keystroke from the store so the
      // anchor value is always the latest pause-excluding capture clock — never
      // a wall-clock delta. `getState()` avoids re-creating the editor when the
      // clock advances.
      clockSource: () => {
        const s = useRecordingStore.getState();
        return {
          recording: s.state.kind === "recording",
          clockMs: s.recordingClockMs,
          // Wall-clock at the stamp moment, paired with the offset for the
          // gutter's time-of-day display. Correct across pauses (captured live).
          wallMs: s.state.kind === "recording" ? Date.now() : null,
        };
      },
      // The open/recording meeting's start wall-clock, for the gutter to derive a
      // time-of-day on older notes that predate the stored per-note wall-clock.
      startedAtMs: () => {
        const rs = useRecordingStore.getState().state;
        // Only the `recording` variant carries the start wall-clock; new notes
        // during a recording stamp their own wall-clock anyway, so the fallback
        // is really for a saved meeting's older notes (read from its metadata).
        if (rs.kind === "recording") return rs.started_at_ms;
        const startedAt =
          useMeetingsStore.getState().openMeetingState?.meta?.started_at;
        if (!startedAt) return null;
        const t = Date.parse(startedAt);
        return Number.isNaN(t) ? null : t;
      },
      // FR-22: a hovered paragraph's anchor span maps to the RANGE of transcript
      // segments in [anchorMs, nextAnchorMs) (on Segment.start_ms, the
      // pause-excluding clock — never Date.now()). The bridge supplies the next
      // anchored paragraph's anchor; the cross-ref store owns the range
      // computation against the active transcript (live or saved meeting).
      onHoverAnchor: (anchorMs, nextAnchorMs) =>
        hoverNotesAnchor(anchorMs, nextAnchorMs, activeTranscript()),
      // Resolve a stored portable image/attachment ref → a `meetingasset:` /
      // `attachment:` URL at render time. Read lazily so it tracks the
      // open/recording meeting.
      meetingIdSource: currentMeetingId,
      // Expand a non-image AttachmentRef: open it in the host OS default
      // application via the same affordance the attachments pane uses. The
      // meeting id is read lazily (not closed over) so it tracks the
      // currently open/recording meeting at click time, not editor-construction
      // time.
      onOpenAttachment: (attachmentId) => {
        const meetingId = currentMeetingId();
        if (meetingId === null) return;
        void openAttachmentById(meetingId, attachmentId).catch(reportAttachError);
      },
    }),
    editorProps: {
      attributes: {
        class: "notes-editor__content",
        "aria-label": "Notes",
      },
      // Override copy/cut to write a Word-friendly HTML payload; handle drops of
      // a transcript segment (FR-24) by inserting a transcript-chip node, and
      // paste/drop of FILES (any type, #0038) by registering each as a meeting
      // attachment and inserting an inline AttachmentRef node.
      handleDOMEvents: {
        copy: (view, event) => writeClipboard(view.dom, event as ClipboardEvent),
        cut: (view, event) => writeClipboard(view.dom, event as ClipboardEvent),
        // Themed right-click menu (#0034), replacing the native WebView2 one.
        contextmenu: (_view, event) => {
          const mouseEvent = event as MouseEvent;
          mouseEvent.preventDefault();
          setMenuPos({ x: mouseEvent.clientX, y: mouseEvent.clientY });
          return true;
        },
        // File paste: only intercept when the clipboard carries files and no
        // text payload (returns false otherwise, so text / markdown paste
        // flows through the existing tiptap-markdown handling untouched).
        paste: (_view, event) => {
          const current = editorRef.current;
          if (!current) return false;
          const clipboardEvent = event as ClipboardEvent;
          const handled = handleAttachmentPaste(
            current,
            clipboardEvent,
            currentMeetingId,
            reportAttachError,
          );
          if (handled) clipboardEvent.preventDefault();
          return handled;
        },
        drop: (_view, event) => {
          const current = editorRef.current;
          if (!current) return false;
          const dragEvent = event as DragEvent;
          // Transcript-segment drop takes precedence (it carries our private
          // MIME type); a file drop is handled only when that misses.
          let handled = handleSegmentDrop(current, dragEvent);
          if (!handled) {
            handled = handleAttachmentDrop(
              current,
              dragEvent,
              currentMeetingId,
              reportAttachError,
            );
          }
          if (handled) dragEvent.preventDefault();
          return handled;
        },
      },
    },
    },
    // Re-create the editor when the bound Y.Doc changes (a meeting open/close or
    // switch). The Collaboration extension binds to a specific Y.Doc at
    // construction, so a swap requires a fresh editor — keyed on the doc
    // identity. `null` (no meeting) also re-creates a plain, unbound editor.
    [collabDoc],
  );

  // The collab sync renders `notes.md` from the live editor; keep the renderer
  // in a ref so the hook (created before `editor` exists) always reads the
  // current instance.
  collabMarkdownRef.current = () => {
    if (!editor) return "";
    const markdownStorage = (
      editor.storage as unknown as Record<string, unknown>
    )["markdown"] as { getMarkdown: () => string } | undefined;
    return markdownStorage?.getMarkdown() ?? "";
  };

  // Legacy JSON autosave path (`save_notes`). It is the SINGLE WRITER only when
  // there is no collaboration doc bound (e.g. the editor unit tests, or a
  // never-collab context); when `collabDoc` is present the Y.Doc → `apply_notes_
  // update` path is authoritative and this autosave is disabled so the two never
  // race on the same files (D-O2.1 single-writer story).
  const { flush } = useAutosave({
    state: recordingState,
    openMeetingId,
    intervalSecs,
    enabled: collabDoc === null,
    getSnapshot: () => {
      if (!editor) return null;
      const markdownStorage = (
        editor.storage as unknown as Record<string, unknown>
      )["markdown"] as { getMarkdown: () => string } | undefined;
      return {
        notesJson: JSON.stringify(editor.getJSON()),
        notesMarkdown: markdownStorage?.getMarkdown() ?? "",
      };
    },
  });

  // U1 (production): when a saved meeting is open, hydrate the editor from its
  // restored notes so opening a past meeting shows its notes instead of an empty
  // sheet (SPEC Phase-4 acceptance: "load a past meeting fully restores notes,
  // transcript, audio, and cross-reference"). Keyed on the open meeting's notes
  // so re-opening a different meeting re-hydrates; an open meeting with no saved
  // notes resets the editor to empty.
  //
  // GATED ON `collabDoc === null`: when a collaboration doc is bound (B6 WU7),
  // the Y.Doc is the source of truth and is hydrated from `load_notes_ydoc` by
  // `useNotesCollab` — the editor's content is already populated from it. Calling
  // `setContent`/`clearContent` here would bypass the CRDT (and its history) and
  // race the Y.Doc, so this legacy JSON hydration only runs in the non-collab
  // fallback (e.g. tests that don't bind a doc).
  useEffect(() => {
    if (!editor || collabDoc !== null) return;
    const notes = openMeetingState?.notes ?? null;
    if (!notes) {
      // Open meeting with no notes (or no meeting open): start from an empty
      // sheet rather than carrying a prior meeting's notes over.
      if (openMeetingState !== null) editor.commands.clearContent();
      return;
    }
    try {
      editor.commands.setContent(JSON.parse(notes.notes_json));
    } catch {
      /* malformed stored notes — leave the editor empty */
    }
  }, [editor, openMeetingState, collabDoc]);

  // Find bar: highlight the matches in the notes and report how many there are,
  // following edits for as long as a pattern is set.
  const findPattern = useFindPattern();
  const findActive = useFindStore((s) => currentIndexIn(s, "notes"));
  const findReveal = useFindStore((s) => s.revealNonce);
  const setFindCount = useFindStore((s) => s.setCount);
  useEffect(() => {
    if (!editor) return;
    setFindHighlight(editor, findPattern, findPattern ? findActive : -1);
    const report = () => setFindCount("notes", findMatchCount(editor.state));
    report();
    if (findPattern === null) return;
    editor.on("transaction", report);
    return () => {
      editor.off("transaction", report);
    };
  }, [editor, findPattern, findActive, setFindCount]);
  // A hidden notes pane has nothing to count.
  useEffect(() => () => setFindCount("notes", 0), [setFindCount]);
  useEffect(() => {
    if (!editor || findActive < 0) return;
    editor.view.dom
      .querySelector(".find-match--current")
      ?.scrollIntoView?.({ block: "center", inline: "nearest" });
  }, [editor, findReveal, findActive]);

  // DEV-only: in a plain `vite dev` browser (no Tauri backend, no open meeting)
  // seed the editor with sample notes so the themed sheet renders populated for
  // visual QA. The shim's `loadNotes` returns a heading + paragraphs incl. an
  // anchored one, so the left-margin timestamp marginalia shows. No-op in
  // production and tests (the guard is false, and tests mock `../ipc/notes`).
  // Skips when a saved meeting is open so the production restore effect above
  // owns the content.
  useEffect(() => {
    if (!editor || collabDoc !== null) return;
    if (!import.meta.env.DEV || !shouldUseDevShim()) return;
    if (useMeetingsStore.getState().openMeetingState !== null) return;
    let cancelled = false;
    void loadNotes("dev-meeting-0001").then((doc) => {
      if (cancelled || !doc) return;
      try {
        editor.commands.setContent(JSON.parse(doc.notes_json));
      } catch {
        /* malformed seed — leave the editor empty */
      }
    });
    return () => {
      cancelled = true;
    };
  }, [editor, collabDoc]);

  // Keep the editor ref current for the construction-time `drop` handler.
  editorRef.current = editor;

  // FR-23: a clicked transcript segment publishes a scroll request (carrying the
  // segment's start_ms on the pause-excluding clock). Scroll the notes editor to
  // the paragraph whose anchor is nearest that value. The `nonce` makes repeated
  // clicks on the same segment re-trigger the effect.
  useEffect(() => {
    if (!editor || !scrollRequest) return;
    scrollToNearestAnchor(
      editor.view.dom as HTMLElement,
      scrollRequest.anchorMs,
    );
  }, [editor, scrollRequest]);

  // Flush on blur so notes are persisted the instant focus leaves the editor.
  // Flushes BOTH writers: the collab sync (when a doc is bound — the active
  // path) and the legacy autosave (otherwise). Only one is doing real work at a
  // time (the other's meeting id / dirty state is null), so flushing both is
  // safe and keeps the blur handler agnostic of which path is live.
  const flushRef = useRef<() => void>(() => {});
  flushRef.current = () => {
    flushCollab();
    flush();
  };
  useEffect(() => {
    if (!editor) return;
    const handleBlur = () => flushRef.current();
    editor.on("blur", handleBlur);
    return () => {
      editor.off("blur", handleBlur);
    };
  }, [editor]);

  // An attach failure belongs to the meeting it happened in.
  useEffect(() => setAttachError(null), [collabMeetingId]);

  // Writing-paper rules (on by default; `notes_paper_rules` Appearance setting).
  // Presentation-only — toggles the faint horizontal rules behind the text. The
  // oxblood margin rule that divides the timestamp gutter is structural and
  // shown regardless.
  const paperRules = readNotesPaperRules(settings);

  return (
    <div className={`notes-editor${paperRules ? " notes-editor--ruled" : ""}`}>
      {/*
        The scroll field holds a single sheet of binder paper that fills the
        pane: a narrow timestamp gutter on the left, an oxblood margin rule, then
        the writing column (optionally over faint writing-paper rules).
      */}
      <div className="notes-editor__field">
        <div className="notes-editor__sheet">
          <EditorContent editor={editor} />
        </div>
      </div>

      {attachError && (
        <p className="notes-editor__error" role="alert">
          <span>{attachError}</span>
          <button type="button" onClick={() => setAttachError(null)}>
            Dismiss
          </button>
        </p>
      )}

      {menuPos && editor && (
        <ContextMenu
          x={menuPos.x}
          y={menuPos.y}
          entries={buildEditorMenuEntries(editor)}
          onClose={() => setMenuPos(null)}
        />
      )}
    </div>
  );
}

/**
 * Write the current selection (or whole doc) to the clipboard as HTML + text.
 *
 * Returns `true` to tell ProseMirror the event is handled (we set the data and
 * `preventDefault`).
 */
function writeClipboard(dom: HTMLElement, event: ClipboardEvent): boolean {
  const clipboardData = event.clipboardData;
  if (!clipboardData) return false;

  const selection = window.getSelection();
  const html =
    selection && selection.rangeCount > 0 && !selection.isCollapsed
      ? selectionToHtml(selection)
      : dom.innerHTML;
  const text = selection && !selection.isCollapsed ? selection.toString() : dom.textContent ?? "";

  const payload = buildClipboardPayload(html, text);
  clipboardData.setData("text/html", payload["text/html"]);
  clipboardData.setData("text/plain", payload["text/plain"]);
  event.preventDefault();
  return true;
}

/** Serialise a DOM selection to an HTML string. */
function selectionToHtml(selection: Selection): string {
  const container = document.createElement("div");
  for (let i = 0; i < selection.rangeCount; i += 1) {
    container.appendChild(selection.getRangeAt(i).cloneContents());
  }
  return container.innerHTML;
}

export type { TiptapEditor };
