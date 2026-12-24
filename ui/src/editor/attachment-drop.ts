/**
 * Attachment paste/drop handling for the notes editor (#0038).
 *
 * A file dropped or pasted into the notes editor — of ANY type, not just
 * images — is registered as a normal meeting attachment (the `add_attachment`
 * pipeline: manifest entry, attachments pane, markdown conversion fed to the
 * summariser) via the attachments STORE's `add` action (so the attachments
 * pane reflects it the same way a pane-side "Add files" drop does), and an
 * `AttachmentRef` node carrying the returned entry's portable ref is inserted
 * at the drop/paste point.
 *
 * Images go the same way as every other file; `./note-image`'s `NoteImage` node
 * only renders images already stored as note-assets.
 *
 * CRUCIAL non-interference rule: these handlers return `false` (do NOT
 * `preventDefault`) whenever the clipboard/drop carries NO files, so a
 * text / markdown / HTML paste falls through to the existing `tiptap-markdown`
 * paste handling untouched. A paste that ALSO carries meaningful text/html is
 * treated as a rich-text paste, not a file paste, so as not to hijack it.
 */
import type { Editor } from "@tiptap/core";
import { NodeSelection, TextSelection } from "@tiptap/pm/state";
import { useAttachmentsStore } from "../state/attachments";
import type { AttachmentEntry, MeetingId } from "../ipc/bindings";
import { ATTACHMENT_REF_NODE_NAME } from "./attachment-ref";

/** Resolves the editor's current meeting id, or `null` when none is open. */
export type MeetingIdSource = () => string | null;

/** Pull every `File` out of a `DataTransfer` (clipboard or drop), any type. */
export function filesFromDataTransfer(data: DataTransfer | null): File[] {
  if (!data) return [];
  if (data.files && data.files.length > 0) {
    return Array.from(data.files);
  }
  // Clipboard pastes sometimes carry the file only under `items`.
  if (data.items && data.items.length > 0) {
    const files: File[] = [];
    for (const item of Array.from(data.items)) {
      if (item.kind === "file") {
        const file = item.getAsFile();
        if (file) files.push(file);
      }
    }
    return files;
  }
  return [];
}

/** True when the transfer carries text/markdown/html the user likely wants. */
function hasTextPayload(data: DataTransfer | null): boolean {
  if (!data) return false;
  const text = data.getData("text/plain");
  const html = data.getData("text/html");
  return (text && text.trim().length > 0) || (html && html.trim().length > 0)
    ? true
    : false;
}

/**
 * The attachment extension for a file name: its lower-cased, dot-less suffix,
 * or `"bin"` when it has none the backend accepts (1 to 16 ASCII
 * alphanumerics). The displayed name keeps the original spelling either way.
 */
function extOf(file: File): string {
  const match = /\.([a-z0-9]{1,16})$/.exec(file.name.toLowerCase());
  return match ? match[1]! : "bin";
}

/**
 * Insert the reference for `entry` after the current selection (never replacing
 * it: the upload is async, so the selection may be something the user has picked
 * since) and leave a text cursor after it. Tiptap otherwise node-selects an
 * inserted atom, and the next insert or keystroke would replace it.
 */
function insertReference(editor: Editor, entry: AttachmentEntry): void {
  editor
    .chain()
    .focus()
    .insertContentAt(editor.state.selection.to, {
      type: ATTACHMENT_REF_NODE_NAME,
      attrs: {
        attachmentId: entry.id,
        filename: `${entry.hash}.${entry.ext}`,
        originalFilename: entry.original_filename,
        ext: entry.ext,
        byteLen: entry.byte_len,
      },
    })
    .command(({ tr }) => {
      if (!(tr.selection instanceof NodeSelection)) return true;
      const after = tr.selection.to;
      if (!tr.doc.resolve(after).nodeAfter?.isTextblock) {
        tr.insert(after, editor.schema.nodes.paragraph!.create());
      }
      tr.setSelection(TextSelection.create(tr.doc, after + 1));
      return true;
    })
    .run();
}

/**
 * Attach `files` and insert an `AttachmentRef` node for each at the current
 * selection. Runs asynchronously (the IPC add is async) but inserts in order.
 *
 * A per-file failure (over the size limit, or the backend could not store it) is
 * reported to `onError` and skipped: one bad file must not abort the rest. If the
 * editor is destroyed meanwhile (meeting switch), the remaining files are still
 * attached to their meeting but get no reference.
 */
async function insertAttachments(
  editor: Editor,
  meetingId: MeetingId,
  files: File[],
  onError?: (err: unknown) => void,
): Promise<void> {
  const add = useAttachmentsStore.getState().add;
  for (const file of files) {
    try {
      const entry = await add(meetingId, file, extOf(file));
      if (!entry) {
        // The store recorded the cause on `lastError`.
        const cause = useAttachmentsStore.getState().lastError;
        onError?.(
          new Error(
            `Couldn't attach "${file.name}"${cause ? `: ${cause}` : ""}`,
          ),
        );
        continue;
      }
      if (!editor.isDestroyed) insertReference(editor, entry);
    } catch (err) {
      onError?.(err);
    }
  }
}

/**
 * Handle a clipboard paste. Returns `true` (and the caller should treat the
 * event as handled) only when files were found and a meeting is open;
 * otherwise returns `false` so the normal paste pipeline runs.
 */
export function handleAttachmentPaste(
  editor: Editor,
  event: ClipboardEvent,
  meetingIdSource: MeetingIdSource,
  onError?: (err: unknown) => void,
): boolean {
  const data = event.clipboardData;
  const files = filesFromDataTransfer(data);
  if (files.length === 0) return false;
  // A paste that also carries real text/html is a rich-text paste, not a file
  // paste — let the markdown handler own it (do not hijack).
  if (hasTextPayload(data)) return false;

  const meetingId = meetingIdSource();
  if (meetingId === null) return false;

  void insertAttachments(editor, meetingId, files, onError);
  return true;
}

/**
 * Handle a native file drop. Returns `true` only when files were found and a
 * meeting is open; otherwise `false` so other drop handlers (the
 * transcript-segment drop, ProseMirror's own) run.
 */
export function handleAttachmentDrop(
  editor: Editor,
  event: DragEvent,
  meetingIdSource: MeetingIdSource,
  onError?: (err: unknown) => void,
): boolean {
  const data = event.dataTransfer;
  const files = filesFromDataTransfer(data);
  if (files.length === 0) return false;

  const meetingId = meetingIdSource();
  if (meetingId === null) return false;

  // Place the cursor where the drop landed before inserting, when coordinates
  // are available, so the reference lands at the pointer (mirrors the
  // transcript DnD handler).
  if (typeof event.clientX === "number" && typeof event.clientY === "number") {
    const coords = editor.view.posAtCoords({
      left: event.clientX,
      top: event.clientY,
    });
    if (coords) editor.commands.setTextSelection(coords.pos);
  }

  void insertAttachments(editor, meetingId, files, onError);
  return true;
}
