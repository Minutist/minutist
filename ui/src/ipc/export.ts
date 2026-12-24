/**
 * IPC seam for exporting a meeting's summary or transcript to a file.
 *
 * The backend shows the native Save-As dialog and writes the file, so no path
 * reaches the webview. Tests mock THIS module.
 */
import { commands, unwrap } from "./client";
import type { ExportKind, MeetingId } from "./bindings";

/** Export through a Save-As dialog; resolves on save or cancel. */
export async function exportMeeting(
  meetingId: MeetingId,
  kind: ExportKind,
): Promise<void> {
  unwrap(await commands.exportMeeting(meetingId, kind));
}
