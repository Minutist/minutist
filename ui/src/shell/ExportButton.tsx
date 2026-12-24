/**
 * Button that exports a meeting's summary or transcript. Disabled while the
 * Save-As dialog is open; a failure is shown beside it.
 */
import { useState } from "react";
import { exportMeeting } from "../ipc/export";
import type { ExportKind, MeetingId } from "../ipc/bindings";

type ExportButtonProps = {
  meetingId: MeetingId;
  kind: ExportKind;
  className: string;
};

export function ExportButton({ meetingId, kind, className }: ExportButtonProps) {
  const [exporting, setExporting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleClick() {
    setExporting(true);
    setError(null);
    try {
      await exportMeeting(meetingId, kind);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setExporting(false);
    }
  }

  return (
    <>
      <button
        type="button"
        className={className}
        disabled={exporting}
        onClick={() => void handleClick()}
        title={
          kind === "summary"
            ? "Save the summary as a Markdown file."
            : "Save the transcript as a JSON file."
        }
      >
        Export…
      </button>
      {error !== null && <span role="alert">{error}</span>}
    </>
  );
}
