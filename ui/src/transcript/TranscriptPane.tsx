import {
  useEffect,
  useRef,
  useState,
  useCallback,
  useMemo,
  memo,
  forwardRef,
} from "react";
import type { CSSProperties, ReactNode } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import { useCrossRefStore } from "../state/cross-ref";
import { useActiveTranscript } from "../state/active-transcript";
import { useMeetingsStore } from "../state/meetings";
import { useRecordingStore } from "../state/recording";
import { useOperationProgressStore } from "../state/operation-progress";
import { useTranslationsStore } from "../state/translations";
import { OUTPUT_LANGUAGES } from "../shell/OutputLanguagePicker";
import { writeSegmentDrag } from "../editor/transcript-dnd";
import { speakerColorIndex } from "./speaker-color";
import { MAX_TRACKED_SPEAKERS, SPEAKER_LIMIT_NOTICE } from "../lib/speakers";
import { convertFileSrc } from "@tauri-apps/api/core";
import type { AsrProvenance, MeetingId, Segment } from "../ipc/bindings";
import "./TranscriptPane.css";
import { AudioMeter } from "../shell/AudioMeter";
import { ContextMenu } from "../shell/ContextMenu";
import { ExportButton } from "../shell/ExportButton";
import { buildTranscriptMenuEntries } from "./transcript-context-menu";
import { currentIndexIn, useFindPattern, useFindStore } from "../state/find";
import { findRanges as findTextRanges } from "../lib/find";
import type { TextRange } from "../lib/find";

/**
 * Custom URI scheme for serving a transcript window's audio to the webview.
 * Mirrors `ipc_bridge::MEETING_RECORDING_SCHEME`. Used with
 * `convertFileSrc("<meeting_id>/<start_ms>-<end_ms>", MEETING_RECORDING_SCHEME)`
 * so the rendered clip URL routes to `app-main`'s recording-audio handler.
 */
const MEETING_RECORDING_SCHEME = "meetingrecording";

/**
 * Action toolbar at the top of the transcript pane (#67).
 *
 * Holds the offline Reprocess action (one button that re-transcribes THEN
 * re-diarizes under a single backend claim, #0015) and the translation controls
 * (language selector + Translate / Show original button). All actions operate on
 * the OPEN saved meeting and are shown only when one is open and nothing is
 * recording — an offline op must not contend with the live pipeline (the backend
 * refuses unless `Idle`).
 *
 * Each action is disabled while a recording is live OR while an offline op is
 * already in flight for the open meeting (read from the operation-progress
 * store, keyed on `meeting_id` + op), so a double-press cannot re-claim the
 * offline slot. The merged backend op still reports two progress phases
 * (`re_transcribe` then `rediarize`); the button treats either as "reprocessing".
 *
 * The translation controls:
 *   - A `<select>` pre-seeded to the first language in OUTPUT_LANGUAGES when
 *     no language is selected.
 *   - A "Translate" button (disabled while a translate op is in flight or any
 *     other op occupies the slot for this meeting).
 *   - Once a translated view is active, a "Show original" button flips back to
 *     the verbatim transcript.
 */
/** Format a millisecond duration as `M:SS` for the elapsed / ETA readout. */
function formatClock(ms: number): string {
  const totalSeconds = Math.max(0, Math.round(ms / 1000));
  const mm = Math.floor(totalSeconds / 60);
  const ss = totalSeconds % 60;
  return `${mm}:${String(ss).padStart(2, "0")}`;
}

/**
 * Progress readout for an in-flight reprocess: a full-width bar plus a text line
 * (phase label, percent, elapsed, and — during the determinate re-transcribe
 * phase — a rough ETA). Before the backend's first `operation_progress` event
 * lands, the op is absent, so it shows an indeterminate "Starting…" state driven
 * by the store's local flag — giving the click immediate visible feedback.
 *
 * Phases: re-transcribe reports a determinate fraction (a bar + ETA); the
 * subsequent diarize phase is indeterminate (an animated bar, no ETA).
 */
function ReprocessProgress({
  meetingId,
  startedMs,
}: {
  meetingId: MeetingId;
  startedMs: number | null;
}) {
  const op = useOperationProgressStore((s) => s.operations[meetingId]);
  // Tick once a second so the elapsed / ETA readout advances live.
  const [nowMs, setNowMs] = useState(() => Date.now());
  useEffect(() => {
    const id = setInterval(() => setNowMs(Date.now()), 1000);
    return () => clearInterval(id);
  }, []);

  const fraction = op?.fraction ?? null;
  const determinate = fraction !== null;
  const pct = determinate
    ? Math.round(Math.min(1, Math.max(0, fraction)) * 100)
    : null;
  const label = op?.label ?? "Starting…";

  const elapsedMs = startedMs !== null ? Math.max(0, nowMs - startedMs) : null;
  // A rough ETA from the determinate fraction; suppressed below 3 % so the first
  // ticks don't show a wildly swinging estimate.
  const etaMs =
    elapsedMs !== null && determinate && (fraction as number) > 0.03
      ? (elapsedMs * (1 - (fraction as number))) / (fraction as number)
      : null;

  return (
    <div
      className="transcript-pane__progress"
      role="status"
      aria-live="polite"
      data-op={op?.op}
    >
      <div
        className="transcript-pane__progress-track"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={pct ?? undefined}
      >
        <div
          className={
            determinate
              ? "transcript-pane__progress-fill"
              : "transcript-pane__progress-fill transcript-pane__progress-fill--indeterminate"
          }
          style={determinate ? { width: `${pct}%` } : undefined}
        />
      </div>
      <span className="transcript-pane__progress-text tnum">
        {label}
        {pct !== null ? ` · ${pct}%` : ""}
        {elapsedMs !== null ? ` · ${formatClock(elapsedMs)} elapsed` : ""}
        {etaMs !== null ? ` · ~${formatClock(etaMs)} left` : ""}
      </span>
    </div>
  );
}

function TranscriptToolbar() {
  const openMeetingId = useMeetingsStore((s) => s.openMeetingId);
  const reprocess = useMeetingsStore((s) => s.reprocess);
  const reprocessingId = useMeetingsStore((s) => s.reprocessingId);
  const reprocessStartedMs = useMeetingsStore((s) => s.reprocessStartedMs);
  const recordingState = useRecordingStore((s) => s.state);
  const operation = useOperationProgressStore((s) =>
    openMeetingId !== null ? s.operations[openMeetingId] : undefined,
  );

  const selectedLanguage = useTranslationsStore((s) => s.selectedLanguage);
  const translateInFlight = useTranslationsStore((s) => s.translateInFlight);
  const translate = useTranslationsStore((s) => s.translate);
  const showVerbatim = useTranslationsStore((s) => s.showVerbatim);
  // The toolbar only renders for a saved, idle meeting (the gate above), so
  // this is always the restored transcript `translate` needs to key its
  // result against.
  const transcript = useActiveTranscript();

  // Translation target language. Starts UNSELECTED (a "Translate to…"
  // placeholder) rather than pre-seeded to the alphabetically-first language, so
  // the control never silently defaults to e.g. Arabic.
  const [pickedLanguage, setPickedLanguage] = useState<string>("");

  // Offline reprocessing only applies to a saved meeting that is open while the
  // recorder is idle (recording / paused / stopping / finalising would contend
  // with the live pipeline). Render nothing otherwise.
  if (openMeetingId === null || recordingState.kind !== "idle") return null;

  // In flight the INSTANT the user clicks (the store's local `reprocessingId`
  // flag, set before the IPC await), then corroborated by the backend's progress
  // events (`re_transcribe` then `rediarize`). The local flag spans the whole
  // pass; the events also feed the progress bar.
  const localReprocessing = reprocessingId === openMeetingId;
  const reprocessInFlight =
    localReprocessing ||
    operation?.op === "re_transcribe" ||
    operation?.op === "rediarize";
  const translateOpInFlight = operation?.op === "translate";
  // Every offline op contends for the same backend claim — reprocess and
  // translate each refuse while the other runs. Disable BOTH buttons whenever
  // any offline op is in flight.
  const anyOfflineOpInFlight =
    reprocessInFlight || translateOpInFlight || translateInFlight;
  const reprocessDisabled = anyOfflineOpInFlight;
  const translateDisabled = anyOfflineOpInFlight;

  return (
    <>
      <div
        className="transcript-pane__toolbar"
        role="toolbar"
        aria-label="Transcript actions"
      >
        <button
          type="button"
          className="transcript-pane__action"
          disabled={reprocessDisabled}
          onClick={() => void reprocess(openMeetingId)}
          title="Re-run speech recognition and speaker identification on this recording, using the transcription language and model set in Settings. Speaker names are kept where a speaker matches the same parts of the recording; others are cleared."
        >
          {reprocessInFlight ? "Reprocessing…" : "Reprocess"}
        </button>
        <span className="transcript-pane__toolbar-sep" aria-hidden="true" />
        {selectedLanguage !== null ? (
          <button
            type="button"
            className="transcript-pane__action"
            onClick={showVerbatim}
            title="Return to the verbatim transcript."
          >
            Show original
          </button>
        ) : (
          <>
            <select
              className="transcript-pane__lang-select"
              aria-label="Translation target language"
              value={pickedLanguage}
              onChange={(e) => setPickedLanguage(e.target.value)}
            >
              <option value="">Translate to…</option>
              {OUTPUT_LANGUAGES.map((l) => (
                <option key={l} value={l}>
                  {l}
                </option>
              ))}
            </select>
            <button
              type="button"
              className="transcript-pane__action"
              disabled={translateDisabled || pickedLanguage === ""}
              onClick={() =>
                void translate(openMeetingId, pickedLanguage, transcript)
              }
              title="Translate this transcript into the selected language using the local LLM."
            >
              {translateOpInFlight || translateInFlight
                ? "Translating…"
                : "Translate"}
            </button>
          </>
        )}
        {transcript.length > 0 && (
          <ExportButton
            key={openMeetingId}
            meetingId={openMeetingId}
            kind="transcript"
            className="transcript-pane__action"
          />
        )}
      </div>
      {reprocessInFlight && (
        <ReprocessProgress
          meetingId={openMeetingId}
          startedMs={reprocessStartedMs}
        />
      )}
    </>
  );
}

/**
 * Format a recording-clock millisecond offset as MM:SS.cc.
 *
 * `start_ms` is a recording-clock offset (ms from the start of the
 * recording), not a wall-clock timestamp.
 *
 * Examples:
 *   0       → "00:00.00"
 *   1234    → "00:01.23"
 *   75400   → "01:15.40"
 *   3723456 → "62:03.45"
 */
/**
 * The speaker control of a row. The run-leading row shows a chip with the
 * speaker's display name (`speaker_names[label]`), otherwise the bare
 * `Speaker {label}`; a continuation row shows the colour dot alone.
 *
 * `editable` is true only when viewing a saved, finalised meeting. There the
 * chip or dot is a button that opens an inline editor: the name field renames
 * the label on every row, and the buttons below it move this row only to
 * another speaker. During a live recording the labels are provisional, so both
 * are non-interactive. Neither is the row's drag handle (the timestamp is), and
 * clicks do not trigger the row's jump.
 */
function SpeakerChip({
  seg,
  names,
  labels,
  continuation,
  dotColor,
  editable,
  onRename,
  onMove,
}: {
  seg: Segment;
  names: SpeakerNames;
  /** Every speaker label in the meeting. */
  labels: string[];
  continuation: boolean;
  dotColor: string | undefined;
  editable: boolean;
  onRename: (label: string, name: string) => void;
  onMove: (seg: Segment, speaker: string | null) => void;
}) {
  const label = seg.speaker_id as string;
  const name = names?.[label] ?? null;
  const display = name ?? `Speaker ${label}`;
  const [editing, setEditing] = useState(false);
  const [value, setValue] = useState(name ?? "");
  // Unmounting the focused editor can still deliver a blur; it must not commit.
  const closedRef = useRef(true);
  const dot = (
    <span className="transcript-pane__speaker-dot" aria-hidden="true" />
  );

  function close() {
    closedRef.current = true;
    setEditing(false);
  }

  function commit() {
    if (closedRef.current) return;
    close();
    onRename(label, value.trim());
  }

  function move(speaker: string | null) {
    close();
    onMove(seg, speaker);
  }

  if (!editable) {
    return continuation ? (
      // Decorative: the run's leading chip carries the accessible name.
      <span
        className="transcript-pane__speaker transcript-pane__speaker--cont"
        style={{ ["--dot-color" as string]: dotColor }}
        aria-hidden="true"
      >
        {dot}
      </span>
    ) : (
      <span
        className="transcript-pane__speaker transcript-pane__speaker--readonly"
        style={{ ["--dot-color" as string]: dotColor }}
      >
        {dot}
        {display}
      </span>
    );
  }

  if (editing) {
    return (
      <span
        className="transcript-pane__speaker-editor"
        onClick={(e) => e.stopPropagation()}
        onBlur={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget)) commit();
        }}
        onKeyDown={(e) => {
          if (e.key === "Escape") {
            e.preventDefault();
            // The find bar also closes on Escape.
            e.stopPropagation();
            close();
          }
        }}
      >
        <input
          className="transcript-pane__speaker-input"
          // eslint-disable-next-line jsx-a11y/no-autofocus -- focus the field the click just opened
          autoFocus
          value={value}
          aria-label={`Name for speaker ${label}`}
          placeholder={`Speaker ${label}`}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.preventDefault();
              commit();
            }
          }}
        />
        <span
          className="transcript-pane__speaker-move"
          role="group"
          aria-label="Move this row only"
          // Keep focus in the editor: not every webview focuses a clicked button.
          onMouseDown={(e) => e.preventDefault()}
        >
          <span aria-hidden="true">This row only:</span>
          {labels
            .filter((other) => other !== label)
            .map((other) => {
              const otherName = names?.[other] ?? `Speaker ${other}`;
              return (
                <button
                  key={other}
                  type="button"
                  className="transcript-pane__speaker"
                  aria-label={`Move this row to ${otherName}`}
                  onClick={() => move(other)}
                >
                  {otherName}
                </button>
              );
            })}
          <button
            type="button"
            className="transcript-pane__speaker"
            aria-label="Move this row to a new speaker"
            onClick={() => move(null)}
          >
            New speaker
          </button>
        </span>
      </span>
    );
  }

  return (
    <button
      type="button"
      className={
        continuation
          ? "transcript-pane__speaker transcript-pane__speaker--cont"
          : "transcript-pane__speaker"
      }
      style={{ ["--dot-color" as string]: dotColor }}
      title={
        continuation
          ? "Click to change this row’s speaker"
          : "Click to rename this speaker"
      }
      aria-label={
        continuation ? `Change the speaker of this row (${display})` : undefined
      }
      onClick={(e) => {
        e.stopPropagation();
        setValue(name ?? "");
        closedRef.current = false;
        setEditing(true);
      }}
    >
      {dot}
      {!continuation && display}
    </button>
  );
}

/**
 * Banner that surfaces uncertain-band voiceprint matches as "Is this
 * \<Name\>?" prompts (#0003 §2.4). Shown only when the matcher places a
 * speaker in the uncertain band (T_reject <= sim < T_accept).
 *
 * Accepting a suggestion writes the name via `setSpeakerName` (same path
 * as the speaker chip rename). Dismissing calls `dismissVoiceprintSuggestion`
 * which calls `reject_match` on the backend to drop that meeting/label
 * contribution from the identity's gallery.
 */
function VoiceprintSuggestionBanner() {
  const suggestions = useMeetingsStore((s) => s.voiceprintSuggestions);
  const setSpeakerName = useMeetingsStore((s) => s.setSpeakerName);
  const dismissVoiceprintSuggestion = useMeetingsStore(
    (s) => s.dismissVoiceprintSuggestion,
  );
  if (suggestions.length === 0) return null;
  return (
    <ul className="transcript-pane__vp-suggestions" aria-label="Speaker identification suggestions">
      {suggestions.map((s) => (
        <li key={`${s.label}-${s.identity_id}`} className="transcript-pane__vp-suggestion">
          <span className="transcript-pane__vp-question">
            Is Speaker {s.label}{" "}
            <strong>{s.display_name}</strong>?
          </span>
          <button
            type="button"
            className="transcript-pane__vp-btn transcript-pane__vp-btn--accept"
            onClick={() => void setSpeakerName(s.label, s.display_name)}
          >
            Yes
          </button>
          <button
            type="button"
            className="transcript-pane__vp-btn transcript-pane__vp-btn--dismiss"
            onClick={() => void dismissVoiceprintSuggestion(s)}
          >
            No
          </button>
        </li>
      ))}
    </ul>
  );
}

export function formatTimestamp(start_ms: number): string {
  const totalCentiseconds = Math.floor(start_ms / 10);
  const cs = totalCentiseconds % 100;
  const totalSeconds = Math.floor(totalCentiseconds / 100);
  const ss = totalSeconds % 60;
  const mm = Math.floor(totalSeconds / 60);

  const pad2 = (n: number) => String(n).padStart(2, "0");
  return `${pad2(mm)}:${pad2(ss)}.${pad2(cs)}`;
}

/** Filled play triangle — the per-segment "play this segment's audio" glyph. */
function PlayGlyph() {
  return (
    <svg
      width="12"
      height="12"
      viewBox="0 0 16 16"
      aria-hidden="true"
      focusable="false"
    >
      <path d="M4 3.2 13 8l-9 4.8z" fill="currentColor" />
    </svg>
  );
}

/** Filled stop square — shown while this segment's clip is playing. */
function StopGlyph() {
  return (
    <svg
      width="12"
      height="12"
      viewBox="0 0 16 16"
      aria-hidden="true"
      focusable="false"
    >
      <rect x="3.5" y="3.5" width="9" height="9" rx="1" fill="currentColor" />
    </svg>
  );
}

/** One labelled line of a segment's recognition details. */
type AsrDetailRow = {
  key: string;
  label: string;
  value: string;
  note: string | null;
};

/**
 * The recognition-details lines for one segment. Each language keeps its own
 * label: only the language the engine itself returned is labelled as reported
 * by the engine. The routing estimate and the user's selection are never
 * presented as a detection, and an estimate that disagrees with the engine is
 * shown alongside it rather than replaced.
 */
function asrDetailRows(asr: AsrProvenance): AsrDetailRow[] {
  const rows: AsrDetailRow[] = [
    { key: "model", label: "Model", value: asr.model_id, note: null },
  ];
  const selection = asr.user_language || null;
  if (selection !== null) {
    rows.push({ key: "selection", label: "Language selection", value: selection, note: null });
  }
  const requested = asr.requested_language || null;
  if (requested !== null) {
    rows.push({ key: "requested", label: "Requested language", value: requested, note: null });
  }
  const estimate = asr.routing_language || null;
  if (estimate !== null) {
    rows.push({
      key: "estimate",
      label: "Routing estimate",
      value: estimate,
      note: "Estimated before recognition.",
    });
  }
  const reported = asr.detected_language || null;
  if (reported !== null) {
    const conflicts = estimate !== null && estimate !== reported;
    rows.push({
      key: "reported",
      label: "Engine-reported language",
      value: reported,
      note: conflicts ? `Differs from the routing estimate (${estimate}).` : null,
    });
  }
  return rows;
}

/**
 * Recognition details for one segment: a native disclosure, so it is operable
 * by keyboard and screen reader without a hover-only tooltip. Its clicks are
 * kept from the row's jump-to-paragraph handler.
 */
function RecognitionDetails({ asr }: { asr: AsrProvenance }) {
  return (
    <details
      className="transcript-pane__asr"
      onClick={(e) => e.stopPropagation()}
    >
      <summary>Recognition details</summary>
      <dl>
        {asrDetailRows(asr).map((row) => (
          <div key={row.key}>
            <dt>{row.label}</dt>
            <dd>
              {row.value}
              {row.note !== null && (
                <span className="transcript-pane__asr-note"> {row.note}</span>
              )}
            </dd>
          </div>
        ))}
      </dl>
    </details>
  );
}

/** The text a row displays, and therefore the text find searches. */
function shownText(
  seg: Segment,
  selectedLanguage: string | null,
  translatedText: string | undefined,
): string {
  return selectedLanguage !== null ? (translatedText ?? seg.text) : seg.text;
}

/** Wrap each find range in a `<mark>`, emphasising the one at `current`. */
function markMatches(
  text: string,
  ranges: TextRange[],
  current: number,
): ReactNode[] {
  const parts: ReactNode[] = [];
  let done = 0;
  ranges.forEach(([start, end], i) => {
    parts.push(
      text.slice(done, start),
      <mark
        key={start}
        className={
          i === current ? "find-match find-match--current" : "find-match"
        }
      >
        {text.slice(start, end)}
      </mark>,
    );
    done = end;
  });
  parts.push(text.slice(done));
  return parts;
}

/** The find matches across the whole transcript, including unmounted rows. */
type TranscriptMatches = {
  /** Row index of each match, in order. */
  rowOf: number[];
  /** Per matching row: its first match's ordinal and its ranges. */
  byRow: Map<number, { first: number; ranges: TextRange[] }>;
};

const NO_MATCHES: TranscriptMatches = { rowOf: [], byRow: new Map() };

/** The open meeting's `label → display name` overlay. */
type SpeakerNames = Partial<Record<string, string>> | undefined;

/** Props for one virtualised transcript row (see {@link TranscriptRow}). */
type TranscriptRowProps = {
  seg: Segment;
  idx: number;
  /**
   * The virtualiser's vertical pixel offset for this row within the list.
   * A primitive (not a pre-built style object) so the prop is genuinely
   * stable for `memo`'s shallow comparison; the row derives its own
   * absolute-positioning `style` from it via `useMemo`.
   */
  offsetY: number;
  highlighted: boolean;
  speakerChanged: boolean;
  dotColor: string | undefined;
  speakerNames: SpeakerNames;
  speakerLabels: string[];
  speakerEditable: boolean;
  onRename: (label: string, name: string) => void;
  onMove: (seg: Segment, speaker: string | null) => void;
  selectedLanguage: string | null;
  /** The translated text for this row, or `undefined` when none is cached. */
  translatedText: string | undefined;
  isPlaying: boolean;
  onPlay: (idx: number, seg: Segment) => void;
  onRowClick: (seg: Segment) => void;
  // Themed right-click menu (#0034) — lifted to `TranscriptPane` (see its own
  // doc comment for why: rows are virtualised/recycled, so per-row local
  // state would attach a stale menu to whichever segment scrolls into a
  // reused row, exactly the bug `MeetingList.tsx` had for the same reason).
  menuOpen: boolean;
  menuPos: { x: number; y: number; selectedText: string | null } | null;
  onOpenMenu: (idx: number, x: number, y: number, selectedText: string | null) => void;
  onCloseMenu: () => void;
  /** Find-bar matches within the shown text, or `undefined` for none. */
  findRanges: TextRange[] | undefined;
  /** Index into `findRanges` of the current match, or `-1`. */
  findCurrent: number;
};

/**
 * One row of the transcript list: timestamp drag handle, speaker chip/dot,
 * text (verbatim or translated overlay), the multi-speaker marker, and the
 * per-segment play button.
 *
 * Wrapped in `memo`: a live-recording append only adds one new row and never
 * changes the props of already-rendered ones, so those rows skip
 * re-rendering; combined with the virtualiser in {@link TranscriptPane}, only
 * rows in the visible window are mounted at all, so a long transcript's
 * per-append cost stays bounded instead of scaling with total segment count.
 * `memo`'s shallow prop comparison only pays off when every prop is
 * referentially stable across an unrelated parent render, so the row takes
 * the virtualiser's pixel offset as the primitive `offsetY` and builds its
 * own absolute-positioning `style` object via `useMemo`, rather than
 * receiving a pre-built style object from the parent — a fresh object
 * literal there would be a new reference on every render and defeat the
 * comparison for every row regardless of its own props.
 *
 * `ref` is forwarded to the root `<li>` for the virtualiser's
 * `measureElement` (rows have variable height — wrapped text, speaker chips,
 * the multi-speaker marker — so height is measured, not estimated, once
 * mounted).
 */
const TranscriptRow = memo(
  forwardRef<HTMLLIElement, TranscriptRowProps>(function TranscriptRow(
    {
      seg,
      idx,
      offsetY,
      highlighted,
      speakerChanged,
      dotColor,
      speakerNames,
      speakerLabels,
      speakerEditable,
      onRename,
      onMove,
      selectedLanguage,
      translatedText,
      isPlaying,
      onPlay,
      onRowClick,
      menuOpen,
      menuPos,
      onOpenMenu,
      onCloseMenu,
      findRanges,
      findCurrent,
    },
    ref,
  ) {
    // Built here (not passed down as a prop) so the object identity stays
    // stable whenever `offsetY` itself is unchanged — a style object built by
    // the parent on every render would be a fresh literal each time and
    // defeat `memo`'s shallow comparison for every row.
    const style = useMemo<CSSProperties>(
      () => ({
        position: "absolute",
        top: 0,
        left: 0,
        width: "100%",
        transform: `translateY(${offsetY}px)`,
      }),
      [offsetY],
    );
    return (
      <li
        ref={ref}
        data-index={idx}
        style={style}
        className={
          highlighted
            ? "transcript-pane__row transcript-pane__row--highlighted"
            : "transcript-pane__row"
        }
        aria-current={highlighted ? "true" : undefined}
        onClick={() => onRowClick(seg)}
        onContextMenu={(e) => {
          e.preventDefault();
          // Captured now, before the menu steals focus — see the module doc
          // comment on `buildTranscriptMenuEntries`.
          const selection = window.getSelection();
          const selectedText =
            selection && !selection.isCollapsed ? selection.toString() : null;
          onOpenMenu(idx, e.clientX, e.clientY, selectedText);
        }}
      >
        {/*
          The timestamp is the drag handle (FR-24): only it is `draggable`, so
          the segment text stays freely selectable for copy. Clicking anywhere
          on the row still jumps to the linked paragraph (FR-23, the row's
          onClick).
        */}
        <span
          className="transcript-pane__timestamp tnum"
          draggable
          title="Drag into your notes, or click to jump to the linked paragraph"
          onDragStart={(e) => {
            if (e.dataTransfer) writeSegmentDrag(e.dataTransfer, seg);
          }}
        >
          {formatTimestamp(seg.start_ms)}
        </span>
        <span className="transcript-pane__text">
          {/*
            Phase 6/C: a quiet speaker chip at the start of a speaker's run
            (see `speakerChanged`), and the colour dot alone on continuation
            rows. The dot's palette slot is resolved by the pure
            `speakerColorIndex` mapper and passed via `--dot-color` (tokens
            only, no hard-coded colour in TSX).
          */}
          {seg.speaker_id != null && (
            <SpeakerChip
              seg={seg}
              names={speakerNames}
              labels={speakerLabels}
              continuation={!speakerChanged}
              dotColor={dotColor}
              editable={speakerEditable}
              onRename={onRename}
              onMove={onMove}
            />
          )}
          {/*
            #0002: a quiet marker when the diarizer found this segment spans
            more than one speaker (it is not split). Count only — naming the
            co-speakers would clash with the display-name overlay on the chip.
            Guarded for older/un-diarized segments that predate the field (it
            is omitted from their JSON).
          */}
          {(seg.shared_speakers?.length ?? 0) > 0 && (
            <span
              className="transcript-pane__multi-speaker"
              title="This segment overlaps more than one speaker; it was not split."
            >
              {(seg.shared_speakers?.length ?? 0) + 1} speakers
            </span>
          )}
          {/*
            Translation overlay: when a translated view is active, show the
            translated text instead of `seg.text`. If this segment has no
            translation yet (partial pass, gap, or a reprocess invalidated the
            cache), fall back to the verbatim text so the row is never blank.
            A quiet label identifies translated rows to make the substitution
            explicit.
          */}
          {findRanges === undefined
            ? shownText(seg, selectedLanguage, translatedText)
            : markMatches(
                shownText(seg, selectedLanguage, translatedText),
                findRanges,
                findCurrent,
              )}
          {selectedLanguage !== null && translatedText !== undefined && (
            <span
              className="transcript-pane__translated-label"
              aria-label={`Translated to ${selectedLanguage}`}
            >
              {selectedLanguage}
            </span>
          )}
        </span>
        {seg.asr && <RecognitionDetails asr={seg.asr} />}
        {/*
          Per-segment audio re-listen (#0023): a quiet play/stop glyph at the
          row's right edge, revealed on row hover. Only on a saved, idle
          meeting (same gate as speaker rename — a finalised `audio.opus` must
          exist). `stopPropagation` so it does not also trigger the row's
          jump-to-paragraph click.
        */}
        {speakerEditable && (
          <button
            type="button"
            className={
              isPlaying
                ? "transcript-pane__play transcript-pane__play--active"
                : "transcript-pane__play"
            }
            aria-label={isPlaying ? "Stop playback" : "Play this segment’s audio"}
            title={isPlaying ? "Stop" : "Play this segment’s audio"}
            onClick={(e) => {
              e.stopPropagation();
              onPlay(idx, seg);
            }}
          >
            {isPlaying ? <StopGlyph /> : <PlayGlyph />}
          </button>
        )}
        {menuOpen && menuPos && (
          <ContextMenu
            x={menuPos.x}
            y={menuPos.y}
            entries={buildTranscriptMenuEntries({
              selectedText: menuPos.selectedText,
              canPlay: speakerEditable,
              isPlaying,
              onCopy: (text) => void navigator.clipboard?.writeText(text),
              onJump: () => onRowClick(seg),
              onPlayToggle: () => onPlay(idx, seg),
            })}
            onClose={onCloseMenu}
          />
        )}
      </li>
    );
  }),
);

/**
 * Read-only scrollable transcript view.
 *
 * Virtualised (`@tanstack/react-virtual`): only the rows in the visible
 * window (plus a small overscan) are mounted, so a long transcript's DOM size
 * and per-append render cost stay bounded instead of scaling with total
 * segment count.
 *
 * Auto-scrolls to the bottom on new segments unless the user has scrolled
 * up more than 50 px from the bottom (sticky-bottom behaviour).
 *
 * Cross-reference (Phase 4):
 *   - FR-24: each row is a native drag source — dragging it into the notes
 *     editor inserts a transcript-chip node carrying the segment.
 *   - FR-23: clicking a row publishes a scroll request so the notes editor
 *     scrolls to the nearest-anchored paragraph.
 *   - FR-22: when a notes paragraph is hovered, every segment in the paragraph's
 *     transcript span is highlighted — the half-open `[startIndex, endIndex)`
 *     range published as `highlightedRange` by the cross-ref store.
 *
 * The transcript shown is the ACTIVE transcript (`useActiveTranscript`): a
 * saved meeting's restored segments when viewing a saved meeting (U1), else the
 * live recording transcript.
 */
export function TranscriptPane() {
  const transcript = useActiveTranscript();
  const highlightedRange = useCrossRefStore((s) => s.highlightedRange);
  const clickTranscriptSegment = useCrossRefStore(
    (s) => s.clickTranscriptSegment,
  );
  // Speaker display-name overlay (label → name) for the open saved meeting,
  // and the writer.
  const speakerNames = useMeetingsStore(
    (s) => s.openMeetingState?.meta?.speaker_names,
  );
  const setSpeakerName = useMeetingsStore((s) => s.setSpeakerName);
  const setSegmentSpeaker = useMeetingsStore((s) => s.setSegmentSpeaker);
  const openMeetingId = useMeetingsStore((s) => s.openMeetingId);
  const audioIncomplete = useMeetingsStore((s) => s.openMeetingState?.audio_incomplete);

  // Joined first so the array keeps its identity (and rows stay memoised)
  // while the set of labels is unchanged.
  const speakerLabelKey = useMemo(() => {
    const labels = new Set<string>();
    for (const seg of transcript) {
      if (seg.speaker_id != null) labels.add(seg.speaker_id);
    }
    return [...labels].sort().join("\n");
  }, [transcript]);
  const speakerLabels = useMemo(
    () => (speakerLabelKey === "" ? [] : speakerLabelKey.split("\n")),
    [speakerLabelKey],
  );

  // Translation state.
  const selectedLanguage = useTranslationsStore((s) => s.selectedLanguage);
  const translations = useTranslationsStore((s) => s.translations);
  const setOpenMeeting = useTranslationsStore((s) => s.setOpenMeeting);

  // Notify the translations store when the open meeting changes so it can
  // clear stale translations and re-arm `handleEvent` for the new meeting.
  useEffect(() => {
    setOpenMeeting(openMeetingId);
  }, [openMeetingId, setOpenMeeting]);

  // Renaming is only meaningful — and only persists — on a saved, finalised
  // meeting (open + idle). During a live recording the labels are provisional
  // (re-lettered on stop) and there is no metadata to write, so the chips are
  // display-only. This mirrors `active-transcript`'s saved-vs-live rule.
  const recordingKind = useRecordingStore((s) => s.state.kind);
  // The live audio meter belongs at the top of this pane (above the live
  // transcript) and is only meaningful while capture is running — show it for
  // recording/paused, hide it for a finished (idle) meeting where peak is 0.
  const isLive = recordingKind === "recording" || recordingKind === "paused";
  const speakerEditable = openMeetingId !== null && recordingKind === "idle";

  // Per-segment audio re-listen (#0023 manual-labelling aid). A single shared,
  // off-DOM <audio> plays the WAV the `meetingrecording:` protocol cuts for one
  // transcript window; the clip is pre-sliced to [start_ms, end_ms) so it stops
  // on its own (no seeking — see `Orchestrator::extract_segment_wav`).
  // `playingIdx` is the row whose clip is currently playing (drives the glyph).
  // Play via Web Audio (fetch the pre-cut WAV, decode it fully, play from a
  // buffer) rather than an <audio> element streaming the custom protocol — the
  // latter underran/glitched in WebView2 (slow + periodic ticking). Fully
  // buffering the short clip removes streaming underruns, and decodeAudioData
  // honours the WAV's 16 kHz rate.
  const audioCtxRef = useRef<AudioContext | null>(null);
  const sourceRef = useRef<AudioBufferSourceNode | null>(null);
  // Monotonic token of the latest play request; guards the async fetch/decode
  // so a superseded click can't start or clear the wrong row.
  const playTokenRef = useRef(0);
  const [playingIdx, setPlayingIdxState] = useState<number | null>(null);
  // Mirrors `playingIdx` for `playSegment`'s toggle check without needing
  // `playingIdx` in its dependency list — keeping `playSegment` (and so the
  // `onPlay` prop every `TranscriptRow` receives) referentially stable across
  // ordinary transcript-append renders, so `memo` actually skips re-rendering
  // rows whose own props did not change.
  const playingIdxRef = useRef<number | null>(null);
  const setPlayingIdx = useCallback((idx: number | null) => {
    playingIdxRef.current = idx;
    setPlayingIdxState(idx);
  }, []);

  const stopCurrentClip = useCallback(() => {
    const src = sourceRef.current;
    if (src !== null) {
      src.onended = null;
      try {
        src.stop();
      } catch {
        // already stopped/ended — nothing to do
      }
      sourceRef.current = null;
    }
  }, []);

  const playSegment = useCallback(
    async (idx: number, seg: Segment) => {
      if (openMeetingId === null) return;
      // Clicking the row that is already playing stops it (toggle).
      if (playingIdxRef.current === idx) {
        stopCurrentClip();
        setPlayingIdx(null);
        return;
      }
      stopCurrentClip();
      const token = ++playTokenRef.current;
      setPlayingIdx(idx);
      try {
        if (audioCtxRef.current === null) {
          audioCtxRef.current = new AudioContext();
        }
        const ctx = audioCtxRef.current;
        if (ctx.state === "suspended") await ctx.resume();
        const url = convertFileSrc(
          `${openMeetingId}/${seg.start_ms}-${seg.end_ms}`,
          MEETING_RECORDING_SCHEME,
        );
        const resp = await fetch(url);
        if (!resp.ok) throw new Error(`recording slice HTTP ${resp.status}`);
        if (playTokenRef.current !== token) return;
        const incomplete = resp.headers.get("X-Audio-Incomplete");
        const { openMeetingState } = useMeetingsStore.getState();
        if (
          incomplete !== null &&
          openMeetingState?.meta.uuid === openMeetingId &&
          Boolean(openMeetingState.audio_incomplete) !== (incomplete === "true")
        ) {
          useMeetingsStore.setState({
            openMeetingState: { ...openMeetingState, audio_incomplete: incomplete === "true" },
          });
        }
        const bytes = await resp.arrayBuffer();
        if (playTokenRef.current !== token) return; // superseded mid-fetch
        const buffer = await ctx.decodeAudioData(bytes);
        if (playTokenRef.current !== token) return; // superseded mid-decode
        const source = ctx.createBufferSource();
        source.buffer = buffer;
        source.connect(ctx.destination);
        source.onended = () => {
          if (playTokenRef.current === token) {
            setPlayingIdx(null);
            sourceRef.current = null;
          }
        };
        source.start();
        sourceRef.current = source;
      } catch {
        if (playTokenRef.current === token) setPlayingIdx(null);
      }
    },
    [openMeetingId, stopCurrentClip, setPlayingIdx],
  );

  // Stop playback + release the audio context when the open meeting changes or
  // the pane unmounts, so a clip never outlives the meeting it belongs to.
  useEffect(() => {
    return () => {
      stopCurrentClip();
      setPlayingIdx(null);
      void audioCtxRef.current?.close();
      audioCtxRef.current = null;
    };
  }, [openMeetingId]);

  const scrollRef = useRef<HTMLDivElement>(null);
  // Track whether the user has scrolled away from the bottom.
  const userScrolledUp = useRef(false);

  // Virtualises the row list: only rows in the visible window (plus a small
  // overscan) are mounted. Rows have variable height (wrapped text, speaker
  // chips), so sizes are MEASURED via `measureElement` on each `TranscriptRow`
  // (`estimateSize` only seeds the layout before the first measurement).
  // Keyed by `start_ms` rather than array index — stable across a splice
  // (live append) or a reorder (a reprocess replacing the segment array), so
  // React/the virtualiser never misattribute a measured height or DOM node to
  // the wrong logical segment.
  const rowVirtualizer = useVirtualizer({
    count: transcript.length,
    getScrollElement: () => scrollRef.current,
    // A single-line row's rendered height (~56px) plus the 0.95rem inter-row
    // spacing now baked into the row's own bottom padding (~13px at the
    // 14px root font-size — see `.transcript-pane__row` in TranscriptPane.css).
    estimateSize: () => 70,
    overscan: 8,
    getItemKey: (index) => transcript[index]?.start_ms ?? index,
  });

  // When the transcript grows, scroll to bottom if the user has not scrolled
  // away — via the virtualiser's own `scrollToIndex` (it knows the true
  // scroll-container geometry) rather than setting `scrollTop` directly,
  // since most rows are unmounted and their heights would otherwise be
  // unknown to a manual scroll calculation.
  useEffect(() => {
    if (transcript.length === 0) return;
    if (!userScrolledUp.current) {
      rowVirtualizer.scrollToIndex(transcript.length - 1, { align: "end" });
    }
  }, [transcript, rowVirtualizer]);

  // Find bar: match the whole segment array (rows are virtualised, so the DOM
  // holds only some of them), and only while a pattern is set.
  const findPattern = useFindPattern();
  const findMatches = useMemo(() => {
    if (findPattern === null) return NO_MATCHES;
    const found: TranscriptMatches = { rowOf: [], byRow: new Map() };
    transcript.forEach((seg, row) => {
      const ranges = findTextRanges(
        shownText(seg, selectedLanguage, translations.get(seg.start_ms)),
        findPattern,
      );
      if (ranges.length === 0) return;
      found.byRow.set(row, { first: found.rowOf.length, ranges });
      for (let i = 0; i < ranges.length; i += 1) found.rowOf.push(row);
    });
    return found;
  }, [findPattern, transcript, selectedLanguage, translations]);
  const findActive = useFindStore((s) => currentIndexIn(s, "transcript"));
  const findReveal = useFindStore((s) => s.revealNonce);
  const setFindCount = useFindStore((s) => s.setCount);
  useEffect(() => {
    setFindCount("transcript", findMatches.rowOf.length);
  }, [findMatches, setFindCount]);
  // A hidden transcript pane has nothing to count.
  useEffect(() => () => setFindCount("transcript", 0), [setFindCount]);
  // Deliberately not keyed on `findMatches`: a live append must not pull the
  // view back to the current match.
  useEffect(() => {
    const row = findMatches.rowOf[findActive];
    if (row !== undefined) {
      rowVirtualizer.scrollToIndex(row, { align: "center" });
    }
  }, [findActive, findReveal, rowVirtualizer]);

  function handleScroll() {
    const el = scrollRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    userScrolledUp.current = distanceFromBottom > 50;
  }

  const handleRowClick = useCallback(
    (seg: Segment) => clickTranscriptSegment(seg),
    [clickTranscriptSegment],
  );
  const handleRename = useCallback(
    (label: string, name: string) => void setSpeakerName(label, name),
    [setSpeakerName],
  );
  const handleMove = useCallback(
    (seg: Segment, speaker: string | null) =>
      void setSegmentSpeaker(seg.start_ms, seg.end_ms, speaker),
    [setSegmentSpeaker],
  );
  const handlePlay = useCallback(
    (idx: number, seg: Segment) => void playSegment(idx, seg),
    [playSegment],
  );

  // The open row context menu, if any (#0034) — lifted here rather than kept
  // as local state on each row; see `TranscriptRowProps.menuOpen`'s doc
  // comment for why (virtualised rows are recycled across segments).
  const [menuRow, setMenuRow] = useState<{
    idx: number;
    x: number;
    y: number;
    selectedText: string | null;
  } | null>(null);
  const handleOpenMenu = useCallback(
    (idx: number, x: number, y: number, selectedText: string | null) =>
      setMenuRow({ idx, x, y, selectedText }),
    [],
  );
  const handleCloseMenu = useCallback(() => setMenuRow(null), []);

  return (
    <div className="transcript-pane">
      {isLive && (
        <div className="transcript-pane__meter" aria-label="Audio level">
          <AudioMeter />
        </div>
      )}
      <TranscriptToolbar />
      {audioIncomplete && !isLive && (
        <p role="status" className="transcript-pane__audio-warning">
          Recording incomplete. Only the recovered audio is available for playback.
        </p>
      )}
      {speakerLabels.length === MAX_TRACKED_SPEAKERS && !isLive && (
        <p className="transcript-pane__speaker-limit">{SPEAKER_LIMIT_NOTICE}</p>
      )}
      <VoiceprintSuggestionBanner />
      <div
        className="transcript-pane__scroll"
        ref={scrollRef}
        onScroll={handleScroll}
        aria-label="Transcript"
        aria-live="polite"
      >
        {transcript.length === 0 ? (
          <p className="transcript-pane__empty">
            Transcript will appear here while you record.
          </p>
        ) : (
          <ol
            className="transcript-pane__list"
            style={{
              position: "relative",
              height: rowVirtualizer.getTotalSize(),
            }}
          >
            {rowVirtualizer.getVirtualItems().map((virtualRow) => {
              const idx = virtualRow.index;
              const seg = transcript[idx];
              const highlighted =
                highlightedRange !== null &&
                idx >= highlightedRange.startIndex &&
                idx < highlightedRange.endIndex;
              // Group consecutive rows by speaker: the labelled chip shows only
              // when the speaker changes from the previous row. Continuation rows
              // keep just the colour dot, so the per-speaker colour persists on
              // every diarized row without the "Speaker X" label repeating.
              const prevSpeaker =
                idx > 0 ? transcript[idx - 1].speaker_id : null;
              const speakerChanged =
                seg.speaker_id != null && seg.speaker_id !== prevSpeaker;
              const dotColor =
                seg.speaker_id != null
                  ? `var(--speaker-${speakerColorIndex(seg.speaker_id)})`
                  : undefined;
              const rowMatches = findMatches.byRow.get(idx);
              const activeInRow = rowMatches ? findActive - rowMatches.first : -1;
              return (
                <TranscriptRow
                  key={virtualRow.key}
                  ref={rowVirtualizer.measureElement}
                  seg={seg}
                  idx={idx}
                  offsetY={virtualRow.start}
                  highlighted={highlighted}
                  speakerChanged={speakerChanged}
                  dotColor={dotColor}
                  speakerNames={speakerNames}
                  speakerLabels={speakerLabels}
                  speakerEditable={speakerEditable}
                  onRename={handleRename}
                  onMove={handleMove}
                  selectedLanguage={selectedLanguage}
                  translatedText={translations.get(seg.start_ms)}
                  findRanges={rowMatches?.ranges}
                  findCurrent={
                    rowMatches &&
                    activeInRow >= 0 &&
                    activeInRow < rowMatches.ranges.length
                      ? activeInRow
                      : -1
                  }
                  isPlaying={playingIdx === idx}
                  onPlay={handlePlay}
                  onRowClick={handleRowClick}
                  menuOpen={menuRow?.idx === idx}
                  menuPos={menuRow?.idx === idx ? menuRow : null}
                  onOpenMenu={handleOpenMenu}
                  onCloseMenu={handleCloseMenu}
                />
              );
            })}
          </ol>
        )}
      </div>
    </div>
  );
}
