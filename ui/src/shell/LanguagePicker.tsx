import catalogue from "../../../resources/models.json";
import { useRecordingStore } from "../state/recording";
import {
  asrSelectionCoversLanguage,
  readAsrModelSelection,
} from "../state/asr-model-selection-settings";
import { readTranscriptionLanguage } from "../state/transcription-language-settings";

/**
 * Languages offered by the dropdown, derived from the bundled ASR manifest
 * (`resources/models.json` `asr_languages`) so every catalogue language is
 * selectable. Each value is a full English language name sent verbatim to the
 * backend; "auto" is the sentinel the Rust resolver maps to `None`
 * (auto-detect, no prefix).
 *
 * Nothing is filtered out: a language the current selection does not cover is
 * still selectable, and the option is flagged so the user can see it before
 * picking. Coverage is judged by the selection's combined route (Auto and the
 * routed selections count Cohere ∪ Parakeet Ultra; forced models count their
 * own bundled set; forced legacy models are not flagged — installed-only).
 */
const LANGUAGES: readonly string[] = Object.keys(catalogue.asr_languages).sort(
  (a, b) => a.localeCompare(b),
);

/**
 * Labelled `<select>` for choosing the ASR transcription-language hint.
 *
 * Mirrors {@link DevicePicker}: it reads the current value from the settings
 * snapshot and persists changes through `setTranscriptionLanguage` (which
 * round-trips via `update_settings`). Disabled until the snapshot has loaded so
 * the round-trip never clobbers settings with a partial object.
 */
export function LanguagePicker() {
  const settings = useRecordingStore((s) => s.settings);
  const setTranscriptionLanguage = useRecordingStore(
    (s) => s.setTranscriptionLanguage,
  );

  const current = readTranscriptionLanguage(settings);
  const selection = readAsrModelSelection(settings);
  // Legacy forced models are installed-only; flagging their coverage here
  // would promise a support contract they do not carry.
  const flagCoverage =
    settings !== null &&
    (selection === "auto" ||
      selection === "routed_nano" ||
      selection === "routed_full" ||
      selection === "parakeet_ultra" ||
      selection === "cohere_nano" ||
      selection === "cohere_full");

  return (
    <div className="language-picker">
      <label htmlFor="language-select">Transcription language</label>
      <select
        id="language-select"
        value={current}
        disabled={settings === null}
        onChange={(e) => void setTranscriptionLanguage(e.target.value)}
      >
        <option value="auto">Auto-detect</option>
        {LANGUAGES.map((l) => (
          <option key={l} value={l}>
            {l}
            {flagCoverage && !asrSelectionCoversLanguage(settings, l)
              ? " — not covered by the selected model"
              : ""}
          </option>
        ))}
      </select>
      {flagCoverage && (
        <p className="language-picker__hint">
          Choices the selected model does not cover are marked. Pick one it
          supports, or switch the transcription model in Processing.
        </p>
      )}
    </div>
  );
}