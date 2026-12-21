import catalogue from "../../../resources/models.json";
import { useRecordingStore } from "../state/recording";
import { readTranscriptionLanguage } from "../state/transcription-language-settings";

/**
 * Languages offered by the dropdown, derived from the bundled ASR manifest
 * (`resources/models.json` `asr_languages`) so every catalogue language is
 * selectable. Each value is a full English language name sent verbatim to the
 * backend; "auto" is the sentinel the Rust resolver maps to `None`
 * (auto-detect, no prefix). Choices a forced model does not cover are flagged by
 * the existing settings warnings rather than filtered out here.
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
          </option>
        ))}
      </select>
    </div>
  );
}
