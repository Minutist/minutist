/**
 * ASR model-selection settings helpers.
 *
 * `asr_model_selection` chooses the transcription engine; it is intentionally
 * separate from `gpu_acceleration`, which controls CPU/GPU placement. `Auto`
 * preserves the language-first route: Parakeet for supported selected languages,
 * otherwise the Qwen tier that fits. Explicit selections are never substituted.
 */
import type { AsrModelSelection, Settings } from "../ipc/bindings";

const PARAKEET_LANGUAGE_NAMES: Record<string, true> = {
  bulgarian: true,
  croatian: true,
  czech: true,
  danish: true,
  dutch: true,
  english: true,
  estonian: true,
  finnish: true,
  french: true,
  german: true,
  greek: true,
  hungarian: true,
  italian: true,
  latvian: true,
  lithuanian: true,
  maltese: true,
  polish: true,
  portuguese: true,
  romanian: true,
  russian: true,
  slovak: true,
  slovenian: true,
  spanish: true,
  swedish: true,
  ukrainian: true,
};

/** Whether a forced Parakeet selection needs a language-compatibility warning. */
export function forcedParakeetNeedsWarning(
  selection: AsrModelSelection,
  transcriptionLanguage: string,
): boolean {
  return (
    selection === "parakeet_tdt_v3" &&
    PARAKEET_LANGUAGE_NAMES[
      transcriptionLanguage.trim().toLocaleLowerCase()
    ] !== true
  );
}

/** Read the persisted selection, defaulting older and unloaded snapshots to Auto. */
export function readAsrModelSelection(
  settings: Settings | null,
): AsrModelSelection {
  if (settings === null) return "auto";
  return settings.asr_model_selection ?? "auto";
}

/** Preserve all unrelated settings when changing the model selection. */
export function withAsrModelSelection(
  settings: Settings,
  selection: AsrModelSelection,
): Settings {
  return { ...settings, asr_model_selection: selection };
}
