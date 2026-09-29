/**
 * ASR model-selection settings helpers.
 *
 * `asr_model_selection` chooses the transcription engine; it is intentionally
 * separate from `gpu_acceleration`, which controls CPU/GPU placement. `Auto`
 * preserves the language-first route: Parakeet for supported selected languages,
 * otherwise the Qwen tier that fits. Explicit selections are never substituted.
 */
import type { AsrModelSelection, ModelStatus, Settings } from "../ipc/bindings";

export const PARAKEET_MODEL_ID = "parakeet-tdt-0.6b-v3-q8_0";
export const QWEN_06B_MODEL_ID = "qwen3-asr-0.6b-q8_0";
export const QWEN_17B_MODEL_ID = "qwen3-asr-1.7b-q8_0";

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

/**
 * Ordered ASR models the current settings may use. Auto keeps the backend's
 * availability fallback order, while an explicit selection permits only that
 * one model.
 */
export function asrModelCandidates(settings: Settings | null): string[] {
  const selection = readAsrModelSelection(settings);
  switch (selection) {
    case "parakeet_tdt_v3":
      return [PARAKEET_MODEL_ID];
    case "qwen_06b":
      return [QWEN_06B_MODEL_ID];
    case "qwen_17b":
      return [QWEN_17B_MODEL_ID];
    case "auto": {
      const language = settings?.transcription_language ?? "English";
      if (
        PARAKEET_LANGUAGE_NAMES[
          language.trim().toLocaleLowerCase()
        ] === true
      ) {
        return [PARAKEET_MODEL_ID, QWEN_06B_MODEL_ID, QWEN_17B_MODEL_ID];
      }
      return [QWEN_06B_MODEL_ID, PARAKEET_MODEL_ID, QWEN_17B_MODEL_ID];
    }
  }
}

/** Whether an installed model is permitted by the current ASR selection. */
export function hasAvailableAsrModel(
  models: ModelStatus[],
  settings: Settings | null,
): boolean {
  const candidates = asrModelCandidates(settings);
  return models.some(
    (model) =>
      candidates.includes(model.id) && model.status.state === "available",
  );
}

/** Preserve all unrelated settings when changing the model selection. */
export function withAsrModelSelection(
  settings: Settings,
  selection: AsrModelSelection,
): Settings {
  return { ...settings, asr_model_selection: selection };
}
