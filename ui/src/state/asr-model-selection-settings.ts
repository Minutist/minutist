/**
 * ASR model-selection settings helpers.
 *
 * `asr_model_selection` chooses the transcription engine; it is intentionally
 * separate from `gpu_acceleration`, which controls CPU/GPU placement. `Auto`
 * preserves the language-first route: Parakeet for supported selected languages,
 * otherwise the Qwen tier that fits. Explicit selections are never substituted.
 */
import type { AsrModelSelection, ModelStatus, Settings } from "../ipc/bindings";
import { modelForPurpose } from "./model-catalogue";

function parakeetSupportsLanguage(language: string): boolean {
  return modelForPurpose("parakeet_tdt_v3").languages?.includes(
    language.trim().toLocaleLowerCase(),
  ) === true;
}

/** Whether a forced Parakeet selection needs a language-compatibility warning. */
export function forcedParakeetNeedsWarning(
  selection: AsrModelSelection,
  transcriptionLanguage: string,
): boolean {
  return (
    selection === "parakeet_tdt_v3" &&
    !parakeetSupportsLanguage(transcriptionLanguage)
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
    case "qwen_06b":
    case "qwen_17b":
      return [modelForPurpose(selection).id];
    case "auto": {
      const language = settings?.transcription_language ?? "English";
      if (parakeetSupportsLanguage(language)) {
        return ["parakeet_tdt_v3", "qwen_06b", "qwen_17b"].map(
          (purpose) => modelForPurpose(purpose).id,
        );
      }
      return ["qwen_06b", "parakeet_tdt_v3", "qwen_17b"].map(
        (purpose) => modelForPurpose(purpose).id,
      );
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
