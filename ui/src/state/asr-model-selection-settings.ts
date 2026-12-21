/**
 * ASR model-selection settings helpers.
 *
 * `asr_model_selection` chooses the transcription engine; it is intentionally
 * separate from `gpu_acceleration`, which controls CPU/GPU placement.
 *
 * - `auto` keeps the language-first route and the historical available-model
 *   fallback order. The opt-in selections below never change it.
 * - `parakeet_tdt_v3`, `qwen_06b`, `qwen_17b`, `cohere_nano` and `cohere_full`
 *   force one engine. Explicit selections are never substituted and require
 *   only that model.
 * - `routed_nano` / `routed_full` pair a Cohere size with Qwen 1.7B. An
 *   explicit language is routed without identification: Cohere when it supports
 *   the language, else Qwen 1.7B, else the selection is rejected. Auto-detect
 *   also needs VoxLingua107 for identification, so all three must be local.
 *
 * Nothing here downloads a model. Language support comes from the bundled
 * manifest (`resources/models.json`): `asr_languages` relates display names to
 * ISO codes, and each model's `languages` list may use either form.
 */
import catalogue from "../../../resources/models.json";
import type { AsrModelSelection, ModelStatus, Settings } from "../ipc/bindings";
import { modelForPurpose } from "./model-catalogue";
import { readTranscriptionLanguage } from "./transcription-language-settings";

/** Purposes the bundled catalogue knows about. */
type Purpose = Parameters<typeof modelForPurpose>[0];

/** Lower-cased display name → ISO code, from the bundled manifest. */
const isoByLanguageName: ReadonlyMap<string, string> = new Map(
  Object.entries(catalogue.asr_languages).map(([name, code]) => [
    name.toLocaleLowerCase(),
    code,
  ]),
);

function isAutoLanguage(language: string): boolean {
  return language.trim().toLocaleLowerCase() === "auto";
}

/**
 * Whether a bundled model covers an explicit transcription language. The
 * `auto` sentinel is never covered: it is identification, not a language.
 * A model with no `languages` list supports nothing (fail closed).
 */
export function asrModelSupportsLanguage(
  purpose: Purpose,
  language: string,
): boolean {
  if (isAutoLanguage(language)) return false;
  const iso = isoByLanguageName.get(language.trim().toLocaleLowerCase());
  if (iso === undefined) return false;
  const languages: string[] = modelForPurpose(purpose).languages ?? [];
  return languages.some((entry) => {
    const lower = entry.trim().toLocaleLowerCase();
    return (isoByLanguageName.get(lower) ?? lower) === iso;
  });
}

/**
 * Local models one selection needs. `any` is the Auto fallback list (one is
 * enough). `all` means every listed model must be local before recording.
 * `unsupported` is an explicit language no routed model covers: nothing is
 * downloaded or substituted.
 */
export type AsrRequirement =
  | { kind: "any"; purposes: Purpose[] }
  | { kind: "all"; purposes: Purpose[] }
  | { kind: "unsupported"; language: string };

/** The models the current settings need, derived from selection and language. */
export function asrRequirement(settings: Settings | null): AsrRequirement {
  const selection = readAsrModelSelection(settings);
  const language = readTranscriptionLanguage(settings);
  switch (selection) {
    case "auto": {
      const parakeetFirst = asrModelSupportsLanguage(
        "parakeet_tdt_v3",
        language,
      );
      return {
        kind: "any",
        purposes: parakeetFirst
          ? ["parakeet_tdt_v3", "qwen_06b", "qwen_17b"]
          : ["qwen_06b", "parakeet_tdt_v3", "qwen_17b"],
      };
    }
    case "parakeet_tdt_v3":
    case "qwen_06b":
    case "qwen_17b":
    case "cohere_nano":
    case "cohere_full":
      return { kind: "all", purposes: [selection] };
    case "routed_nano":
    case "routed_full": {
      const cohere = routedCohereModel(selection);
      if (isAutoLanguage(language)) {
        return { kind: "all", purposes: [cohere, "qwen_17b", "voxlingua107"] };
      }
      if (asrModelSupportsLanguage(cohere, language)) {
        return { kind: "all", purposes: [cohere] };
      }
      if (asrModelSupportsLanguage("qwen_17b", language)) {
        return { kind: "all", purposes: ["qwen_17b"] };
      }
      return { kind: "unsupported", language };
    }
  }
}

function routedCohereModel(
  selection: Extract<AsrModelSelection, "routed_nano" | "routed_full">,
): "cohere_nano" | "cohere_full" {
  return selection === "routed_nano" ? "cohere_nano" : "cohere_full";
}

/** Read the persisted selection, defaulting older and unloaded snapshots to Auto. */
export function readAsrModelSelection(
  settings: Settings | null,
): AsrModelSelection {
  if (settings === null) return "auto";
  return settings.asr_model_selection ?? "auto";
}

/** Whether a forced Parakeet selection needs a language-compatibility warning. */
export function forcedParakeetNeedsWarning(
  selection: AsrModelSelection,
  transcriptionLanguage: string,
): boolean {
  return (
    selection === "parakeet_tdt_v3" &&
    !asrModelSupportsLanguage("parakeet_tdt_v3", transcriptionLanguage)
  );
}

/** Whether a forced Cohere selection has a language outside its bundled set. */
export function forcedCohereNeedsWarning(
  selection: AsrModelSelection,
  transcriptionLanguage: string,
): boolean {
  return (
    (selection === "cohere_nano" || selection === "cohere_full") &&
    !asrModelSupportsLanguage(selection, transcriptionLanguage)
  );
}

function isLocal(models: ModelStatus[], purpose: Purpose): boolean {
  const id = modelForPurpose(purpose).id;
  return models.some((m) => m.id === id && m.status.state === "available");
}

/**
 * Whether the current selection may start: Auto needs any one candidate, every
 * other selection needs all of its own required models, and an unsupported
 * routed language never starts.
 */
export function hasAvailableAsrModel(
  models: ModelStatus[],
  settings: Settings | null,
): boolean {
  const requirement = asrRequirement(settings);
  switch (requirement.kind) {
    case "any":
      return requirement.purposes.some((purpose) => isLocal(models, purpose));
    case "all":
      return requirement.purposes.every((purpose) => isLocal(models, purpose));
    case "unsupported":
      return false;
  }
}

/**
 * Model ids the user must download before the selection can start. Auto lists
 * only its first candidate, as before; other selections list every missing
 * required model.
 */
export function missingAsrModelIds(
  models: ModelStatus[],
  settings: Settings | null,
): string[] {
  const requirement = asrRequirement(settings);
  switch (requirement.kind) {
    case "any":
      return hasAvailableAsrModel(models, settings)
        ? []
        : [modelForPurpose(requirement.purposes[0]).id];
    case "all":
      return requirement.purposes
        .filter((purpose) => !isLocal(models, purpose))
        .map((purpose) => modelForPurpose(purpose).id);
    case "unsupported":
      return [];
  }
}

function displayName(purpose: Purpose): string {
  return modelForPurpose(purpose).display_name;
}

/**
 * Plain-language description of an opt-in selection: what it runs, what must be
 * downloaded, and what happens for an unsupported language. Empty for Auto,
 * whose copy is unchanged.
 */
export function asrSelectionHelp(settings: Settings | null): string {
  const selection = readAsrModelSelection(settings);
  const language = readTranscriptionLanguage(settings);
  switch (selection) {
    case "auto":
      return "";
    case "parakeet_tdt_v3":
    case "qwen_06b":
    case "qwen_17b":
    case "cohere_nano":
    case "cohere_full":
      return `Always uses ${displayName(selection)} and never switches to another engine. Requires ${displayName(selection)} to be downloaded.`;
    case "routed_nano":
    case "routed_full": {
      const requirement = asrRequirement(settings);
      const cohere = routedCohereModel(selection);
      if (requirement.kind === "unsupported") {
        return `${language} is not supported by ${displayName(cohere)} or ${displayName("qwen_17b")}. Nothing is downloaded or substituted; choose a supported language or another model.`;
      }
      if (isAutoLanguage(language)) {
        const names = requirement.purposes.map(displayName).join(", ");
        return `Estimates the spoken language with ${displayName("voxlingua107")} from six-second windows, then routes speech between ${displayName(cohere)} and ${displayName("qwen_17b")}. Uncertain estimates do not force a language: the engine keeps decoding with automatic detection. Requires all of these downloaded: ${names}.`;
      }
      const [purpose] = requirement.purposes;
      return `Uses ${displayName(purpose)} for ${language}, set explicitly, so no language identification runs. Requires ${displayName(purpose)} to be downloaded.`;
    }
  }
}

/** Preserve all unrelated settings when changing the model selection. */
export function withAsrModelSelection(
  settings: Settings,
  selection: AsrModelSelection,
): Settings {
  return { ...settings, asr_model_selection: selection };
}
