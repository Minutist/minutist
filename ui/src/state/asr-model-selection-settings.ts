/**
 * ASR model-selection settings helpers.
 *
 * `asr_model_selection` chooses the transcription engine; it is intentionally
 * separate from `gpu_acceleration`, which controls CPU/GPU placement.
 *
 * - `auto` is language-first: Cohere Nano for auto/blank and Cohere-supported
 *   languages, Parakeet Ultra for explicit Ultra-only languages (e.g. Russian).
 *   An explicit language covered by neither is unsupported — never a silent
 *   substitute. When the resolved engine is missing, an installed compatible
 *   legacy model (Parakeet v3, the Qwen tiers) may stand in; legacy models are
 *   never offered as new downloads and are filtered to languages they cover.
 * - `parakeet_ultra` forces Parakeet Ultra. `parakeet_tdt_v3`, `qwen_06b` and
 *   `qwen_17b` are legacy: installed-only, never downloaded, never a primary
 *   Auto route. A forced model whose bundled set excludes an explicit language
 *   is unsupported.
 * - `cohere_nano` / `cohere_full` force one Cohere size.
 * - `routed_nano` / `routed_full` pair a Cohere size with Parakeet Ultra and
 *   VoxLingua107. An explicit language is routed without identification:
 *   Cohere when it supports the language, else Parakeet Ultra when it
 *   supports it, else unsupported. Auto-detect needs all three local. Routed
 *   never routes to Qwen.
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
export type Purpose = Parameters<typeof modelForPurpose>[0];

/** Lower-cased display name → ISO code, from the bundled manifest. */
const isoByLanguageName: ReadonlyMap<string, string> = new Map(
  Object.entries(catalogue.asr_languages).map(([name, code]) => [
    name.toLocaleLowerCase(),
    code,
  ]),
);

/** Auto's installed-only legacy fallback order, mirroring the backend. */
const LEGACY_ASR_FALLBACK: readonly Purpose[] = [
  "parakeet_tdt_v3",
  "qwen_06b",
  "qwen_17b",
];

/** Whether a purpose is a legacy (installed-only) transcription model. */
export function isLegacyPurpose(purpose: Purpose): boolean {
  return LEGACY_ASR_FALLBACK.includes(purpose);
}

/** Whether a selection is one of the legacy installed-only models. */
export function isLegacySelection(
  selection: AsrModelSelection,
): selection is "parakeet_tdt_v3" | "qwen_06b" | "qwen_17b" {
  return (
    selection === "parakeet_tdt_v3" ||
    selection === "qwen_06b" ||
    selection === "qwen_17b"
  );
}

function isAutoLanguage(language: string): boolean {
  const trimmed = language.trim();
  return trimmed === "" || trimmed.toLocaleLowerCase() === "auto";
}

/**
 * Resolve a language to its ISO code: catalogue display names map through
 * `asr_languages`; anything else (already an ISO code, e.g. "ru") passes
 * through, mirroring the backend's `asr_language_code`.
 */
function resolveLanguageCode(value: string): string {
  const lower = value.trim().toLocaleLowerCase();
  return isoByLanguageName.get(lower) ?? lower;
}

/**
 * Whether a bundled model covers a language given as a display name or an ISO
 * code. The `auto`/blank sentinel is never covered: it is identification, not
 * a language. A model with no `languages` list supports nothing (fail closed).
 */
export function asrModelSupportsLanguage(
  purpose: Purpose,
  language: string,
): boolean {
  if (isAutoLanguage(language)) return false;
  const iso = resolveLanguageCode(language);
  const languages: string[] = modelForPurpose(purpose).languages ?? [];
  return languages.some((entry) => resolveLanguageCode(entry) === iso);
}

/**
 * Local models one selection needs. `any` is the Auto route: the resolved
 * engine, or an installed compatible legacy fallback. `all` means every listed
 * model must be local. `unsupported` is a language no model in the selection
 * covers: nothing is downloaded or substituted.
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
      if (isAutoLanguage(language)) {
        return { kind: "any", purposes: ["cohere_nano", ...LEGACY_ASR_FALLBACK] };
      }
      const resolved = autoEnginePurpose(language);
      if (resolved === null) return { kind: "unsupported", language };
      return {
        kind: "any",
        purposes: [resolved, ...legacyFallbackFor(language)],
      };
    }
    case "parakeet_tdt_v3":
    case "parakeet_ultra":
    case "qwen_06b":
    case "qwen_17b":
    case "cohere_nano":
    case "cohere_full":
      if (
        !isAutoLanguage(language) &&
        !asrModelSupportsLanguage(selection, language)
      ) {
        return { kind: "unsupported", language };
      }
      return { kind: "all", purposes: [selection] };
    case "routed_nano":
    case "routed_full": {
      const cohere = routedCohereModel(selection);
      if (isAutoLanguage(language)) {
        return {
          kind: "all",
          purposes: [cohere, "parakeet_ultra", "voxlingua107"],
        };
      }
      if (asrModelSupportsLanguage(cohere, language)) {
        return { kind: "all", purposes: [cohere] };
      }
      if (asrModelSupportsLanguage("parakeet_ultra", language)) {
        return { kind: "all", purposes: ["parakeet_ultra"] };
      }
      return { kind: "unsupported", language };
    }
  }
}

/**
 * The engine `auto` resolves to for an explicit language, mirroring the
 * backend's `asr_engine_for_selection`: Cohere Nano when it supports the
 * language, else Parakeet Ultra when it supports it. `null` when neither
 * covers it — the selection is then unsupported, never a silent substitute.
 */
function autoEnginePurpose(language: string): Purpose | null {
  if (asrModelSupportsLanguage("cohere_nano", language)) return "cohere_nano";
  if (asrModelSupportsLanguage("parakeet_ultra", language)) {
    return "parakeet_ultra";
  }
  return null;
}

/** Legacy fallbacks compatible with an explicit language, mirroring Rust. */
function legacyFallbackFor(language: string): Purpose[] {
  return LEGACY_ASR_FALLBACK.filter((purpose) =>
    asrModelSupportsLanguage(purpose, language),
  );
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
    (selection === "parakeet_tdt_v3" || selection === "parakeet_ultra") &&
    !asrModelSupportsLanguage(selection, transcriptionLanguage)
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
 * Whether the current selection may start: Auto needs its resolved engine or an
 * installed compatible legacy fallback; every other selection needs all of its
 * own required models; an unsupported language never starts.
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
 * only its resolved engine — never a legacy model — and lists nothing when an
 * installed legacy fallback already permits starting. Legacy selections list
 * nothing: installed models are never offered as new downloads.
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
        .filter(
          (purpose) => !isLocal(models, purpose) && !isLegacyPurpose(purpose),
        )
        .map((purpose) => modelForPurpose(purpose).id);
    case "unsupported":
      return [];
  }
}

/**
 * Legacy purposes a forced selection needs but that are not installed. The UI
 * explains these instead of offering a download.
 */
export function missingLegacyAsrPurposes(
  models: ModelStatus[],
  settings: Settings | null,
): Purpose[] {
  const requirement = asrRequirement(settings);
  if (requirement.kind !== "all") return [];
  return requirement.purposes.filter(
    (purpose) => isLegacyPurpose(purpose) && !isLocal(models, purpose),
  );
}

function displayName(purpose: Purpose): string {
  return modelForPurpose(purpose).display_name;
}

/**
 * Actionable text when the selection cannot start because no model in it
 * covers the chosen language. Empty when the language is supported.
 */
export function asrUnavailableMessage(settings: Settings | null): string {
  const requirement = asrRequirement(settings);
  if (requirement.kind !== "unsupported") return "";
  return `No transcription model in the selected choice covers ${requirement.language}. Choose a supported language or another transcription model.`;
}

/**
 * Explanation for a forced legacy selection whose model is not installed:
 * legacy models are never offered as downloads.
 */
export function asrLegacyMissingMessage(settings: Settings | null): string {
  const selection = readAsrModelSelection(settings);
  if (!isLegacySelection(selection)) return "";
  return `${displayName(selection)} is a legacy model and is not installed. Legacy models are never offered as downloads — choose another transcription model.`;
}

/**
 * Plain-language description of an opt-in selection: what it runs, what must be
 * downloaded, and what happens for an unsupported language. Empty for Auto.
 * Legacy selections explain that the model is installed-only.
 */
export function asrSelectionHelp(settings: Settings | null): string {
  const selection = readAsrModelSelection(settings);
  const language = readTranscriptionLanguage(settings);
  switch (selection) {
    case "auto":
      return "";
    case "parakeet_ultra":
      return `Always uses ${displayName(selection)} and never switches to another engine. Requires ${displayName(selection)} to be downloaded.`;
    case "parakeet_tdt_v3":
    case "qwen_06b":
    case "qwen_17b":
      return `${displayName(selection)} is a legacy model: it runs only when it is already installed on this machine, and it is never offered as a new download.`;
    case "cohere_nano":
    case "cohere_full":
      return `Always uses ${displayName(selection)} and never switches to another engine. Requires ${displayName(selection)} to be downloaded.`;
    case "routed_nano":
    case "routed_full": {
      const requirement = asrRequirement(settings);
      if (requirement.kind !== "all") return "";
      const cohere = routedCohereModel(selection);
      if (isAutoLanguage(language)) {
        const names = requirement.purposes.map(displayName).join(", ");
        return `Estimates the spoken language with ${displayName("voxlingua107")} from six-second windows, then routes speech between ${displayName(cohere)} and ${displayName("parakeet_ultra")}. Uncertain estimates do not force a language: the engine keeps decoding with automatic detection. Requires all of these downloaded: ${names}.`;
      }
      const [purpose] = requirement.purposes;
      return `Uses ${displayName(purpose)} for ${language}, set explicitly, so no language identification runs. Requires ${displayName(purpose)} to be downloaded.`;
    }
  }
}

/**
 * Whether the current selection can transcribe `language` at all, ignoring
 * availability. Used by the language picker to flag choices the selection does
 * not cover. Auto and routed selections are judged by their combined route
 * coverage (Cohere ∪ Parakeet Ultra); a forced legacy model is not flagged
 * (installed-only, no coverage promise surfaced here).
 */
export function asrSelectionCoversLanguage(
  settings: Settings | null,
  language: string,
): boolean {
  if (isAutoLanguage(language)) return true;
  const selection = readAsrModelSelection(settings);
  switch (selection) {
    case "auto":
      return (
        asrModelSupportsLanguage("cohere_nano", language) ||
        asrModelSupportsLanguage("parakeet_ultra", language)
      );
    case "routed_nano":
      return (
        asrModelSupportsLanguage("cohere_nano", language) ||
        asrModelSupportsLanguage("parakeet_ultra", language)
      );
    case "routed_full":
      return (
        asrModelSupportsLanguage("cohere_full", language) ||
        asrModelSupportsLanguage("parakeet_ultra", language)
      );
    case "parakeet_tdt_v3":
    case "qwen_06b":
    case "qwen_17b":
      return true;
    default:
      return asrModelSupportsLanguage(selection, language);
  }
}

/** Preserve all unrelated settings when changing the model selection. */
export function withAsrModelSelection(
  settings: Settings,
  selection: AsrModelSelection,
): Settings {
  return { ...settings, asr_model_selection: selection };
}