import { describe, it, expect, vi, beforeEach } from "vitest";
import { act } from "@testing-library/react";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), Channel: vi.fn() }));
vi.mock("@tauri-apps/api/event", () => ({
  listen: vi.fn().mockResolvedValue(() => {}),
  once: vi.fn().mockResolvedValue(() => {}),
  emit: vi.fn().mockResolvedValue(undefined),
}));
vi.mock("@tauri-apps/api/webviewWindow", () => ({ WebviewWindow: vi.fn() }));
vi.mock("../ipc/bindings", () => {
  const updateSettings = vi.fn();
  const getSettings = vi.fn();
  return {
    commands: {
      updateSettings,
      getSettings,
      listDevices: vi.fn(),
      startRecording: vi.fn(),
      pauseRecording: vi.fn(),
      resumeRecording: vi.fn(),
      stopRecording: vi.fn(),
      getRecordingState: vi.fn(),
      listModels: vi.fn(),
      ensureModel: vi.fn(),
    },
    events: {},
  };
});

import { useRecordingStore } from "../state/recording";
import { commands } from "../ipc/bindings";
import {
  asrModelSupportsLanguage,
  asrLegacyMissingMessage,
  asrRequirement,
  asrSelectionHelp,
  asrUnavailableMessage,
  forcedCohereNeedsWarning,
  forcedParakeetNeedsWarning,
  hasAvailableAsrModel,
  isLegacyPurpose,
  isLegacySelection,
  missingAsrModelIds,
  missingLegacyAsrPurposes,
  readAsrModelSelection,
  withAsrModelSelection,
} from "../state/asr-model-selection-settings";
import { modelForPurpose } from "../state/model-catalogue";
import type { ModelStatus, Settings } from "../ipc/bindings";

const okVoid = Promise.resolve({ status: "ok" as const, data: null });
const okSettings = (settings: Settings) =>
  Promise.resolve({ status: "ok" as const, data: settings });
const BASE_SETTINGS: Settings = {
  input_device_id: null,
  theme: "system",
  data_directory: null,
  start_hidden: false,
};

/** Settings carrying an explicit selection and (optionally) a language hint. */
function settingsFor(
  selection: Settings["asr_model_selection"],
  language?: string,
): Settings {
  return {
    ...BASE_SETTINGS,
    asr_model_selection: selection,
    ...(language === undefined ? {} : { transcription_language: language }),
  } as Settings;
}

/** An installed (available) model status for one catalogue purpose. */
function installed(purpose: Parameters<typeof modelForPurpose>[0]): ModelStatus {
  const entry = modelForPurpose(purpose);
  return {
    id: entry.id,
    kind: "asr",
    display_name: entry.display_name,
    status: { state: "available", local_dir: `/models/${entry.id}` },
    license: entry.license,
  };
}

function resetStore() {
  act(() => {
    useRecordingStore.setState({
      state: { kind: "idle" },
      transcript: [],
      settings: null,
      lastError: null,
    });
  });
}

describe("ASR model selection", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    resetStore();
  });

  it("defaults missing and unloaded settings to Auto", () => {
    expect(readAsrModelSelection(null)).toBe("auto");
    expect(readAsrModelSelection(BASE_SETTINGS)).toBe("auto");
  });

  it("defaults a snapshot written before the language field to English", () => {
    // The schema default keeps an older store on the default route rather than
    // treating the absent field as an unknown language.
    expect(asrRequirement(BASE_SETTINGS)).toEqual({
      kind: "any",
      purposes: ["cohere_nano", "parakeet_tdt_v3", "qwen_06b", "qwen_17b"],
    });
  });

  it("persists an explicit model without changing GPU placement", async () => {
    act(() => {
      useRecordingStore.setState({ settings: BASE_SETTINGS });
    });
    vi.mocked(commands.updateSettings).mockReturnValueOnce(okVoid);

    await useRecordingStore.getState().setAsrModelSelection("parakeet_ultra");

    expect(commands.updateSettings).toHaveBeenCalledWith({
      ...BASE_SETTINGS,
      asr_model_selection: "parakeet_ultra",
    });
    expect(readAsrModelSelection(useRecordingStore.getState().settings)).toBe(
      "parakeet_ultra",
    );
  });

  it("round-trips a selected model through a fresh settings load", async () => {
    act(() => {
      useRecordingStore.setState({
        settings: withAsrModelSelection(BASE_SETTINGS, "parakeet_ultra"),
      });
    });
    vi.mocked(commands.updateSettings).mockReturnValueOnce(okVoid);

    await useRecordingStore.getState().setAsrModelSelection("cohere_full");

    vi.mocked(commands.getSettings).mockReturnValueOnce(
      okSettings(withAsrModelSelection(BASE_SETTINGS, "cohere_full") as Settings),
    );
    await useRecordingStore.getState().refreshSettings();
    expect(readAsrModelSelection(useRecordingStore.getState().settings)).toBe(
      "cohere_full",
    );
  });

  it("skips the IPC write until settings have loaded", async () => {
    await useRecordingStore.getState().setAsrModelSelection("parakeet_ultra");

    expect(commands.updateSettings).not.toHaveBeenCalled();
  });

  // -------------------------------------------------------------------------
  // Forced selections: one engine, no substitution
  // -------------------------------------------------------------------------

  it("forces Parakeet Ultra with no fallback, requiring only that model", () => {
    expect(asrRequirement(settingsFor("parakeet_ultra", "English"))).toEqual({
      kind: "all",
      purposes: ["parakeet_ultra"],
    });
    // A forced engine never switches to another engine.
    expect(asrRequirement(settingsFor("parakeet_ultra", "Russian"))).toEqual({
      kind: "all",
      purposes: ["parakeet_ultra"],
    });
  });

  it("forces Cohere with no fallback, requiring only that model", () => {
    expect(asrRequirement(settingsFor("cohere_full", "English"))).toEqual({
      kind: "all",
      purposes: ["cohere_full"],
    });
    expect(asrRequirement(settingsFor("cohere_nano", "Japanese"))).toEqual({
      kind: "all",
      purposes: ["cohere_nano"],
    });
  });

  it("rejects a forced model whose bundled set excludes the language", () => {
    // No silent substitution: the selection is reported unsupported and the
    // message names the language rather than offering a download.
    expect(asrRequirement(settingsFor("parakeet_ultra", "Arabic"))).toEqual({
      kind: "unsupported",
      language: "Arabic",
    });
    expect(asrRequirement(settingsFor("cohere_nano", "Russian"))).toEqual({
      kind: "unsupported",
      language: "Russian",
    });
    expect(asrRequirement(settingsFor("parakeet_tdt_v3", "Japanese"))).toEqual({
      kind: "unsupported",
      language: "Japanese",
    });
    expect(asrUnavailableMessage(settingsFor("parakeet_ultra", "Arabic"))).toContain(
      "Arabic",
    );
    expect(hasAvailableAsrModel([], settingsFor("cohere_nano", "Russian"))).toBe(
      false,
    );
    expect(missingAsrModelIds([], settingsFor("cohere_nano", "Russian"))).toEqual(
      [],
    );
  });

  it("forces a legacy selection on its own engine when installed", () => {
    // The Qwen tiers cover Arabic; Parakeet v3 is European-only.
    for (const selection of ["qwen_06b", "qwen_17b"] as const) {
      expect(asrRequirement(settingsFor(selection, "Arabic"))).toEqual({
        kind: "all",
        purposes: [selection],
      });
    }
    // A legacy model still rejects a language its bundled set excludes.
    for (const [selection, language] of [
      ["parakeet_tdt_v3", "Japanese"],
      ["parakeet_tdt_v3", "Arabic"],
    ] as const) {
      expect(asrRequirement(settingsFor(selection, language))).toEqual({
        kind: "unsupported",
        language,
      });
    }
  });

  // -------------------------------------------------------------------------
  // Auto: language-first, Nano default, Ultra for its own languages
  // -------------------------------------------------------------------------

  it("keeps Auto on Cohere Nano for auto-detect, blank and Cohere languages", () => {
    const expected = {
      kind: "any" as const,
      purposes: ["cohere_nano", "parakeet_tdt_v3", "qwen_06b", "qwen_17b"],
    };
    // The sentinel in each of its forms keeps the whole installed-only list.
    expect(asrRequirement(settingsFor("auto", "auto"))).toEqual(expected);
    expect(asrRequirement(settingsFor("auto", ""))).toEqual(expected);
    // A language Cohere covers filters the legacy fallback to the models that
    // cover it too: Parakeet v3 is European-only, so Japanese drops it.
    expect(asrRequirement(settingsFor("auto", "Japanese"))).toEqual({
      kind: "any",
      purposes: ["cohere_nano", "qwen_06b", "qwen_17b"],
    });
  });

  it("routes Auto to Parakeet Ultra for explicit languages only Ultra covers", () => {
    expect(asrRequirement(settingsFor("auto", "Russian"))).toEqual({
      kind: "any",
      purposes: ["parakeet_ultra", "parakeet_tdt_v3", "qwen_06b", "qwen_17b"],
    });
    // Another Ultra-only language resolves the same way. Legacy v3 covers
    // Ukrainian and Bulgarian (its European set), so it stays a compatible
    // fallback; the Qwen tiers do not cover them and are filtered out.
    expect(asrRequirement(settingsFor("auto", "Ukrainian"))).toEqual({
      kind: "any",
      purposes: ["parakeet_ultra", "parakeet_tdt_v3"],
    });
    expect(asrRequirement(settingsFor("auto", "Bulgarian"))).toEqual({
      kind: "any",
      purposes: ["parakeet_ultra", "parakeet_tdt_v3"],
    });
  });

  it("marks an explicit language no route covers unsupported, never a substitute", () => {
    // A language Qwen's retirement dropped (Thai), one of Nemotron's three held
    // out after its timing gates failed (Hindi), and an unknown language. None
    // is substituted, and no legacy purpose becomes the resolved engine.
    for (const language of ["Thai", "Hindi", "Klingon"]) {
      expect(asrRequirement(settingsFor("auto", language))).toEqual({
        kind: "unsupported",
        language,
      });
      expect(hasAvailableAsrModel([], settingsFor("auto", language))).toBe(false);
      expect(missingAsrModelIds([], settingsFor("auto", language))).toEqual([]);
      expect(asrModelSupportsLanguage("parakeet_ultra", language)).toBe(false);
      expect(asrModelSupportsLanguage("cohere_nano", language)).toBe(false);
      // The unavailable state is explained, never substituted.
      expect(asrUnavailableMessage(settingsFor("auto", language))).toContain(
        language,
      );
    }
    // Auto-detect itself is identification, not an unsupported language.
    expect(asrRequirement(settingsFor("auto", "auto")).kind).toBe("any");
    expect(asrUnavailableMessage(settingsFor("auto", "auto"))).toBe("");
  });

  it("treats the auto sentinel as identification, never as a covered language", () => {
    expect(asrModelSupportsLanguage("cohere_nano", "auto")).toBe(false);
    expect(asrModelSupportsLanguage("parakeet_ultra", "AUTO")).toBe(false);
    expect(asrModelSupportsLanguage("parakeet_ultra", "")).toBe(false);
    // A model with no language list supports nothing (fail closed).
    expect(asrModelSupportsLanguage("voxlingua107", "English")).toBe(false);
  });

  it("accepts an ISO code as well as a display name", () => {
    expect(asrModelSupportsLanguage("parakeet_ultra", "ru")).toBe(true);
    expect(asrModelSupportsLanguage("cohere_nano", "fr")).toBe(true);
    expect(asrRequirement(settingsFor("auto", "ru"))).toEqual({
      kind: "any",
      purposes: ["parakeet_ultra", "parakeet_tdt_v3", "qwen_06b", "qwen_17b"],
    });
  });

  // -------------------------------------------------------------------------
  // Routed: Cohere paired with Parakeet Ultra, never Qwen
  // -------------------------------------------------------------------------

  it("routes an explicit language to Cohere first, then Parakeet Ultra", () => {
    expect(asrRequirement(settingsFor("routed_nano", "English"))).toEqual({
      kind: "all",
      purposes: ["cohere_nano"],
    });
    // Russian: Cohere does not cover it, Ultra does.
    expect(asrRequirement(settingsFor("routed_nano", "Russian"))).toEqual({
      kind: "all",
      purposes: ["parakeet_ultra"],
    });
    expect(asrRequirement(settingsFor("routed_full", "ru"))).toEqual({
      kind: "all",
      purposes: ["parakeet_ultra"],
    });
  });

  it("never routes a routed selection to Qwen, however the language fails", () => {
    for (const selection of ["routed_nano", "routed_full"] as const) {
      // A language neither routed model covers (Nemotron's held-out Hindi).
      expect(asrRequirement(settingsFor(selection, "Hindi"))).toEqual({
        kind: "unsupported",
        language: "Hindi",
      });
      // A language Qwen used to cover: still unsupported, never substituted.
      expect(asrRequirement(settingsFor(selection, "Thai"))).toEqual({
        kind: "unsupported",
        language: "Thai",
      });
      // Every resolved routed purpose stays off the legacy models.
      for (const language of ["English", "Russian"]) {
        const requirement = asrRequirement(settingsFor(selection, language));
        if (requirement.kind === "all") {
          expect(requirement.purposes).not.toContain("qwen_06b");
          expect(requirement.purposes).not.toContain("qwen_17b");
          expect(requirement.purposes).not.toContain("parakeet_tdt_v3");
        }
      }
    }
  });

  it("routed Auto-detect requires Cohere, Parakeet Ultra and VoxLingua together", () => {
    expect(asrRequirement(settingsFor("routed_full", "auto"))).toEqual({
      kind: "all",
      purposes: ["cohere_full", "parakeet_ultra", "voxlingua107"],
    });
    expect(asrRequirement(settingsFor("routed_nano", ""))).toEqual({
      kind: "all",
      purposes: ["cohere_nano", "parakeet_ultra", "voxlingua107"],
    });
  });

  // -------------------------------------------------------------------------
  // Legacy purposes: installed-only, never new downloads
  // -------------------------------------------------------------------------

  it("marks v3 and both Qwen sizes legacy, and nothing else", () => {
    expect(isLegacyPurpose("parakeet_tdt_v3")).toBe(true);
    expect(isLegacyPurpose("qwen_06b")).toBe(true);
    expect(isLegacyPurpose("qwen_17b")).toBe(true);
    expect(isLegacyPurpose("parakeet_ultra")).toBe(false);
    expect(isLegacyPurpose("cohere_nano")).toBe(false);
    expect(isLegacyPurpose("cohere_full")).toBe(false);
    expect(isLegacyPurpose("voxlingua107")).toBe(false);

    expect(isLegacySelection("qwen_17b")).toBe(true);
    expect(isLegacySelection("parakeet_ultra")).toBe(false);
    expect(isLegacySelection("auto")).toBe(false);
    expect(isLegacySelection("routed_nano")).toBe(false);
  });


  it("starts a legacy selection once the installed model is present", () => {
    const settings = settingsFor("parakeet_tdt_v3", "English");
    expect(hasAvailableAsrModel([installed("parakeet_tdt_v3")], settings)).toBe(
      true,
    );
    expect(missingAsrModelIds([installed("parakeet_tdt_v3")], settings)).toEqual(
      [],
    );
    expect(missingLegacyAsrPurposes([installed("parakeet_tdt_v3")], settings)).toEqual(
      [],
    );
  });

  // -------------------------------------------------------------------------
  // Availability: Auto's installed compatible fallback
  // -------------------------------------------------------------------------

  it("offers the resolved download for a missing non-legacy model", () => {
    const settings = settingsFor("parakeet_ultra", "English");
    expect(hasAvailableAsrModel([], settings)).toBe(false);
    expect(missingAsrModelIds([], settings)).toEqual([
      modelForPurpose("parakeet_ultra").id,
    ]);
    expect(missingLegacyAsrPurposes([], settings)).toEqual([]);
    expect(hasAvailableAsrModel([installed("parakeet_ultra")], settings)).toBe(
      true,
    );
  });

  it("lets an installed legacy model stand in for Auto's missing engine", () => {
    // Auto for a Cohere language resolves to Cohere Nano; a machine that
    // already has a compatible legacy model may still start, because legacy
    // models are installed-only and are never re-downloaded.
    const settings = settingsFor("auto", "Japanese");
    expect(hasAvailableAsrModel([], settings)).toBe(false);
    expect(missingAsrModelIds([], settings)).toEqual([
      modelForPurpose("cohere_nano").id,
    ]);
    for (const fallback of ["qwen_06b", "qwen_17b"] as const) {
      expect(
        hasAvailableAsrModel([installed(fallback)], settings),
      ).toBe(true);
      // Once one stands in, nothing is offered for download.
      expect(missingAsrModelIds([installed(fallback)], settings)).toEqual([]);
      expect(missingLegacyAsrPurposes([installed(fallback)], settings)).toEqual(
        [],
      );
    }
  });

  it("filters the legacy fallback list to languages the model covers", () => {
    // Parakeet v3 is European-only: for Japanese it is not a compatible
    // fallback, so it never appears in the Auto requirement.
    const japanese = asrRequirement(settingsFor("auto", "Japanese"));
    expect(japanese).toEqual({
      kind: "any",
      purposes: ["cohere_nano", "qwen_06b", "qwen_17b"],
    });
    // A European language keeps v3 as a compatible fallback.
    const english = asrRequirement(settingsFor("auto", "English"));
    expect(english).toEqual({
      kind: "any",
      purposes: ["cohere_nano", "parakeet_tdt_v3", "qwen_06b", "qwen_17b"],
    });
    // Auto-detect keeps the whole installed-only list: nothing is known about
    // the spoken language yet, so nothing is filtered out.
    const auto = asrRequirement(settingsFor("auto", "auto"));
    expect(auto).toEqual({
      kind: "any",
      purposes: ["cohere_nano", "parakeet_tdt_v3", "qwen_06b", "qwen_17b"],
    });
  });

  it("never starts an unsupported routed language, whatever is installed", () => {
    const settings = settingsFor("routed_nano", "Hindi");
    expect(
      hasAvailableAsrModel(
        [
          installed("cohere_nano"),
          installed("parakeet_ultra"),
          installed("voxlingua107"),
        ],
        settings,
      ),
    ).toBe(false);
    expect(missingAsrModelIds([], settings)).toEqual([]);
  });

  it("requires every routed Auto model before starting", () => {
    const settings = settingsFor("routed_nano", "auto");
    expect(hasAvailableAsrModel([installed("cohere_nano")], settings)).toBe(
      false,
    );
    expect(
      hasAvailableAsrModel(
        [installed("cohere_nano"), installed("voxlingua107")],
        settings,
      ),
    ).toBe(false);
    expect(missingAsrModelIds([installed("cohere_nano")], settings)).toEqual([
      modelForPurpose("parakeet_ultra").id,
      modelForPurpose("voxlingua107").id,
    ]);
    expect(
      hasAvailableAsrModel(
        [
          installed("cohere_nano"),
          installed("parakeet_ultra"),
          installed("voxlingua107"),
        ],
        settings,
      ),
    ).toBe(true);
  });

  // -------------------------------------------------------------------------
  // Warnings and copy
  // -------------------------------------------------------------------------

  it("warns only for a forced Parakeet outside its supported language set", () => {
    expect(forcedParakeetNeedsWarning("parakeet_tdt_v3", "Arabic")).toBe(true);
    expect(forcedParakeetNeedsWarning("parakeet_tdt_v3", "English")).toBe(false);
    expect(forcedParakeetNeedsWarning("parakeet_ultra", "Arabic")).toBe(true);
    expect(forcedParakeetNeedsWarning("parakeet_ultra", "English")).toBe(false);
    expect(forcedParakeetNeedsWarning("qwen_06b", "Arabic")).toBe(false);
  });

  it("warns only for a forced Cohere outside its supported language set", () => {
    expect(forcedCohereNeedsWarning("cohere_nano", "Klingon")).toBe(true);
    expect(forcedCohereNeedsWarning("cohere_nano", "English")).toBe(false);
    expect(forcedCohereNeedsWarning("qwen_06b", "Klingon")).toBe(false);
  });

  it("describes each opt-in selection without naming a retired model", () => {
    expect(asrSelectionHelp(settingsFor("auto", "English"))).toBe("");
    expect(asrSelectionHelp(settingsFor("parakeet_ultra", "English"))).toContain(
      modelForPurpose("parakeet_ultra").display_name,
    );
    expect(asrSelectionHelp(settingsFor("qwen_17b", "Arabic"))).toContain(
      "legacy",
    );
    expect(asrSelectionHelp(settingsFor("routed_nano", "auto"))).toContain(
      modelForPurpose("parakeet_ultra").display_name,
    );
    expect(asrSelectionHelp(settingsFor("routed_nano", "auto"))).not.toContain(
      "Qwen",
    );
    // An unsupported routed language is explained by the unavailable message;
    // the selection help defers to it.
    expect(asrUnavailableMessage(settingsFor("routed_full", "Hindi"))).toContain(
      "Hindi",
    );
    expect(asrSelectionHelp(settingsFor("routed_nano", "Russian"))).toContain(
      modelForPurpose("parakeet_ultra").display_name,
    );
  });
});
