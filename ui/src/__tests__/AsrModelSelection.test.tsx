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
  forcedParakeetNeedsWarning,
  readAsrModelSelection,
  withAsrModelSelection,
} from "../state/asr-model-selection-settings";
import type { Settings } from "../ipc/bindings";

const okVoid = Promise.resolve({ status: "ok" as const, data: null });
const okSettings = (settings: Settings) =>
  Promise.resolve({ status: "ok" as const, data: settings });
const BASE_SETTINGS: Settings = {
  input_device_id: null,
  theme: "system",
  data_directory: null,
  start_hidden: false,
};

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

  it("persists an explicit model without changing GPU placement", async () => {
    act(() => {
      useRecordingStore.setState({ settings: BASE_SETTINGS });
    });
    vi.mocked(commands.updateSettings).mockReturnValueOnce(okVoid);

    await useRecordingStore.getState().setAsrModelSelection("qwen_17b");

    expect(commands.updateSettings).toHaveBeenCalledWith({
      ...BASE_SETTINGS,
      asr_model_selection: "qwen_17b",
    });
    expect(readAsrModelSelection(useRecordingStore.getState().settings)).toBe(
      "qwen_17b",
    );
  });

  it("round-trips a selected model through a fresh settings load", async () => {
    act(() => {
      useRecordingStore.setState({
        settings: withAsrModelSelection(BASE_SETTINGS, "qwen_06b"),
      });
    });
    vi.mocked(commands.updateSettings).mockReturnValueOnce(okVoid);

    await useRecordingStore.getState().setAsrModelSelection("qwen_17b");

    vi.mocked(commands.getSettings).mockReturnValueOnce(
      okSettings(withAsrModelSelection(BASE_SETTINGS, "qwen_17b") as Settings),
    );
    await useRecordingStore.getState().refreshSettings();
    expect(readAsrModelSelection(useRecordingStore.getState().settings)).toBe(
      "qwen_17b",
    );
  });

  it("warns only for forced Parakeet outside its supported language set", () => {
    expect(forcedParakeetNeedsWarning("parakeet_tdt_v3", "Arabic")).toBe(
      true,
    );
    expect(forcedParakeetNeedsWarning("parakeet_tdt_v3", "English")).toBe(
      false,
    );
    expect(forcedParakeetNeedsWarning("qwen_06b", "Arabic")).toBe(false);
  });

  it("skips the IPC write until settings have loaded", async () => {
    await useRecordingStore.getState().setAsrModelSelection("qwen_06b");

    expect(commands.updateSettings).not.toHaveBeenCalled();
  });
});
