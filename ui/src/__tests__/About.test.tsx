/**
 * Phase 7 (S6) About-dialog tests.
 *
 * Covers the acceptance item "About dialog lists the bundled-model SPDX
 * licenses + NOTICE/attribution" plus the open/close affordance wired into the
 * main-window header. The IPC layer is mocked at the generated-bindings seam
 * (per `architecture/cross-cutting.md` — Automated-testing policy), mirroring
 * the onboarding tests.
 *
 * Model rows are derived from backend model-status entries in the models store.
 *
 * This is a default-suite test: no model, GPU, or microphone.
 */
import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, act } from "@testing-library/react";

// ---------------------------------------------------------------------------
// Tauri API mocks — declared before importing any module that pulls in
// `../ipc/bindings`.
// ---------------------------------------------------------------------------
vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), Channel: vi.fn() }));
vi.mock("@tauri-apps/api/event", () => ({
  listen: vi.fn().mockResolvedValue(() => {}),
  once: vi.fn().mockResolvedValue(() => {}),
  emit: vi.fn().mockResolvedValue(undefined),
}));
vi.mock("@tauri-apps/api/webviewWindow", () => ({ WebviewWindow: vi.fn() }));
vi.mock("@tauri-apps/api/app", () => ({
  getVersion: vi.fn().mockResolvedValue("1.2.3"),
}));

const noticesModule = vi.hoisted(() => ({ fail: false }));
vi.mock("../../../resources/third-party-notices.txt?raw", () => ({
  get default() {
    if (noticesModule.fail) throw new Error("chunk load failed");
    return "First notice line\nSecond notice line\n";
  },
}));

// The generated bindings: MainWindow mounts stores that read these at module
// load; provide a minimal commands surface (mirrors Onboarding.test).
vi.mock("../ipc/bindings", () => ({
  commands: {
    updateSettings: vi.fn(),
    getSettings: vi.fn(),
    listDevices: vi.fn().mockResolvedValue({ status: "ok", data: [] }),
    startRecording: vi.fn(),
    pauseRecording: vi.fn(),
    resumeRecording: vi.fn(),
    stopRecording: vi.fn(),
    getRecordingState: vi.fn(),
    listModels: vi.fn().mockResolvedValue({ status: "ok", data: [] }),
    ensureModel: vi.fn(),
  },
  events: {
    appEventPayload: { listen: vi.fn().mockResolvedValue(() => {}) },
  },
}));

vi.mock("../ipc/meetings", () => ({
  listMeetings: vi.fn().mockResolvedValue([]),
  openMeeting: vi.fn(),
  renameMeeting: vi.fn().mockResolvedValue(undefined),
  deleteMeeting: vi.fn().mockResolvedValue(undefined),
  reprocess: vi.fn().mockResolvedValue(undefined),
}));
vi.mock("../ipc/notes", () => ({
  saveNotes: vi.fn().mockResolvedValue(undefined),
  loadNotes: vi.fn().mockResolvedValue(null),
  applyNotesUpdate: vi.fn().mockResolvedValue(undefined),
  loadNotesYdoc: vi.fn().mockResolvedValue(null),
}));

import { About } from "../shell/About";
import { MainWindow } from "../shell/MainWindow";
import { useRecordingStore } from "../state/recording";
import { useModelsStore } from "../state/models";
import { useMeetingsStore } from "../state/meetings";
import { commands } from "../ipc/bindings";
import type { ModelStatus } from "../ipc/bindings";

const MANIFEST_MODELS: ModelStatus[] = [
  {
    id: "test-speech",
    kind: "asr",
    display_name: "Test speech model",
    status: { state: "available", local_dir: "/models/asr" },
    license: "apache-2.0",
  },
  {
    id: "test-summary",
    kind: "llm",
    display_name: "Test summary model",
    status: { state: "available", local_dir: "/models/llm" },
    license: "mit",
  },
];

function seedModels(models: ModelStatus[] = MANIFEST_MODELS) {
  act(() => {
    useModelsStore.setState({ models });
  });
}

function resetStores() {
  act(() => {
    useRecordingStore.setState({
      state: { kind: "idle" },
      transcript: [],
      settings: null,
      lastError: null,
    });
    useModelsStore.setState({
      models: [],
      isAsrModelReady: false,
      downloadInProgress: {},
    });
    useMeetingsStore.setState({
      meetings: [],
      loading: false,
      openMeetingId: null,
      openMeetingState: null,
      lastError: null,
    });
  });
}

beforeEach(() => {
  vi.clearAllMocks();
  resetStores();
});

// ---------------------------------------------------------------------------
// 1. Model licensing and application attribution.
// ---------------------------------------------------------------------------

describe("About dialog content (Phase 7 S6)", () => {
  it("lists the bundled models from the store with their SPDX licenses", () => {
    seedModels();
    render(<About onClose={() => {}} />);

    const dialog = screen.getByRole("dialog");

    expect(screen.getByText("Test speech model")).toBeInTheDocument();
    expect(screen.getByText("Test summary model")).toBeInTheDocument();
    const modelList = screen.getByRole("region", { name: "Bundled models" });
    expect(within(modelList, "Apache-2.0")).toHaveLength(1);
    expect(within(modelList, "MIT")).toHaveLength(1);

    // The NOTICE / attribution line is present.
    expect(
      screen.getByText(/licences and notices for the libraries and models/i),
    ).toBeInTheDocument();
  });

  it("shows the app name, version, and the major OSS attributions", async () => {
    render(<About onClose={() => {}} />);

    expect(
      screen.getByRole("heading", { name: "Minutist" }),
    ).toBeInTheDocument();
    expect(await screen.findByText("Version 1.2.3")).toBeInTheDocument();

    // Major OSS components.
    for (const name of ["Tauri", "llama.cpp", "transcribe.cpp", "ONNX Runtime", "Tiptap", "React"]) {
      expect(screen.getByText(name)).toBeInTheDocument();
    }
  });
});

describe("About licences and notices view", () => {
  async function openNotices(onClose: () => void) {
    render(<About onClose={onClose} />);
    await screen.findByText(/^Version /);
    fireEvent.click(
      screen.getByRole("button", { name: "View licences and notices" }),
    );
  }

  it("shows the shipped notices text with focus on Back", async () => {
    await openNotices(() => {});

    const text = await screen.findByRole("region", {
      name: "Licences and notices text",
    });
    expect(text.textContent).toBe("First notice line\nSecond notice line\n");
    expect(screen.getByRole("button", { name: "Back" })).toHaveFocus();
  });

  it.each([
    [
      "Back",
      () => fireEvent.click(screen.getByRole("button", { name: "Back" })),
    ],
    ["Escape", () => fireEvent.keyDown(document, { key: "Escape" })],
  ])("%s returns to About without closing", async (_, leave) => {
    const onClose = vi.fn();
    await openNotices(onClose);
    await screen.findByRole("region", { name: "Licences and notices text" });

    leave();

    expect(
      screen.getByRole("button", { name: "View licences and notices" }),
    ).toHaveFocus();
    expect(onClose).not.toHaveBeenCalled();

    fireEvent.keyDown(document, { key: "Escape" });
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("shows an error when the notices cannot be loaded", async () => {
    noticesModule.fail = true;
    try {
      await openNotices(() => {});
      expect(await screen.findByRole("alert")).toHaveTextContent(
        "Could not load the licences and notices.",
      );
    } finally {
      noticesModule.fail = false;
    }
  });
});

/** Count elements with exact text inside a container. */
function within(container: HTMLElement, text: string): HTMLElement[] {
  return Array.from(container.querySelectorAll("*")).filter(
    (el) =>
      el.children.length === 0 && el.textContent?.trim() === text,
  ) as HTMLElement[];
}

// ---------------------------------------------------------------------------
// 2. Open/close affordance from the main window.
// ---------------------------------------------------------------------------

describe("About affordance (Phase 7 S6)", () => {
  it("opening the About control shows the dialog; closing hides it", () => {
    // MainWindow fires refreshModels() on mount; return the manifest models so
    // the async refresh repopulates the store rather than clobbering the seed.
    vi.mocked(commands.listModels).mockResolvedValue({
      status: "ok",
      data: MANIFEST_MODELS,
    });
    seedModels();
    render(<MainWindow />);

    // Closed by default.
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();

    // Open via the Settings drawer's About affordance (the header About button
    // moved into the drawer footer to keep the masthead a single row).
    act(() =>
      fireEvent.click(screen.getByRole("button", { name: "Settings" })),
    );
    act(() =>
      fireEvent.click(
        screen.getByRole("button", { name: "About Minutist" }),
      ),
    );
    const dialog = screen.getByRole("dialog");
    expect(dialog).toBeInTheDocument();

    // Close via the Close button.
    act(() =>
      fireEvent.click(screen.getByRole("button", { name: "Close" })),
    );
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("clicking the dialog overlay (outside the sheet) closes it", async () => {
    const onClose = vi.fn();
    const { container } = render(<About onClose={onClose} />);
    await screen.findByText(/^Version /);

    const overlay = container.querySelector(".about-overlay") as HTMLElement;
    act(() => fireEvent.click(overlay));
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("clicking inside the sheet does not close the dialog", async () => {
    const onClose = vi.fn();
    render(<About onClose={onClose} />);
    await screen.findByText(/^Version /);

    act(() => fireEvent.click(screen.getByRole("dialog")));
    expect(onClose).not.toHaveBeenCalled();
  });
});
