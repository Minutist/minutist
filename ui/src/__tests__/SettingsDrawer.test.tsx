/**
 * Settings-drawer tests.
 *
 * The capture / processing controls moved out of the top bar into a drawer.
 * These cover the drawer's own behaviour: open/closed gating, the controls it
 * surfaces, the transcription-model choices it offers (the new default route,
 * the routed partners and the installed-only legacy entries), and the dismissal
 * affordances (Done, Escape, scrim). The per-setting persistence is unchanged
 * and stays covered by the store-seam tests (Diarization / GpuAcceleration /
 * SystemAudio / TranscriptionLanguage / DevicePersistence) — the drawer routes
 * through those same seams.
 *
 * The lazy-wiring tests (describe "MCP pane lazy wiring") assert that the
 * drawer mounts McpSettingsPane via the Suspense/lazy path in every build,
 * and that the error boundary absorbs a render failure cleanly. The MCP pane
 * is no longer gated on VITE_CONNECTED (issue 0044, D15); SyncSettingsPane
 * stays gated, and VITE_CONNECTED is baked to "1" by vite.config.ts at
 * transform time, so the Sync gate's false branch cannot be exercised in the
 * vitest suite (that property is verified by the free-build grep in CI
 * instead).
 */
import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, act } from "@testing-library/react";
import { SettingsDrawer } from "../shell/SettingsDrawer";
import { useVoiceprintsStore } from "../state/voiceprints";
import { commands } from "../ipc/client";
import { useRecordingStore } from "../state/recording";
import { modelForPurpose } from "../state/model-catalogue";
import type { Settings } from "../ipc/bindings";

// ---------------------------------------------------------------------------
// IPC mocks — required by the lazy McpSettingsPane which calls getMcpServerInfo
// on mount via mcp-server-info.ts -> ipc/client.ts -> bindings.ts.
// These mocks are hoisted by vitest and apply to all tests in this file.
// The existing synchronous drawer tests are unaffected: they do not await any
// IPC call.
// ---------------------------------------------------------------------------
vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), Channel: vi.fn() }));
vi.mock("@tauri-apps/api/event", () => ({
  listen: vi.fn().mockResolvedValue(() => {}),
  once: vi.fn().mockResolvedValue(() => {}),
  emit: vi.fn().mockResolvedValue(undefined),
}));
vi.mock("@tauri-apps/api/webviewWindow", () => ({ WebviewWindow: vi.fn() }));
vi.mock("../ipc/client", () => ({
  commands: {
    getMcpServerInfo: vi.fn(async () => ({
      status: "ok",
      data: { url: "http://127.0.0.1:8765/mcp", token: "tok" },
    })),
    updateSettings: vi.fn(async () => ({ status: "ok", data: null })),
    getSettings: vi.fn(async () => ({ status: "ok", data: null })),
    // The lazy SyncSettingsPane calls account_status + sync_status on mount.
    accountStatus: vi.fn(async () => ({
      status: "ok",
      data: { status: "signed_out", account_id: null },
    })),
    syncStatus: vi.fn(async () => ({
      status: "ok",
      data: { kind: "idle" },
    })),
    // VoiceprintPane loads the saved identities on mount.
    listVoiceprints: vi.fn(async () => ({ status: "ok", data: [] })),
  },
  unwrap: <T,>(r: { status: string; data: T }) => {
    if (r.status !== "ok") throw new Error("err");
    return r.data;
  },
  ipcErrorMessage: (e: unknown) => String(e),
}));

const BASE_SETTINGS: Settings = {
  input_device_id: null,
  theme: "system",
  data_directory: null,
  start_hidden: false,
};

function seedStore(settings: Settings = BASE_SETTINGS) {
  act(() => {
    useRecordingStore.setState({
      settings,
      devices: [{ id: "mic-1", name: "Built-in Mic", is_default: true }],
      selectedDeviceId: null,
    });
  });
}

/** The transcription-model `<select>`'s option values, in display order. */
function modelOptionValues(): string[] {
  const select = screen.getByLabelText("Transcription model") as HTMLSelectElement;
  return Array.from(select.options).map((option) => option.value);
}

describe("SettingsDrawer", () => {
  beforeEach(() => seedStore());

  it("renders nothing when closed", () => {
    const { container } = render(
      <SettingsDrawer open={false} onClose={() => {}} onAbout={() => {}} />,
    );
    expect(container).toBeEmptyDOMElement();
  });

  it("surfaces the appearance + capture + processing controls when open", () => {
    render(<SettingsDrawer open onClose={() => {}} onAbout={() => {}} />);
    // Appearance: colour theme + writing-paper rules.
    expect(screen.getByLabelText("Colour theme")).toBeInTheDocument();
    expect(screen.getByText("Ruled writing paper")).toBeInTheDocument();
    // Capture + processing.
    expect(screen.getByLabelText("Input device")).toBeInTheDocument();
    expect(screen.getByLabelText("Transcription language")).toBeInTheDocument();
    // Live-test UX T5: the diarization toggle is relabelled "Identify speakers"
    // (the wire name `diarization_enabled` is unchanged).
    expect(screen.getByText("Identify speakers")).toBeInTheDocument();
    expect(screen.getByText("GPU acceleration")).toBeInTheDocument();
    expect(screen.getByLabelText("Transcription model")).toBeInTheDocument();
    expect(screen.getByText("Capture call / system audio")).toBeInTheDocument();
    expect(
      screen.getByText("Start recording immediately on a new meeting"),
    ).toBeInTheDocument();
    // Output language dropdown (Processing section).
    expect(screen.getByLabelText("Output language")).toBeInTheDocument();
  });

  it("reflects the persisted appearance defaults (system theme, ruled paper on)", () => {
    render(<SettingsDrawer open onClose={() => {}} onAbout={() => {}} />);
    // BASE_SETTINGS omits both fields → the schema defaults apply: theme falls
    // back to "system" and the writing-paper rules read as on.
    const theme = screen.getByLabelText("Colour theme") as HTMLSelectElement;
    expect(theme.value).toBe("system");
    const ruled = screen
      .getByText("Ruled writing paper")
      .closest("label")!
      .querySelector("input") as HTMLInputElement;
    expect(ruled.checked).toBe(true);
  });

  // -------------------------------------------------------------------------
  // Transcription-model choices
  // -------------------------------------------------------------------------

  it("offers Auto first and the new default route, with no legacy choice", () => {
    render(<SettingsDrawer open onClose={() => {}} onAbout={() => {}} />);

    const select = screen.getByLabelText(
      "Transcription model",
    ) as HTMLSelectElement;
    expect(select.value).toBe("auto");
    expect(modelOptionValues()).toEqual([
      "auto",
      "parakeet_ultra",
      "cohere_nano",
      "cohere_full",
      "routed_nano",
      "routed_full",
    ]);
    const labels = Array.from(select.options).map((option) => option.textContent);
    // Routing pairs a Cohere size with Parakeet Ultra.
    expect(labels).toContain("Routed: Nano + Parakeet Ultra");
    expect(labels).toContain("Routed: Full + Parakeet Ultra");
  });

  it("describes the Auto route from the catalogue", () => {
    render(<SettingsDrawer open onClose={() => {}} onAbout={() => {}} />);

    const hints = screen
      .getAllByText(/Auto uses/)
      .map((node) => node.textContent ?? "");
    expect(hints).toHaveLength(1);
    expect(hints[0]).toContain(modelForPurpose("cohere_nano").display_name);
    expect(hints[0]).toContain(modelForPurpose("parakeet_ultra").display_name);
    expect(hints[0]).toContain("Russian");
  });

  it("adds a legacy entry only for a selection that is already installed-only", () => {
    seedStore({
      ...BASE_SETTINGS,
      asr_model_selection: "parakeet_tdt_v3",
      transcription_language: "Arabic",
    } as Settings);

    render(<SettingsDrawer open onClose={() => {}} onAbout={() => {}} />);

    const select = screen.getByLabelText(
      "Transcription model",
    ) as HTMLSelectElement;
    // A historical selection stays selectable (its metadata and caches are
    // preserved) but is labelled as legacy, and it explains why there is no
    // download for it.
    expect(select.value).toBe("parakeet_tdt_v3");
    expect(modelOptionValues()).toContain("parakeet_tdt_v3");
    const legacy = Array.from(select.options).find(
      (option) => option.value === "parakeet_tdt_v3",
    )!;
    expect(legacy.textContent).toContain("(legacy)");
    expect(
      screen.getByText(/is a legacy model: it runs only when it is already installed on this machine/),
    ).toBeInTheDocument();
    expect(
      screen.getByText(/it is never offered as a new download/),
    ).toBeInTheDocument();
    // The language warning still applies on top of the legacy explanation.
    expect(screen.getAllByRole("alert").length).toBeGreaterThan(0);
  });

  it("warns when forced Parakeet does not support the selected language", () => {
    // v3 is European-only: Arabic is outside its bundled set, so the drawer
    // keeps the selection and warns instead of substituting another engine.
    seedStore({
      ...BASE_SETTINGS,
      asr_model_selection: "parakeet_tdt_v3",
      transcription_language: "Arabic",
    } as Settings);

    render(<SettingsDrawer open onClose={() => {}} onAbout={() => {}} />);

    expect(screen.getByLabelText("Transcription model")).toHaveValue(
      "parakeet_tdt_v3",
    );
    expect(
      screen.getByText(
        /This model does not support the selected language/,
      ),
    ).toBeInTheDocument();
  });

  it("warns when a routed selection has a language neither routed model covers", () => {
    seedStore({
      ...BASE_SETTINGS,
      asr_model_selection: "routed_nano",
      transcription_language: "Hindi",
    } as Settings);

    render(<SettingsDrawer open onClose={() => {}} onAbout={() => {}} />);

    // Hindi's Nemotron route failed its timing gates, so it is unavailable:
    // the drawer says so instead of substituting another engine.
    expect(
      screen.getByText(
        /No transcription model in the selected choice covers Hindi/,
      ),
    ).toBeInTheDocument();
  });

  it("explains a routed Auto-detect selection and names its three models", () => {
    seedStore({
      ...BASE_SETTINGS,
      asr_model_selection: "routed_full",
      transcription_language: "auto",
    } as Settings);

    render(<SettingsDrawer open onClose={() => {}} onAbout={() => {}} />);

    const help = screen.getByText(/Estimates the spoken language with/);
    expect(help.textContent).toContain(
      modelForPurpose("voxlingua107").display_name,
    );
    expect(help.textContent).toContain(
      modelForPurpose("cohere_full").display_name,
    );
    expect(help.textContent).toContain(
      modelForPurpose("parakeet_ultra").display_name,
    );
  });

  it("calls onClose on the Done button and on Escape", () => {
    const onClose = vi.fn();
    render(<SettingsDrawer open onClose={onClose} onAbout={() => {}} />);
    fireEvent.click(screen.getByRole("button", { name: "Close settings" }));
    expect(onClose).toHaveBeenCalledTimes(1);
    fireEvent.keyDown(document, { key: "Escape" });
    expect(onClose).toHaveBeenCalledTimes(2);
  });

  it("dismisses on a scrim click but not on a click inside the panel", () => {
    const onClose = vi.fn();
    const { container } = render(<SettingsDrawer open onClose={onClose} onAbout={() => {}} />);
    // Click inside the dialog panel — stopPropagation keeps it open.
    fireEvent.click(screen.getByRole("dialog"));
    expect(onClose).not.toHaveBeenCalled();
    // Click the scrim (the overlay root) — dismisses.
    fireEvent.click(container.firstChild as Element);
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});

describe("MCP pane lazy wiring", () => {
  beforeEach(() => seedStore());

  // The MCP pane is present in every build (issue 0044, D15 ungated it);
  // LazyMcpSettingsPane is a plain lazy component rendered inside
  // Suspense/McpPaneErrorBoundary. This test verifies that the Suspense
  // resolves and the pane appears in the DOM, catching a broken lazy wiring
  // before it reaches users.
  //
  // (The MCP pane has no gate left to exercise: issue 0044, D15 removed the
  // VITE_CONNECTED gating from it.)
  it("renders the MCP pane via the lazy path", async () => {
    render(<SettingsDrawer open onClose={() => {}} onAbout={() => {}} />);
    // The lazy chunk resolves asynchronously; findByText waits for it.
    await screen.findByText("Enable MCP server (loopback)");
  });

  // The Sync pane (which also carries account sign-in) stays gated on
  // VITE_CONNECTED; verify it resolves via the lazy path in
  // the connected build. The free-build absence is verified by the CI grep.
  it("renders the Sync pane via the lazy path in the connected build", async () => {
    render(<SettingsDrawer open onClose={() => {}} onAbout={() => {}} />);
    await screen.findByText("Sync");
  });
});

describe("Remember named speakers", () => {
  beforeEach(() => {
    vi.mocked(commands.updateSettings).mockClear();
    useVoiceprintsStore.setState({ identities: [], lastError: null });
    seedStore();
  });

  it("reflects and writes the setting, preserving other settings", async () => {
    render(<SettingsDrawer open onClose={() => {}} onAbout={() => {}} />);
    const checkbox = screen.getByRole("checkbox", {
      name: "Remember named speakers",
    });
    expect(checkbox).not.toBeChecked();

    await act(async () => {
      fireEvent.click(checkbox);
    });
    expect(commands.updateSettings).toHaveBeenLastCalledWith({
      ...BASE_SETTINGS,
      voiceprint_enrolment_enabled: true,
    });
    expect(checkbox).toBeChecked();
    expect(
      screen.getByRole("region", { name: "Speaker voiceprints" }),
    ).toBeInTheDocument();

    await act(async () => {
      fireEvent.click(checkbox);
    });
    expect(commands.updateSettings).toHaveBeenLastCalledWith({
      ...BASE_SETTINGS,
      voiceprint_enrolment_enabled: false,
    });
    expect(checkbox).not.toBeChecked();
  });

  it("hides the voiceprint pane when off with nothing saved", async () => {
    await act(async () => {
      render(<SettingsDrawer open onClose={() => {}} onAbout={() => {}} />);
    });
    expect(
      screen.queryByRole("region", { name: "Speaker voiceprints" }),
    ).not.toBeInTheDocument();
  });

  it("shows the voiceprint pane when off but identities are saved", async () => {
    vi.mocked(commands.listVoiceprints).mockResolvedValueOnce({
      status: "ok",
      data: [
        {
          identityId: "id-1",
          displayName: "Alice",
          modelId: "model",
          centroids: [],
        },
      ],
    });
    render(<SettingsDrawer open onClose={() => {}} onAbout={() => {}} />);

    expect(await screen.findByText("Alice")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Delete" })).toBeInTheDocument();
  });
});
