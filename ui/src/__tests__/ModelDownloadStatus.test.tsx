/**
 * Unit tests for ModelDownloadStatus.
 *
 * The surface is derived from the current ASR selection: one download card per
 * model the selection still needs, nothing for a model that is already local,
 * an actionable message instead of a download for an unsupported routed
 * language, and no download at all for a legacy (installed-only) model.
 *
 * Verifies the Download Model button when the selected model is missing, the
 * progress bar when a download is in progress, and the hidden state when the
 * selection is satisfied.
 */
import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { act } from "react";

// ---------------------------------------------------------------------------
// Tauri API mocks
// ---------------------------------------------------------------------------
vi.mock("@tauri-apps/api/core", () => ({
  invoke: vi.fn(),
  Channel: vi.fn(),
}));
vi.mock("@tauri-apps/api/event", () => ({
  listen: vi.fn().mockResolvedValue(() => {}),
  once: vi.fn().mockResolvedValue(() => {}),
  emit: vi.fn().mockResolvedValue(undefined),
}));
vi.mock("@tauri-apps/api/webviewWindow", () => ({
  WebviewWindow: vi.fn(),
}));

import { ModelDownloadStatus } from "../shell/ModelDownloadStatus";
import { useModelsStore } from "../state/models";
import { modelForPurpose } from "../state/model-catalogue";
import type { ModelStatus, Settings } from "../ipc/bindings";

const NANO_ID = modelForPurpose("cohere_nano").id;
const ULTRA_ID = modelForPurpose("parakeet_ultra").id;
const VOX_ID = modelForPurpose("voxlingua107").id;

function modelStatus(
  purpose: Parameters<typeof modelForPurpose>[0],
  status: ModelStatus["status"],
): ModelStatus {
  const entry = modelForPurpose(purpose);
  return {
    id: entry.id,
    kind: "asr",
    display_name: entry.display_name,
    status,
    license: entry.license,
  };
}

const missing = (purpose: Parameters<typeof modelForPurpose>[0]): ModelStatus =>
  modelStatus(purpose, { state: "missing", bytes_present: 0, bytes_total: 1000000 });

const downloading = (
  purpose: Parameters<typeof modelForPurpose>[0],
  bytes_done: number,
): ModelStatus =>
  modelStatus(purpose, { state: "downloading", bytes_done, bytes_total: 1000000 });

const local = (purpose: Parameters<typeof modelForPurpose>[0]): ModelStatus =>
  modelStatus(purpose, { state: "available", local_dir: `/models/${purpose}` });

function settingsFor(
  selection: Settings["asr_model_selection"],
  language?: string,
): Settings {
  return {
    asr_model_selection: selection,
    ...(language === undefined ? {} : { transcription_language: language }),
  } as Settings;
}

describe("ModelDownloadStatus", () => {
  beforeEach(() => {
    act(() => {
      useModelsStore.setState({
        models: [],
        isAsrModelReady: false,
        downloadInProgress: {},
        downloadErrors: {},
      });
    });
  });

  it("shows the Download Model button for the default first-run model", () => {
    // No settings snapshot yet and nothing installed: the first-run prompt
    // offers the default route's resolved engine (Cohere Nano), and that is the
    // only model offered.
    act(() => {
      useModelsStore.setState({
        models: [],
        isAsrModelReady: false,
        downloadInProgress: {},
      });
    });

    render(<ModelDownloadStatus />);

    expect(
      screen.getByRole("button", { name: "Download" }),
    ).toBeInTheDocument();
    expect(screen.getAllByRole("region")).toHaveLength(1);
    expect(screen.getByRole("region")).toHaveAccessibleName("Model Speech (Cohere)");
    expect(screen.queryByRole("progressbar")).not.toBeInTheDocument();
  });

  it("hides the first-run prompt once any ASR model is ready", () => {
    act(() => {
      useModelsStore.setState({
        models: [local("cohere_nano")],
        isAsrModelReady: true,
        downloadInProgress: {},
      });
    });

    const { container } = render(<ModelDownloadStatus />);
    expect(container).toBeEmptyDOMElement();
  });

  it("offers only the routed partner models for a routed Auto selection", () => {
    act(() => {
      useModelsStore.setState({
        models: [missing("cohere_nano"), missing("parakeet_ultra")],
        isAsrModelReady: false,
        downloadInProgress: {},
      });
    });

    render(<ModelDownloadStatus settings={settingsFor("routed_nano", "auto")} />);

    const regions = screen.getAllByRole("region").map((r) =>
      r.getAttribute("aria-label"),
    );
    expect(regions).toEqual([
      "Model Speech (Cohere)",
      "Model Speech (Parakeet Ultra)",
      "Model Language identification",
    ]);
    expect(
      screen.getAllByRole("button", { name: "Download" }),
    ).toHaveLength(3);
  });

  it("drops a routed model from the download list once it is local", () => {
    act(() => {
      useModelsStore.setState({
        models: [local("cohere_full"), missing("parakeet_ultra"), missing("voxlingua107")],
        isAsrModelReady: false,
        downloadInProgress: {},
      });
    });

    render(<ModelDownloadStatus settings={settingsFor("routed_full", "auto")} />);

    const regions = screen.getAllByRole("region").map((r) =>
      r.getAttribute("aria-label"),
    );
    expect(regions).toEqual([
      "Model Speech (Parakeet Ultra)",
      "Model Language identification",
    ]);
  });

  it("shows a progress bar when a download is in progress (via downloadInProgress)", () => {
    act(() => {
      useModelsStore.setState({
        models: [downloading("cohere_nano", 250000)],
        isAsrModelReady: false,
        downloadInProgress: {
          [NANO_ID]: { bytes_done: 250000, bytes_total: 1000000 },
        },
      });
    });

    render(<ModelDownloadStatus />);

    expect(screen.getByRole("progressbar")).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: "Download" }),
    ).not.toBeInTheDocument();
  });

  it("shows a progress bar when model status is downloading (no downloadInProgress entry)", () => {
    act(() => {
      useModelsStore.setState({
        models: [downloading("cohere_nano", 100000)],
        isAsrModelReady: false,
        downloadInProgress: {},
      });
    });

    render(<ModelDownloadStatus />);

    expect(screen.getByRole("progressbar")).toBeInTheDocument();
  });

  it("renders nothing when the selection is already satisfied", () => {
    act(() => {
      useModelsStore.setState({
        models: [local("cohere_nano")],
        isAsrModelReady: true,
        downloadInProgress: {},
      });
    });

    const { container } = render(<ModelDownloadStatus />);
    expect(container).toBeEmptyDOMElement();
  });

  it("shows the failure reason and a Retry button when a download errored", () => {
    act(() => {
      useModelsStore.setState({
        models: [missing("cohere_nano")],
        isAsrModelReady: false,
        downloadInProgress: {},
        downloadErrors: {
          [NANO_ID]: "Model download failed: sha256 mismatch for b.gguf",
        },
      });
    });

    render(<ModelDownloadStatus />);

    expect(screen.getByRole("alert")).toHaveTextContent("sha256 mismatch");
    expect(
      screen.getByRole("button", { name: "Retry Download" }),
    ).toBeInTheDocument();
    // No frozen progress bar while in the errored state.
    expect(screen.queryByRole("progressbar")).not.toBeInTheDocument();
  });

  it("keeps the selected model download visible when another ASR model is available", () => {
    const ensureModel = vi
      .spyOn(useModelsStore.getState(), "ensureModel")
      .mockResolvedValue(undefined);
    act(() => {
      useModelsStore.setState({
        models: [local("cohere_nano")],
        isAsrModelReady: true,
        downloadInProgress: {},
      });
    });

    render(<ModelDownloadStatus settings={settingsFor("parakeet_ultra", "English")} />);

    expect(
      screen.getByRole("button", { name: "Download" }),
    ).toBeInTheDocument();
    act(() => fireEvent.click(screen.getByRole("button", { name: "Download" })));
    expect(ensureModel).toHaveBeenCalledWith(ULTRA_ID);
    ensureModel.mockRestore();
  });

  it("explains instead of offering a download for a missing legacy model", () => {
    // v3 and the Qwen sizes are installed-only: the UI explains them instead of
    // offering a download that the catalogue would never serve.
    act(() => {
      useModelsStore.setState({
        models: [],
        isAsrModelReady: false,
        downloadInProgress: {},
      });
    });

    render(<ModelDownloadStatus settings={settingsFor("qwen_17b", "Arabic")} />);

    expect(screen.getByRole("alert")).toHaveTextContent("legacy model");
    expect(screen.getByRole("alert")).toHaveTextContent("never offered as downloads");
    expect(
      screen.queryByRole("button", { name: "Download" }),
    ).not.toBeInTheDocument();
    expect(screen.queryByRole("region")).not.toBeInTheDocument();
  });

  it("renders nothing for a legacy selection that is installed", () => {
    act(() => {
      useModelsStore.setState({
        models: [local("parakeet_tdt_v3")],
        isAsrModelReady: true,
        downloadInProgress: {},
      });
    });

    const { container } = render(
      <ModelDownloadStatus settings={settingsFor("parakeet_tdt_v3", "English")} />,
    );
    expect(container).toBeEmptyDOMElement();
  });

  it("shows an actionable message and no download for an unsupported routed language", () => {
    // Hindi is not covered by Cohere or Ultra: Nemotron's timing gates failed,
    // so its languages stay unavailable rather than being substituted.
    act(() => {
      useModelsStore.setState({
        models: [missing("cohere_nano")],
        isAsrModelReady: false,
        downloadInProgress: {},
      });
    });

    render(<ModelDownloadStatus settings={settingsFor("routed_full", "Hindi")} />);

    expect(screen.getByRole("alert")).toHaveTextContent(
      "No transcription model in the selected choice covers Hindi",
    );
    expect(
      screen.queryByRole("button", { name: "Download" }),
    ).not.toBeInTheDocument();
    expect(screen.queryByRole("region")).not.toBeInTheDocument();
  });

  it("shows an actionable message when a forced model excludes the language", () => {
    act(() => {
      useModelsStore.setState({
        models: [missing("cohere_nano")],
        isAsrModelReady: false,
        downloadInProgress: {},
      });
    });

    render(<ModelDownloadStatus settings={settingsFor("cohere_nano", "Russian")} />);

    expect(screen.getByRole("alert")).toHaveTextContent("Russian");
    expect(
      screen.queryByRole("button", { name: "Download" }),
    ).not.toBeInTheDocument();
  });

});
