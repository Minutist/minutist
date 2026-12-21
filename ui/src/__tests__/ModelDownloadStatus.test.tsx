/**
 * Unit tests for ModelDownloadStatus.
 *
 * Verifies the Download Model button when the ASR model is missing, the
 * progress bar when a download is in progress, and the hidden state when
 * the model is already available.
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

const ASR_MODEL_ID = modelForPurpose("qwen_06b").id;

function makeMissingModel(): ModelStatus {
  return {
    id: ASR_MODEL_ID,
    kind: "asr",
    display_name: "Qwen3-ASR 0.6B",
    status: { state: "missing", bytes_present: 0, bytes_total: 1000000 },
    license: "apache-2.0",
  };
}

function makeDownloadingModel(bytes_done: number, bytes_total: number): ModelStatus {
  return {
    id: ASR_MODEL_ID,
    kind: "asr",
    display_name: "Qwen3-ASR 0.6B",
    status: { state: "downloading", bytes_done, bytes_total },
    license: "apache-2.0",
  };
}

function makeAvailableModel(): ModelStatus {
  return {
    id: ASR_MODEL_ID,
    kind: "asr",
    display_name: "Qwen3-ASR 0.6B",
    status: { state: "available", local_dir: "/path/to/model" },
    license: "apache-2.0",
  };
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

  it("shows the Download Model button when ASR model status is missing", () => {
    act(() => {
      useModelsStore.setState({
        models: [makeMissingModel()],
        isAsrModelReady: false,
        downloadInProgress: {},
      });
    });

    render(<ModelDownloadStatus />);

    expect(
      screen.getByRole("button", { name: "Download" }),
    ).toBeInTheDocument();
    expect(screen.queryByRole("progressbar")).not.toBeInTheDocument();
  });

  it("shows a progress bar when a download is in progress (via downloadInProgress)", () => {
    act(() => {
      useModelsStore.setState({
        models: [makeDownloadingModel(250000, 1000000)],
        isAsrModelReady: false,
        downloadInProgress: {
          [ASR_MODEL_ID]: { bytes_done: 250000, bytes_total: 1000000 },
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
        models: [makeDownloadingModel(100000, 1000000)],
        isAsrModelReady: false,
        downloadInProgress: {},
      });
    });

    render(<ModelDownloadStatus />);

    expect(screen.getByRole("progressbar")).toBeInTheDocument();
  });

  it("renders nothing when the ASR model is available", () => {
    act(() => {
      useModelsStore.setState({
        models: [makeAvailableModel()],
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
        models: [makeMissingModel()],
        isAsrModelReady: false,
        downloadInProgress: {},
        downloadErrors: {
          [ASR_MODEL_ID]: "Model download failed: sha256 mismatch for b.gguf",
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
        models: [makeAvailableModel()],
        isAsrModelReady: true,
        downloadInProgress: {},
      });
    });

    render(
      <ModelDownloadStatus
        settings={{ asr_model_selection: "parakeet_tdt_v3" } as Settings}
      />,
    );

    expect(
      screen.getByRole("button", { name: "Download" }),
    ).toBeInTheDocument();
    act(() => fireEvent.click(screen.getByRole("button", { name: "Download" })));
    expect(ensureModel).toHaveBeenCalledWith(
      modelForPurpose("parakeet_tdt_v3").id,
    );
    ensureModel.mockRestore();
  });

  it("offers a download card for each missing model a routed Auto selection needs", () => {
    act(() => {
      useModelsStore.setState({
        models: [makeAvailableModel()],
        isAsrModelReady: false,
        downloadInProgress: {},
      });
    });

    render(
      <ModelDownloadStatus
        settings={
          {
            asr_model_selection: "routed_nano",
            transcription_language: "auto",
          } as unknown as Settings
        }
      />,
    );

    expect(screen.getAllByRole("button", { name: "Download" })).toHaveLength(3);
  });

  it("shows an actionable message and no download for an unsupported routed language", () => {
    act(() => {
      useModelsStore.setState({
        models: [makeMissingModel()],
        isAsrModelReady: false,
        downloadInProgress: {},
      });
    });

    render(
      <ModelDownloadStatus
        settings={
          {
            asr_model_selection: "routed_full",
            transcription_language: "Klingon",
          } as unknown as Settings
        }
      />,
    );

    expect(screen.getByRole("alert")).toHaveTextContent("Klingon");
    expect(
      screen.queryByRole("button", { name: "Download" }),
    ).not.toBeInTheDocument();
  });
});
