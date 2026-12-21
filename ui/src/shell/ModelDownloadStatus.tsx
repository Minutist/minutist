import { useModelsStore } from "../state/models";
import {
  asrLegacyMissingMessage,
  asrRequirement,
  asrUnavailableMessage,
  missingAsrModelIds,
  missingLegacyAsrPurposes,
} from "../state/asr-model-selection-settings";
import type { Settings } from "../ipc/bindings";
import { bundledModels, modelForPurpose } from "../state/model-catalogue";

/**
 * Per-model download surface.
 *
 * `ModelDownloadCard` renders one model's status (a role-first label such as
 * "Speech (Parakeet)", the backend's technical name + size underneath, a
 * progress bar while downloading, an error + retry on failure, a "ready" tick
 * when present) and a Download button otherwise. It is model-agnostic — keyed
 * entirely by `modelId` against the models store, which tracks progress and
 * errors per id. Used for both the ASR models and the summarisation LLM.
 *
 * `ModelDownloadStatus` is the ASR-only wrapper the main window uses: it
 * self-hides once the ASR model is ready (the first-run prompt disappears).
 */

function formatBytes(n: number): string {
  if (n <= 0) return "";
  const gb = n / 1_000_000_000;
  if (gb >= 1) return `${gb.toFixed(1)} GB`;
  return `${Math.round(n / 1_000_000)} MB`;
}

export function ModelDownloadCard({
  modelId,
  label,
  hint,
  badge,
}: {
  modelId: string;
  label?: string;
  hint?: string;
  badge?: string;
}) {
  const models = useModelsStore((s) => s.models);
  const downloadInProgress = useModelsStore((s) => s.downloadInProgress);
  const downloadErrors = useModelsStore((s) => s.downloadErrors);
  const ensureModel = useModelsStore((s) => s.ensureModel);

  const model = models.find((m) => m.id === modelId);
  const catalogueEntry = bundledModels.find((entry) => entry.id === modelId);
  const status = model?.status;
  const ready = status?.state === "available";
  const roleLabel =
    label ?? catalogueEntry?.role_label ?? model?.display_name ?? modelId;
  const technicalName = model?.display_name ?? catalogueEntry?.display_name;
  const inProgress = downloadInProgress[modelId];
  const downloadError = downloadErrors[modelId];
  const isDownloading =
    inProgress !== undefined || status?.state === "downloading";

  // Progress fraction + total size for the bar / size hint.
  let progressFraction = 0;
  let totalBytes = catalogueEntry?.total_size_bytes ?? 0;
  if (inProgress && inProgress.bytes_total > 0) {
    progressFraction = inProgress.bytes_done / inProgress.bytes_total;
    totalBytes = inProgress.bytes_total;
  } else if (status?.state === "downloading" && status.bytes_total > 0) {
    progressFraction = status.bytes_done / status.bytes_total;
    totalBytes = status.bytes_total;
  } else if (status?.state === "missing" && status.bytes_total > 0) {
    totalBytes = status.bytes_total;
  }
  const progressPct = `${(progressFraction * 100).toFixed(1)}%`;
  const sizeHint = !ready && totalBytes > 0 ? formatBytes(totalBytes) : "";

  return (
    <div
      className="model-download-status"
      role="region"
      aria-label={`Model ${roleLabel}`}
    >
      <p className="model-download-status__name">
        <span className="model-download-status__display-name">{roleLabel}</span>
        {ready && (
          <span className="model-download-status__ready"> · ready</span>
        )}
        {!ready && badge && (
          <span className="model-download-status__badge">{badge}</span>
        )}
      </p>
      {hint && <p className="model-download-status__hint">{hint}</p>}
      {(technicalName || sizeHint) && (
        <p className="model-download-status__technical">
          {technicalName && <span>{technicalName}</span>}
          {technicalName && sizeHint && " · "}
          {sizeHint && <span>{sizeHint}</span>}
        </p>
      )}

      {isDownloading && (
        <div
          className="model-download-status__progress-track"
          role="progressbar"
          aria-valuenow={Math.round(progressFraction * 100)}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-label={`Downloading ${roleLabel}`}
        >
          <div
            className="model-download-status__progress-bar"
            style={{ width: progressPct }}
          />
        </div>
      )}

      {!isDownloading && !ready && downloadError && (
        <p className="model-download-status__error" role="alert">
          {downloadError}
        </p>
      )}

      {!isDownloading && !ready && (
        <button
          className="model-download-status__download-btn"
          onClick={() => void ensureModel(modelId)}
        >
          {downloadError ? "Retry Download" : "Download"}
        </button>
      )}
    </div>
  );
}

/**
 * First-run ASR download prompt for the current selection. Each missing model
 * the selection needs gets its own card; nothing downloads automatically. A
 * language no model in the selection covers gets an actionable message, and a
 * missing legacy (installed-only) model gets an explanation that points at
 * another model — legacy models are never offered as downloads.
 */
export function ModelDownloadStatus({
  settings = null,
}: {
  settings?: Settings | null;
}) {
  const models = useModelsStore((s) => s.models);
  if (settings === null) {
    if (useModelsStore.getState().isAsrModelReady) return null;
    return <ModelDownloadCard modelId={modelForPurpose("cohere_nano").id} />;
  }
  const requirement = asrRequirement(settings);
  if (requirement.kind === "unsupported") {
    return (
      <p className="model-download-status__message" role="alert">
        {asrUnavailableMessage(settings)}
      </p>
    );
  }
  const legacyMissing = missingLegacyAsrPurposes(models, settings);
  const downloadIds = missingAsrModelIds(models, settings);
  if (legacyMissing.length > 0 && downloadIds.length === 0) {
    return (
      <p className="model-download-status__message" role="alert">
        {asrLegacyMissingMessage(settings)}
      </p>
    );
  }
  return (
    <>
      {legacyMissing.length > 0 && (
        <p className="model-download-status__message" role="alert">
          {asrLegacyMissingMessage(settings)}
        </p>
      )}
      {downloadIds.map((id) => (
        <ModelDownloadCard key={id} modelId={id} />
      ))}
    </>
  );
}
