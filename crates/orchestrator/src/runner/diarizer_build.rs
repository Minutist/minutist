//! Construction of the offline (post-recording) and live (Phase B) diarizer instances from the model registry.

use super::*;

/// Resolve only weights declared as `format`.
fn declared_weights(
    entry: &minutist_common::ModelManifestEntry,
    dir: &std::path::Path,
    format: minutist_common::ModelFormat,
) -> AppResult<std::path::PathBuf> {
    if entry.runtime.as_ref().map(|runtime| runtime.format) != Some(format) {
        return Err(AppError::ModelLoad {
            model_id: entry.id.0.clone(),
            context: format!("diarization requires a declared {format:?} runtime"),
        });
    }
    entry.weights_path(dir)
}

/// Weights of the speaker-embedding model, which must be declared ONNX.
pub(crate) fn embedding_weights(
    entry: &minutist_common::ModelManifestEntry,
    dir: &std::path::Path,
) -> AppResult<std::path::PathBuf> {
    declared_weights(entry, dir, minutist_common::ModelFormat::Onnx)
}

/// Resolve the diarization model's weights, downloading and hash-verifying
/// them when absent.
pub(crate) async fn resolve_diarizer_weights(
    model_registry: &ModelRegistry,
) -> AppResult<std::path::PathBuf> {
    let id = &minutist_common::model_for_purpose(minutist_common::ModelPurpose::Diarize).id;
    let dir = model_registry.ensure(id).await?;
    declared_weights(
        model_registry.model_entry(id)?,
        &dir,
        minutist_common::ModelFormat::TranscribeGguf,
    )
}

/// Best-effort, local-only builder for the live [`OnlineDiarizer`] (Phase B).
///
/// Unlike [`resolve_diarizer_weights`] (which `ensure()`s the model — an explicit
/// operation may download), this is the LIVE path: it must NEVER download or
/// block at record start. It resolves the embedding model purely from disk via
/// the synchronous `Available`-check ([`ModelRegistry::list_models`] →
/// `compute_status_sync`, a `std::fs` size-only check — the exact non-blocking,
/// no-network precedent `init_asr_backend` uses), wraps ONLY the embedding model
/// (VAD upstream supplies segment boundaries), and opens
/// `OnlineDiarizer::open(emb_onnx, OnlineDiarizerConfig::default())`.
///
/// Returns `None` on EVERY non-happy path so a failure degrades to "no live
/// label" without affecting recording/transcription:
/// - embedding model not locally `Available` → `info` log, `None` (the explicit
///   locked-constraint behaviour: no mid/at-start multi-GB download, no block);
/// - the `.onnx` cannot be located, or `OnlineDiarizer::open` fails (corrupt
///   model / load error) → `warn` log, `None`.
///
/// `list_models()` is synchronous, so this is a plain (non-async) fn; the heavy
/// `EmbeddingModel::open` load inside `open` is the caller's responsibility to
/// run off the async executor (the start path drives it on `spawn_blocking`).
pub(crate) fn build_online_diarizer(model_registry: &ModelRegistry) -> Option<Arc<OnlineDiarizer>> {
    let emb_id =
        minutist_common::model_for_purpose(minutist_common::ModelPurpose::DiarizeEmbedding)
            .id
            .clone();

    // Local-only resolve: the embedding model must already be `Available`.
    let local_dir = model_registry
        .list_models()
        .into_iter()
        .find(|s| s.id == emb_id)
        .and_then(|s| match s.status {
            ModelStatusState::Available { local_dir } => Some(local_dir),
            _ => None,
        });

    let local_dir = match local_dir {
        Some(d) => d,
        None => {
            tracing::info!(
                target: "orchestrator",
                "live diarization: embedding model not downloaded; skipping (recording unaffected)"
            );
            return None;
        }
    };

    let emb_onnx = match model_registry
        .model_entry(&emb_id)
        .and_then(|entry| embedding_weights(entry, std::path::Path::new(&local_dir)))
    {
        Ok(p) => p,
        Err(e) => {
            tracing::warn!(
                target: "orchestrator",
                "live diarization: embedding .onnx not located ({e}); skipping"
            );
            return None;
        }
    };

    match OnlineDiarizer::open(&emb_onnx, OnlineDiarizerConfig::default()) {
        Ok(diarizer) => {
            tracing::info!(
                target: "orchestrator",
                emb = %emb_onnx.display(),
                "live online diarizer initialised"
            );
            Some(Arc::new(diarizer))
        }
        Err(e) => {
            tracing::warn!(
                target: "orchestrator",
                "live diarization: OnlineDiarizer::open failed ({e}); skipping"
            );
            None
        }
    }
}
