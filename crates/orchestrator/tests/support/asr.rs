//! Shared support for the gated real-model integration tests
//! (`transcription_e2e.rs`, `re_transcribe.rs`), included via
//! `#[path = "support/asr.rs"] mod asr;`.

use std::path::Path;
use std::sync::Arc;

use minutist_common::{model_for_purpose, AppEvent, ModelId, ModelManifestEntry, ModelPurpose};
use model_registry::ModelRegistry;
use orchestrator::Orchestrator;
use settings::{JsonFileStore, SettingsHandle};
use tokio::sync::broadcast;

/// The Cohere Nano GGUF named by the environment, if set (non-empty).
pub fn model_path() -> Option<std::path::PathBuf> {
    non_empty_env("MINUTIST_TC_COHERE_NANO_PATH").map(std::path::PathBuf::from)
}

/// The bundled catalogue identity of the model the gated suite runs against.
pub fn model_id() -> ModelId {
    model_for_purpose(ModelPurpose::CohereNano).id.clone()
}

fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

/// Link the env-var GGUF into the registry cache under the BUNDLED catalogue
/// entry's id and weights filename. The external fixtures exactly match the
/// pinned catalogue SHA-256 and sizes (verified centrally), so the bundled
/// entry is staged as-is — no hashing, no metadata rewriting.
pub fn stage_model(model_path: &Path, cache_dir: &Path) -> ModelManifestEntry {
    let entry = model_for_purpose(ModelPurpose::CohereNano).clone();
    let weights = entry
        .runtime
        .as_ref()
        .expect("ASR catalogue entry must declare transcribe_gguf runtime")
        .weights
        .clone();
    let model_cache = cache_dir.join("asr").join(&entry.id.0);
    std::fs::create_dir_all(&model_cache).expect("create model cache dir");
    link_or_copy(model_path, &model_cache.join(&weights));
    entry
}

fn link_or_copy(src: &Path, dst: &Path) {
    if std::fs::hard_link(src, dst).is_ok() {
        return;
    }
    #[cfg(unix)]
    {
        if std::os::unix::fs::symlink(src, dst).is_ok() {
            return;
        }
    }
    #[cfg(windows)]
    {
        if std::os::windows::fs::symlink_file(src, dst).is_ok() {
            return;
        }
    }
    std::fs::copy(src, dst).unwrap_or_else(|e| panic!("link/copy {src:?} -> {dst:?}: {e}"));
}

/// Build an `Orchestrator` over `persistence_root` with a registry backed by
/// `manifest_entry` in `model_cache`. Default settings, so the `Auto` model
/// selection resolves to Cohere Nano as it does in production.
pub fn e2e_orchestrator(
    persistence_root: std::path::PathBuf,
    model_cache: std::path::PathBuf,
    manifest_entry: ModelManifestEntry,
) -> (Orchestrator, broadcast::Receiver<AppEvent>) {
    let settings_path = persistence_root.join(".e2e_settings.json");
    let store = JsonFileStore::new(settings_path);
    let settings = SettingsHandle::new(store).expect("SettingsHandle construction");

    let (event_tx, event_rx) = broadcast::channel::<AppEvent>(512);
    let registry = ModelRegistry::new(model_cache, vec![manifest_entry], event_tx.clone())
        .expect("ModelRegistry construction");

    let orch =
        Orchestrator::with_event_tx(settings, persistence_root, Arc::new(registry), event_tx);
    (orch, event_rx)
}
