//! Shared support for the gated real-model integration tests
//! (`transcription_e2e.rs`, `re_transcribe.rs`), included via
//! `#[path = "support/asr.rs"] mod asr;`.

use std::path::Path;
use std::sync::Arc;

use minutist_common::{
    model_for_purpose, AppEvent, AsrModelSelection, ModelId, ModelManifestEntry, ModelPurpose,
};
use model_registry::ModelRegistry;
use orchestrator::Orchestrator;
use settings::{JsonFileStore, SettingsHandle};
use tokio::sync::broadcast;

/// One real model the gated suite runs against: its bundled catalogue
/// identity, the selection that drives the production route to it, and the
/// GGUF path from the environment.
pub struct GatedModel {
    pub purpose: ModelPurpose,
    /// Qwen runs force the legacy explicit selection; the Nano run uses the
    /// production default — Auto resolves to Cohere Nano.
    pub selection: AsrModelSelection,
    pub path: std::path::PathBuf,
}

impl GatedModel {
    pub fn id(&self) -> ModelId {
        model_for_purpose(self.purpose).id.clone()
    }

    /// Cohere requests `TimestampKind::Word`; Qwen requests `None`.
    pub fn emits_native_word_timing(&self) -> bool {
        matches!(self.purpose, ModelPurpose::CohereNano)
    }
}

/// Every gated real model whose env var is set (non-empty), Qwen first.
pub fn model_env_vars() -> Vec<GatedModel> {
    let mut models = Vec::new();
    if let Some(path) = non_empty_env("MINUTIST_TC_QWEN_PATH") {
        models.push(GatedModel {
            purpose: ModelPurpose::Qwen06b,
            selection: AsrModelSelection::Qwen06B,
            path: std::path::PathBuf::from(path),
        });
    }
    if let Some(path) = non_empty_env("MINUTIST_TC_COHERE_NANO_PATH") {
        models.push(GatedModel {
            purpose: ModelPurpose::CohereNano,
            selection: AsrModelSelection::Auto,
            path: std::path::PathBuf::from(path),
        });
    }
    models
}

fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

/// Link the env-var GGUF into the registry cache under the BUNDLED catalogue
/// entry's id and weights filename. The external fixtures exactly match the
/// pinned catalogue SHA-256 and sizes (verified centrally), so the bundled
/// entry is staged as-is — no hashing, no metadata rewriting.
pub fn stage_model(model: &GatedModel, cache_dir: &Path) -> ModelManifestEntry {
    let entry = model_for_purpose(model.purpose).clone();
    let weights = entry
        .runtime
        .as_ref()
        .expect("ASR catalogue entry must declare transcribe_gguf runtime")
        .weights
        .clone();
    let model_cache = cache_dir.join("asr").join(&entry.id.0);
    std::fs::create_dir_all(&model_cache).expect("create model cache dir");
    link_or_copy(&model.path, &model_cache.join(&weights));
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
/// `manifest_entry` in `model_cache`, configured with `selection`.
pub async fn e2e_orchestrator(
    persistence_root: std::path::PathBuf,
    model_cache: std::path::PathBuf,
    manifest_entry: ModelManifestEntry,
    selection: AsrModelSelection,
) -> (Orchestrator, broadcast::Receiver<AppEvent>) {
    let settings_path = persistence_root.join(".e2e_settings.json");
    let store = JsonFileStore::new(settings_path);
    let settings = SettingsHandle::new(store).expect("SettingsHandle construction");
    settings
        .update(|s| s.asr_model_selection = selection)
        .await
        .expect("persist ASR model selection");

    let (event_tx, event_rx) = broadcast::channel::<AppEvent>(512);
    let registry = ModelRegistry::new(model_cache, vec![manifest_entry], event_tx.clone())
        .expect("ModelRegistry construction");

    let orch =
        Orchestrator::with_event_tx(settings, persistence_root, Arc::new(registry), event_tx);
    (orch, event_rx)
}
