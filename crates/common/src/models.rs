use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use serde::Deserialize;

use crate::{AppError, AppResult, ModelId, ModelManifestEntry, ModelPurpose};

#[derive(Deserialize)]
struct Catalogue {
    version: u32,
    models: Vec<ModelManifestEntry>,
}

static BUNDLED_MODELS: LazyLock<Vec<ModelManifestEntry>> = LazyLock::new(|| {
    let catalogue: Catalogue =
        serde_json::from_slice(include_bytes!("../../../resources/models.json"))
            .expect("bundled model catalogue must be valid JSON");
    assert_eq!(
        catalogue.version, 1,
        "unsupported bundled model catalogue version"
    );
    validate_model_manifest(&catalogue.models).expect("bundled model catalogue must be valid");
    catalogue.models
});

/// All bundled specifications, parsed once from the authoritative catalogue.
pub fn bundled_models() -> &'static [ModelManifestEntry] {
    &BUNDLED_MODELS
}

/// Resolve an application role to its bundled model specification.
pub fn model_for_purpose(purpose: ModelPurpose) -> &'static ModelManifestEntry {
    bundled_models()
        .iter()
        .find(|entry| entry.purpose == Some(purpose))
        .expect("bundled catalogue must declare each application model purpose")
}

/// Look up a bundled model without interpreting its id or cache contents.
pub fn bundled_model(id: &ModelId) -> AppResult<&'static ModelManifestEntry> {
    bundled_models()
        .iter()
        .find(|entry| &entry.id == id)
        .ok_or_else(|| AppError::ModelNotFound {
            model_id: id.0.clone(),
        })
}

/// Validate identity and runtime-file declarations for bundled or custom manifests.
/// Custom download-only entries may omit runtime metadata.
pub fn validate_model_manifest(entries: &[ModelManifestEntry]) -> AppResult<()> {
    let mut ids = HashSet::with_capacity(entries.len());
    let mut purposes = HashSet::new();
    for entry in entries {
        if !ids.insert(&entry.id) {
            return Err(entry.load_error("duplicate model id"));
        }
        if let Some(purpose) = entry.purpose {
            if !purposes.insert(purpose) {
                return Err(entry.load_error("duplicate model purpose"));
            }
        }
        if let Some(runtime) = &entry.runtime {
            entry.validate_filename(&runtime.weights)?;
            if let Some(projector) = &runtime.projector {
                entry.validate_filename(projector)?;
            }
        }
    }
    Ok(())
}

impl ModelManifestEntry {
    /// Resolve only the declared weights file, ignoring every undeclared cache asset.
    pub fn weights_path(&self, model_dir: &Path) -> AppResult<PathBuf> {
        let runtime = self
            .runtime
            .as_ref()
            .ok_or_else(|| self.load_error("runtime metadata is missing"))?;
        self.declared_path(model_dir, &runtime.weights)
    }

    /// Resolve the declared vision projector; missing metadata is an error, not a scan.
    pub fn projector_path(&self, model_dir: &Path) -> AppResult<PathBuf> {
        let runtime = self
            .runtime
            .as_ref()
            .ok_or_else(|| self.load_error("runtime metadata is missing"))?;
        let projector = runtime
            .projector
            .as_deref()
            .ok_or_else(|| self.load_error("no projector is declared"))?;
        self.declared_path(model_dir, projector)
    }

    fn declared_path(&self, model_dir: &Path, filename: &str) -> AppResult<PathBuf> {
        self.validate_filename(filename)?;
        let path = model_dir.join(filename);
        if !path.is_file() {
            return Err(self.load_error(&format!(
                "declared runtime file is missing: {}",
                path.display()
            )));
        }
        Ok(path)
    }

    fn validate_filename(&self, filename: &str) -> AppResult<()> {
        // Reject both platform separators even when validating on Unix for Windows use.
        if filename.is_empty()
            || filename == "."
            || filename == ".."
            || filename.contains(['/', '\\', ':', '\0'])
        {
            return Err(self.load_error(&format!("invalid runtime filename: {filename:?}")));
        }
        if !self.files.iter().any(|file| file.filename == filename) {
            return Err(self.load_error(&format!(
                "runtime file is not listed for download: {filename}"
            )));
        }
        Ok(())
    }

    fn load_error(&self, message: &str) -> AppError {
        AppError::ModelLoad {
            model_id: self.id.0.clone(),
            context: message.to_string(),
        }
    }
}
