use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use serde::Deserialize;

use crate::{AppError, AppResult, ModelId, ModelManifestEntry, ModelPurpose};

#[derive(Deserialize)]
struct Catalogue {
    version: u32,
    asr_languages: HashMap<String, String>,
    models: Vec<ModelManifestEntry>,
}

static BUNDLED_MODELS: LazyLock<Catalogue> = LazyLock::new(|| {
    let catalogue: Catalogue =
        serde_json::from_slice(include_bytes!("../../../resources/models.json"))
            .expect("bundled model catalogue must be valid JSON");
    assert_eq!(
        catalogue.version, 1,
        "unsupported bundled model catalogue version"
    );
    validate_model_manifest(&catalogue.models).expect("bundled model catalogue must be valid");
    catalogue
});

/// All bundled specifications, parsed once from the authoritative catalogue.
pub fn bundled_models() -> &'static [ModelManifestEntry] {
    &BUNDLED_MODELS.models
}

/// Map a settings language name to its native code. Unknown explicit values are
/// preserved so the runtime rejects them rather than silently auto-detecting.
pub fn asr_language_code(language: &str) -> Option<&str> {
    let language = language.trim();
    if language.is_empty() || language.eq_ignore_ascii_case("auto") {
        return None;
    }
    BUNDLED_MODELS
        .asr_languages
        .iter()
        .find(|(name, code)| {
            name.eq_ignore_ascii_case(language) || code.eq_ignore_ascii_case(language)
        })
        .map(|(_, code)| code.as_str())
        .or(Some(language))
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

/// Whether the catalogue language list for `purpose` accepts `language`.
///
/// Blank and `auto` are never supported: their language is unknown before
/// transcription.
pub(crate) fn purpose_supports_language(purpose: ModelPurpose, language: &str) -> bool {
    let lang = language.trim();
    !lang.is_empty()
        && !lang.eq_ignore_ascii_case("auto")
        && model_for_purpose(purpose)
            .languages
            .iter()
            .any(|candidate| asr_language_code(candidate) == asr_language_code(lang))
}

/// Whether Cohere Transcribe 2 accepts `code` (ISO code or catalogue name).
/// Nano and full share one language list.
pub fn cohere_supports(code: &str) -> bool {
    purpose_supports_language(ModelPurpose::CohereNano, code)
}

/// Whether Parakeet Ultra accepts `code` (ISO code or catalogue name).
/// Ultra covers exactly the same 25 languages as v3.
pub fn parakeet_ultra_supports(code: &str) -> bool {
    purpose_supports_language(ModelPurpose::ParakeetUltra, code)
}

/// Whether Qwen3-ASR 1.7B accepts `code` (ISO code or catalogue name).
pub fn qwen_supports(code: &str) -> bool {
    purpose_supports_language(ModelPurpose::Qwen17b, code)
}

#[cfg(test)]
mod language_tests {
    use super::{
        asr_language_code, cohere_supports, model_for_purpose, parakeet_ultra_supports,
        qwen_supports,
    };
    use crate::ModelPurpose;

    #[test]
    fn explicit_language_names_and_codes_are_normalised_without_losing_unknowns() {
        assert_eq!(asr_language_code(" English "), Some("en"));
        assert_eq!(asr_language_code("EN"), Some("en"));
        assert_eq!(asr_language_code("japanese"), Some("ja"));
        assert_eq!(asr_language_code("Cantonese"), Some("yue"));
        assert_eq!(asr_language_code("unsupported"), Some("unsupported"));
        assert_eq!(asr_language_code(" AUTO "), None);
        assert_eq!(asr_language_code(" "), None);
    }

    #[test]
    fn blank_and_auto_are_never_supported_by_cohere_qwen_or_ultra() {
        for language in ["", " ", "auto", " AUTO "] {
            assert!(!cohere_supports(language));
            assert!(!qwen_supports(language));
            assert!(!parakeet_ultra_supports(language));
        }
    }

    #[test]
    fn catalogued_languages_are_supported_by_their_own_model() {
        for language in &model_for_purpose(ModelPurpose::CohereNano).languages {
            assert!(cohere_supports(language), "{language} should be Cohere");
        }
        for language in &model_for_purpose(ModelPurpose::Qwen17b).languages {
            assert!(qwen_supports(language), "{language} should be Qwen 1.7B");
        }
        for language in &model_for_purpose(ModelPurpose::ParakeetUltra).languages {
            assert!(
                parakeet_ultra_supports(language),
                "{language} should be Ultra"
            );
        }
    }

    #[test]
    fn ultra_has_same_languages_as_v3() {
        let v3_langs = &model_for_purpose(ModelPurpose::ParakeetTdtV3).languages;
        let ultra_langs = &model_for_purpose(ModelPurpose::ParakeetUltra).languages;
        assert_eq!(
            v3_langs.len(),
            ultra_langs.len(),
            "Ultra and v3 must have the same language count"
        );
        for lang in v3_langs {
            assert!(
                parakeet_ultra_supports(lang),
                "{lang} should be Ultra-supported"
            );
        }
        for lang in ultra_langs {
            assert!(
                v3_langs
                    .iter()
                    .any(|v| asr_language_code(v) == asr_language_code(lang)),
                "{lang} in Ultra but not v3"
            );
        }
    }

    #[test]
    fn ultra_excludes_retired_and_non_european_languages() {
        for lang in [
            "yue",
            "fil",
            "id",
            "mk",
            "ms",
            "fa",
            "th",
            "Chinese",
            "Japanese",
            "Korean",
            "Arabic",
            "Vietnamese",
            "Hindi",
            "Turkish",
            "Norwegian",
            "nb",
        ] {
            assert!(!parakeet_ultra_supports(lang), "{lang} should not be Ultra");
        }
    }
}
