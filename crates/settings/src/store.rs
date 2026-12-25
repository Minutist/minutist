//! `SettingsStore` trait and `JsonFileStore` implementation.
//!
//! The store abstraction keeps the `settings` crate free of any Tauri
//! dependency. `app-main` resolves the platform-specific file path and
//! hands it to `JsonFileStore`; the settings crate never sees `tauri::*`.

use std::path::PathBuf;

use minutist_common::AsrModelSelection;
use serde_json::{json, Value};

use crate::{error::Error, Settings};

/// On-disk key carrying the real ASR choice when it cannot be represented by
/// the legacy `asr_model_selection` key. v1.9.3 and earlier parse
/// `asr_model_selection` strictly and treat any unknown value as a corrupt
/// file; the five selections added after that release are persisted as
/// `asr_model_selection: "auto"` plus this key holding the true value.
const ASR_CHOICE_KEY: &str = "asr_model_choice";
const LEGACY_ASR_KEY: &str = "asr_model_selection";

/// Wire string of `selection`, or `None` when v1.9.3 cannot represent it.
fn legacy_representable(selection: AsrModelSelection) -> Option<Value> {
    match selection {
        AsrModelSelection::Auto => Some(json!("auto")),
        AsrModelSelection::ParakeetTdtV3 => Some(json!("parakeet_tdt_v3")),
        // parakeet_ultra, cohere_nano, cohere_full, routed_nano, routed_full
        // are unknown to v1.9.3: persist "auto" and stash the real choice.
        _ => None,
    }
}

/// Parse the wire string of an [`AsrModelSelection`].
fn asr_selection_from_wire(wire: &str) -> Option<AsrModelSelection> {
    serde_json::from_value::<AsrModelSelection>(json!(wire)).ok()
}

/// Wire string of `selection`, using the enum's own serde representation.
fn asr_selection_to_wire(selection: AsrModelSelection) -> Option<Value> {
    serde_json::to_value(selection).ok()
}

/// Apply the on-disk compatibility mapping before deserialising.
///
/// A legacy key holding `qwen_06b` or `qwen_17b` names no available model and
/// reads as `auto`, ignoring any stash.
///
/// When the legacy key reads `auto` and `asr_model_choice` carries a value
/// v1.9.3 cannot represent, substitute that value for the legacy key so the
/// selection survives the round trip. A legacy key holding a non-`auto`
/// selection wins: a v1.9.3 user who changed the selection after a rollback
/// drops the stash on the next save, and this build must not resurrect it.
fn deserialise_asr_choice(mut value: Value) -> Value {
    match value.get(LEGACY_ASR_KEY).and_then(Value::as_str) {
        Some("auto") => {}
        Some("qwen_06b" | "qwen_17b") => {
            value[LEGACY_ASR_KEY] = json!("auto");
            return value;
        }
        _ => return value,
    }
    let Some(stashed) = value
        .get(ASR_CHOICE_KEY)
        .and_then(Value::as_str)
        .map(str::to_owned)
    else {
        return value;
    };
    let Some(selection) = asr_selection_from_wire(&stashed) else {
        return value;
    };
    if legacy_representable(selection).is_some() {
        return value;
    }
    if let Some(object) = value.as_object_mut() {
        object.insert(LEGACY_ASR_KEY.to_string(), json!(stashed));
    }
    value
}

/// Apply the on-disk compatibility mapping after serialising.
///
/// A selection v1.9.3 cannot represent is written as `asr_model_selection:
/// "auto"` plus `asr_model_choice` holding the real value. A
/// legacy-representable selection omits the stash key entirely, so a store
/// never carries a stale choice alongside a newer legacy selection.
fn serialise_asr_choice(settings: &Settings) -> Value {
    let mut value = serde_json::to_value(settings).expect("Settings serialises to JSON");
    let Some(object) = value.as_object_mut() else {
        return value;
    };
    let selection = settings.asr_model_selection;
    match legacy_representable(selection) {
        Some(wire) => {
            object.insert(LEGACY_ASR_KEY.to_string(), wire);
            object.remove(ASR_CHOICE_KEY);
        }
        None => {
            object.insert(LEGACY_ASR_KEY.to_string(), json!("auto"));
            let real = asr_selection_to_wire(selection).unwrap_or(json!("auto"));
            object.insert(ASR_CHOICE_KEY.to_string(), real);
        }
    }
    value
}

/// Persistence backend for settings.
///
/// Implementations must be `Send + Sync` so the `SettingsHandle` can
/// share the store across tokio worker threads.
pub trait SettingsStore: Send + Sync {
    /// Load settings from the backing store.
    ///
    /// A missing store returns `Settings::default()` (see [`JsonFileStore::load`]).
    /// A corrupt store propagates `Err`; the default-on-corrupt-with-warning
    /// contract the app needs is provided one layer up, by
    /// `SettingsHandle::new` (`crates/settings/src/handle.rs`), which is the
    /// sole production caller of this method.
    fn load(&self) -> Result<Settings, Error>;

    /// Persist `settings` to the backing store.
    fn save(&self, settings: &Settings) -> Result<(), Error>;
}

/// A `SettingsStore` backed by a single JSON file on disk.
///
/// The file path is supplied by the caller at construction time (typically
/// `{app-data}/settings.store`). A missing file yields `Settings::default()`
/// directly from [`Self::load`]; a corrupt file's `Err` propagates to the
/// caller. `SettingsHandle::new` is the sole production caller, and applies
/// the default-on-corrupt-with-warning fallback the app needs on top of this
/// store.
pub struct JsonFileStore {
    path: PathBuf,
}

impl JsonFileStore {
    /// Create a new `JsonFileStore` targeting `path`.
    ///
    /// The file need not exist yet; it is created on the first `save` call.
    pub fn new(path: PathBuf) -> Self {
        Self { path }
    }
}

impl SettingsStore for JsonFileStore {
    fn load(&self) -> Result<Settings, Error> {
        match std::fs::read_to_string(&self.path) {
            Ok(content) => {
                let parsed: Value = serde_json::from_str(&content)?;
                let settings: Settings = serde_json::from_value(deserialise_asr_choice(parsed))?;
                Ok(settings)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                // Missing file is not an error; return defaults.
                Ok(Settings::default())
            }
            Err(e) => Err(Error::Io(e)),
        }
    }

    fn save(&self, settings: &Settings) -> Result<(), Error> {
        // Create parent directories if they don't exist.
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let value = serialise_asr_choice(settings);
        let content = serde_json::to_string_pretty(&value)?;
        minutist_common::fs::write_atomic(&self.path, content.as_bytes())
            .map_err(|e| Error::Io(std::io::Error::other(e)))
    }
}
