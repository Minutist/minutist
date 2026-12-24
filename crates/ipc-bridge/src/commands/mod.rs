//! Tauri command handlers for the Phase 1 IPC surface.
//!
//! Every command is annotated with both `#[tauri::command]` (wires it into
//! Tauri's invoke handler) and `#[specta::specta]` (registers its signature
//! for TypeScript generation).
//!
//! Commands are `async fn` because the orchestrator's methods are async.
//!
//! `list_devices` routes through `Orchestrator::list_devices` (which wraps
//! the cpal enumeration in `spawn_blocking`), preserving the dependency-table
//! invariant that `ipc-bridge` depends only on `orchestrator + settings +
//! common`.
//!
//! All commands return `AppResult<T>` (`Result<T, AppError>`). The `?`
//! operator converts a per-crate `Error` at the crate boundary via
//! `From<Error> for AppError`.
//!
//! ## Specta types
//!
//! `common` and `settings` derive `specta::Type` directly (gated on the
//! `specta` feature, which this crate enables on both deps). The mirror
//! layer that Phase 1 carried in `specta_types.rs` was removed in P0a;
//! commands return `common` / `settings` types directly.
//!
//! ## Tauri State
//!
//! Each command that needs the orchestrator or settings receives its handles
//! as `tauri::State<'_, IpcState>`.
//!
//! ## Module layout
//!
//! Commands are grouped by domain into submodules (`device`, `recording`,
//! `models`, `settings_commands`, `notes`, `attachments_commands`,
//! `meetings`, `export`, `collections_commands`, `summary`, `chat_commands`, `translation`,
//! `voiceprints`). Every item any submodule exposes is re-exported here at
//! the flat `commands::name` path, so callers (including
//! `tauri::generate_handler!` in `lib.rs`) are unaffected by this internal
//! grouping.

use std::collections::HashMap;
use std::path::Path;

use std::sync::Arc;

use agent_tools::{ToolContext, ToolOutput};
use chat_agent::{LlamaTurnBackend, LlamaTurnConfig, TurnEngine};
use minutist_common::{
    AppError, AppEvent, AppResult, AttachmentEntry, AttachmentId, AudioDevice, ChatMessage,
    ChatRole, ChatSession, ChatSessionId, Collection, CollectionId, ConversionState, MeetingId,
    MeetingListEntry, MeetingMeta, MeetingState, ModelId, ModelStatus, NotesDocument,
    OperationKind, RecordingState, Summariser, VoiceprintIdentityId,
};
use notes_crdt::NotesStore;
use persistence::{collections, meeting_ops, ChatStore};
use settings::Settings;
use summariser::{LlamaSummariser, SummariseProgress, SummariserConfig};
use tauri::State;
use tokio::sync::broadcast;

use crate::attachments::ConvertJob;
use crate::chat::{
    engine_message_from_wire, initial_history, run_chat_turn, wire_role, CHAT_N_CTX,
};
use crate::chat_runtime::ChatHandles;
use crate::live_agent::{UserChatRequest, UserReplyChunk};
use crate::output_language::resolve_output_language;
use crate::IpcState;

mod attachments_commands;
mod chat_commands;
mod collections_commands;
mod device;
mod export;
mod meetings;
mod models;
mod notes;
mod recording;
mod settings_commands;
mod summary;
mod translation;
mod voiceprints;

#[cfg(test)]
mod tests;

/// The app-data root (the dir holding `index.db`, `meetings/`, and
/// `collections.json`), derived from the index path.
pub(super) fn app_data_root(state: &IpcState) -> &Path {
    state
        .index_db_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
}

pub use attachments_commands::*;
pub use chat_commands::*;
pub use collections_commands::*;
pub use device::*;
pub use export::*;
pub use meetings::*;
pub use models::*;
pub use notes::*;
pub use recording::*;
pub use settings_commands::*;
pub use summary::*;
pub use translation::*;
pub use voiceprints::*;

/// Append an output-language instruction to a system prompt when
/// `settings.output_language` resolves to a concrete language name.
///
/// Applies to both the summariser system prompt and the chat system prompt:
/// when [`resolve_output_language`] returns `Some(lang)`, appends
/// `"\n\nRespond entirely in {lang}."` after the full prompt (including any
/// user-customised text). Appending AFTER any user-customised prompt ensures
/// the explicit output-language setting is honoured even when the user's
/// custom prompt itself says something different. Returns the prompt unchanged
/// when the setting resolves to `None` (e.g. `"auto"` on an unmapped locale).
pub(crate) fn apply_output_language(prompt: &str, output_language_setting: &str) -> String {
    match resolve_output_language(output_language_setting) {
        Some(lang) => format!("{prompt}\n\nRespond entirely in {lang}."),
        None => prompt.to_string(),
    }
}

/// Resolve the LLM model id used by [`summarise_meeting`]: the user-selected
/// `settings.llm_model_id` if set, else the bundled default
/// selected by the catalogue's `DefaultLlm` purpose.
///
/// Extracted (rather than inlined in the command) so the settings-override /
/// fallback decision is unit-testable without a Tauri runtime or an
/// orchestrator (a Phase 5 design decision).
pub(crate) fn resolve_llm_model_id(settings: &Settings) -> ModelId {
    settings.llm_model_id.clone().unwrap_or_else(|| {
        minutist_common::model_for_purpose(minutist_common::ModelPurpose::DefaultLlm)
            .id
            .clone()
    })
}
