//! Export commands: save a meeting's summary or transcript to a file the user
//! picks in a native Save-As dialog.
//!
//! The dialog and the write both happen here, so no filesystem path crosses the
//! IPC boundary and the webview needs no dialog or fs capability.

use chrono::{DateTime, TimeZone};
use tauri_plugin_dialog::DialogExt;

use super::*;

/// Byte budget for the title part of a default file name, leaving room for the
/// date suffix and extension within the common 255-byte file-name limit.
const MAX_TITLE_BYTES: usize = 150;

/// Which of a meeting's artefacts to export.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize, specta::Type)]
#[serde(rename_all = "snake_case")]
pub enum ExportKind {
    /// `summary.md`, written as Markdown.
    Summary,
    /// The transcript segments, written as JSON.
    Transcript,
}

impl ExportKind {
    fn extension(self) -> &'static str {
        match self {
            ExportKind::Summary => "md",
            ExportKind::Transcript => "json",
        }
    }

    fn filter_name(self) -> &'static str {
        match self {
            ExportKind::Summary => "Markdown",
            ExportKind::Transcript => "JSON",
        }
    }
}

/// The content to export and the file name to offer for it.
#[derive(Debug)]
pub(crate) struct ExportDocument {
    pub(crate) file_name: String,
    pub(crate) bytes: Vec<u8>,
}

/// Export a meeting's summary or transcript through a native Save-As dialog.
///
/// The default file name is `{title}-{YYYY-MM-DD}.{md|json}`. Cancelling the
/// dialog is not an error. A meeting without the requested content is
/// `AppError::InvalidInput` and no dialog is shown.
#[tauri::command]
#[specta::specta]
pub async fn export_meeting(
    meeting_id: MeetingId,
    kind: ExportKind,
    app: tauri::AppHandle,
    window: tauri::Window,
    state: State<'_, IpcState>,
) -> AppResult<()> {
    let meetings_dir = state.meetings_dir.clone();
    // `blocking_save_file` must run off the main thread.
    tokio::task::spawn_blocking(move || -> AppResult<()> {
        let document = export_document(&meetings_dir, meeting_id, kind, &chrono::Local)?;
        let Some(chosen) = app
            .dialog()
            .file()
            .set_parent(&window)
            .set_file_name(document.file_name)
            .add_filter(kind.filter_name(), &[kind.extension()])
            .blocking_save_file()
        else {
            return Ok(());
        };
        let path = chosen.into_path().map_err(|e| AppError::Internal {
            context: format!("the chosen export destination is not a file path: {e}"),
        })?;
        std::fs::write(&path, document.bytes).map_err(|e| AppError::Io {
            context: format!("writing the export failed: {e}"),
        })
    })
    .await
    .map_err(|e| AppError::Internal {
        context: format!("export_meeting task join failed: {e}"),
    })?
}

/// Read the requested content and build its default file name, dating it in
/// `timezone`. Missing or empty content is `AppError::InvalidInput`.
pub(crate) fn export_document<Tz: TimeZone>(
    meetings_dir: &Path,
    meeting_id: MeetingId,
    kind: ExportKind,
    timezone: &Tz,
) -> AppResult<ExportDocument>
where
    Tz::Offset: std::fmt::Display,
{
    let meeting_dir = meetings_dir.join(meeting_id.0.to_string());
    let bytes = match kind {
        ExportKind::Summary => persistence::read_summary(&meeting_dir)?
            .filter(|summary| !summary.trim().is_empty())
            .ok_or_else(|| AppError::InvalidInput {
                context: "this meeting has no summary to export".into(),
            })?
            .into_bytes(),
        ExportKind::Transcript => {
            let segments = persistence::read_transcript(&meeting_dir)?;
            if segments.is_empty() {
                return Err(AppError::InvalidInput {
                    context: "this meeting has no transcript to export".into(),
                });
            }
            serde_json::to_vec_pretty(&segments).map_err(|e| AppError::Internal {
                context: format!("serialising the transcript failed: {e}"),
            })?
        }
    };
    let meta = persistence::read_metadata(&meeting_dir)?;
    Ok(ExportDocument {
        file_name: export_file_name(&meta.title, &meta.started_at, timezone, kind.extension()),
        bytes,
    })
}

/// `{title}-{YYYY-MM-DD}.{extension}`, safe to use as a file name on Windows,
/// macOS and Linux.
pub(crate) fn export_file_name<Tz: TimeZone>(
    title: &str,
    started_at: &str,
    timezone: &Tz,
    extension: &str,
) -> String
where
    Tz::Offset: std::fmt::Display,
{
    let replaced: String = title
        .chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' => '-',
            c if c.is_control() => '-',
            c => c,
        })
        .collect();
    let trimmed = replaced.trim_matches(|c: char| c == '.' || c.is_whitespace());
    let mut end = trimmed.len().min(MAX_TITLE_BYTES);
    while !trimmed.is_char_boundary(end) {
        end -= 1;
    }
    let stem = trimmed[..end].trim_end();
    let stem = if stem.is_empty() { "meeting" } else { stem };
    let date = DateTime::parse_from_rfc3339(started_at)
        .map(|at| at.with_timezone(timezone).format("%Y-%m-%d").to_string())
        .unwrap_or_else(|_| "undated".into());
    format!("{stem}-{date}.{extension}")
}
