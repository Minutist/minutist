use std::path::{Path, PathBuf};

use minutist_common::{AppResult, AudioFormat, MeetingId, MeetingMeta};
use uuid::Uuid;

use crate::error::Error;

/// Represents the on-disk layout `{root}/{uuid}/`.
///
/// Creating a `MeetingFolder` creates the directory on disk. The caller is
/// responsible for supplying the correct root (e.g. `{app-data}/meetings/`).
/// `persistence` is the only crate that writes under that root.
pub struct MeetingFolder {
    path: PathBuf,
    id: MeetingId,
}

impl MeetingFolder {
    /// Create the per-meeting directory on disk and return a handle.
    ///
    /// Fails with `AppError::InvalidInput` if the directory already exists
    /// (indicates a UUID collision — astronomically unlikely but caught
    /// explicitly to avoid clobbering a prior recording).
    pub fn create(root: &Path, meeting_id: MeetingId) -> AppResult<Self> {
        let path = root.join(meeting_id.0.to_string());

        if path.exists() {
            return Err(Error::FolderExists(path).into());
        }

        std::fs::create_dir_all(&path)
            .map_err(Error::Io)
            .map_err(minutist_common::AppError::from)?;

        tracing::info!(
            target: "notes-crdt",
            folder = %path.display(),
            "created meeting folder"
        );

        Ok(Self {
            path,
            id: meeting_id,
        })
    }

    /// Build a handle for a meeting folder ASSUMED to already exist at
    /// `{root}/{meeting_id}/` — pure path construction, no I/O, no existence
    /// check. The one place that knows the on-disk layout (`{root}/{uuid}/`),
    /// for callers that need a path into an existing folder rather than to
    /// create one — use [`Self::create`] for a brand-new folder,
    /// [`Self::ensure`] to idempotently create one, or
    /// [`Self::open_existing`] when the folder's absence must be an error.
    pub fn open(root: &Path, meeting_id: MeetingId) -> Self {
        Self {
            path: root.join(meeting_id.0.to_string()),
            id: meeting_id,
        }
    }

    /// Open a handle to an already-existing per-meeting directory.
    ///
    /// Fails with `Error::MeetingNotFound` if the folder is absent — unlike
    /// [`Self::create`], this never creates anything, and unlike
    /// [`Self::open`] it checks. The seam for promoting an existing "New
    /// meeting" prep draft to an active recording: the folder (and its
    /// `metadata.json` + `notes.ydoc`) already exist from draft creation,
    /// only the audio capture is new.
    pub fn open_existing(root: &Path, meeting_id: MeetingId) -> AppResult<Self> {
        let path = root.join(meeting_id.0.to_string());

        if !path.exists() {
            return Err(Error::MeetingNotFound(meeting_id).into());
        }

        Ok(Self {
            path,
            id: meeting_id,
        })
    }

    /// Absolute path to the meeting folder.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The `{root}` this folder was created/opened under — `self.path`'s
    /// parent. Always `Some` in practice (`path` is always `root.join(uuid)`);
    /// `AppResult` only to give callers a real error instead of a panic on
    /// the theoretical case of a root with no parent component.
    pub fn meetings_root(&self) -> AppResult<&Path> {
        self.path
            .parent()
            .ok_or_else(|| minutist_common::AppError::Internal {
                context: "meeting folder has no parent; cannot resolve meetings_root".to_string(),
            })
    }

    /// The `MeetingId` this folder was created for.
    pub fn id(&self) -> MeetingId {
        self.id
    }

    /// Path to `audio.opus` within the folder.
    pub fn audio_path(&self) -> PathBuf {
        self.path.join("audio.opus")
    }

    /// Path to `metadata.json` within the folder.
    pub fn metadata_path(&self) -> PathBuf {
        self.path.join("metadata.json")
    }

    /// Path to `transcript.json` within the folder.
    pub fn transcript_path(&self) -> PathBuf {
        self.path.join("transcript.json")
    }

    /// Path to `summary.md` within the folder.
    ///
    /// `summary.md` holds the markdown summary produced by `summariser`
    /// (Phase 5). The read/write I/O lives in `persistence::summary`; the file
    /// is written by `summariser` via `persistence`.
    pub fn summary_path(&self) -> PathBuf {
        self.path.join("summary.md")
    }

    /// Path to `notes.json` within the folder.
    ///
    /// `notes.json` holds the opaque Tiptap document (see [`crate::NotesStore`]).
    /// It is written by `NotesStore`, never by `persistence`'s `MeetingWriter`.
    pub fn notes_path(&self) -> PathBuf {
        self.path.join("notes.json")
    }

    /// Path to `notes.md` within the folder.
    ///
    /// `notes.md` holds the markdown rendering of the notes document, written
    /// alongside `notes.json` by [`crate::NotesStore`].
    pub fn notes_md_path(&self) -> PathBuf {
        self.path.join("notes.md")
    }

    /// Path to `translations.json` within the folder.
    ///
    /// `translations.json` holds per-language translations of transcript
    /// segments, indexed by segment position. It is a derived sidecar written
    /// by the translation commands in `ipc-bridge`; `write_transcript` clears
    /// it automatically when the transcript is replaced. See
    /// `persistence::translations`.
    pub fn translations_path(&self) -> std::path::PathBuf {
        self.path.join("translations.json")
    }

    /// Ensure a meeting folder exists at `{root}/{uuid}/`, seeding a minimal
    /// `metadata.json` when it is absent, and return its path. Idempotent: an
    /// existing folder (and an existing `metadata.json`) is left untouched.
    ///
    /// This is the seam a sync receiver calls before merging an inbound document
    /// for a meeting this device has never seen: a brand-new meeting arriving from
    /// a paired device must not fail for want of its folder. `persistence` stays
    /// the sole owner of folder + projection writes, so the receiver routes the
    /// folder/metadata creation through here rather than touching the layout
    /// itself. The seeded metadata is a placeholder — `uuid`, the current time as
    /// `started_at`, an empty title, and the standard 16 kHz mono Opus
    /// `audio_format` — that the authoritative `metadata.json` overwrites when it
    /// later syncs across (a metadata/media payload, a separate slice). It exists
    /// only so the folder is a valid meeting on disk the moment notes land in it.
    ///
    /// Unlike [`Self::create`], this does NOT fail when the folder already exists;
    /// the converged steady state of a paired device is that the folder is already
    /// there, and re-running a sync must be a no-op.
    pub fn ensure(root: &Path, meeting_id: MeetingId) -> AppResult<PathBuf> {
        let path = root.join(meeting_id.0.to_string());

        let freshly_created = !path.exists();
        std::fs::create_dir_all(&path)
            .map_err(Error::Io)
            .map_err(minutist_common::AppError::from)?;

        // Serialise the check-then-seed against every other `metadata.json`
        // writer for this meeting (the `persistence::meeting_ops` RMW ops): the
        // placeholder seed must not clobber — or be clobbered by — a concurrent
        // authoritative write. Held only across the synchronous check + write,
        // never an `.await` (this fn is sync). See `crate::metadata_lock`.
        let metadata_path = path.join("metadata.json");
        let seed_lock = crate::metadata_lock(meeting_id);
        let _seed_guard = seed_lock.lock().expect("metadata lock poisoned");
        if !metadata_path.exists() {
            let placeholder = MeetingMeta {
                uuid: meeting_id,
                title: String::new(),
                started_at: now_iso8601(),
                ended_at: None,
                duration_ms: 0,
                speaker_count: 0,
                audio_format: AudioFormat {
                    codec: "opus".to_string(),
                    sample_rate: 16_000,
                    channels: 1,
                    bitrate_kbps: Some(32),
                },
                asr_model: None,
                llm_model: None,
                diarizer: None,
                speaker_names: std::collections::BTreeMap::new(),
                notes_format: 0,
                collection_id: None,
                // Inbound placeholder defaults to `Local` (the ProcessingLifecycle
                // default). We never guess `PendingProcessing` here: the lifecycle
                // sync exchange overwrites this with the source host's
                // authoritative state, and a `Processed` meeting synced for viewing
                // must not look adoptable. See
                // planning/DESIGN_processing-lifecycle.md §7 Q4.
                processing: Default::default(),
                // Never treat a fresh inbound-sync arrival as a resumable
                // draft — `true` is the safe default so this device does not
                // itself start recording into a folder it did not originate.
                // NOT a converged value: `recording_started` is not carried
                // in the meta CRDT, so a peer syncing an ORIGIN's still-
                // unpromoted "New meeting" draft (title/notes, no audio) ends
                // up with `true` here regardless — a known gap, not a
                // guarantee this placeholder can make. See
                // `MeetingMeta::recording_started`.
                recording_started: true,
                // Never adopted-and-deleted before the origin's real
                // `deletion` state syncs in — the discovery exchange
                // overwrites this with the source host's authoritative
                // state, mirroring `processing` above.
                deletion: Default::default(),
                pauses: None,
                app_version: String::new(),
            };
            crate::write_metadata(&path, &placeholder)?;
        }

        if freshly_created {
            tracing::info!(
                target: "notes-crdt",
                folder = %path.display(),
                "ensured inbound meeting folder (seeded placeholder metadata)"
            );
        }

        Ok(path)
    }

    /// Path to the `assets/` subdirectory within the folder.
    ///
    /// `assets/` holds pasted/dropped note image files (see
    /// `persistence::save_note_asset`). The files are referenced from
    /// `notes.json` by bare filename (a portable, machine-independent reference)
    /// so the meeting folder — including `assets/` — can be copied to another
    /// machine and the notes still resolve. The directory is created lazily by
    /// `persistence::save_note_asset`, and removed wholesale by
    /// `persistence::meeting_ops::delete_meeting`'s `remove_dir_all` (no extra
    /// cleanup).
    pub fn assets_dir(&self) -> PathBuf {
        self.path.join("assets")
    }

    /// Path to the `attachments/` subdirectory within the folder.
    ///
    /// `attachments/` holds uploaded document originals
    /// (`<sha256>.<ext>`) and their converted markdown siblings
    /// (`<sha256>.md`), plus the `attachments.json` manifest. The
    /// directory is created lazily by `persistence::save_attachment_original`
    /// and removed wholesale by `persistence::meeting_ops::delete_meeting`'s
    /// `remove_dir_all` (no extra cleanup). "attachments/" is used rather
    /// than "resources/" to avoid collision with the repo-root `resources/`
    /// directory.
    pub fn attachments_dir(&self) -> PathBuf {
        self.path.join("attachments")
    }

    /// Path to `attachments/attachments.json` — the manifest of all attachment
    /// rows for this meeting. Written atomically (tmp+rename) by
    /// `persistence::add_manifest_entry` / `persistence::remove_manifest_entry`
    /// / `persistence::set_entry_conversion`.
    pub fn attachments_manifest_path(&self) -> PathBuf {
        self.attachments_dir().join("attachments.json")
    }
}

/// The current UTC time as an ISO 8601 / RFC 3339 string, matching the
/// `started_at` format the orchestrator writes (`chrono::Utc::now().to_rfc3339()`).
fn now_iso8601() -> String {
    chrono::Utc::now().to_rfc3339()
}

/// A directory entry IS a meeting folder iff it is a directory whose name
/// parses as a UUID — a meeting UUID's string form never begins with a dot,
/// so this also rejects the dot-prefixed blob-store dir (`.blobs`). Returns
/// the parsed [`MeetingId`], or `None` for anything else (a file, a non-UUID
/// name, unrelated clutter).
///
/// The single "is this folder a meeting" predicate — [`list_meeting_ids`] and
/// `persistence::index`'s own directory scans (which need their own
/// `read_dir` error handling and so cannot delegate the whole scan) both
/// filter through this, so a folder is never a meeting to one and clutter to
/// another.
pub fn parse_meeting_dir(entry: &std::fs::DirEntry) -> Option<MeetingId> {
    if !entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
        return None;
    }
    let name = entry.file_name().to_str()?.to_string();
    Uuid::parse_str(&name).ok().map(MeetingId)
}

/// The meeting ids on disk — the `{uuid}` directories directly under `root`.
///
/// Non-meeting entries are skipped per [`parse_meeting_dir`]; an unreadable
/// `root` yields no ids.
///
/// This is the CANONICAL scan. It lives here, beside the meeting-folder layout it
/// enumerates, so the "which meetings does this device hold" question has one
/// implementation: `sync`'s discovery exchange, the `headless` hub, and the
/// producer-gate election loop all reach it (directly or via the `persistence`
/// re-export) rather than each keeping its own copy.
pub fn list_meeting_ids(root: &Path) -> Vec<MeetingId> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter_map(|entry| parse_meeting_dir(&entry))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::read_metadata;

    #[test]
    fn open_derives_the_path_without_touching_disk() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let id = MeetingId::new();

        let folder = MeetingFolder::open(dir.path(), id);
        assert_eq!(folder.path(), dir.path().join(id.0.to_string()));
        assert_eq!(folder.id(), id);
        assert!(
            !folder.path().exists(),
            "open must not create the folder on disk"
        );
    }

    #[test]
    fn ensure_creates_folder_and_seeds_metadata() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let id = MeetingId::new();

        let path = MeetingFolder::ensure(dir.path(), id).expect("ensure");
        assert!(path.is_dir(), "the meeting folder must exist");
        assert!(
            path.join("metadata.json").is_file(),
            "a placeholder metadata.json must be seeded"
        );

        let meta = read_metadata(&path).expect("read seeded metadata");
        assert_eq!(meta.uuid, id);
        assert!(
            meta.title.is_empty(),
            "the placeholder carries no title until the authoritative metadata syncs"
        );
        assert!(
            meta.recording_started,
            "an inbound-sync placeholder must never look like a resumable draft"
        );
    }

    #[test]
    fn open_existing_rejects_an_absent_folder() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let id = MeetingId::new();
        assert!(
            MeetingFolder::open_existing(dir.path(), id).is_err(),
            "open_existing must not create a folder that isn't there"
        );
    }

    #[test]
    fn open_existing_opens_a_folder_created_by_create() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let id = MeetingId::new();
        let created = MeetingFolder::create(dir.path(), id).expect("create");
        let opened = MeetingFolder::open_existing(dir.path(), id).expect("open_existing");
        assert_eq!(created.path(), opened.path());
        assert_eq!(opened.id(), id);
    }

    #[test]
    fn ensure_is_idempotent_and_preserves_existing_metadata() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let id = MeetingId::new();

        // First call seeds the placeholder; overwrite it with a real title to
        // stand in for the authoritative metadata having synced across.
        let path = MeetingFolder::ensure(dir.path(), id).expect("first ensure");
        let mut meta = read_metadata(&path).expect("read seeded metadata");
        meta.title = "Real meeting".to_string();
        crate::write_metadata(&path, &meta).expect("overwrite metadata");

        // A second ensure (a re-sync of the same meeting) must not clobber it.
        let path2 = MeetingFolder::ensure(dir.path(), id).expect("second ensure");
        assert_eq!(path, path2);
        let reloaded = read_metadata(&path2).expect("read metadata after re-ensure");
        assert_eq!(
            reloaded.title, "Real meeting",
            "ensure must leave an existing metadata.json untouched"
        );
    }

    #[test]
    fn ensure_succeeds_where_create_would_reject() {
        // `create` rejects a pre-existing folder; `ensure` is the converged-steady
        // -state path and must succeed on it (a re-sync of an already-present
        // meeting).
        let dir = tempfile::TempDir::new().expect("tempdir");
        let id = MeetingId::new();
        MeetingFolder::create(dir.path(), id).expect("create");
        assert!(
            MeetingFolder::create(dir.path(), id).is_err(),
            "create must reject an existing folder"
        );
        MeetingFolder::ensure(dir.path(), id).expect("ensure on an existing folder");
    }

    #[test]
    fn list_meeting_ids_finds_uuid_dirs_and_skips_others() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let root = tmp.path();
        let a = MeetingId::new();
        std::fs::create_dir(root.join(a.0.to_string())).expect("mk uuid dir");
        std::fs::create_dir(root.join(".blobs")).expect("mk .blobs");
        std::fs::create_dir(root.join("not-a-uuid")).expect("mk non-uuid dir");
        std::fs::write(root.join("loose-file"), b"x").expect("mk loose file");
        assert_eq!(list_meeting_ids(root), vec![a]);
    }

    #[test]
    fn list_meeting_ids_empty_for_absent_or_empty_root() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        assert!(list_meeting_ids(tmp.path()).is_empty());
        assert!(list_meeting_ids(&tmp.path().join("does-not-exist")).is_empty());
    }
}
