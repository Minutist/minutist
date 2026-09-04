//! The peer-to-peer notes-sync IPC surface (WS4-B S5).
//!
//! The webview drives manual sync through these commands; the sync engine's
//! live state and per-meeting transfer progress ride
//! `AppEvent::{SyncProgress, SyncReady, SyncError}` on the existing event bus
//! (no second event registration). Sync turns on automatically once the
//! device signs in ([`crate::account`]) — there is no separate enable
//! toggle and no manual device pairing exposed here; that existed only as
//! an interim mechanism before account sign-in shipped.
//!
//! # Why a trait seam
//!
//! `ipc-bridge` must NOT depend on `sync` (the dependency table keeps the sync
//! crate a near-leaf, and `sync` pulls in iroh). The actual endpoint + pairing +
//! notes-sync logic lives in `sync` and is wired in `app-main` behind the
//! `connected` feature. So this module defines [`SyncControl`] — an async trait
//! the command handlers call — and `app-main` injects a connected implementation
//! that holds the `sync` types. The free build (and any connected build before a
//! sync engine is started) gets [`DisabledSync`], a no-op that reports `Disabled`
//! and rejects sync operations as unsupported, so the commands compile and
//! behave gracefully with no sync engine present.
//!
//! The trait object lives in [`IpcState::sync`](crate::IpcState). The commands
//! never touch `sync` types directly — only [`SyncControl`] and the IPC-facing
//! shapes below. This mirrors the account seam in [`crate::account`].

use std::sync::Arc;

use async_trait::async_trait;
use minutist_common::{AppError, AppResult, HostRef, MeetingId, SyncStatus};
use serde::{Deserialize, Serialize};
use specta::Type;

use crate::IpcState;
use tauri::State;

/// One peer the account directory has offered that has not yet been confirmed
/// or refused, with the six-digit code to compare against that device's own
/// screen. Mirrors `sync::PendingEnrolment` across the trait-seam boundary —
/// plain strings only, so this crate never needs an `iroh` or crypto type
/// (0054 gap 3).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct PendingEnrolment {
    pub peer_id: String,
    pub safety_code: String,
}

/// The device-confirmation snapshot for the Settings → Sync pane (0054 gap 3).
/// `self_enrolled == false` on its own is NOT a prompt — it also covers
/// "waiting for another device to confirm this one," indistinguishable from
/// "the account directory hasn't been polled yet." Only a non-empty `pending`
/// list is ever a decision this device must make.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct EnrolmentSnapshot {
    pub self_enrolled: bool,
    pub pending: Vec<PendingEnrolment>,
}

/// The control surface `app-main` injects so the IPC commands can drive the sync
/// engine without `ipc-bridge` depending on `sync`.
///
/// All methods are `async` (they perform network I/O or await the engine). The
/// implementation is responsible for emitting `AppEvent::{SyncProgress,
/// SyncReady, SyncError}` as transfers run; the commands only request actions and
/// read the status.
#[async_trait]
pub trait SyncControl: Send + Sync {
    /// The sync engine's current live state. Never errors — a disabled engine
    /// reports [`SyncStatus::Disabled`].
    async fn status(&self) -> SyncStatus;

    /// This device's identity for cross-device merge arbitration — stamped on
    /// a meeting's [`minutist_common::DeletionState`] by [`crate::commands::delete_meeting`]
    /// / `restore_meeting`, mirroring the production `HostRef(endpoint_id().to_string())`
    /// shape `crates/election` uses for `ProcessingClaim`. Infallible — a
    /// soft-delete/restore must succeed even while the engine is mid-dial or
    /// disabled: [`DisabledSync`] returns a fixed placeholder (there is nothing
    /// to disambiguate against when this device never syncs), and a connected
    /// implementation whose engine has not yet bound does the same.
    async fn host_ref(&self) -> HostRef;

    /// Trigger a notes sync for one meeting with the paired peers. Progress and
    /// completion arrive on the event bus (`SyncProgress` / `SyncReady`), not the
    /// return value; an error here means the sync could not be started.
    async fn sync_now(&self, meeting_id: MeetingId) -> AppResult<()>;

    /// Best-effort: unpin `meeting_id`'s media + derived-artifact blobs from the
    /// local blob store (so the bytes become GC-eligible) after its folder has
    /// already been deleted. Called from [`crate::commands::delete_meeting`]. A
    /// free build, or a connected build whose sync engine has not started, is a
    /// no-op — [`DisabledSync`] never errors here, since the meeting is gone
    /// either way and there is nothing more this call could accomplish.
    async fn delete_meeting_blobs(&self, meeting_id: MeetingId) -> AppResult<()>;

    /// Enable or disable the sync engine (and, transitively, the producer-gate
    /// election loop it starts once bound). Called alongside a successful
    /// sign-in (`true`) or account deletion (`false`) from [`crate::account`]
    /// — signing in is the only thing that turns sync on.
    ///
    /// `true` starts the engine if it is not already running or starting
    /// (idempotent — a re-enable, or a race between two calls, never
    /// double-spawns it). `false` persists the disabled setting via
    /// `settings.connector_enabled`; an implementation MAY leave an
    /// already-started engine running (there is no requirement here to tear
    /// one down — see [`DisabledSync`] and the connected implementation's doc
    /// for what each actually does). Never errors: a start failure is logged
    /// and reflected in [`Self::status`].
    async fn set_enabled(&self, enabled: bool) -> AppResult<()>;

    /// The device-confirmation snapshot for the Settings → Sync pane (0054
    /// gap 3). Never errors — an engine not yet bound reports
    /// `self_enrolled: false, pending: []`, same spirit as [`Self::status`]
    /// never erroring.
    async fn enrolment_status(&self) -> AppResult<EnrolmentSnapshot>;

    /// Record that the user confirmed `peer_id` is a device they own.
    /// Records only — no dial. The account-refresh loop's existing
    /// `deliver_pending_keys()` sweep (already running every poll) hands the
    /// peer the content key on its own once it's reachable; this must NOT be
    /// wired to the dialing `confirm_and_offer` engine method, which can hang
    /// on a sleeping peer.
    async fn confirm_enrolment(&self, peer_id: String) -> AppResult<()>;

    /// Record that the user refused `peer_id` and drop it from the peer
    /// directory. Does not revoke a key it already holds — nothing rotates
    /// the account content key yet.
    async fn refuse_enrolment(&self, peer_id: String) -> AppResult<()>;
}

/// The no-op sync control used by the free build and by a connected build with
/// no sync engine wired. Always reports `Disabled` and rejects sync operations
/// as unsupported, so the commands behave gracefully with no engine present.
pub struct DisabledSync;

/// The message every rejecting [`DisabledSync`] method returns, so the UI shows a
/// single consistent reason.
const SYNC_UNAVAILABLE: &str = "sync not available in this build";

#[async_trait]
impl SyncControl for DisabledSync {
    async fn status(&self) -> SyncStatus {
        SyncStatus::Disabled
    }

    async fn host_ref(&self) -> HostRef {
        // Never compared against another device's — this build never syncs.
        HostRef("local".to_string())
    }

    async fn sync_now(&self, _meeting_id: MeetingId) -> AppResult<()> {
        Err(minutist_common::AppError::Unsupported {
            context: SYNC_UNAVAILABLE.to_string(),
        })
    }

    async fn delete_meeting_blobs(&self, _meeting_id: MeetingId) -> AppResult<()> {
        // No blob store in this build — nothing to unpin. Never an error: the
        // meeting folder is already gone by the time this is called, so a free
        // build has genuinely finished the deletion.
        Ok(())
    }

    async fn set_enabled(&self, _enabled: bool) -> AppResult<()> {
        // No engine in this build — nothing to start or stop.
        Ok(())
    }

    async fn enrolment_status(&self) -> AppResult<EnrolmentSnapshot> {
        Ok(EnrolmentSnapshot {
            self_enrolled: false,
            pending: Vec::new(),
        })
    }

    async fn confirm_enrolment(&self, _peer_id: String) -> AppResult<()> {
        Err(AppError::Unsupported {
            context: SYNC_UNAVAILABLE.to_string(),
        })
    }

    async fn refuse_enrolment(&self, _peer_id: String) -> AppResult<()> {
        Err(AppError::Unsupported {
            context: SYNC_UNAVAILABLE.to_string(),
        })
    }
}

/// The default sync control: a [`DisabledSync`] behind an `Arc`. `app-main`
/// constructs `IpcState.sync` with this in the free build (and as the initial
/// value in the connected build before a sync engine is injected).
pub fn disabled_sync() -> Arc<dyn SyncControl> {
    Arc::new(DisabledSync)
}

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------

/// The sync engine's current live status for the Settings → Sync pane.
#[tauri::command]
#[specta::specta]
pub async fn sync_status(state: State<'_, IpcState>) -> AppResult<SyncStatus> {
    Ok(state.connected.sync.status().await)
}

/// Trigger a notes sync for one meeting with the paired peers. Progress and
/// completion arrive on the event bus (`AppEvent::SyncProgress` / `SyncReady`).
#[tauri::command]
#[specta::specta]
pub async fn sync_now(state: State<'_, IpcState>, meeting_id: MeetingId) -> AppResult<()> {
    state.connected.sync.sync_now(meeting_id).await
}

/// The device-confirmation snapshot for the Settings → Sync pane (0054 gap 3).
#[tauri::command]
#[specta::specta]
pub async fn sync_enrolment_status(state: State<'_, IpcState>) -> AppResult<EnrolmentSnapshot> {
    state.connected.sync.enrolment_status().await
}

/// Confirm a pending peer is a device the user owns. Records the decision;
/// the account-refresh loop delivers the content key once the peer is
/// reachable — this never dials.
#[tauri::command]
#[specta::specta]
pub async fn sync_confirm_enrolment(state: State<'_, IpcState>, peer_id: String) -> AppResult<()> {
    state.connected.sync.confirm_enrolment(peer_id).await
}

/// Refuse a pending peer. Does not revoke a key it already holds.
#[tauri::command]
#[specta::specta]
pub async fn sync_refuse_enrolment(state: State<'_, IpcState>, peer_id: String) -> AppResult<()> {
    state.connected.sync.refuse_enrolment(peer_id).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use minutist_common::AppError;

    #[tokio::test]
    async fn disabled_sync_reports_disabled_and_rejects_operations() {
        let s = DisabledSync;
        assert_eq!(s.status().await, SyncStatus::Disabled);
        assert!(matches!(
            s.sync_now(MeetingId::new()).await,
            Err(AppError::Unsupported { .. })
        ));
        assert!(s.delete_meeting_blobs(MeetingId::new()).await.is_ok());
        assert!(s.set_enabled(true).await.is_ok());
    }

    #[tokio::test]
    async fn disabled_sync_reports_empty_enrolment_and_rejects_decisions() {
        let s = DisabledSync;
        assert_eq!(
            s.enrolment_status().await.unwrap(),
            EnrolmentSnapshot {
                self_enrolled: false,
                pending: Vec::new(),
            }
        );
        assert!(matches!(
            s.confirm_enrolment("peer".to_string()).await,
            Err(AppError::Unsupported { .. })
        ));
        assert!(matches!(
            s.refuse_enrolment("peer".to_string()).await,
            Err(AppError::Unsupported { .. })
        ));
    }

    #[tokio::test]
    async fn disabled_sync_helper_constructs_a_disabled_control() {
        let s = disabled_sync();
        assert_eq!(s.status().await, SyncStatus::Disabled);
    }
}
