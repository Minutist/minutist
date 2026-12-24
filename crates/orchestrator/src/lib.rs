//! `orchestrator` — the live recording state machine and its offline
//! companion passes.
//!
//! Owns the recording lifecycle (start / pause / resume / stop), wires
//! `audio-capture → vad-chunker → asr-transcribe-cpp → persistence`, resolves
//! ASR selection and placement, kicks off `diarizer` on stop, and fans out
//! `AppEvent` (transcript-segment-appended, meter-level, state-changed,
//! recording-clock, diarization-complete, …) that `ipc-bridge` forwards to the
//! webview.
//!
//! This is the **thorniest crate** in the workspace: it is the one place that
//! wires `audio-capture`, `vad-chunker`, `asr-transcribe-cpp`, `diarizer`,
//! `model-registry`, `persistence`, and `settings` together into one state
//! machine. A change to any one of those crates that affects the live
//! pipeline's shape (buffering, flush cadence, event ordering) is an
//! orchestration-owner decision here, not something a parallel change to the
//! upstream crate alone can settle.
//!
//! ## Dependency shape
//!
//! `orchestrator → { audio-capture, vad-chunker, asr-transcribe-cpp, diarizer,
//! model-registry, persistence, settings }` (see `Cargo.toml`). It
//! is the only crate below `ipc-bridge` allowed to depend on `model-registry`
//! AND `diarizer` AND `persistence` simultaneously: the live pipeline needs
//! model resolution (ASR + diarize models), audio persistence, and the
//! diarizer's clustering pipeline all in the same place to keep the
//! `model-registry` edge out of `diarizer` and `agent-tools` (see the
//! `diarizer` crate's dependency-boundary note, and the transcribe/relisten
//! surfaces below). It does **not** depend on `summariser` — `ipc-bridge`
//! loads the summariser directly (`ensure_model_path` resolves the model
//! directory here, but the summariser itself is opened by `ipc-bridge`) — nor
//! on `ipc-bridge` itself, so no `tauri::*` import is reachable from this
//! crate (see "No Tauri" below).
//!
//! ## "New meeting" prep drafts (see `persistence`)
//!
//! [`Orchestrator::start`] takes `(meeting_id, device_id)`: `meeting_id` is
//! always caller-supplied — either an existing "New meeting" prep draft
//! (created ahead of time by `ipc-bridge`'s `create_meeting` IPC command) or,
//! for the auto-start-immediately setting, a draft created by that same
//! command called immediately beforehand — never minted inside `start()`
//! itself. `start()` promotes the draft to an actively-recording meeting via
//! [`persistence::MeetingWriter::open_for_recording`] rather than
//! [`persistence::MeetingWriter::open`].
//!
//! A prep draft with no active capture has no representation of its own in
//! `RecordingState`/`InternalState`: it stays `Idle` from the orchestrator's
//! point of view, and the orchestrator only learns the meeting exists at the
//! moment `start()` promotes it. Title/notes/attachment edits made during the
//! prep phase converge through the draft's `notes.ydoc`, independent of this
//! crate.
//!
//! [`Orchestrator::stop`]'s title has three sources, in priority order: the
//! live `pending_title` set mid-recording via
//! [`Orchestrator::set_pending_title`] wins if present and non-blank;
//! otherwise whatever title is already on disk (e.g. one set via
//! `rename_meeting` during the prep phase, before recording ever started);
//! only when neither is set does it fall back to the synthesized `Recording
//! <timestamp>` default. The on-disk title must be read back explicitly for
//! this fallback to take effect: `stop()`'s `metadata.json` write is a raw
//! overwrite of the `MeetingMeta` it builds, so without that read-back a
//! prep-phase title would be silently clobbered by the synthesized default.
//!
//! ## Live pipeline
//!
//! The live pipeline is VAD → batched-VAD accumulator → ASR →
//! `AppEvent::TranscriptSegment`, with an additive live diarizer hint layered
//! on top:
//! - The capture-drain runner (`runner` module, private — see its module doc)
//!   feeds sample batches through a `VadChunker`, accumulates VAD segments
//!   with zero-padded gap capping, and flushes to a separate ASR worker task
//!   on a size/latency/end-of-stream trigger. See `runner.rs`'s module doc and
//!   `architecture/cross-cutting.md` "ASR chunking constraint".
//! - When `diarization_enabled` is on and the embedding model is locally
//!   available (no download, no block), an `Arc<OnlineDiarizer>` assigns a
//!   sticky speaker label to each VAD segment as it closes, threaded through
//!   to `Segment::speaker_id`. This is a best-effort, additive hint only.
//! - The runner emits a throttled `AppEvent::RecordingClock { clock_ms }`
//!   (~5 Hz) on the sample-receive path, `clock_ms` being the pause-EXCLUDING
//!   capture-sample clock the notes editor uses to stamp paragraph anchors
//!   (see `architecture/cross-cutting.md` "Notes paragraph-anchor clock").
//! - A user-typed title set mid-recording (`set_pending_title`) is consumed by
//!   `stop()` in place of the synthesized `Recording <timestamp>` default; it
//!   is user content and is never logged.
//! - `pause`/`resume`/`stop` deliver their writer commands to the runner via
//!   an awaited channel `send()` — back-pressured, never dropped, since a lost
//!   pause/resume command would desynchronise the encoder-pause silence from
//!   the pause-excluding timeline. Both stop paths (Recording-stop and
//!   paused-stop) drain every sample batch still queued in the channel
//!   through the writer AND the VAD before finalising, so a batch accepted
//!   just before a stop is never stranded.
//!
//! ## On-stop diarization (the `orchestrator → diarizer` edge)
//!
//! The orchestrator owns the diarizer's lifecycle end to end: it resolves
//! both model directories via `model-registry` and opens a `SherpaDiarizer`,
//! keeping the `model-registry` edge out of `diarizer` (which takes only
//! resolved `&Path`s — see that crate's doc). Diarization is **decoupled**
//! from `stop()`: `stop()` finalises and returns the meeting un-diarized the
//! instant it is on disk, and — when the user's `diarization_enabled` setting
//! (surfaced via [`Orchestrator::diarization_enabled`]) is true — `ipc-bridge`
//! spawns [`Orchestrator::rediarize`] in the background afterward, so a slow
//! or hung diarization pass can never wedge `stop()` or hide the meeting.
//!
//! ## Offline surfaces
//!
//! Beyond the live state machine, this crate exposes offline, `Idle`-only
//! (claim-guarded) operations over a previously-recorded meeting, all
//! rejecting a concurrent live recording or another offline op with
//! `AppError::InvalidInput`:
//! - [`Orchestrator::re_transcribe`] — re-runs ASR over the stored
//!   `audio.opus` through the same batched-VAD machinery the live path uses,
//!   rewriting `transcript.json`. Also run as an automatic background repair
//!   after `stop()` when the live transcript fell behind.
//! - [`Orchestrator::rediarize`] — re-runs diarization (with the #0015
//!   re-ASR split of mixed segments) over the existing transcript; this IS the
//!   on-stop pass, auto-triggered.
//! - [`Orchestrator::reprocess`] — re-transcribe THEN re-diarize under one
//!   claim, so no `Idle` window opens between the two sub-steps.
//! - [`Orchestrator::transcribe_pcm_window`] and
//!   [`Orchestrator::extract_segment_wav`] — read-only, take no offline claim
//!   (safe during a live recording), and back the agent `relisten_section`
//!   tool and the transcript pane's per-segment playback control
//!   respectively.
//! - [`Orchestrator::enrol_voiceprint`] — builds a speaker voiceprint centroid
//!   from the word-level eligible clips of a finished meeting and enrols it into
//!   a `VoiceprintStore` passed in by `ipc-bridge`.
//!
//! All of these translate between the transcript's pause-EXCLUDING clock and
//! the decoded audio's pause-INCLUDING clock via `runner::pcm_window_for_excluding_range`
//! (`pub(crate)`), and keep the `model-registry` resolution edge inside this
//! crate so callers like `agent-tools` never reach `model-registry` directly.
//!
//! ## Test seams
//!
//! Test-only constructor and driver variants are consolidated behind one
//! `#[cfg(any(test, feature = "test-source"))]` seam per production entry
//! point (`re_transcribe_with_backend`, `rediarize_with_split_inputs`,
//! `transcribe_pcm_window_with_backend`, `start_with_streams_and_backend`),
//! each delegating to the same inner implementation the production path uses
//! with a caller-supplied `AsrBackend`/turns stub in place of a resolved
//! model — so the default (model-free) test suite exercises the real
//! machinery without a multi-GB model on disk. See `test_support` and
//! `tests/` for the integration-test harnesses built on these seams.
//!
//! ## Threading model
//!
//! - `Orchestrator` is `Send + Sync` and intended to live behind an `Arc`.
//! - A `tokio::sync::Mutex<OrchestratorInner>` serialises state transitions.
//! - The capture-drain runner runs as one `tokio::task::spawn_blocking` task
//!   per recording session. It owns `AudioStreams`, `MeetingWriter`, and
//!   `VadChunker`.
//! - A separate `spawn_blocking` ASR worker drains flush payloads from the
//!   runner via a shared bounded queue (`Arc<Mutex<VecDeque>>` + `Notify`,
//!   capacity 4) with drop-oldest backpressure: on overflow the runner pops
//!   the OLDEST pending flush (a self-healing, log-only WARN — not a UI error).
//!   Audio is preserved in `audio.opus`, and the `incomplete` flag drives a
//!   post-stop re-transcribe that restores the dropped flush's transcript. See
//!   `runner.rs`.
//! - Events are broadcast via `tokio::sync::broadcast::channel(256)`.
//!   Slow subscribers drop old events (broadcast semantics); a `tracing::warn!`
//!   fires when a subscriber reports lag.
//!
//! ## Tracing
//!
//! All log calls use `target: "orchestrator"`.
//!
//! ## No Tauri
//!
//! This crate does **not** import `tauri::*`. Tauri glue lives only in
//! `ipc-bridge` and `app-main`.

mod diarize_pipeline;
pub mod error;
pub mod matcher;
mod runner;
mod state;

#[cfg(any(test, feature = "test-source"))]
pub mod test_support;

#[cfg(test)]
mod tests;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use audio_capture::AudioCaptureManager;
use chrono::{DateTime, Utc};
use diarize_pipeline::{
    centroid_from_windows, run_diarization_blocking, timeline_jaccard, total_speech_ms,
    voiceprint_windows_for_label, DiarizationJob, TIMELINE_JACCARD_THRESHOLD,
};
use diarizer::OnlineDiarizer;
#[cfg(feature = "test-source")]
use diarizer::SpeakerTurn;
use minutist_common::{
    AppError, AppEvent, AppResult, AsrBackend, AudioFormat, MeetingId, MeetingListEntry,
    MeetingMeta, ModelDescriptor, ModelId, ModelStatus, RecordingState, Segment,
};
use model_registry::ModelRegistry;
use persistence::{MeetingIndex, MeetingWriter};
use settings::SettingsHandle;
use state::{
    transition_finalising, transition_idle, transition_offline_claim, transition_offline_release,
    transition_pause, transition_resume, transition_start, transition_stop, InternalState,
};
use tokio::sync::{broadcast, Mutex, Semaphore};

pub use error::Error;

// ---------------------------------------------------------------------------
// Orchestrator
// ---------------------------------------------------------------------------

/// Maximum span of a single transcript "play segment" / re-listen clip
/// (`extract_segment_wav`). A transcript segment is a VAD chunk — seconds — so
/// this is generous; its purpose is to cap the WAV a `meetingrecording:` request
/// can produce, so a crafted oversized `end_ms` cannot be amplified (via the
/// pause-window clamp) into a whole-region decode/encode.
const MAX_RELISTEN_CLIP_MS: u64 = 300_000;

/// Concurrent whole-file decodes permitted on the re-listen cache-miss path.
const RELISTEN_DECODE_CONCURRENCY: usize = 2;

/// Depth of the resampled-sample channel passed to [`AudioManager::start`]. Deep
/// (≈ several seconds of batches) on purpose: the consumer stalls during the
/// model-load burst at record start, and a shallow channel would back-pressure
/// the capture forwarder into drop-flooding (truncating the recording). Deep
/// buffering rides the stall — the backlog drains once models load, losing no
/// audio. Partner of `audio-capture`'s `RAW_RING_CAPACITY` (the raw-frame ring).
const CAPTURE_SAMPLE_CHANNEL_DEPTH: usize = 512;

/// Depth of the level-meter channel passed to [`AudioManager::start`]; small —
/// meter updates are advisory and only the newest value matters.
const CAPTURE_METER_CHANNEL_DEPTH: usize = 64;

/// The automatic post-stop reprocess loss-guard threshold (#0075): when the
/// AUTOMATIC reprocess produces less than `1 / AUTO_REPROCESS_MIN_TEXT_RATIO`
/// of the live transcript's text (Unicode scalar count), the fresh transcript
/// is treated as degraded — the live text is preserved and re-diarized
/// instead of being replaced. Applies ONLY to [`ReprocessMode::Automatic`];
/// explicit reprocesses never consult it.
const AUTO_REPROCESS_MIN_TEXT_RATIO: usize = 4;

/// Which kind of reprocess is running — whether the #0075 live-text loss guard
/// applies. `Automatic` is the post-stop background pass `stop_recording`
/// fires (guarded: never replaces a substantive live transcript with far less
/// text); `Explicit` is the user-triggered reprocess (unguarded — the user
/// asked for a redo and accepts whatever the re-transcribe produces).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReprocessMode {
    /// The automatic post-stop background pass (loss-guarded).
    #[default]
    Automatic,
    /// A user-triggered reprocess (unguarded — always replaces).
    Explicit,
}

/// What a reprocess did — `Fresh` when the fresh re-transcribed transcript
/// replaced the old one, `PreservedLiveText` when the #0075 guard tripped and
/// the live text was kept (and diarized) in its place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReprocessOutcome {
    /// The fresh transcript replaced the old one and was diarized.
    Fresh,
    /// The guard tripped: the fresh text collapsed far below the live
    /// transcript. The live text was preserved and diarized; the fresh
    /// segments were discarded (logged), and metadata is not stamped from
    /// them.
    PreservedLiveText,
}


/// The recording orchestrator. `Send + Sync`; intended to live in `Arc<Orchestrator>`.
pub struct Orchestrator {
    settings: SettingsHandle,
    persistence_root: PathBuf,
    model_registry: Arc<ModelRegistry>,
    /// Internal state machine, serialised by a mutex.
    inner: Mutex<OrchestratorInner>,
    /// Broadcast channel for `AppEvent`. Capacity 256 (~8 s of meter at 30 Hz).
    event_tx: broadcast::Sender<AppEvent>,
    /// Whether the most recent recording's live transcript was incomplete (the
    /// drop-oldest flush queue lost audio, or the stop-time drain timed out).
    /// `stop()` copies the runner's flag here; `ipc-bridge` reads it via
    /// `take_transcript_incomplete()` to decide whether to run a background
    /// re-transcribe of the complete `audio.opus`.
    last_transcript_incomplete: Arc<AtomicBool>,
    /// Process-held prewarmed ASR backend (live-test UX T2). [`Self::prewarm_asr`]
    /// loads a backend on `spawn_blocking` and stores its inference configuration
    /// alongside it. `start()` takes it only when model, language and placement
    /// match, otherwise it uses the lazy worker-init path. The synchronous mutex
    /// protects the `Send` but not `Sync` backend during brief take/insert access.
    #[allow(clippy::type_complexity)]
    prewarmed_asr:
        Arc<parking_lot::Mutex<Option<(runner::ResolvedAsrConfig, Box<dyn AsrBackend + Send>)>>>,
    /// Single-entry decoded-PCM cache for the transcript "play segment" /
    /// re-listen path ([`Self::extract_segment_wav`]). Holds the most-recently-
    /// played meeting's pause-INCLUDING f32 PCM **plus its pause-excluding
    /// kept-region table and the decode's truncation flag**, so rapid clicking
    /// through a meeting's segments (the manual-labelling workflow, #0023)
    /// decodes `audio.opus` AND runs the O(samples) pause scan once rather than
    /// once per click — each clip request then does only the cheap region→slice
    /// math. The source stamp invalidates cached prefixes after audio replacement.
    relisten_pcm_cache: StdMutex<Option<Arc<PlaybackAudio>>>,
    /// Caps concurrent whole-file decodes on the re-listen cache-miss path so a
    /// flood of `meetingrecording:` requests for distinct meetings cannot pile up
    /// unbounded full-file PCM allocations (defence-in-depth — the normal UI uses
    /// a single shared `<audio>`).
    relisten_decode_sem: Semaphore,
}

struct PlaybackAudio {
    meeting_id: MeetingId,
    source: Option<(u64, std::time::SystemTime)>,
    audio: persistence::DecodedAudio,
    regions: Vec<runner::KeptRegion>,
}

struct OrchestratorInner {
    state: InternalState,
    /// `AudioCaptureManager` held alive during a session. `AudioCaptureManager`
    /// is `Send` but not `Sync`; keeping it inside the mutex satisfies both.
    capture: Option<AudioCaptureManager>,
    /// Handle to the running drain task, present while Recording or Paused.
    runner: Option<runner::RunnerHandle>,
    /// Wall-clock instant the current recording started.
    started_at: Option<DateTime<Utc>>,
    /// User-typed meeting title captured DURING the live recording (via
    /// `set_pending_title`), consumed by `stop()` in place of the synthesized
    /// `Recording <timestamp>` default. `None` = unnamed → the default is used.
    /// Reset at `start()` so a title never bleeds across meetings.
    pending_title: Option<String>,
}

impl Orchestrator {
    /// Construct an `Orchestrator`.
    ///
    /// `persistence_root` is the directory under which per-meeting folders are
    /// created (typically `{app-data}/meetings/`). The caller resolves the
    /// platform app-data path; this crate carries no `tauri::*` dependency.
    ///
    /// `model_registry` is used by the live pipeline to locate and lazy-load
    /// the ASR model on the first flush.
    ///
    /// **Breaking change from Phase 1**: this constructor now requires a
    /// `model_registry` parameter. Callers in `src-tauri` must be updated
    /// (Stream E/F responsibility).
    pub fn new(
        settings: SettingsHandle,
        persistence_root: PathBuf,
        model_registry: Arc<ModelRegistry>,
    ) -> Self {
        let (event_tx, _) = broadcast::channel(256);
        Self::with_event_tx(settings, persistence_root, model_registry, event_tx)
    }

    /// Construct an `Orchestrator` sharing an externally-owned event bus.
    ///
    /// Used by `app-main` so the `ModelRegistry` and the orchestrator emit
    /// `AppEvent`s onto the *same* broadcast channel — the IPC forwarder
    /// subscribes once via [`subscribe_events`](Self::subscribe_events) and
    /// sees both orchestrator events (meter, state, transcript) and registry
    /// events (`ModelDownloadProgress`). Construct the channel, pass
    /// `event_tx.clone()` to `ModelRegistry::new`, and pass `event_tx` here.
    pub fn with_event_tx(
        settings: SettingsHandle,
        persistence_root: PathBuf,
        model_registry: Arc<ModelRegistry>,
        event_tx: broadcast::Sender<AppEvent>,
    ) -> Self {
        Orchestrator {
            settings,
            persistence_root,
            model_registry,
            inner: Mutex::new(OrchestratorInner {
                state: InternalState::Idle,
                capture: None,
                runner: None,
                started_at: None,
                pending_title: None,
            }),
            event_tx,
            last_transcript_incomplete: Arc::new(AtomicBool::new(false)),
            prewarmed_asr: Arc::new(parking_lot::Mutex::new(None)),
            relisten_pcm_cache: StdMutex::new(None),
            relisten_decode_sem: Semaphore::new(RELISTEN_DECODE_CONCURRENCY),
        }
    }

    // ------------------------------------------------------------------
    // Model registry surface
    // ------------------------------------------------------------------

    /// Snapshot the runtime status of all known models.
    ///
    /// Thin wrapper over `ModelRegistry::list_models` so that the IPC bridge
    /// does not need a direct `model-registry` dependency.
    pub fn list_models(&self) -> Vec<ModelStatus> {
        self.model_registry.list_models()
    }

    /// Ensure a model is downloaded and hash-verified.
    ///
    /// Wraps `ModelRegistry::ensure` for the webview first-run flow. Returns
    /// `Ok(())` when the model is ready for use.
    pub async fn ensure_model(&self, model_id: &ModelId) -> AppResult<()> {
        self.model_registry.ensure(model_id).await.map(|_| ())
    }

    /// Ensure a model is present and return its on-disk model **directory**.
    ///
    /// A thin wrapper over `ModelRegistry::ensure` (which downloads + verifies
    /// when absent and resolves to the per-model directory under
    /// `{app-data}/models/{kind}/{model-id}/`). `ipc-bridge`'s
    /// `summarise_meeting` calls this to resolve the selected LLM directory
    /// before locating the `.gguf` and opening the summariser — keeping the
    /// `model-registry` edge inside the orchestrator (there is **no**
    /// `orchestrator → summariser` edge; the summariser is loaded in
    /// `ipc-bridge`).
    pub async fn ensure_model_path(&self, model_id: &ModelId) -> AppResult<PathBuf> {
        self.model_registry.ensure(model_id).await
    }

    /// Live and offline transcription use the same model, language and placement policy.
    fn asr_config(&self) -> runner::ResolvedAsrConfig {
        self.asr_config_for_language(None)
    }

    fn asr_config_for_language(&self, language: Option<&str>) -> runner::ResolvedAsrConfig {
        let settings = self.settings.current();
        let (probe, plan) = minutist_common::probe_and_resolve_gpu_plan(settings.gpu_acceleration);
        runner::resolve_asr_config(
            language.unwrap_or(&settings.transcription_language),
            settings.asr_model_selection,
            settings.gpu_acceleration,
            probe.is_some(),
            plan,
        )
    }

    /// Cache a locally available backend for the next matching recording.
    pub async fn prewarm_asr(&self) {
        let asr_config = self.asr_config();
        // Reuse only when language, model selection and placement still match.
        {
            let mut guard = self.prewarmed_asr.lock();
            if guard
                .as_ref()
                .map(|(cached, _)| cached == &asr_config)
                .unwrap_or(false)
            {
                return;
            }
            // Release stale model memory before loading the replacement.
            guard.take();
        }

        let registry = Arc::clone(&self.model_registry);

        // Build off the async executor (the model load is heavy + synchronous).
        // Drive the async `init_asr_backend` on a current-thread runtime inside
        // the blocking closure, exactly as the re-transcribe path does.
        let built = tokio::task::spawn_blocking(
            move || -> Option<(runner::ResolvedAsrConfig, Box<dyn AsrBackend + Send>)> {
                let rt = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(r) => r,
                    Err(e) => {
                        tracing::warn!(target: "orchestrator", "prewarm runtime build failed: {e}");
                        return None;
                    }
                };
                match rt.block_on(runner::build_asr_backend_for_retranscribe(
                    &registry,
                    asr_config.clone(),
                )) {
                    Ok(Some(backend)) => Some((asr_config, backend)),
                    Ok(None) => {
                        tracing::info!(
                            target: "orchestrator",
                            "ASR prewarm skipped: routed model not downloaded yet"
                        );
                        None
                    }
                    Err(e) => {
                        tracing::warn!(target: "orchestrator", "ASR prewarm build failed: {e}");
                        None
                    }
                }
            },
        )
        .await;

        match built {
            Ok(Some(pair)) => {
                let mut guard = self.prewarmed_asr.lock();
                *guard = Some(pair);
                tracing::info!(target: "orchestrator", "ASR backend prewarmed");
            }
            Ok(None) => {}
            Err(join_err) => {
                tracing::warn!(
                    target: "orchestrator",
                    "ASR prewarm join failed: {join_err}; the lazy path remains the fallback"
                );
            }
        }
    }

    /// Take a backend only when the recording's full inference config matches.
    /// A mismatch drops stale model memory before the lazy build path.
    fn take_prewarmed_asr(
        &self,
        config: &runner::ResolvedAsrConfig,
    ) -> Option<Box<dyn AsrBackend + Send>> {
        let mut guard = self.prewarmed_asr.lock();
        match guard.take() {
            Some((cached_config, backend)) if &cached_config == config => Some(backend),
            _ => None,
        }
    }

    // ------------------------------------------------------------------
    // Public command surface
    // ------------------------------------------------------------------

    /// Start recording into an existing "New meeting" prep draft.
    ///
    /// Opens an audio capture device (`device_id = None` → OS default) and
    /// starts the drain runner task, promoting `meeting_id`'s draft folder
    /// (created by the `create_meeting` IPC command — or, for the
    /// auto-start-immediately setting, by the same command called
    /// immediately beforehand) to an actively-recording meeting via
    /// [`persistence::MeetingWriter::open_for_recording`].
    ///
    /// Returns `meeting_id` unchanged, for IPC-call-signature symmetry with
    /// the pre-draft API.
    ///
    /// # Errors
    ///
    /// `AppError::InvalidInput` if not in `Idle` state, or if no draft folder
    /// exists for `meeting_id`.
    pub async fn start(
        &self,
        meeting_id: MeetingId,
        device_id: Option<String>,
    ) -> AppResult<MeetingId> {
        // The state-transition fields are mutated under the lock, then the lock
        // is released before any of the `await`s below (device open, model
        // loads) — holding it across an await would block every other async
        // caller of the orchestrator (including plain `state()` reads) for the
        // duration of that work, same rationale as `pause`/`resume`/`stop`.
        let started_at_ms = {
            let mut guard = self.inner.lock().await;
            let started_at_ms = transition_start(&mut guard.state, meeting_id)?;
            let started_at = DateTime::<Utc>::from_timestamp_millis(started_at_ms as i64)
                .unwrap_or_else(Utc::now);
            guard.started_at = Some(started_at);
            // Fresh recording: drop any title left over from a prior meeting so
            // it cannot bleed across. A live title arrives later via
            // `set_pending_title`.
            guard.pending_title = None;
            started_at_ms
        };

        // Resolve device: caller wins; fall back to settings; then OS default.
        let resolved_device = device_id.or_else(|| self.settings.current().input_device_id);

        // Open and start audio capture.
        let mut capture = match AudioCaptureManager::open(resolved_device) {
            Ok(c) => c,
            Err(e) => {
                self.inner.lock().await.state = InternalState::Idle;
                return Err(e);
            }
        };

        // When `capture_system_audio` is on, also capture + mix the system/call
        // (loopback) audio so all participants are transcribed; mic-only
        // otherwise. On non-Windows / loopback-open failure the capture layer
        // falls back to mic-only (logged) rather than failing the recording.
        let capture_system_audio = self.settings.current().capture_system_audio;
        let streams = match capture.start(
            CAPTURE_SAMPLE_CHANNEL_DEPTH,
            CAPTURE_METER_CHANNEL_DEPTH,
            capture_system_audio,
        ) {
            Ok(s) => s,
            Err(e) => {
                self.inner.lock().await.state = InternalState::Idle;
                return Err(e);
            }
        };

        let audio_format = AudioFormat {
            codec: "opus".into(),
            sample_rate: 16_000,
            channels: 1,
            bitrate_kbps: Some(32),
        };

        let writer = match MeetingWriter::open_for_recording(
            &self.persistence_root,
            meeting_id,
            audio_format,
        ) {
            Ok(w) => w,
            Err(e) => {
                self.inner.lock().await.state = InternalState::Idle;
                // Stop the capture stream we already started.
                let _ = capture.stop();
                return Err(e);
            }
        };

        // Surface the live state NOW — capture is already running and the writer
        // is open, so the recording is genuinely live. Emitting here, BEFORE the
        // GPU probe + (optional) live-diarizer model load + runner spawn below,
        // makes the meeting screen and the rec indicator appear immediately
        // instead of waiting on that setup. The runner (drain → transcribe) and
        // the lazy ASR model load follow in the background; no audio is lost (the
        // capture ring buffers until the runner drains it, exactly as before —
        // only the event moved earlier). No state rollback follows this point:
        // the remaining steps degrade rather than fail.
        self.emit(AppEvent::StateChanged {
            state: RecordingState::Recording {
                meeting_id,
                started_at_ms,
            },
        });

        // Resolve model selection and placement once for this recording. Auto is
        // language-first; explicit selections remain fixed regardless of VRAM.
        let asr_config = self.asr_config();

        // Live diarization (Phase B): build the additive `OnlineDiarizer` BEFORE
        // spawning the runner, gated on the `diarization_enabled` setting AND the
        // embedding model being locally `Available` (no download, no block — see
        // `runner::build_online_diarizer`). The heavy `EmbeddingExtractor::new`
        // load runs on `spawn_blocking` so it never stalls the async runtime,
        // mirroring the on-stop diarizer build. Every failure mode degrades to
        // `None` → no live label; recording/transcription proceed identically.
        let online_diarizer = self
            .build_live_diarizer(self.settings.current().diarization_enabled)
            .await;

        // Live-test UX T2: hand the runner the prewarmed backend if one was
        // warmed for this session's inference config; else the worker lazy-inits
        // it on the first flush (the pre-existing path, never regressed).
        let prewarmed_backend = self.take_prewarmed_asr(&asr_config);
        if prewarmed_backend.is_some() {
            tracing::info!(
                target: "orchestrator",
                "using prewarmed ASR backend for this recording"
            );
        }

        let runner_handle = runner::spawn_runner(
            streams,
            writer,
            self.event_tx.clone(),
            Arc::clone(&self.model_registry),
            meeting_id,
            asr_config,
            online_diarizer,
            prewarmed_backend,
        );

        {
            let mut guard = self.inner.lock().await;
            guard.capture = Some(capture);
            guard.runner = Some(runner_handle);
        }

        // StateChanged(Recording) was already emitted above (right after capture +
        // writer came up) so the UI switched to the meeting screen immediately;
        // do not re-emit here.
        tracing::info!(
            target: "orchestrator",
            meeting_id = %meeting_id.0,
            "recording started"
        );

        Ok(meeting_id)
    }

    /// Pause the current recording.
    ///
    /// Pauses the capture stream and instructs the runner to pause the
    /// `MeetingWriter` (option-b gap encoding per `architecture/components.md`).
    ///
    /// # Errors
    ///
    /// `AppError::InvalidInput` if not in `Recording` state.
    pub async fn pause(&self) -> AppResult<()> {
        // The cmd_tx sender is cloned while the lock is held (for the state
        // transition), then the lock is released before awaiting the send. The
        // runner thread never takes this mutex, so there is no deadlock risk,
        // but holding the lock across an `await` would block every other async
        // caller of the orchestrator for the duration of the send.
        let (cmd_tx, new_state) = {
            let mut guard = self.inner.lock().await;
            let _meeting_id = transition_pause(&mut guard.state)?;

            // Pause the audio capture stream first so no new samples arrive while
            // the writer is transitioning.
            if let Some(capture) = &mut guard.capture {
                capture.pause()?;
            }

            let cmd_tx = guard.runner.as_ref().map(|r| r.cmd_tx.clone());
            let new_state = guard.state.as_public();
            (cmd_tx, new_state)
        };

        // Send the WriterPause command with back-pressure: if the channel is
        // full (runner busy under load), this yields until space is available
        // rather than silently dropping the command. A dropped WriterPause would
        // desynchronise the encoder-pause silence vs the pause-excluding timeline.
        if let Some(tx) = cmd_tx {
            if let Err(e) = tx.send(runner::RunnerCommand::WriterPause).await {
                tracing::warn!(target: "orchestrator", "WriterPause send failed: {e}");
            }
        }

        self.emit(AppEvent::StateChanged { state: new_state });

        tracing::info!(target: "orchestrator", "recording paused");
        Ok(())
    }

    /// Resume after a pause.
    ///
    /// Instructs the runner to resume the `MeetingWriter` (inserts a
    /// granule-position gap), then resumes the capture stream.
    ///
    /// # Errors
    ///
    /// `AppError::InvalidInput` if not in `Paused` state.
    pub async fn resume(&self) -> AppResult<()> {
        let (cmd_tx, new_state) = {
            let mut guard = self.inner.lock().await;
            let _meeting_id = transition_resume(&mut guard.state)?;

            let cmd_tx = guard.runner.as_ref().map(|r| r.cmd_tx.clone());
            let new_state = guard.state.as_public();
            (cmd_tx, new_state)
        };

        // Send WriterResume before resuming the capture stream so the writer is
        // ready to accept samples before the capture callback pushes them. A
        // dropped WriterResume would strand the encoder in Paused, causing every
        // subsequent push_samples call to return Err (silently swallowed) and
        // the audio tail to be lost. Using send().await makes delivery reliable.
        if let Some(tx) = cmd_tx {
            if let Err(e) = tx.send(runner::RunnerCommand::WriterResume).await {
                tracing::warn!(target: "orchestrator", "WriterResume send failed: {e}");
            }
        }

        // Resume audio capture so samples start flowing again.
        {
            let mut guard = self.inner.lock().await;
            if let Some(capture) = &mut guard.capture {
                capture.resume()?;
            }
        }

        self.emit(AppEvent::StateChanged { state: new_state });

        tracing::info!(target: "orchestrator", "recording resumed");
        Ok(())
    }

    /// Stop the current recording and finalise the meeting.
    ///
    /// Stops audio capture, waits for the runner to flush and finalise the
    /// `MeetingWriter`, then returns the completed `MeetingMeta`.
    ///
    /// # Errors
    ///
    /// `AppError::InvalidInput` if not in `Recording` or `Paused` state.
    pub async fn stop(&self) -> AppResult<MeetingMeta> {
        // Extract runner + capture + timestamps while holding the lock, then
        // release it so the runner can complete without deadlocking.
        let (meeting_id, runner_handle, started_at, capture_opt, pending_title) = {
            let mut guard = self.inner.lock().await;
            let meeting_id = transition_stop(&mut guard.state)?;

            let new_state = guard.state.as_public();
            self.emit(AppEvent::StateChanged { state: new_state });

            let runner = guard.runner.take();
            let started_at = guard.started_at.take().unwrap_or_else(Utc::now);
            let capture = guard.capture.take();
            // The title the user typed during the recording (if any), consumed here.
            let pending_title = guard.pending_title.take();
            (meeting_id, runner, started_at, capture, pending_title)
        };

        // Stop audio capture (drops the cpal stream → signals forwarder to exit).
        if let Some(mut capture) = capture_opt {
            if let Err(e) = capture.stop() {
                tracing::warn!(
                    target: "orchestrator",
                    "capture.stop() error during recording stop: {e}"
                );
            }
        }

        let ended_at = Utc::now();
        let duration_ms = (ended_at - started_at).num_milliseconds().max(0) as u64;

        // `finalise`'s metadata.json write below is a raw overwrite driven
        // entirely by this `meta` — so any field the recording itself does
        // not own must be read back from disk and carried forward here, or
        // it is silently lost. That is `title` (may have been set via
        // `rename_meeting` during the "New meeting" prep phase, before
        // recording started), `collection_id` (a folder assignment made
        // during prep), and `notes_format` (the draft's `1`, Yjs-authoritative
        // — this device's own literal default of `0` would falsify it, self-
        // healing only on next open). An absent/unreadable meeting_dir (should
        // not happen — the folder exists from draft creation onward) leaves
        // all three at their fresh-meeting defaults.
        let meeting_dir = self.persistence_root.join(meeting_id.0.to_string());
        let existing =
            tokio::task::spawn_blocking(move || persistence::read_metadata(&meeting_dir).ok())
                .await
                .unwrap_or(None);
        let existing_title = existing
            .as_ref()
            .map(|m| m.title.clone())
            .filter(|t| !t.trim().is_empty());
        let collection_id = existing.as_ref().and_then(|m| m.collection_id);
        let notes_format = existing.as_ref().map_or(0, |m| m.notes_format);
        // Carried forward for the same reason as `collection_id`: a "New
        // meeting" draft can be soft-deleted before it is ever promoted to
        // recording (unusual, but the raw-overwrite finalise write must not
        // silently un-delete it).
        let deletion = existing
            .as_ref()
            .map_or_else(Default::default, |m| m.deletion.clone());

        // Use the title the user typed during recording when present + non-blank;
        // else fall back to whatever is already on disk. Only when NEITHER
        // source has a title does it synthesize the `Recording <timestamp>`
        // default.
        let title = pending_title
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
            .or(existing_title)
            .unwrap_or_else(|| format!("Recording {}", started_at.format("%Y-%m-%dT%H:%M:%SZ")));

        let meta = MeetingMeta {
            uuid: meeting_id,
            title,
            started_at: started_at.to_rfc3339(),
            ended_at: Some(ended_at.to_rfc3339()),
            duration_ms,
            speaker_count: 0,
            audio_format: AudioFormat {
                codec: "opus".into(),
                sample_rate: 16_000,
                channels: 1,
                bitrate_kbps: Some(32),
            },
            asr_model: None,
            llm_model: None,
            diarizer: None,
            speaker_names: std::collections::BTreeMap::new(),
            notes_format,
            collection_id,
            // Recorded and processed on this device → the `Local` default.
            processing: Default::default(),
            recording_started: true,
            deletion,
            app_version: env!("CARGO_PKG_VERSION").to_string(),
        };

        // Send stop command to runner and await the finalised metadata. The whole
        // handshake below is one fallible unit: a channel-send failure, a dropped
        // reply, or `MeetingWriter::finalise` returning an I/O error must all
        // release the recorder back to `Idle` rather than leaving it wedged in
        // `Stopping`/`Finalising` — see `Self::abort_finalise`.
        let finalised_meta = if let Some(handle) = runner_handle {
            let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
            let handshake: AppResult<MeetingMeta> = async {
                handle
                    .cmd_tx
                    .send(runner::RunnerCommand::Stop {
                        meta: Box::new(meta.clone()),
                        reply: reply_tx,
                    })
                    .await
                    .map_err(|_| AppError::Internal {
                        context: "runner command channel closed before stop could be sent".into(),
                    })?;

                // Capture has stopped and the Stop command is dispatched; the runner
                // now finalises (drain + writes) on its own thread. Mark the recorder
                // Finalising and broadcast it so the UI stays responsive while the
                // (possibly slow) drain runs — `Stopping` was momentary; only a NEW
                // recording is gated until finalise completes.
                {
                    let mut guard = self.inner.lock().await;
                    if let Err(e) = transition_finalising(&mut guard.state) {
                        tracing::warn!(
                            target: "orchestrator",
                            "unexpected state entering finalise: {e:?}"
                        );
                    }
                }
                self.emit(AppEvent::StateChanged {
                    state: RecordingState::Finalising { meeting_id },
                });
                // Live-test UX T4(c): the finalise drain (ASR-backlog drain + the
                // transcript/metadata/audio writes) is opaque, so emit an
                // INDETERMINATE progress event for it. The terminal
                // `AppEvent::MeetingFinalised` below clears the per-row indicator.
                self.emit(AppEvent::OperationProgress {
                    meeting_id,
                    op: minutist_common::OperationKind::Finalise,
                    fraction: None,
                    label: "Finalising…".to_string(),
                });

                let finalised = reply_rx.await.map_err(|_| AppError::Internal {
                    context: "runner reply channel closed before finalise completed".into(),
                })??;

                // Record whether the live transcript fell behind (drop-oldest loss
                // or a stop-drain timeout). The runner sets this before sending the
                // reply, so it is visible now. `ipc-bridge` reads it via
                // `take_transcript_incomplete()` to trigger a background re-transcribe.
                self.last_transcript_incomplete.store(
                    handle.transcript_incomplete.load(Ordering::Acquire),
                    Ordering::Release,
                );

                Ok(finalised)
            }
            .await;

            match handshake {
                Ok(finalised) => finalised,
                Err(err) => return self.abort_finalise(meeting_id, err).await,
            }
        } else {
            // No runner (e.g. test path with no real audio device).
            self.last_transcript_incomplete
                .store(false, Ordering::Release);
            meta
        };

        // Transition Stopping → Idle.
        {
            let mut guard = self.inner.lock().await;
            if let Err(e) = transition_idle(&mut guard.state) {
                tracing::warn!(target: "orchestrator", "unexpected state after stop: {e:?}");
            }
        }

        // Announce the finalised meeting BEFORE the `Idle` transition. The webview
        // opens the just-recorded meeting on `MeetingFinalised` (so the user stays
        // on it instead of bouncing to the list); emitting it first means the
        // meeting is already opening by the time `Idle` arrives, so the workspace
        // never flashes the list as the recorder goes idle. The meeting is fully
        // on disk at this point (the runner reply was awaited above), so the row
        // also appears via `reconcile_orphans`/`upsert` on the list refresh.
        self.emit(AppEvent::MeetingFinalised { meeting_id });

        self.emit(AppEvent::StateChanged {
            state: RecordingState::Idle,
        });

        tracing::info!(
            target: "orchestrator",
            meeting_id = %meeting_id.0,
            "recording stopped and finalised"
        );

        // Diarization is NOT run inline here. The on-stop diarization pass
        // (FR-11) is now a DECOUPLED background job: `stop()` returns the
        // finalised meeting un-diarized (`speaker_count` 0, `diarizer` None) the
        // instant the recording is on disk and the recorder is back to `Idle`,
        // so the `stop_recording` command can index it immediately — in-session
        // visibility no longer waits on diarization. When `diarization_enabled`
        // is set, `ipc-bridge` spawns `Orchestrator::rediarize` in the
        // background; that pass re-writes the transcript + metadata, refreshes
        // the index row, and emits `AppEvent::DiarizationComplete` when done. A
        // slow or hung diarization can therefore never wedge `stop()` or hide
        // the meeting (the original failure mode). See
        // `architecture/components.md`, orchestrator "on-stop diarization".
        Ok(finalised_meta)
    }

    /// Recover from a failure in the [`Self::stop`] finalise handshake (the
    /// runner-command channel closing before `Stop` could be sent, the finalise
    /// reply channel dropping, or `MeetingWriter::finalise` itself returning an
    /// I/O error): release the recorder back to `Idle` and surface the failure,
    /// then return it as `Err` so the caller can `return
    /// self.abort_finalise(...).await;` directly from the handshake's error arm.
    ///
    /// Every exit path out of the handshake MUST go through here rather than
    /// propagating with a bare `?` — without it the state machine stays in
    /// `Stopping`/`Finalising` forever (no further recording is possible until
    /// the process restarts), because only the happy path drove the
    /// `Stopping`/`Finalising` → `Idle` transition.
    async fn abort_finalise(&self, meeting_id: MeetingId, err: AppError) -> AppResult<MeetingMeta> {
        {
            let mut guard = self.inner.lock().await;
            if let Err(e) = transition_idle(&mut guard.state) {
                tracing::warn!(
                    target: "orchestrator",
                    "unexpected state aborting finalise: {e:?}"
                );
            }
        }
        self.emit(AppEvent::StateChanged {
            state: RecordingState::Idle,
        });
        // Surfaces the failure as a global notification. This does NOT clear the
        // per-row `Finalise` `OperationProgress` indicator started above:
        // `ErrorOccurred` carries no `meeting_id`, and the webview's
        // per-meeting progress store (`ui/src/state/operation-progress.ts`)
        // only clears on `transcript_ready` / `diarization_complete` /
        // `summary_ready` / `summary_unavailable` / `meeting_finalised` /
        // `translation_ready` — `error_occurred` is not among them, so the
        // "Finalising…" spinner is left showing on this meeting's row.
        // Clearing it requires a UI-side change (treating `error_occurred` as
        // terminal, or a new meeting-scoped failure event); tracked as a
        // follow-up outside this crate.
        self.emit(AppEvent::ErrorOccurred { error: err.clone() });

        tracing::warn!(
            target: "orchestrator",
            meeting_id = %meeting_id.0,
            "finalise handshake failed, recorder released to Idle: {err:?}"
        );

        Err(err)
    }

    /// Whether the on-stop diarization pass should run (the user's
    /// `diarization_enabled` setting). `ipc-bridge` reads this after `stop()` to
    /// decide whether to spawn the background [`Self::rediarize`] pass; the
    /// decision lives here so the orchestrator stays the single owner of the
    /// settings read, but the *execution* is decoupled from `stop()`.
    pub fn diarization_enabled(&self) -> bool {
        self.settings.current().diarization_enabled
    }

    /// Set the title the user typed for the LIVE recording, captured in-progress
    /// and consumed by [`Self::stop`] in place of the `Recording <timestamp>`
    /// default. A no-op unless `meeting_id` is the currently recording/paused
    /// meeting (guards against a late set racing a stop, or a stale id). An empty
    /// / whitespace title clears it (revert to the default). `metadata.json` is
    /// untouched here — it does not exist until finalise — so this never violates
    /// the "metadata present ⇒ finalised" invariant.
    ///
    /// Privacy (issue #0014): the title is user content; like `rename_meeting`
    /// this MUST NOT log the title — only the meeting id.
    pub async fn set_pending_title(&self, meeting_id: MeetingId, title: String) -> AppResult<()> {
        let mut guard = self.inner.lock().await;
        if guard.state.live_meeting_id() != Some(meeting_id) {
            // Not the live meeting (already stopping/finalised, or a stale id).
            return Ok(());
        }
        let trimmed = title.trim();
        guard.pending_title = if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        };
        tracing::info!(
            target: "orchestrator",
            meeting_id = %meeting_id.0,
            "pending meeting title set"
        );
        Ok(())
    }

    /// Take (read + reset) whether the most recent `stop()`'s live transcript
    /// was incomplete — the drop-oldest flush queue lost audio during recording,
    /// or the stop-time ASR drain timed out. `ipc-bridge` calls this once after
    /// `stop()`; when true it runs a background re-transcribe of the complete
    /// `audio.opus` (the authoritative repair, since the audio is fully captured
    /// regardless of live-ASR speed). Read-and-reset so it is consumed once.
    pub fn take_transcript_incomplete(&self) -> bool {
        self.last_transcript_incomplete
            .swap(false, Ordering::AcqRel)
    }

    /// Return a snapshot of the current recording state.
    pub async fn state(&self) -> RecordingState {
        self.inner.lock().await.state.as_public()
    }

    /// Re-run transcription for a previously-recorded meeting offline.
    ///
    /// Decodes the meeting's `audio.opus` (pause-INCLUDING 16 kHz mono PCM via
    /// `persistence::reader::read_audio_pcm`) and runs it through the **same**
    /// batched-VAD accumulator + `AsrBackend` machinery the live pipeline uses
    /// (`runner::re_transcribe_buffer`), so the 30 s encoder window and the
    /// silence-preservation constraint hold identically. The refreshed
    /// transcript replaces `transcript.json`; `AppEvent::TranscriptSegment`
    /// events are emitted as segments are produced, and the supplied
    /// [`MeetingIndex`] row is refreshed (`upsert`) so the meeting-list excerpt
    /// reflects the new first segment. The heavy decode + inference runs on
    /// `spawn_blocking`.
    ///
    /// # Errors
    ///
    /// - `AppError::InvalidInput` if a recording is in progress (state is not
    ///   `Idle`) — re-transcribe is an offline operation and must not contend
    ///   with the live pipeline for the ASR model.
    /// - `AppError::ModelLoad` / `AppError::Inference` if the ASR model is not
    ///   available or fails to load (unlike the live path's best-effort skip, an
    ///   explicit user-triggered re-transcribe with no model is an error).
    pub async fn re_transcribe(
        &self,
        index: &MeetingIndex,
        meeting_id: MeetingId,
    ) -> AppResult<()> {
        // Atomically CLAIM the recorder (not just check Idle) so a concurrent
        // start / re_transcribe / rediarize is rejected and cannot clobber the
        // same `transcript.json` (TIMELINE-DRIFT #5). Released on every exit.
        self.claim_offline(meeting_id).await?;
        let result = self.re_transcribe_claimed(index, meeting_id).await;
        self.release_offline().await;
        result
    }

    /// The re-transcribe body, run while the offline claim is held. Split out so
    /// [`Self::re_transcribe`] can guarantee the claim is released on every exit
    /// path (success and error).
    async fn re_transcribe_claimed(
        &self,
        index: &MeetingIndex,
        meeting_id: MeetingId,
    ) -> AppResult<()> {
        let meeting_dir = self.persistence_root.join(meeting_id.0.to_string());
        let segments = self
            .re_transcribe_segments(meeting_id, &meeting_dir)
            .await?;
        self.finalise_retranscribe(index, meeting_id, &meeting_dir, segments)
            .await
    }

    /// Decode `audio.opus` + run VAD + ASR and return the FRESH segment list,
    /// WITHOUT persisting or finalising it.
    ///
    /// This is the post-claim re-transcribe COMPUTE step, factored out so it is
    /// shared, with no re-claim, by both [`Self::re_transcribe_claimed`] (which
    /// finalises the result on its own) and [`Self::reprocess_claimed`] (which
    /// feeds the fresh transcript straight into the diarize/split step before a
    /// single finalise). The caller owns persistence + the offline claim; this
    /// method neither writes `transcript.json` nor touches the claim.
    async fn re_transcribe_segments(
        &self,
        meeting_id: MeetingId,
        meeting_dir: &std::path::Path,
    ) -> AppResult<Vec<Segment>> {
        // Decode audio + run VAD + ASR on a blocking thread. Build the ASR
        // backend inside the blocking closure so the heavy model load is off the
        // async worker threads. The model is resolved via the same registry path
        // the live pipeline uses.
        let registry = Arc::clone(&self.model_registry);
        let event_tx = self.event_tx.clone();
        let meeting_dir_for_blocking = meeting_dir.to_path_buf();
        // Resolve one configuration before the blocking closure. Offline
        // re-transcription uses the same model selection and placement policy as
        // live recording.
        let asr_config = self.asr_config();
        // Captured before `asr_config` moves into the blocking closure: both are
        // 'static (the catalogue entry outlives the call), so the error path
        // needs no up-front clone of the config or the model id.
        let missing_model_id: &'static ModelId = &runner::engine_model(asr_config.engine).id;
        let missing_model_context: &'static str = runner::missing_model_context(&asr_config);

        // Bound the (uninterruptible) offline ASR run with a length-relative
        // timeout sized for ASR (slower than diarization), mirroring the
        // diarization timeout in `rediarize_inner`: a wedged or pathologically
        // slow re-transcribe must not hold the offline claim — and thereby block
        // the next recording — without bound. On timeout we return before any
        // transcript write; the abandoned `spawn_blocking` thread's result is
        // discarded (tokio cannot cancel it).
        let duration_dir = meeting_dir.to_path_buf();
        let duration_ms = tokio::task::spawn_blocking(move || {
            persistence::read_metadata(&duration_dir).map(|m| m.duration_ms)
        })
        .await
        .map_err(|e| AppError::Internal {
            context: format!("re_transcribe metadata read join failed: {e}"),
        })??;
        let budget = retranscribe_timeout(recording_duration_for_budget(duration_ms));

        let segments: Vec<Segment> = match tokio::time::timeout(
            budget,
            tokio::task::spawn_blocking(move || -> AppResult<Vec<Segment>> {
                // Decode pause-INCLUDING PCM. `persistence` owns the
                // `audio.incomplete` sidecar marking for a truncated prefix; a
                // partial transcript never supplies a duration (0065).
                let pcm = persistence::read_audio_pcm(&meeting_dir_for_blocking)?.pcm;

                // Build the production ASR backend for the routed engine.
                // `init_asr_backend` is async; drive it on a current-thread runtime
                // inside this blocking context (the same approach the ASR worker
                // uses). Model resolution itself is the only async step.
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|e| AppError::Internal {
                        context: format!("re_transcribe runtime build failed: {e}"),
                    })?;

                let mut runtime = match rt.block_on(runner::build_asr_backend_for_retranscribe(
                    &registry, asr_config,
                ))? {
                    Some(r) => r,
                    None => {
                        return Err(AppError::ModelLoad {
                            model_id: missing_model_id.0.clone(),
                            context: missing_model_context.to_owned(),
                        });
                    }
                };

                runner::re_transcribe_buffer(&pcm, runtime.as_mut(), &event_tx, meeting_id)
            }),
        )
        .await
        {
            Ok(joined) => joined.map_err(|e| AppError::Internal {
                context: format!("re_transcribe spawn_blocking join failed: {e}"),
            })??,
            Err(_elapsed) => {
                return Err(AppError::Inference {
                    backend: "asr".to_string(),
                    context: format!(
                        "re-transcribe exceeded its {} s budget (recording {duration_ms} ms); \
                         transcript left unchanged",
                        budget.as_secs(),
                    ),
                });
            }
        };

        Ok(segments)
    }

    /// Re-run transcription THEN speaker diarization for a previously-recorded
    /// meeting in ONE offline operation (#0015 phase 5).
    ///
    /// Merges [`Self::re_transcribe`] + [`Self::rediarize`] under a SINGLE
    /// `claim_offline`/`release_offline`: a concurrent `start` / re-transcribe /
    /// re-diarize is rejected for the WHOLE pass (no `Idle` window opens between
    /// the two sub-steps), so the fresh transcript can never be clobbered by a
    /// racing op.
    ///
    /// Internal order is **re-transcribe FIRST, then diarize/split/merge over the
    /// fresh transcript, then finalise ONCE** (with `finalise_diarization`
    /// semantics). Diarize-first would be a guaranteed lost-update: the
    /// re-transcribe finalise's `write_transcript` would clobber the just-written
    /// split.
    ///
    /// **Clears `speaker_names` on every call.** The merged op always diarizes, so
    /// `finalise_diarization` clears `MeetingMeta.speaker_names` (a re-diarize can
    /// re-letter speakers, invalidating the old label→name map) every time — even
    /// a text-only repair loses user-assigned names. This is the accepted product
    /// default (accept-and-warn, 2026-06-17): consistent with re-diarize's existing
    /// behaviour; the durable fix is embedding-anchored retention (#0003
    /// voiceprints). The merged tool carries the "RESETS speaker names" warning
    /// (WU4). See `architecture/cross-cutting.md` — "Offline reprocessing".
    ///
    /// Does NOT summarise (parity with today; `Summarise` stays a separate
    /// post-stop pass, gated by `recorder_is_live`).
    ///
    /// `mode` selects the #0075 loss guard ([`ReprocessMode::Automatic`] is
    /// guarded; [`ReprocessMode::Explicit`] is not) and returns
    /// [`ReprocessOutcome`] telling the caller which text won.
    ///
    /// # Errors
    ///
    /// - `AppError::InvalidInput` if a recording is in progress / another offline
    ///   op holds the claim.
    /// - `AppError::ModelLoad` / `AppError::Inference` if the ASR or diarize model
    ///   is unavailable or fails (the re-transcribe model is required, as in
    ///   [`Self::re_transcribe`]; the re-ASR split backend degrades to keep-whole
    ///   when absent, as in [`Self::rediarize`]).
    pub async fn reprocess(
        &self,
        index: &MeetingIndex,
        meeting_id: MeetingId,
        mode: ReprocessMode,
    ) -> AppResult<ReprocessOutcome> {
        // ONE claim for the whole serial pass (re-transcribe → diarize). Both
        // sub-steps share it: the standalone commands each take their own claim,
        // but `reprocess` claims once and drives their CLAIMED bodies so no `Idle`
        // window opens mid-pass (TIMELINE-DRIFT #5). Released on every exit.
        self.claim_offline(meeting_id).await?;
        let result = self.reprocess_claimed(index, meeting_id, mode).await;
        self.release_offline().await;
        result
    }

    /// Enrol a speaker voiceprint for `label` in `meeting_id` into `store`.
    ///
    /// Runs on a `spawn_blocking` thread, holding the per-meeting offline claim
    /// for the duration so that a concurrent `reprocess` cannot rewrite
    /// `transcript.json` and invalidate the label→segment mapping mid-enrolment.
    ///
    /// Steps (all on the blocking thread):
    /// 1. Read `transcript.json` for `meeting_id`.
    /// 2. Read and decode `audio.opus` (pause-INCLUDING PCM).
    /// 3. Word-level selection (§2.3.1) for `label`: only genuine word timings
    ///    of segments with `speaker_id == label` and no `shared_speakers`, each
    ///    word kept clear of other/unattributed/shared speech, pooled into clips
    ///    of at least 1.0 s. A segment without word timings contributes nothing.
    /// 4. Map each clip through the pause-excl → incl clock mapper
    ///    (`runner::excluding_range_to_pcm_slice`) to get the correct PCM slice.
    /// 5. Build a centroid via `diarizer::VoiceprintExtractor::centroid`.
    /// 6. Call `VoiceprintStore::enrol` with the centroid vector, `name`, `model_id`,
    ///    `meeting_id`, and `label`.
    ///
    /// Skips silently (returns `Ok(None)`) when no clip survives the selection —
    /// enrolment is not forced, and rejected audio never reaches the extractor.
    /// Uses `claim_offline` / `release_offline`
    /// so a `reprocess` racing this call is rejected until enrolment finishes.
    ///
    /// Returns the `VoiceprintIdentityId` on success, or `Ok(None)` when skipped.
    /// Errors from the extractor or store are propagated; the caller (ipc-bridge)
    /// is expected to log-and-swallow so a rename never fails because of enrolment.
    pub async fn enrol_voiceprint(
        &self,
        meeting_id: MeetingId,
        label: String,
        name: String,
        store: &persistence::VoiceprintStore,
    ) -> AppResult<Option<minutist_common::VoiceprintIdentityId>> {
        // Hold the claim so that a concurrent reprocess cannot rewite
        // transcript.json while we read it. Best-effort: if the claim cannot
        // be taken (a reprocess or re-transcribe is already running), we skip
        // enrolment rather than blocking the rename.
        if self.claim_offline(meeting_id).await.is_err() {
            tracing::debug!(
                target: "orchestrator",
                meeting_id = %meeting_id.0,
                label = %label,
                "enrol_voiceprint: offline claim unavailable, skipping enrolment"
            );
            return Ok(None);
        }
        let result = self
            .enrol_voiceprint_claimed(meeting_id, label, name, store)
            .await;
        self.release_offline().await;
        result
    }

    /// The enrol_voiceprint body under the held offline claim.
    async fn enrol_voiceprint_claimed(
        &self,
        meeting_id: MeetingId,
        label: String,
        name: String,
        store: &persistence::VoiceprintStore,
    ) -> AppResult<Option<minutist_common::VoiceprintIdentityId>> {
        let meeting_dir = self.persistence_root.join(meeting_id.0.to_string());
        let registry = Arc::clone(&self.model_registry);

        // Resolve the embedding model path synchronously (no download — must be
        // Available for the offline diarizer to have run at all). Mirrors the
        // `build_online_diarizer` local-only resolve.
        let emb_id = minutist_common::ModelId::from(
            minutist_common::model_for_purpose(minutist_common::ModelPurpose::DiarizeEmbedding)
                .id
                .0
                .as_str(),
        );
        let emb_dir_opt = {
            use minutist_common::ModelStatusState;
            registry
                .list_models()
                .into_iter()
                .find(|s| s.id == emb_id)
                .and_then(|s| match s.status {
                    ModelStatusState::Available { local_dir } => Some(local_dir),
                    _ => None,
                })
        };
        let emb_dir = match emb_dir_opt {
            Some(d) => d,
            None => {
                tracing::debug!(
                    target: "orchestrator",
                    meeting_id = %meeting_id.0,
                    label = %label,
                    "enrol_voiceprint: embedding model not available; skipping"
                );
                return Ok(None);
            }
        };

        let label_clone = label.clone();
        let name_clone = name.clone();
        let model_id_str =
            minutist_common::model_for_purpose(minutist_common::ModelPurpose::DiarizeEmbedding)
                .id
                .0
                .as_str()
                .to_string();

        // The heavy work (read PCM + transcript, extract embeddings) runs on
        // spawn_blocking. The store async operations are awaited afterwards.
        // Returns `(centroid, window_count)` so the caller can use the count
        // as the contribution weight when refining an existing identity.
        let centroid_result = tokio::task::spawn_blocking(
            move || -> AppResult<Option<(diarizer::Voiceprint, u64)>> {
                let emb_onnx = runner::diarizer_weights(
                    registry.model_entry(&emb_id)?,
                    std::path::Path::new(&emb_dir),
                )?;

                let extractor = diarizer::VoiceprintExtractor::open(&emb_onnx)?;

                // `persistence` owns the `audio.incomplete` sidecar marking for a
                // truncated prefix; the enrolment path consumes the PCM as-is.
                let pcm = persistence::read_audio_pcm(&meeting_dir)?.pcm;
                let segments = persistence::read_transcript(&meeting_dir)?;

                // §2.3.1 word-level selection: only genuine word timings of
                // speaker_id == label segments with no shared_speakers, each word
                // kept clear of other/unattributed/shared speech, pooled into
                // clips of at least 1.0 s. An untimed segment contributes nothing.
                // No surviving clip means abstain: no centroid, no profile write.
                // The pause scan runs ONCE for the meeting (B2).
                let regions = runner::pause_excluding_segments(&pcm);
                let windows = voiceprint_windows_for_label(&pcm, &regions, &segments, &label_clone);

                if windows.is_empty() {
                    tracing::debug!(
                        target: "orchestrator",
                        label = %label_clone,
                        "enrol_voiceprint: word-level selection yielded no eligible clips; skipping"
                    );
                    return Ok(None);
                }

                let (centroid, window_count) = centroid_from_windows(&extractor, &windows, 16_000)?;

                tracing::debug!(
                    target: "orchestrator",
                    label = %label_clone,
                    windows = window_count,
                    dim = centroid.dim(),
                    "enrol_voiceprint: centroid built"
                );

                Ok(Some((centroid, window_count)))
            },
        )
        .await
        .map_err(|e| AppError::Internal {
            context: format!("enrol_voiceprint spawn_blocking join failed: {e}"),
        })??;

        let (centroid, window_count) = match centroid_result {
            Some(pair) => pair,
            None => return Ok(None),
        };

        // If an identity already exists for this display_name + model, this is a
        // confirmed subsequent association: call refine rather than enrol.
        // The UI rename path is always a confirmed association (§2.9.3 trigger (a)).
        let existing_id = store
            .find_identity_by_name_and_model(&name_clone, &model_id_str)
            .await?;

        let identity_id = if let Some(id) = existing_id {
            store
                .refine(
                    id,
                    &centroid.vector,
                    window_count,
                    &model_id_str,
                    meeting_id,
                    &label,
                )
                .await?;
            tracing::info!(
                target: "orchestrator",
                meeting_id = %meeting_id.0,
                label = %label,
                identity_id = %id.0,
                windows = window_count,
                "voiceprint refined (confirmed subsequent association)"
            );
            id
        } else {
            let dim = centroid.dim();
            let id = store
                .enrol(
                    &name_clone,
                    &centroid.vector,
                    dim,
                    &model_id_str,
                    meeting_id,
                    &label,
                )
                .await?;
            tracing::info!(
                target: "orchestrator",
                meeting_id = %meeting_id.0,
                label = %label,
                identity_id = %id.0,
                "voiceprint enrolled"
            );
            id
        };

        Ok(Some(identity_id))
    }

    /// Correct a false-accept match: remove the name overlay for `label` in
    /// `meeting_id` and drop that meeting/label's contribution from
    /// `identity_id`'s gallery, then recompute the affected centroid (§2.4
    /// correction path — `reject_match`).
    ///
    /// Steps:
    /// 1. Clear `speaker_names[label]` for `meeting_id` via
    ///    `persistence::meeting_ops::set_speaker_name(..., "")` (empty name =
    ///    remove the mapping — the same write as "unname a speaker").
    /// 2. Load all centroids for `identity_id` via `VoiceprintStore::all`, filter
    ///    to the identity, then call `VoiceprintStore::forget_contribution` on each
    ///    centroid. The method is idempotent when no matching contribution exists.
    ///
    /// The name-clear is best-effort: if the meeting folder is absent (already
    /// deleted) it returns `MeetingNotFound`; the caller (`ipc-bridge`) decides
    /// whether to surface this. The contribution drop is also best-effort.
    pub async fn reject_match(
        &self,
        meeting_id: MeetingId,
        label: String,
        identity_id: minutist_common::VoiceprintIdentityId,
        model_id: &str,
        store: &persistence::VoiceprintStore,
    ) -> AppResult<()> {
        // Step 1: clear the name overlay — empty string removes the mapping.
        let _ = persistence::meeting_ops::set_speaker_name(
            &self.persistence_root,
            meeting_id,
            &label,
            "",
        )
        .await;
        // Ignore MeetingNotFound (folder may have been deleted already); propagate
        // other errors.

        // Step 2: iterate the identity's gallery centroids and drop the
        // (meeting_id, label) contribution from each. The forget_contribution
        // call is idempotent when no row matches.
        let gallery = store.all(model_id).await?;
        for entry in gallery.iter().filter(|e| e.identity_id == identity_id) {
            store
                .forget_contribution(entry.centroid_id, meeting_id, &label)
                .await?;
        }

        tracing::info!(
            target: "orchestrator",
            meeting_id = %meeting_id.0,
            label = %label,
            identity_id = %identity_id.0,
            "reject_match: name overlay cleared and contribution dropped"
        );

        Ok(())
    }

    /// The reprocess body, run while the SINGLE offline claim is held. Split out
    /// so [`Self::reprocess`] can guarantee the claim is released on every exit
    /// path (success and error).
    ///
    /// Composes the re-transcribe + diarize CLAIMED bodies WITHOUT re-claiming:
    /// 1. [`Self::re_transcribe_segments`] — decode + VAD + ASR → the FRESH
    ///    transcript (no finalise here).
    /// 2. The #0075 loss guard (`ReprocessMode::Automatic` only): when the
    ///    fresh text is less than `1/`[`AUTO_REPROCESS_MIN_TEXT_RATIO`] of the
    ///    live transcript's text size, the live text is preserved for
    ///    diarization instead of being replaced
    ///    ([`ReprocessOutcome::PreservedLiveText`]; the fresh ASR provenance
    ///    is NOT stamped). Explicit mode always uses the fresh text.
    /// 3. The chosen text is persisted so the diarize funnel — which re-reads
    ///    `transcript.json` — diarizes it, then finalises ONCE via
    ///    [`Self::finalise_diarization`] and refreshes the index row.
    async fn reprocess_claimed(
        &self,
        index: &MeetingIndex,
        meeting_id: MeetingId,
        mode: ReprocessMode,
    ) -> AppResult<ReprocessOutcome> {
        let meeting_dir = self.persistence_root.join(meeting_id.0.to_string());

        // §2.6 snapshot: capture old speaker_names + transcript BEFORE the
        // re-transcribe overwrites transcript.json. The snapshot is passed to
        // `rediarize_inner_with_snapshot` so it can restore matched names after
        // the fresh diarize pass. Best-effort: a snapshot failure is logged and
        // the re-map is skipped for this run; the reprocess itself continues.
        let pre_snapshot = self
            .capture_reprocess_snapshot(meeting_id, &meeting_dir)
            .await;

        // Timeout budget under the single claim: each sub-step keeps its own
        // `retranscribe_timeout(duration_ms)` watchdog (the ASR run inside
        // `re_transcribe_segments`, and the diarize+split run inside
        // `rediarize_inner` — already on `retranscribe_timeout` from WU2). They
        // run SERIALLY, so the budgets compose additively (≈2× the per-step ASR
        // budget) and neither blocking pass is cut off mid-run; no single
        // watchdog straddles both. A wedged sub-step still releases the claim
        // (each `spawn_blocking` is individually bounded).

        // (a) Re-transcribe FIRST: produce the fresh segment list (no finalise).
        let segments = self
            .re_transcribe_segments(meeting_id, &meeting_dir)
            .await?;

        // ASR provenance of the fresh transcript, stamped into metadata only once
        // the whole reprocess succeeds (see `stamp_asr_model`).
        let asr_model = transcript_asr_model(&segments);

        // (b) #0075 loss guard — AUTOMATIC mode only: compare the fresh text
        // against the current (live) transcript BEFORE the intermediate write.
        // On that path a failed live-text read errors rather than being
        // swallowed — without it there is nothing to compare, so the pass must
        // not silently overwrite. Explicit reprocesses skip the guard. The
        // chosen text is written to `transcript.json` before diarization so
        // `run_diarization_blocking` (which re-reads the file) diarizes
        // exactly that text; this is the ONLY transcript write before the
        // diarize finalise.

        let (segments_to_write, outcome) = match mode {
            ReprocessMode::Automatic => {
                let dir = meeting_dir.clone();
                let live = tokio::task::spawn_blocking(move || persistence::read_transcript(&dir))
                    .await
                    .map_err(|e| AppError::Internal {
                        context: format!("reprocess current-transcript read join failed: {e}"),
                    })??;
                if auto_reprocess_is_degraded(&live, &segments) {
                    tracing::warn!(
                        target: "orchestrator",
                        meeting_id = %meeting_id.0,
                        live_chars = transcript_text_len(&live),
                        fresh_chars = transcript_text_len(&segments),
                        "auto post-stop reprocess produced drastically less text than the \
                         live transcript (#0075); keeping the live transcript and \
                         re-diarizing it instead of replacing it"
                    );
                    (live, ReprocessOutcome::PreservedLiveText)
                } else {
                    (segments, ReprocessOutcome::Fresh)
                }
            }
            ReprocessMode::Explicit => (segments, ReprocessOutcome::Fresh),
        };

        // (b2) Persist the chosen transcript so the diarize funnel diarizes it.
        let meeting_dir_for_write = meeting_dir.clone();
        tokio::task::spawn_blocking(move || -> AppResult<()> {
            persistence::write_transcript(&meeting_dir_for_write, &segments_to_write)
        })
        .await
        .map_err(|e| AppError::Internal {
            context: format!("reprocess transcript write join failed: {e}"),
        })??;

        // (c) Diarize/split/merge over the chosen transcript, then finalise ONCE
        // (write transcript + speaker_count + diarizer + speaker_names.clear()).
        // Build the production diarizer + best-effort re-ASR split backend off the
        // async worker threads, exactly as `rediarize_claimed` does.
        let registry = Arc::clone(&self.model_registry);
        let diarizer =
            tokio::task::spawn_blocking(move || -> AppResult<diarizer::SherpaDiarizer> {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|e| AppError::Internal {
                        context: format!("reprocess diarizer runtime build failed: {e}"),
                    })?;
                rt.block_on(runner::build_diarizer(&registry))
            })
            .await
            .map_err(|e| AppError::Internal {
                context: format!("reprocess diarizer-build join failed: {e}"),
            })??;
        let backend = self.build_split_backend().await;

        // The reprocess path does not pre-load the gallery; the prune-veto requires
        // the store which is held by ipc-bridge. Pass Vec::new() here — the veto
        // will be a no-op for the reprocess path. The ipc-bridge calls
        // apply_voiceprint_matches after reprocess to handle post-diarize matching.
        self.rediarize_inner_with_snapshot_and_gallery(
            index,
            meeting_id,
            DiarizationJob::Production { diarizer, backend },
            pre_snapshot,
            Vec::new(),
        )
        .await?;

        // (d) Stamp the ASR provenance ONLY when the fresh transcript actually
        // won (#0075): a preserved-live-text pass must not leave metadata
        // implying a fresh transcription (let alone diarization of the fresh
        // text) occurred. The preserved live text keeps its existing provenance.
        if outcome == ReprocessOutcome::Fresh {
            self.stamp_asr_model(meeting_id, asr_model).await?;
        }
        Ok(outcome)
    }

    /// Capture an optional pre-reprocess snapshot of `(old_speaker_names, old_segments)`.
    ///
    /// Used by the `reprocess` path to snapshot the old state BEFORE re-transcribe
    /// overwrites `transcript.json`. Returns `None` when enrolment is disabled, when
    /// old names are empty, or when the read fails (best-effort).
    async fn capture_reprocess_snapshot(
        &self,
        meeting_id: MeetingId,
        meeting_dir: &std::path::Path,
    ) -> Option<(std::collections::BTreeMap<String, String>, Vec<Segment>)> {
        if !self.settings.current().voiceprint_enrolment_enabled {
            return None;
        }
        let snap_dir = meeting_dir.to_path_buf();
        match tokio::task::spawn_blocking(
            move || -> AppResult<(std::collections::BTreeMap<String, String>, Vec<Segment>)> {
                let meta = persistence::read_metadata(&snap_dir)?;
                let segs = persistence::read_transcript(&snap_dir)?;
                Ok((meta.speaker_names, segs))
            },
        )
        .await
        {
            Ok(Ok(pair)) => {
                if pair.0.is_empty() {
                    None
                } else {
                    Some(pair)
                }
            }
            Ok(Err(e)) => {
                tracing::warn!(
                    target: "orchestrator",
                    meeting_id = %meeting_id.0,
                    error = %e,
                    "reprocess pre-snapshot read failed; ephemeral re-map skipped"
                );
                None
            }
            Err(e) => {
                tracing::warn!(
                    target: "orchestrator",
                    meeting_id = %meeting_id.0,
                    error = %e,
                    "reprocess pre-snapshot join failed; ephemeral re-map skipped"
                );
                None
            }
        }
    }

    /// Atomically claim the recorder for an offline operation (re-transcribe /
    /// re-diarize), under the state lock (TIMELINE-DRIFT #5).
    ///
    /// Returns `AppError::InvalidInput` if the recorder is not `Idle` — i.e. a
    /// live recording is in progress OR another offline op already holds the
    /// claim. On success the state is `Offline { meeting_id }` until
    /// [`Self::release_offline`] is called. This is the single seam both the
    /// production offline ops and their test-only `*_with_*` variants go through,
    /// so two concurrent offline ops (or an offline op racing a `start`) can no
    /// longer both pass the gate and clobber the same `transcript.json`.
    async fn claim_offline(&self, meeting_id: MeetingId) -> AppResult<()> {
        let mut guard = self.inner.lock().await;
        transition_offline_claim(&mut guard.state, meeting_id)?;
        // No StateChanged broadcast: `Offline` reports the public `Idle` (the
        // recorder stays READY — a `start` preempts the pass), so claiming the
        // slot does not change the public state. The repair's progress surfaces
        // per-meeting via `OperationProgress`, not the transport state.
        Ok(())
    }

    /// Release an offline claim, returning the recorder to `Idle`.
    ///
    /// Called on every exit path of an offline op (success and error) so a
    /// failed op never wedges the recorder out of `Idle`. PREEMPTION-SAFE: if a
    /// new recording has preempted the slot (`start` took it while this op ran),
    /// the release is a no-op and the `Idle` broadcast is suppressed — otherwise
    /// the late release would clobber the live session's `Recording` state in
    /// both the internal state and the UI.
    async fn release_offline(&self) {
        let released = {
            let mut guard = self.inner.lock().await;
            transition_offline_release(&mut guard.state)
        };
        // Only broadcast Idle when we actually released the claim. If the slot
        // was preempted, the `start` path already broadcast `Recording`; emitting
        // `Idle` here would wrongly tell the UI the new recording had stopped.
        if released {
            self.emit(AppEvent::StateChanged {
                state: RecordingState::Idle,
            });
        }
    }

    /// True when a live recording session holds the recorder (`Recording`,
    /// `Paused`, or `Stopping`) — i.e. a new meeting has started, possibly
    /// preempting a post-stop repair pass.
    ///
    /// The post-stop chain uses this to skip its remaining best-effort passes
    /// once the user has started the next meeting (the re-transcribe / re-diarize
    /// passes self-skip because their offline claim now fails, but the
    /// auto-summarise pass does not take the claim, so it checks this gate
    /// explicitly to avoid contending with the new recording's GPU use).
    pub async fn recorder_is_live(&self) -> bool {
        matches!(
            self.inner.lock().await.state,
            InternalState::Recording { .. }
                | InternalState::Paused { .. }
                | InternalState::Stopping { .. }
        )
    }

    /// Rewrite `transcript.json` from the refreshed `segments`, carry forward
    /// any prior diarization via a time-overlap join so speaker names remain
    /// valid, and refresh the supplied index row so the meeting-list excerpt
    /// reflects the new first segment.
    ///
    /// Shared by the production [`Self::re_transcribe`] and the test-only
    /// `re_transcribe_with_backend`: both produce a `Vec<Segment>` via the same
    /// `runner::re_transcribe_buffer` machinery, then persist + index it
    /// identically. The blocking `std::fs` writes run on `spawn_blocking`; the
    /// async index `upsert` is awaited (never `block_on`).
    ///
    /// Before writing, the function reads the OLD `transcript.json` (if any) and
    /// calls [`diarizer::overlay_speakers_from_prior`] to assign each new segment
    /// the `speaker_id` of the prior segment that covers the majority of its time.
    /// New segments with no prior overlap keep `speaker_id = None`. Because the
    /// prior label strings ("A", "B", …) are carried verbatim, any user-set
    /// `speaker_names` in metadata remain keyed correctly. A meeting that was never
    /// diarized (all prior `speaker_id = None`) leaves the new transcript as `None`
    /// with no regression.
    async fn finalise_retranscribe(
        &self,
        index: &MeetingIndex,
        meeting_id: MeetingId,
        meeting_dir: &std::path::Path,
        segments: Vec<Segment>,
    ) -> AppResult<()> {
        // Derive the ASR descriptor from the fresh segments before they move into
        // the blocking task (provenance is read from `Segment.asr`, never guessed).
        let asr_model = transcript_asr_model(&segments);

        // Read the existing transcript (prior diarization) and apply its labels
        // onto the new segments before writing. All done in one blocking task to
        // avoid two round-trips.
        let meeting_dir_for_write = meeting_dir.to_path_buf();
        let (segments_written, speaker_count) =
            tokio::task::spawn_blocking(move || -> AppResult<(Vec<Segment>, u32)> {
                // Build the prior (start_ms, end_ms, speaker_id) triples from the
                // existing transcript.json, if present. Missing or unreadable transcript
                // is treated as an empty prior (first-ever transcription).
                let prior_triples: Vec<(u64, u64, Option<String>)> =
                    persistence::read_transcript(&meeting_dir_for_write)
                        .unwrap_or_default()
                        .into_iter()
                        .map(|s| (s.start_ms, s.end_ms, s.speaker_id))
                        .collect();

                let mut new_segments = segments;
                diarizer::overlay_speakers_from_prior(&mut new_segments, &prior_triples);

                // Count the distinct non-None labels now present in the new transcript.
                let mut seen_labels: Vec<String> = Vec::new();
                for seg in &new_segments {
                    if let Some(ref label) = seg.speaker_id {
                        if !seen_labels.contains(label) {
                            seen_labels.push(label.clone());
                        }
                    }
                }
                let speaker_count = seen_labels.len() as u32;

                persistence::write_transcript(&meeting_dir_for_write, &new_segments)?;
                Ok((new_segments, speaker_count))
            })
            .await
            .map_err(|e| AppError::Internal {
                context: format!("re_transcribe transcript write join failed: {e}"),
            })??;

        // Update metadata.speaker_count to reflect the distinct labels in the new
        // transcript (may differ from before if ASR boundary changes moved some
        // segments off their prior speaker).
        let meeting_dir_for_meta = meeting_dir.to_path_buf();
        let root = self.persistence_root.clone();
        let entry: MeetingListEntry =
            tokio::task::spawn_blocking(move || -> AppResult<MeetingListEntry> {
                // Guarded RMW of `speaker_count` (issue 0025): the per-meeting metadata
                // lock serialises this against the sync lifecycle subscriber so neither
                // reverts the other's field. Returns the post-write meta for the entry.
                let meta = persistence::meeting_ops::update_metadata(&root, meeting_id, |meta| {
                    meta.speaker_count = speaker_count;
                    meta.asr_model = asr_model.clone();
                    meta.clone()
                })?;
                // Mirror into the meta CRDT (issue 0052) — after the RMW, un-nested
                // (see `meeting_ops::rename_meeting`'s lock-ordering note).
                persistence::meeting_ops::meta_crdt::edit_meta_ydoc(&root, meeting_id, |doc| {
                    persistence::meeting_ops::meta_crdt::set_speaker_count(doc, speaker_count);
                    persistence::meeting_ops::meta_crdt::set_asr_model(doc, asr_model.as_ref());
                })?;
                let transcript = persistence::read_transcript(&meeting_dir_for_meta)?;
                Ok(MeetingListEntry {
                    id: meta.uuid,
                    title: meta.title,
                    started_at: meta.started_at,
                    duration_ms: meta.duration_ms,
                    speaker_count: meta.speaker_count,
                    excerpt: transcript.first().map(|s| s.text.clone()),
                    collection_id: meta.collection_id,
                    recording_started: meta.recording_started,
                    deleted_at: meta.deletion.deleted_at(),
                })
            })
            .await
            .map_err(|e| AppError::Internal {
                context: format!("re_transcribe metadata read join failed: {e}"),
            })??;

        index.upsert(&entry).await?;

        // Announce the refreshed transcript so the webview re-reads it (the
        // meeting-list excerpt + any open-meeting view), mirroring how
        // `finalise_diarization` emits `DiarizationComplete`. Without this, a
        // background re-transcribe with diarization OFF would leave the UI
        // showing the stale/truncated transcript until a manual refresh.
        self.emit(AppEvent::TranscriptReady { meeting_id });

        tracing::info!(
            target: "orchestrator",
            meeting_id = %meeting_id.0,
            segments = segments_written.len(),
            "re_transcribe completed"
        );

        Ok(())
    }

    /// Reconcile `meta.asr_model` after a successful reprocess. `Some` stamps the
    /// descriptor; `None` (mixed, unstamped, or unknown model) CLEARS any prior
    /// stamp in both `metadata.json` and the meta CRDT mirror, so a stale value
    /// cannot survive. Writes happen only when the stored value actually changes.
    async fn stamp_asr_model(
        &self,
        meeting_id: MeetingId,
        asr_model: Option<ModelDescriptor>,
    ) -> AppResult<()> {
        let root = self.persistence_root.clone();
        tokio::task::spawn_blocking(move || -> AppResult<()> {
            let update = persistence::meeting_ops::update_metadata_if(&root, meeting_id, |meta| {
                if same_descriptor(meta.asr_model.as_ref(), asr_model.as_ref()) {
                    return None;
                }
                meta.asr_model = asr_model.clone();
                Some(())
            })?;
            if matches!(update, persistence::meeting_ops::MetaUpdate::Applied(())) {
                persistence::meeting_ops::meta_crdt::edit_meta_ydoc(&root, meeting_id, |doc| {
                    persistence::meeting_ops::meta_crdt::set_asr_model(doc, asr_model.as_ref());
                })?;
            }
            Ok(())
        })
        .await
        .map_err(|e| AppError::Internal {
            context: format!("reprocess asr_model metadata write join failed: {e}"),
        })?
    }

    /// Re-run ASR over a bounded audio window and return what was actually said
    /// there (Phase 9 — backs the `agent-tools` `relisten_section` tool).
    ///
    /// This is a **read-only** compute op: it never rewrites `transcript.json`
    /// and never takes the offline claim, so it is safe to run during a live
    /// recording (at a transient second-ASR-model memory cost — the backend is
    /// built fresh and dropped after the call). The heavy decode + inference run
    /// on `spawn_blocking`.
    ///
    /// `start_ms`/`end_ms` are **transcript timestamps** (the pause-EXCLUDING
    /// `Segment` clock — the only timeline an agent reading a transcript has).
    /// The mapping onto the pause-INCLUDING decoded PCM is documented in
    /// [`pcm_window_for_excluding_range`].
    ///
    /// Resolution of the ASR backend stays inside the orchestrator (it owns the
    /// `model-registry` edge); `agent-tools` never reaches `model-registry`.
    ///
    /// # Errors
    ///
    /// - `AppError::InvalidInput` if `end_ms <= start_ms`.
    /// - `AppError::ModelLoad` if the routed ASR model is not available.
    /// - `AppError::Inference` if the slice transcription fails.
    pub async fn transcribe_pcm_window(
        &self,
        meeting_id: MeetingId,
        start_ms: u64,
        end_ms: u64,
        language: Option<String>,
    ) -> AppResult<Vec<Segment>> {
        if end_ms <= start_ms {
            return Err(AppError::InvalidInput {
                context: format!(
                    "relisten window end_ms ({end_ms}) must exceed start_ms ({start_ms})"
                ),
            });
        }

        // Re-listen is defined only over FINALISED audio. Reject the meeting that
        // is currently being recorded/finalised (W2): its `audio.opus` is still
        // being appended, so a full-file decode can hit a truncated OGG page and
        // the window may fall past what has been flushed.
        let active = match self.state().await {
            RecordingState::Recording { meeting_id, .. }
            | RecordingState::Paused { meeting_id, .. }
            | RecordingState::Stopping { meeting_id }
            | RecordingState::Finalising { meeting_id } => Some(meeting_id),
            RecordingState::Idle => None,
        };
        if active == Some(meeting_id) {
            return Err(AppError::InvalidInput {
                context: "cannot re-listen to a meeting that is still recording or finalising; \
                          finish it first"
                    .into(),
            });
        }

        // An explicit per-call language overrides Settings, including "auto".
        let asr_config = self.asr_config_for_language(language.as_deref());
        let missing_model_id: &'static ModelId = &runner::engine_model(asr_config.engine).id;
        let missing_model_context: &'static str = runner::missing_model_context(&asr_config);
        let registry = Arc::clone(&self.model_registry);

        let meeting_dir = self.persistence_root.join(meeting_id.0.to_string());

        // Bound the (uninterruptible) windowed ASR run with a length-relative
        // timeout sized for the requested span (S2): unlike `re_transcribe`, a
        // re-listen does NOT hold the offline claim, but an MCP/bridged caller
        // could still pin a blocking-pool thread + the second ASR model's memory
        // indefinitely on a wedged or pathologically slow decode. On timeout we
        // return before any result; the abandoned `spawn_blocking` thread's
        // result is discarded (tokio cannot cancel it).
        let budget = relisten_timeout(end_ms.saturating_sub(start_ms));

        match tokio::time::timeout(
            budget,
            tokio::task::spawn_blocking(move || -> AppResult<Vec<Segment>> {
                let pcm = persistence::read_audio_pcm(&meeting_dir)?.pcm;

                // Build the production ASR backend for the routed engine on a
                // current-thread runtime (model resolution is the only async step),
                // exactly as `re_transcribe_claimed` does.
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|e| AppError::Internal {
                        context: format!("transcribe_pcm_window runtime build failed: {e}"),
                    })?;
                let mut backend = match rt.block_on(runner::build_asr_backend_for_retranscribe(
                    &registry, asr_config,
                ))? {
                    Some(b) => b,
                    None => {
                        return Err(AppError::ModelLoad {
                            model_id: missing_model_id.0.clone(),
                            context: missing_model_context.to_owned(),
                        });
                    }
                };

                transcribe_pcm_window_blocking(&pcm, backend.as_mut(), start_ms, end_ms)
            }),
        )
        .await
        {
            Ok(joined) => joined.map_err(|e| AppError::Internal {
                context: format!("transcribe_pcm_window spawn_blocking join failed: {e}"),
            })?,
            Err(_elapsed) => Err(AppError::Inference {
                backend: "asr".to_string(),
                context: format!(
                    "re-listen exceeded its {} s budget (window [{start_ms}, {end_ms}) ms)",
                    budget.as_secs(),
                ),
            }),
        }
    }

    /// Extract the audio for a transcript window as a self-contained 16 kHz mono
    /// PCM16 WAV, for the in-app transcript "play segment" affordance (re-listen
    /// without re-ASR).
    ///
    /// Unlike [`Self::transcribe_pcm_window`] this runs **no inference**: it
    /// decodes `audio.opus`, maps the pause-EXCLUDING `[start_ms, end_ms)`
    /// transcript window onto the pause-INCLUDING PCM via
    /// [`runner::pcm_window_for_excluding_range`] (same clamp-across-a-pause
    /// rule), and returns a WAV of exactly that slice. Serving a pre-cut WAV lets
    /// the webview play the clip start-to-finish with no seeking, so the Ogg
    /// granule-position non-conformance (#0024) and container quirks never enter
    /// the playback path.
    ///
    /// Read-only and cheap (decode-once, then cache). Rejects a window outside
    /// the recording, a window longer than [`MAX_RELISTEN_CLIP_MS`] (so the
    /// pause-window clamp can never amplify a crafted oversized `end_ms` into a
    /// whole-region WAV), and — mirroring `transcribe_pcm_window`'s W2 guard — a
    /// meeting that is still recording/finalising (its `audio.opus` is mid-write).
    ///
    /// **Reprocess concurrency.** A background re-transcribe/re-diarize reports
    /// the recorder as `Idle` (it holds the separate offline claim), so this is
    /// reachable during a reprocess. That is safe — it only reads `audio.opus`,
    /// which reprocess never rewrites — but a `[start_ms, end_ms)` the caller
    /// captured before the rewrite may cut a window stale relative to the new
    /// `transcript.json`. The displayed transcript is likewise stale until the
    /// reprocess completes, so the clip still matches what the user sees.
    ///
    /// # Errors
    ///
    /// - `AppError::InvalidInput` if `end_ms <= start_ms`, the window exceeds the
    ///   clip cap, the meeting is still active, or the window falls outside the
    ///   recording.
    /// - The `persistence` decode error if `audio.opus` is missing/corrupt.
    pub async fn extract_segment_wav(
        &self,
        meeting_id: MeetingId,
        start_ms: u64,
        end_ms: u64,
    ) -> AppResult<(Vec<u8>, bool)> {
        if end_ms <= start_ms {
            return Err(AppError::InvalidInput {
                context: format!(
                    "segment window end_ms ({end_ms}) must exceed start_ms ({start_ms})"
                ),
            });
        }
        // Cap the REQUESTED span before any decode. The pause-window clamp only
        // ever shrinks the mapped slice, so a bounded request → bounded output —
        // this is what closes the amplification path (a crafted huge `end_ms`).
        if end_ms - start_ms > MAX_RELISTEN_CLIP_MS {
            return Err(AppError::InvalidInput {
                context: format!(
                    "segment window [{start_ms}, {end_ms}) ms exceeds the {MAX_RELISTEN_CLIP_MS} ms re-listen cap"
                ),
            });
        }

        // Re-listen is defined only over FINALISED audio (W2): reject the meeting
        // currently being recorded/finalised — its `audio.opus` is still being
        // appended, so a full-file decode can hit a truncated OGG page.
        let active = match self.state().await {
            RecordingState::Recording { meeting_id, .. }
            | RecordingState::Paused { meeting_id, .. }
            | RecordingState::Stopping { meeting_id }
            | RecordingState::Finalising { meeting_id } => Some(meeting_id),
            RecordingState::Idle => None,
        };
        if active == Some(meeting_id) {
            return Err(AppError::InvalidInput {
                context: "cannot play audio from a meeting that is still recording or finalising"
                    .into(),
            });
        }

        let meeting_dir = self.persistence_root.join(meeting_id.0.to_string());
        let source = minutist_common::resolve_audio_path(&meeting_dir)
            .and_then(|path| path.metadata().ok())
            .and_then(|meta| Some((meta.len(), meta.modified().ok()?)));
        let cached = self
            .relisten_pcm_cache
            .lock()
            .unwrap()
            .as_ref()
            .filter(|entry| {
                entry.meeting_id == meeting_id && source.is_some() && entry.source == source
            })
            .cloned();
        let playback =
            match cached {
                Some(hit) => hit,
                None => {
                    let _permit = self.relisten_decode_sem.acquire().await.map_err(|e| {
                        AppError::Internal {
                            context: format!("relisten decode semaphore closed: {e}"),
                        }
                    })?;
                    let (decoded, regions) = tokio::task::spawn_blocking(move || {
                        persistence::read_audio_pcm(&meeting_dir).map(|audio| {
                            let regions = runner::pause_excluding_segments(&audio.pcm);
                            (audio, regions)
                        })
                    })
                    .await
                    .map_err(|e| AppError::Internal {
                        context: format!("extract_segment_wav decode join failed: {e}"),
                    })??;
                    let entry = Arc::new(PlaybackAudio {
                        meeting_id,
                        source,
                        audio: decoded,
                        regions,
                    });
                    *self.relisten_pcm_cache.lock().unwrap() = Some(entry.clone());
                    entry
                }
            };

        // Map the window + encode the WAV off the async threads. The per-request
        // region→slice math is cheap; the O(samples) pause scan was done at decode
        // time (and cached). The mapped slice is ≤ the requested span, hence bounded.
        // The truncation flag rides along: `app-main` surfaces it as the
        // `X-Audio-Incomplete` response header for the transcript pane's warning.
        tokio::task::spawn_blocking(move || -> AppResult<(Vec<u8>, bool)> {
            let range = runner::excluding_range_to_pcm_slice(&playback.regions, start_ms, end_ms)
                .ok_or_else(|| AppError::InvalidInput {
                context: format!(
                    "segment window [{start_ms}, {end_ms}) ms is outside the recording"
                ),
            })?;
            Ok((
                runner::pcm16_wav(&playback.audio.pcm[range]),
                playback.audio.truncated,
            ))
        })
        .await
        .map_err(|e| AppError::Internal {
            context: format!("extract_segment_wav encode join failed: {e}"),
        })?
    }

    /// Re-run speaker diarization for a previously-recorded meeting offline
    /// (FR-11 user action).
    ///
    /// Mirrors [`Self::re_transcribe`]'s offline one-shot idiom: it refuses
    /// unless the recorder is `Idle` (an offline diarization pass must not
    /// contend with the live pipeline), then on a `spawn_blocking` thread it
    /// decodes the meeting's `audio.opus` (pause-INCLUDING 16 kHz mono PCM via
    /// `persistence::reader::read_audio_pcm`), reads `transcript.json`
    /// (`persistence::read_transcript`), runs the bundled `SherpaDiarizer`'s
    /// `compute_turns` over the audio, overlays first-seen speaker labels, and
    /// (#0015 phase 4) re-ASRs each kept mixed Qwen segment into single-speaker
    /// sub-clips via the best-effort routed Qwen backend. The result is the
    /// speaker-labelled, possibly split segment list plus the distinct speaker
    /// count; the refreshed transcript replaces `transcript.json`
    /// (`persistence::write_transcript`), `metadata.json` is updated
    /// (`notes_crdt::write_metadata`, setting `speaker_count` + the `diarizer`
    /// [`ModelDescriptor`]), the supplied [`MeetingIndex`] row's `speaker_count`
    /// is refreshed (`upsert`), and `AppEvent::DiarizationComplete` is emitted on
    /// the shared bus.
    ///
    /// The diarizer + re-ASR backend are built lazily off the async worker
    /// threads (resolving model directories via `model-registry`), mirroring the
    /// re-transcribe lazy transcribe.cpp pattern so the heavy model loads do not
    /// stall the runtime. An absent re-ASR model degrades the split to
    /// keep-whole-and-flag (no regression).
    ///
    /// # Errors
    ///
    /// - `AppError::InvalidInput` if a recording is in progress (state is not
    ///   `Idle`).
    /// - `AppError::ModelLoad` / `AppError::ModelDownload` if a diarize model is
    ///   not available or fails to load.
    /// - `AppError::Inference` if sherpa diarization fails.
    /// Re-diarize a completed meeting, overlaying fresh speaker labels on the
    /// existing transcript.
    ///
    /// `voiceprint_store` is optional. When `Some`, the prune-veto pass (§2.5)
    /// loads the enrolled gallery and may rescue low-share clusters that match an
    /// enrolled speaker above `T_ACCEPT`. When `None` (or when
    /// `voiceprint_enrolment_enabled` is OFF), the prune runs normally.
    pub async fn rediarize(
        &self,
        index: &MeetingIndex,
        meeting_id: MeetingId,
        voiceprint_store: Option<&persistence::VoiceprintStore>,
    ) -> AppResult<()> {
        // Atomic claim/release (TIMELINE-DRIFT #5): rediarize also rewrites
        // `transcript.json`, so it must claim the slot just like re_transcribe.
        self.claim_offline(meeting_id).await?;
        let result = self
            .rediarize_claimed(index, meeting_id, voiceprint_store)
            .await;
        self.release_offline().await;
        result
    }

    /// The re-diarize body, run while the offline claim is held (so the claim is
    /// released on every exit path).
    async fn rediarize_claimed(
        &self,
        index: &MeetingIndex,
        meeting_id: MeetingId,
        voiceprint_store: Option<&persistence::VoiceprintStore>,
    ) -> AppResult<()> {
        // Build the production diarizer off the async worker threads (the model
        // load is heavy). It is handed to the shared inner path inside a
        // `DiarizationJob::Production`, alongside the best-effort routed Qwen
        // re-ASR backend used to split kept mixed Qwen segments (#0015 phase 4).
        let registry = Arc::clone(&self.model_registry);
        let diarizer =
            tokio::task::spawn_blocking(move || -> AppResult<diarizer::SherpaDiarizer> {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|e| AppError::Internal {
                        context: format!("rediarize runtime build failed: {e}"),
                    })?;
                rt.block_on(runner::build_diarizer(&registry))
            })
            .await
            .map_err(|e| AppError::Internal {
                context: format!("rediarize diarizer-build join failed: {e}"),
            })??;

        // Build the routed Qwen re-ASR backend best-effort (honours `gpu_plan` +
        // the same engine routing + language hint as `re_transcribe`). An absent
        // model yields `None` → the split degrades to keep-whole-and-flag (no
        // regression vs. the pre-split behaviour). The VRAM cost is bounded: the
        // backend is dropped at the end of the split loop (Qwen GGUF co-resident
        // with the sherpa diarizer models).
        let backend = self.build_split_backend().await;

        // Pre-load the voiceprint gallery for the §2.5 prune-veto pass. The gallery
        // is a plain Vec so it can be moved into the spawn_blocking closure.
        let gallery = load_voiceprint_gallery(voiceprint_store, meeting_id).await;

        self.rediarize_inner_with_gallery(
            index,
            meeting_id,
            DiarizationJob::Production { diarizer, backend },
            gallery,
        )
        .await
    }

    /// Build the routed re-ASR backend for the #0015-phase-4 split, best-effort.
    ///
    /// Resolves the same GPU plan + ASR engine + language hint as the live and
    /// re-transcribe paths (so a split re-ASRs with the same tier the meeting was
    /// transcribed with) and builds the backend off the async worker threads.
    /// Returns `None` on ANY failure (model absent, build error, join failure) so
    /// a split simply degrades to keep-whole — a missing re-ASR model must never
    /// fail the whole diarization pass.
    async fn build_split_backend(&self) -> Option<Box<dyn AsrBackend + Send>> {
        let asr_config = self.asr_config();
        let registry = Arc::clone(&self.model_registry);

        let built = tokio::task::spawn_blocking(move || -> Option<Box<dyn AsrBackend + Send>> {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .ok()?;
            match rt.block_on(runner::build_asr_backend_for_retranscribe(
                &registry, asr_config,
            )) {
                Ok(opt) => opt,
                Err(e) => {
                    tracing::warn!(
                        target: "orchestrator",
                        "split re-ASR backend build failed ({e}); keeping mixed Qwen segments whole"
                    );
                    None
                }
            }
        })
        .await;

        match built {
            Ok(opt) => opt,
            Err(join_err) => {
                tracing::warn!(
                    target: "orchestrator",
                    "split re-ASR backend build join failed ({join_err}); keeping mixed Qwen segments whole"
                );
                None
            }
        }
    }

    /// Build a `VoiceprintExtractor` for the §2.5 prune-veto pass, best-effort.
    ///
    /// Returns `None` on ANY failure (model not downloaded, `.onnx` not located,
    /// open error) so the diarization pass degrades to no-veto — missing model
    /// files must never block the diarization. The extractor is opened on a
    /// `spawn_blocking` thread (the heavy `EmbeddingExtractor::new` load is
    /// synchronous). The gallery is pre-loaded by the caller and passed separately.
    async fn build_prune_veto_extractor(
        &self,
        meeting_id: MeetingId,
    ) -> Option<diarizer::VoiceprintExtractor> {
        use minutist_common::ModelStatusState;

        let emb_id =
            minutist_common::model_for_purpose(minutist_common::ModelPurpose::DiarizeEmbedding)
                .id
                .clone();
        let registry = Arc::clone(&self.model_registry);

        let emb_onnx_opt: Option<std::path::PathBuf> =
            tokio::task::spawn_blocking(move || -> Option<std::path::PathBuf> {
                let local_dir = registry
                    .list_models()
                    .into_iter()
                    .find(|s| s.id == emb_id)
                    .and_then(|s| match s.status {
                        ModelStatusState::Available { local_dir } => Some(local_dir),
                        _ => None,
                    });
                let local_dir = local_dir?;
                runner::diarizer_weights(
                    registry.model_entry(&emb_id).ok()?,
                    std::path::Path::new(&local_dir),
                )
                .ok()
            })
            .await
            .unwrap_or(None);

        let emb_onnx = match emb_onnx_opt {
            Some(p) => p,
            None => {
                tracing::debug!(
                    target: "orchestrator",
                    meeting_id = %meeting_id.0,
                    "prune-veto: embedding model not available; skipping"
                );
                return None;
            }
        };

        // Open the extractor on spawn_blocking (heavy ONNX load).
        match tokio::task::spawn_blocking(move || diarizer::VoiceprintExtractor::open(&emb_onnx))
            .await
        {
            Ok(Ok(ext)) => Some(ext),
            Ok(Err(e)) => {
                tracing::warn!(
                    target: "orchestrator",
                    meeting_id = %meeting_id.0,
                    error = %e,
                    "prune-veto: VoiceprintExtractor open failed; skipping"
                );
                None
            }
            Err(join_err) => {
                tracing::warn!(
                    target: "orchestrator",
                    meeting_id = %meeting_id.0,
                    error = %join_err,
                    "prune-veto: extractor build join failed; skipping"
                );
                None
            }
        }
    }

    /// Shared diarization-and-persist core for the user-triggered re-diarize.
    ///
    /// Driven by the production [`Self::rediarize`] (a
    /// `DiarizationJob::Production` with the bundled `SherpaDiarizer` + Qwen
    /// backend) and the test-only `rediarize_with_split_inputs` (a
    /// `DiarizationJob::Stub` with caller-supplied turns + backend). On a
    /// `spawn_blocking` thread it decodes the meeting's
    /// pause-INCLUDING PCM (`persistence::read_audio_pcm`), reads
    /// `transcript.json` (`persistence::read_transcript`), and resolves the
    /// turns + re-ASR backend from `job` (production `SherpaDiarizer` +
    /// best-effort Qwen backend, or stub-supplied turns + backend) to drive the
    /// [`diarize_split_merge`] core — which overlays speaker labels, splits each
    /// kept mixed Qwen segment into single-speaker sub-clips by re-ASR (#0015
    /// phase 4), and returns the (possibly longer) segment list plus the distinct
    /// speaker count. It then calls
    /// [`Self::finalise_diarization`] to rewrite `transcript.json` + update
    /// `metadata.json`, and finally refreshes the supplied index row's
    /// `speaker_count` (`upsert`).
    /// Convenience wrapper with no pre-snapshot and no gallery (stub/test paths).
    #[cfg_attr(not(any(test, feature = "test-source")), allow(dead_code))]
    async fn rediarize_inner(
        &self,
        index: &MeetingIndex,
        meeting_id: MeetingId,
        job: DiarizationJob,
    ) -> AppResult<()> {
        self.rediarize_inner_with_snapshot_and_gallery(index, meeting_id, job, None, Vec::new())
            .await
    }

    /// Convenience wrapper with a pre-loaded gallery but no pre-snapshot (production
    /// rediarize path where the store is available).
    async fn rediarize_inner_with_gallery(
        &self,
        index: &MeetingIndex,
        meeting_id: MeetingId,
        job: DiarizationJob,
        gallery: Vec<persistence::StoredVoiceprint>,
    ) -> AppResult<()> {
        self.rediarize_inner_with_snapshot_and_gallery(index, meeting_id, job, None, gallery)
            .await
    }

    /// Inner re-diarize body that accepts an optional pre-computed snapshot of
    /// `(old_speaker_names, old_segments)`.
    ///
    /// When `pre_snapshot` is `Some`, it was captured before a re-transcribe step
    /// overwrote `transcript.json` (the `reprocess` path). When `None`, this
    /// method reads the snapshot itself from the current on-disk state — correct
    /// for the standalone `rediarize` path where the transcript has not yet been
    /// overwritten.
    ///
    /// `gallery` is the voiceprint library for the §2.5 prune-veto pass. An empty
    /// Vec disables the veto pass (the prune runs normally). The gallery is
    /// pre-loaded by the caller (from `VoiceprintStore::all(model_id)`) so the
    /// spawn_blocking thread has a plain Vec with no DB handle.
    async fn rediarize_inner_with_snapshot_and_gallery(
        &self,
        index: &MeetingIndex,
        meeting_id: MeetingId,
        job: DiarizationJob,
        pre_snapshot: Option<(std::collections::BTreeMap<String, String>, Vec<Segment>)>,
        gallery: Vec<persistence::StoredVoiceprint>,
    ) -> AppResult<()> {
        let meeting_dir = self.persistence_root.join(meeting_id.0.to_string());

        // §2.6 re-map: when voiceprint enrolment is enabled, ensure we have a
        // snapshot of old speaker_names + old transcript BEFORE the fresh diarize
        // rewrites them. On the reprocess path the caller provides `pre_snapshot`
        // (captured before re-transcribe); on the standalone rediarize path we read
        // it here while the transcript still holds the pre-diarize state.
        let old_snapshot: Option<(std::collections::BTreeMap<String, String>, Vec<Segment>)> =
            if self.settings.current().voiceprint_enrolment_enabled {
                match pre_snapshot {
                    Some(snap) => {
                        if snap.0.is_empty() {
                            None
                        } else {
                            Some(snap)
                        }
                    }
                    None => {
                        let snap_dir = meeting_dir.clone();
                        match tokio::task::spawn_blocking(move || -> AppResult<(std::collections::BTreeMap<String, String>, Vec<Segment>)> {
                        let meta = persistence::read_metadata(&snap_dir)?;
                        let segs = persistence::read_transcript(&snap_dir)?;
                        Ok((meta.speaker_names, segs))
                    })
                    .await
                    .map_err(|e| AppError::Internal {
                        context: format!("rediarize pre-snapshot join failed: {e}"),
                    })? {
                        Ok(pair) => {
                            if pair.0.is_empty() {
                                None
                            } else {
                                Some(pair)
                            }
                        }
                        Err(e) => {
                            tracing::warn!(
                                target: "orchestrator",
                                meeting_id = %meeting_id.0,
                                error = %e,
                                "rediarize pre-snapshot failed; proceeding without ephemeral re-map"
                            );
                            None
                        }
                    }
                    }
                }
            } else {
                None
            };

        // Read the recording length to size the timeout (a small metadata read on
        // a blocking thread).
        let duration_dir = meeting_dir.clone();
        let duration_ms = tokio::task::spawn_blocking(move || {
            persistence::read_metadata(&duration_dir).map(|m| m.duration_ms)
        })
        .await
        .map_err(|e| AppError::Internal {
            context: format!("diarize metadata read join failed: {e}"),
        })??;
        // #0015 phase 4: the pass now budgets for the sherpa compute AND the N
        // `transcribe_chunk` re-ASR passes of the split, so a split-heavy meeting
        // is not cut off mid-split. Sized like `retranscribe_timeout` (ASR is the
        // slow part once the split runs) rather than the diarize-only budget.
        let budget = retranscribe_timeout(recording_duration_for_budget(duration_ms));

        // Live-test UX T4(c): the sherpa diarization compute is one opaque FFI
        // call with no progress callback, so emit a single INDETERMINATE
        // (`fraction = None`) progress event before it runs. The terminal
        // `AppEvent::DiarizationComplete` (emitted by `finalise_diarization`)
        // clears the per-row indicator. Labelled with the user-facing
        // "Identifying speakers…" wording (T5 — internal name unchanged).
        self.emit(AppEvent::OperationProgress {
            meeting_id,
            op: minutist_common::OperationKind::Rediarize,
            fraction: None,
            label: "Identifying speakers…".to_string(),
        });

        // §2.5 prune-veto: build the second VoiceprintExtractor best-effort, gated
        // on voiceprint_enrolment_enabled and model availability. The gallery was
        // pre-loaded by the caller from VoiceprintStore::all(model_id) and passed in
        // as `gallery`; the extractor is built here (heavy ONNX load, blocking).
        // When either is absent (model not downloaded, gallery empty), the veto pass
        // is a no-op and the prune runs normally.
        let prune_veto_extractor =
            if self.settings.current().voiceprint_enrolment_enabled && !gallery.is_empty() {
                self.build_prune_veto_extractor(meeting_id).await
            } else {
                None
            };

        // Bound the (uninterruptible) sherpa `compute` + re-ASR split: a
        // pathologically slow or hung pass on a long recording must not block
        // forever (the original on-stop hang). On timeout we return BEFORE
        // `finalise_diarization`, so nothing is written — the meeting is left
        // un-diarized and the abandoned blocking thread's result (if it ever
        // completes) is dropped. `tokio` cannot cancel a `spawn_blocking` thread,
        // so a true infinite hang leaks one thread until process exit; the budget
        // bounds the wait, not the thread.
        let (segments, speaker_count, veto_names) = match tokio::time::timeout(
            budget,
            run_diarization_blocking(
                meeting_dir.clone(),
                job,
                prune_veto_extractor,
                gallery,
                self.event_tx.clone(),
                meeting_id,
            ),
        )
        .await
        {
            Ok(result) => result?,
            Err(_elapsed) => {
                return Err(AppError::Inference {
                    backend: "diarizer".to_string(),
                    context: format!(
                        "diarization exceeded its {} s budget (recording {duration_ms} ms); \
                         left un-diarized",
                        budget.as_secs(),
                    ),
                });
            }
        };

        self.finalise_diarization(meeting_id, &meeting_dir, &segments, speaker_count)
            .await?;

        // Write any prune-veto names (enrolled quiet speakers rescued by the veto
        // pass) to speaker_names. This is a second metadata write after
        // finalise_diarization's clear, the same pattern as apply_voiceprint_matches.
        // The offline claim is still held throughout, so no concurrent op races this.
        if !veto_names.is_empty() {
            let root = self.persistence_root.clone();
            let veto_names_copy = veto_names.clone();
            let write_result = tokio::task::spawn_blocking(move || -> AppResult<()> {
                // Guarded RMW (issue 0025): serialises with the lifecycle subscriber.
                persistence::meeting_ops::update_metadata(&root, meeting_id, |meta| {
                    for (letter, name) in &veto_names_copy {
                        meta.speaker_names.insert(letter.clone(), name.clone());
                    }
                })
            })
            .await;
            match write_result {
                Ok(Ok(())) => {
                    tracing::info!(
                        target: "orchestrator",
                        meeting_id = %meeting_id.0,
                        count = veto_names.len(),
                        "prune-veto: wrote enrolled-speaker names to speaker_names"
                    );
                }
                Ok(Err(e)) => {
                    tracing::warn!(
                        target: "orchestrator",
                        meeting_id = %meeting_id.0,
                        error = %e,
                        "prune-veto: names write failed (best-effort); continuing"
                    );
                }
                Err(join_err) => {
                    tracing::warn!(
                        target: "orchestrator",
                        meeting_id = %meeting_id.0,
                        error = %join_err,
                        "prune-veto: names write join failed (best-effort); continuing"
                    );
                }
            }
        }

        // §2.6 ephemeral re-map: if we snapshotted old names before the diarize,
        // try to restore names to the fresh clusters via timeline-coherence and
        // (when the embedding model is available) centroid matching. Best-effort:
        // errors are logged; the meeting is left with cleared names, not failed.
        if let Some((old_names, old_segments)) = old_snapshot {
            self.apply_ephemeral_remap(
                meeting_id,
                &meeting_dir,
                old_names,
                old_segments,
                &segments,
            )
            .await;
        }

        // Refresh the index row's speaker_count (and keep the excerpt current).
        let meeting_dir_for_meta = meeting_dir.clone();
        let entry: MeetingListEntry =
            tokio::task::spawn_blocking(move || -> AppResult<MeetingListEntry> {
                let meta = persistence::read_metadata(&meeting_dir_for_meta)?;
                let transcript = persistence::read_transcript(&meeting_dir_for_meta)?;
                Ok(MeetingListEntry {
                    id: meta.uuid,
                    title: meta.title,
                    started_at: meta.started_at,
                    duration_ms: meta.duration_ms,
                    speaker_count: meta.speaker_count,
                    excerpt: transcript.first().map(|s| s.text.clone()),
                    collection_id: meta.collection_id,
                    recording_started: meta.recording_started,
                    deleted_at: meta.deletion.deleted_at(),
                })
            })
            .await
            .map_err(|e| AppError::Internal {
                context: format!("rediarize metadata read join failed: {e}"),
            })??;

        index.upsert(&entry).await?;

        tracing::info!(
            target: "orchestrator",
            meeting_id = %meeting_id.0,
            speaker_count,
            "rediarize completed"
        );

        Ok(())
    }

    /// Persist a diarization result and announce it (no index touch).
    ///
    /// Shared by [`Self::rediarize_inner`] and the on-stop pass. Rewrites
    /// `transcript.json` (with the overlaid `speaker_id`s) and updates
    /// `metadata.json`'s `{ speaker_count, diarizer }` via
    /// `notes_crdt::write_metadata`, keeping `persistence` the sole writer under
    /// `meetings/{uuid}/` (the diarizer never touches disk), then emits
    /// `AppEvent::DiarizationComplete` on the shared `event_tx`. The blocking
    /// `std::fs` writes run on `spawn_blocking`.
    ///
    /// The user-triggered re-diarize layers an index `upsert` on top of this; the
    /// on-stop pass does not (the `stop_recording` command upserts from the
    /// returned `MeetingMeta`, whose `speaker_count` this pass has updated).
    async fn finalise_diarization(
        &self,
        meeting_id: MeetingId,
        meeting_dir: &std::path::Path,
        segments: &[Segment],
        speaker_count: u32,
    ) -> AppResult<()> {
        let meeting_dir_for_write = meeting_dir.to_path_buf();
        let segments_for_write = segments.to_vec();
        let descriptor = diarizer_descriptor();
        let root = self.persistence_root.clone();
        tokio::task::spawn_blocking(move || -> AppResult<()> {
            persistence::write_transcript(&meeting_dir_for_write, &segments_for_write)?;
            // Guarded RMW (issue 0025): the per-meeting metadata lock serialises
            // this against the sync lifecycle subscriber, so a concurrent
            // `Claimed`/`Processed` write cannot be reverted (and vice versa).
            persistence::meeting_ops::update_metadata(&root, meeting_id, |meta| {
                meta.speaker_count = speaker_count;
                meta.diarizer = Some(descriptor.clone());
                // Phase 9 (§4.4): a (re-)diarization pass can re-letter speakers, so
                // any user-set `speaker_names` keyed on the OLD letters is now
                // potentially wrong. Clear it in this same metadata write (no second
                // write) so the map can never silently mis-label a re-lettered
                // speaker. The chat tool's description states this; an MCP client
                // cannot re-map the way the UI could, so clearing is the only safe
                // cross-consumer behaviour. See `cross-cutting.md` "Agent chat loop".
                meta.speaker_names.clear();
            })?;
            // Mirror into the meta CRDT (issue 0052) — after the RMW, un-nested,
            // batched into one edit since all three change together (see
            // `meeting_ops::rename_meeting`'s lock-ordering note).
            persistence::meeting_ops::meta_crdt::edit_meta_ydoc(&root, meeting_id, |doc| {
                persistence::meeting_ops::meta_crdt::set_speaker_count(doc, speaker_count);
                persistence::meeting_ops::meta_crdt::set_diarizer(doc, Some(&descriptor));
                persistence::meeting_ops::meta_crdt::set_speaker_names(
                    doc,
                    &std::collections::BTreeMap::new(),
                );
            })
        })
        .await
        .map_err(|e| AppError::Internal {
            context: format!("diarization transcript/metadata write join failed: {e}"),
        })??;

        self.emit(AppEvent::DiarizationComplete {
            meeting_id,
            speaker_count,
        });

        Ok(())
    }

    /// Apply voiceprint matches for `meeting_id` after a completed diarisation pass.
    ///
    /// Runs the §2.4 global greedy assignment against the stored gallery. For each
    /// accepted match (sim >= `T_ACCEPT` with margin), restores the matched name
    /// into `speaker_names`. For each uncertain match (`T_REJECT <= sim <
    /// T_ACCEPT`), emits `AppEvent::VoiceprintSuggestions` so the UI can present
    /// the "is this \<Name\>?" affordance.
    ///
    /// Called by ipc-bridge after `reprocess` or a standalone `rediarize`
    /// completes, gated on `voiceprint_enrolment_enabled`. Best-effort: errors
    /// are logged and the meeting is left with cleared names rather than
    /// propagated.
    ///
    /// This is a second write to `metadata.json` (after `finalise_diarization`'s
    /// transcript + meta write). The offline claim is still held by the caller,
    /// so no concurrent op can race this write.
    pub async fn apply_voiceprint_matches(
        &self,
        meeting_id: MeetingId,
        store: &persistence::VoiceprintStore,
    ) -> AppResult<()> {
        let meeting_dir = self.persistence_root.join(meeting_id.0.to_string());
        let model_id =
            minutist_common::model_for_purpose(minutist_common::ModelPurpose::DiarizeEmbedding)
                .id
                .0
                .as_str()
                .to_string();

        // Read the fresh transcript to know which labels exist.
        let meeting_dir_r = meeting_dir.clone();
        let segments =
            tokio::task::spawn_blocking(move || persistence::read_transcript(&meeting_dir_r))
                .await
                .map_err(|e| AppError::Internal {
                    context: format!("apply_voiceprint_matches transcript read join failed: {e}"),
                })??;

        let (matched_names, uncertain) = match self
            .compute_voiceprint_matches(meeting_id, &meeting_dir, &segments, store, &model_id)
            .await
        {
            Ok(pair) => pair,
            Err(e) => {
                tracing::warn!(
                    target: "orchestrator",
                    meeting_id = %meeting_id.0,
                    error = %e,
                    "apply_voiceprint_matches: matching failed (best-effort); speaker names unchanged"
                );
                return Ok(());
            }
        };

        if matched_names.is_empty() && uncertain.is_empty() {
            return Ok(());
        }

        // Update speaker_names: restore accepted matches on top of the cleared map.
        if !matched_names.is_empty() {
            let root = self.persistence_root.clone();
            let names_copy = matched_names.clone();
            tokio::task::spawn_blocking(move || -> AppResult<()> {
                // Guarded RMW (issue 0025): serialises with the lifecycle subscriber.
                // speaker_names was cleared by finalise_diarization; restore accepted ones.
                persistence::meeting_ops::update_metadata(&root, meeting_id, |meta| {
                    for (label, name) in &names_copy {
                        meta.speaker_names.insert(label.clone(), name.clone());
                    }
                })
            })
            .await
            .map_err(|e| AppError::Internal {
                context: format!("apply_voiceprint_matches metadata write join failed: {e}"),
            })??;

            tracing::info!(
                target: "orchestrator",
                meeting_id = %meeting_id.0,
                accepted_count = matched_names.len(),
                "voiceprint matching restored accepted names"
            );
        }

        // Emit uncertain suggestions for the UI affordance.
        if !uncertain.is_empty() {
            self.emit(AppEvent::VoiceprintSuggestions {
                meeting_id,
                suggestions: uncertain,
            });
        }

        Ok(())
    }

    /// Compute voiceprint matches for all fresh diariser labels in `segments`.
    ///
    /// For each unique label, extracts a centroid from the word-level eligible
    /// clips (the same §2.3.1 selection and clock mapper used by
    /// `enrol_voiceprint_claimed`), then runs `matcher::assign_identities` against
    /// the stored gallery. A label with no eligible clip abstains and is skipped.
    ///
    /// Returns `(accepted_names, uncertain_suggestions)` where:
    /// - `accepted_names`: label → display_name for matches in the Accept band.
    /// - `uncertain_suggestions`: one entry per Uncertain-band match.
    ///
    /// Best-effort: if the embedding model is absent, returns two empty maps so
    /// the caller falls back to `speaker_names.clear()`.
    async fn compute_voiceprint_matches(
        &self,
        meeting_id: MeetingId,
        meeting_dir: &std::path::Path,
        segments: &[Segment],
        store: &persistence::VoiceprintStore,
        model_id: &str,
    ) -> AppResult<(
        std::collections::BTreeMap<String, String>,
        Vec<minutist_common::VoiceprintSuggestion>,
    )> {
        use crate::matcher::{assign_identities, MatchBand, QueryCluster};

        // Collect the distinct labels from the fresh segments.
        let labels: Vec<String> = {
            let mut seen = std::collections::HashSet::new();
            segments
                .iter()
                .filter_map(|s| s.speaker_id.clone())
                .filter(|l| seen.insert(l.clone()))
                .collect()
        };

        if labels.is_empty() {
            return Ok(Default::default());
        }

        // Load the gallery filtered to the active model. If no enrolled speakers,
        // there is nothing to match against.
        let gallery = store.all(model_id).await?;
        if gallery.is_empty() {
            return Ok(Default::default());
        }

        // Resolve the embedding model path; skip if not locally available.
        let registry = Arc::clone(&self.model_registry);
        let emb_id = minutist_common::ModelId::from(
            minutist_common::model_for_purpose(minutist_common::ModelPurpose::DiarizeEmbedding)
                .id
                .0
                .as_str(),
        );
        let emb_dir_opt = {
            use minutist_common::ModelStatusState;
            registry
                .list_models()
                .into_iter()
                .find(|s| s.id == emb_id)
                .and_then(|s| match s.status {
                    ModelStatusState::Available { local_dir } => Some(local_dir),
                    _ => None,
                })
        };
        let emb_dir = match emb_dir_opt {
            Some(d) => d,
            None => {
                tracing::debug!(
                    target: "orchestrator",
                    meeting_id = %meeting_id.0,
                    "compute_voiceprint_matches: embedding model not available; skipping"
                );
                return Ok(Default::default());
            }
        };

        let meeting_dir_owned = meeting_dir.to_path_buf();
        let segments_owned = segments.to_vec();
        let model_id_str = model_id.to_string();

        // Extract a centroid for every label on spawn_blocking.
        let query_clusters: Vec<QueryCluster> =
            tokio::task::spawn_blocking(move || -> AppResult<Vec<QueryCluster>> {
                let emb_onnx = runner::diarizer_weights(
                    registry.model_entry(&emb_id)?,
                    std::path::Path::new(&emb_dir),
                )?;
                let extractor = diarizer::VoiceprintExtractor::open(&emb_onnx)?;
                let pcm = persistence::read_audio_pcm(&meeting_dir_owned)?.pcm;
                // ONE pause scan for the whole meeting (B2), shared across every label.
                let regions = runner::pause_excluding_segments(&pcm);

                let mut clusters = Vec::new();

                for label in &labels {
                    // §2.3.1 word-level selection: abstain (skip the label) when no
                    // clip of at least 1.0 s survives, so a label whose words are
                    // all untimed, shared or near another speaker never reaches the
                    // encoder.
                    let windows =
                        voiceprint_windows_for_label(&pcm, &regions, &segments_owned, label);

                    if windows.is_empty() {
                        tracing::debug!(
                            target: "orchestrator",
                            label = %label,
                            "compute_voiceprint_matches: no eligible word clips for label, skipping"
                        );
                        continue;
                    }

                    match centroid_from_windows(&extractor, &windows, 16_000) {
                        Ok((centroid, window_count)) => clusters.push(QueryCluster {
                            label: label.clone(),
                            centroid: centroid.vector,
                            window_count,
                        }),
                        Err(e) => {
                            tracing::warn!(
                                target: "orchestrator",
                                label = %label,
                                error = %e,
                                "compute_voiceprint_matches: centroid extraction failed for label"
                            );
                        }
                    }
                }

                let _ = model_id_str; // silence dead-code warning — used in the outer scope
                Ok(clusters)
            })
            .await
            .map_err(|e| AppError::Internal {
                context: format!("voiceprint match extraction join failed: {e}"),
            })??;

        if query_clusters.is_empty() {
            return Ok(Default::default());
        }

        // Run the global greedy assignment.
        let assignments = assign_identities(&query_clusters, &gallery);

        let mut accepted: std::collections::BTreeMap<String, String> = Default::default();
        let mut uncertain_out: Vec<minutist_common::VoiceprintSuggestion> = Vec::new();

        // Label -> (centroid, window_count) for refining auto-accepted matches.
        let by_label: std::collections::HashMap<&str, (&[f32], u64)> = query_clusters
            .iter()
            .map(|q| (q.label.as_str(), (q.centroid.as_slice(), q.window_count)))
            .collect();

        for m in assignments {
            match m.band {
                MatchBand::Accept => {
                    // Refinement-on-confirm (§2.9.3 trigger b): an Accept-band match
                    // has cleared T_accept *and* the assignment margin, so fold this
                    // meeting's centroid into the matched identity to strengthen it.
                    // refine is idempotent per (identity, meeting), so re-running on a
                    // later reprocess replaces rather than double-counts. Best-effort:
                    // a refine failure must not block applying the name.
                    if let Some((centroid, window_count)) = by_label.get(m.query_label.as_str()) {
                        if let Err(e) = store
                            .refine(
                                m.identity_id,
                                centroid,
                                *window_count,
                                model_id,
                                meeting_id,
                                &m.query_label,
                            )
                            .await
                        {
                            tracing::warn!(
                                target: "orchestrator",
                                meeting_id = %meeting_id.0,
                                identity_id = %m.identity_id.0,
                                error = %e,
                                "auto-accept refinement failed (best-effort; name still applied)"
                            );
                        }
                    }
                    accepted.insert(m.query_label, m.display_name);
                }
                MatchBand::Uncertain => {
                    uncertain_out.push(minutist_common::VoiceprintSuggestion {
                        label: m.query_label,
                        display_name: m.display_name,
                        identity_id: m.identity_id,
                        model_id: model_id.to_string(),
                        similarity: m.similarity,
                    });
                }
                MatchBand::Reject => {} // nothing to do
            }
        }

        if !accepted.is_empty() {
            tracing::info!(
                target: "orchestrator",
                meeting_id = %meeting_id.0,
                accepted_count = accepted.len(),
                uncertain_count = uncertain_out.len(),
                "voiceprint matching applied accepted names"
            );
        }

        Ok((accepted, uncertain_out))
    }

    /// Restore speaker names from the pre-reprocess snapshot after a fresh diarize
    /// has re-lettered the clusters (§2.6 clear-then-restore-matched).
    ///
    /// Attempts two matching strategies for each fresh label, in order:
    /// 1. **Centroid matching** (requires the embedding model): extracts centroids
    ///    for both the fresh clusters and the old named labels from the same meeting,
    ///    then runs `assign_identities` to find accept-band matches.
    /// 2. **Timeline coherence fallback**: computes Jaccard temporal overlap between
    ///    each fresh label's total speech span and each old label's total speech
    ///    span. If the overlap clears [`TIMELINE_JACCARD_THRESHOLD`], the name is
    ///    restored — this makes the re-map testable without a real embedding model
    ///    and guards against mis-transfer when segment boundaries shift across
    ///    reprocess runs.
    ///
    /// Only accept-band centroid matches or timeline-coherent pairs produce a
    /// name transfer. Ambiguous pairs (two old labels with equal best overlap for
    /// the same fresh label, or `< TIMELINE_JACCARD_THRESHOLD`) are skipped —
    /// the fresh label stays unlabelled. This is **clear-then-restore-matched**,
    /// not blanket retention.
    ///
    /// Best-effort: any failure (read, extractor, write) is logged but does not
    /// propagate — the meeting is left with cleared names, not errored.
    async fn apply_ephemeral_remap(
        &self,
        meeting_id: MeetingId,
        meeting_dir: &std::path::Path,
        old_names: std::collections::BTreeMap<String, String>,
        old_segments: Vec<Segment>,
        new_segments: &[Segment],
    ) {
        // Collect the distinct fresh labels.
        let new_labels: Vec<String> = {
            let mut seen = std::collections::HashSet::new();
            new_segments
                .iter()
                .filter_map(|s| s.speaker_id.clone())
                .filter(|l| seen.insert(l.clone()))
                .collect()
        };
        if new_labels.is_empty() || old_names.is_empty() {
            return;
        }

        // --- Strategy 1: centroid matching (requires embedding model) ----------
        let centroid_matches: std::collections::BTreeMap<String, String> = self
            .ephemeral_centroid_match(
                meeting_id,
                meeting_dir,
                &old_names,
                &old_segments,
                new_segments,
            )
            .await
            .unwrap_or_default();

        // --- Strategy 2: timeline coherence fallback ---------------------------
        // For any fresh label not already covered by centroid matching, check
        // whether its total speech span overlaps an old label's span clearly enough
        // (Jaccard >= TIMELINE_JACCARD_THRESHOLD) to accept the name transfer.
        let mut restored: std::collections::BTreeMap<String, String> = centroid_matches;

        for new_label in &new_labels {
            if restored.contains_key(new_label.as_str()) {
                continue; // already matched by centroid
            }
            let new_span_ms = total_speech_ms(new_segments, new_label);
            if new_span_ms == 0 {
                continue;
            }
            let mut best: Option<(&str, f64)> = None;
            for (old_label, name) in &old_names {
                let old_span_ms = total_speech_ms(&old_segments, old_label);
                let jaccard = timeline_jaccard(new_segments, new_label, &old_segments, old_label);
                if old_span_ms == 0 || jaccard < TIMELINE_JACCARD_THRESHOLD {
                    continue;
                }
                match best {
                    None => best = Some((name.as_str(), jaccard)),
                    Some((_, prev_j)) => {
                        if (jaccard - prev_j).abs() < 1e-9 {
                            // Tie: two old labels overlap equally — ambiguous, skip.
                            best = None;
                            break;
                        } else if jaccard > prev_j {
                            best = Some((name.as_str(), jaccard));
                        }
                    }
                }
            }
            if let Some((name, jaccard)) = best {
                tracing::debug!(
                    target: "orchestrator",
                    meeting_id = %meeting_id.0,
                    new_label = %new_label,
                    name = %name,
                    jaccard,
                    "ephemeral re-map: timeline-coherence accepted"
                );
                restored.insert(new_label.clone(), name.to_string());
            }
        }

        if restored.is_empty() {
            tracing::debug!(
                target: "orchestrator",
                meeting_id = %meeting_id.0,
                "ephemeral re-map: no names restored"
            );
            return;
        }

        // Write the restored names back into metadata.json (on top of the cleared map).
        let root = self.persistence_root.clone();
        let names_copy = restored.clone();
        let write_result = tokio::task::spawn_blocking(move || -> AppResult<()> {
            // Guarded RMW (issue 0025): serialises with the lifecycle subscriber.
            // speaker_names was cleared by finalise_diarization; restore matched ones.
            persistence::meeting_ops::update_metadata(&root, meeting_id, |meta| {
                for (label, name) in &names_copy {
                    meta.speaker_names.insert(label.clone(), name.clone());
                }
            })
        })
        .await;

        match write_result {
            Ok(Ok(())) => {
                tracing::info!(
                    target: "orchestrator",
                    meeting_id = %meeting_id.0,
                    restored_count = restored.len(),
                    "ephemeral re-map: restored names after reprocess"
                );
            }
            Ok(Err(e)) => {
                tracing::warn!(
                    target: "orchestrator",
                    meeting_id = %meeting_id.0,
                    error = %e,
                    "ephemeral re-map: metadata write failed"
                );
            }
            Err(e) => {
                tracing::warn!(
                    target: "orchestrator",
                    meeting_id = %meeting_id.0,
                    error = %e,
                    "ephemeral re-map: metadata write join failed"
                );
            }
        }
    }

    /// Attempt centroid-based name matching between fresh clusters and old named
    /// labels from the same meeting (§2.6 strategy 1).
    ///
    /// Extracts a centroid for each old named label (from the pre-reprocess
    /// transcript + audio) and for each fresh label (from the post-diarize
    /// transcript + the same audio), then runs `assign_identities` treating the
    /// old named centroids as the "gallery". Returns accept-band matches only.
    ///
    /// Returns an empty map — not an error — when the embedding model is absent
    /// or when either side has no extractable centroids.
    async fn ephemeral_centroid_match(
        &self,
        meeting_id: MeetingId,
        meeting_dir: &std::path::Path,
        old_names: &std::collections::BTreeMap<String, String>,
        old_segments: &[Segment],
        new_segments: &[Segment],
    ) -> AppResult<std::collections::BTreeMap<String, String>> {
        use crate::matcher::{assign_identities, MatchBand, QueryCluster};
        use persistence::StoredVoiceprint;

        // Resolve the embedding model path; skip gracefully if absent.
        let registry = Arc::clone(&self.model_registry);
        let emb_id = minutist_common::ModelId::from(
            minutist_common::model_for_purpose(minutist_common::ModelPurpose::DiarizeEmbedding)
                .id
                .0
                .as_str(),
        );
        let emb_dir_opt = {
            use minutist_common::ModelStatusState;
            registry
                .list_models()
                .into_iter()
                .find(|s| s.id == emb_id)
                .and_then(|s| match s.status {
                    ModelStatusState::Available { local_dir } => Some(local_dir),
                    _ => None,
                })
        };
        let emb_dir = match emb_dir_opt {
            Some(d) => d,
            None => {
                tracing::debug!(
                    target: "orchestrator",
                    meeting_id = %meeting_id.0,
                    "ephemeral_centroid_match: embedding model not available; skipping"
                );
                return Ok(Default::default());
            }
        };

        let meeting_dir_owned = meeting_dir.to_path_buf();
        let old_names_owned = old_names.clone();
        let old_segments_owned = old_segments.to_vec();
        let new_segments_owned = new_segments.to_vec();

        let result = tokio::task::spawn_blocking(move || -> AppResult<std::collections::BTreeMap<String, String>> {
            use minutist_common::VoiceprintIdentityId;

            let emb_onnx = runner::diarizer_weights(registry.model_entry(&emb_id)?, std::path::Path::new(&emb_dir))?;
            let extractor = diarizer::VoiceprintExtractor::open(&emb_onnx)?;
            let pcm = persistence::read_audio_pcm(&meeting_dir_owned)?.pcm;
            // ONE pause scan for the whole meeting (B2), shared across both loops
            // below (old labels, then fresh labels).
            let regions = runner::pause_excluding_segments(&pcm);

            // Build an ephemeral gallery from the old named labels.
            // Each old label becomes a `StoredVoiceprint` (with a placeholder
            // `VoiceprintIdentityId`) so `assign_identities` can score them.
            let mut gallery: Vec<StoredVoiceprint> = Vec::new();
            // Map from ephemeral identity id back to the display name.
            let mut id_to_name: std::collections::HashMap<VoiceprintIdentityId, String> = Default::default();

            for (old_label, name) in &old_names_owned {
                // §2.3.1 word-level selection. An old label whose words are all
                // untimed, shared or near another speaker yields no clip, so it
                // contributes no ephemeral gallery entry and its name is simply
                // not transferable by centroid matching; the timeline-coherence
                // fallback in `apply_ephemeral_remap` still runs over every old
                // name, so the manual name is never cleared by this abstention.
                let windows =
                    voiceprint_windows_for_label(&pcm, &regions, &old_segments_owned, old_label);
                if windows.is_empty() {
                    continue;
                }
                match centroid_from_windows(&extractor, &windows, 16_000) {
                    Ok((vp, window_count)) => {
                        let eph_id = VoiceprintIdentityId::new();
                        let dim = vp.vector.len();
                        id_to_name.insert(eph_id, name.clone());
                        gallery.push(StoredVoiceprint {
                            identity_id: eph_id,
                            centroid_id: minutist_common::VoiceprintCentroidId::new(),
                            display_name: name.clone(),
                            embedding: vp.vector,
                            dim,
                            sample_count: window_count,
                            model_id: minutist_common::model_for_purpose(minutist_common::ModelPurpose::DiarizeEmbedding).id.0.as_str().to_string(),
                            condition_label: None,
                        });
                    }
                    Err(e) => {
                        tracing::debug!(
                            target: "orchestrator",
                            old_label = %old_label,
                            error = %e,
                            "ephemeral_centroid_match: centroid extraction failed for old label"
                        );
                    }
                }
            }

            if gallery.is_empty() {
                return Ok(Default::default());
            }

            // Extract centroids for fresh labels.
            let mut queries: Vec<QueryCluster> = Vec::new();
            for label in new_segments_owned.iter().filter_map(|s| s.speaker_id.as_ref()).collect::<std::collections::HashSet<_>>() {
                // §2.3.1 word-level selection: a fresh label with no eligible
                // clip abstains and stays unlabelled.
                let windows =
                    voiceprint_windows_for_label(&pcm, &regions, &new_segments_owned, label);
                if windows.is_empty() {
                    continue;
                }
                match centroid_from_windows(&extractor, &windows, 16_000) {
                    Ok((vp, window_count)) => queries.push(QueryCluster {
                        label: label.clone(),
                        centroid: vp.vector,
                        window_count,
                    }),
                    Err(e) => {
                        tracing::debug!(
                            target: "orchestrator",
                            label = %label,
                            error = %e,
                            "ephemeral_centroid_match: centroid extraction failed for fresh label"
                        );
                    }
                }
            }

            if queries.is_empty() {
                return Ok(Default::default());
            }

            let assignments = assign_identities(&queries, &gallery);
            let mut result: std::collections::BTreeMap<String, String> = Default::default();
            for m in assignments {
                if m.band == MatchBand::Accept {
                    if let Some(name) = id_to_name.get(&m.identity_id) {
                        result.insert(m.query_label, name.clone());
                    }
                }
            }
            Ok(result)
        })
        .await
        .map_err(|e| AppError::Internal {
            context: format!("ephemeral_centroid_match spawn_blocking join failed: {e}"),
        })?;

        result
    }

    /// Enumerate available audio-input devices.
    ///
    /// Thin wrapper over `audio_capture::AudioCaptureManager::list_devices()`
    /// so that the IPC layer does not need a direct `audio-capture`
    /// dependency. Runs on `spawn_blocking` because cpal's device
    /// enumeration is FFI-bound (especially on Linux/PulseAudio cold-start).
    pub async fn list_devices(&self) -> AppResult<Vec<minutist_common::AudioDevice>> {
        tokio::task::spawn_blocking(audio_capture::AudioCaptureManager::list_devices)
            .await
            .map_err(|join_err| AppError::Internal {
                context: format!("list_devices spawn_blocking join: {join_err}"),
            })?
    }

    /// Subscribe to `AppEvent` broadcasts.
    ///
    /// Emitted events include `StateChanged` on every transition and
    /// `AudioMeter` frames at ~30 Hz while recording.
    ///
    /// If the receiver falls behind (> 256 events), tokio will skip frames and
    /// return `RecvError::Lagged`. Callers should handle this with a
    /// `tracing::warn!` and continue consuming.
    pub fn subscribe_events(&self) -> broadcast::Receiver<AppEvent> {
        let rx = self.event_tx.subscribe();
        tracing::debug!(
            target: "orchestrator",
            "new AppEvent subscriber (broadcast capacity 256)"
        );
        rx
    }

    // ------------------------------------------------------------------
    // Private helpers
    // ------------------------------------------------------------------

    /// Build the live [`OnlineDiarizer`] for a record session (Phase B),
    /// best-effort.
    ///
    /// Returns `None` immediately (no `spawn_blocking`) when `enabled` is false
    /// — the `diarization_enabled` setting gates entry, so the heavy model load
    /// only runs when a real load is warranted. When enabled, the
    /// local-only/no-download `runner::build_online_diarizer` resolver +
    /// `OnlineDiarizer::open` run inside `spawn_blocking` (the `EmbeddingExtractor`
    /// load is heavy) so the async runtime is never stalled at record start,
    /// mirroring the on-stop diarizer build. Any failure (model absent, locate
    /// fail, open fail, join fail) degrades to `None` → no live label; recording
    /// proceeds identically.
    async fn build_live_diarizer(&self, enabled: bool) -> Option<Arc<OnlineDiarizer>> {
        if !enabled {
            tracing::debug!(
                target: "orchestrator",
                "live diarization disabled (diarization_enabled = false); skipping"
            );
            return None;
        }

        let registry = Arc::clone(&self.model_registry);
        match tokio::task::spawn_blocking(move || runner::build_online_diarizer(&registry)).await {
            Ok(opt) => opt,
            Err(join_err) => {
                tracing::warn!(
                    target: "orchestrator",
                    "live diarizer build join failed: {join_err}; skipping (recording unaffected)"
                );
                None
            }
        }
    }

    fn emit(&self, event: AppEvent) {
        match self.event_tx.send(event) {
            Ok(n) => {
                tracing::trace!(target: "orchestrator", receivers = n, "AppEvent broadcast");
            }
            Err(_) => {
                tracing::trace!(target: "orchestrator", "AppEvent dropped (no subscribers)");
            }
        }
    }
}

/// Slice the decoded `pcm` to the requested pause-EXCLUDING window, run the
/// `backend` over the slice, and re-map the chunk-relative timestamps back onto
/// the meeting timeline (Phase 9 — the body of
/// [`Orchestrator::transcribe_pcm_window`], factored out so the test seam can
/// drive it with a stub backend).
///
/// The pause-clock mapping (and its clamp-at-pause decision) lives in
/// [`runner::pcm_window_for_excluding_range`]. The backend stamps each returned
/// segment at the start of the chunk it is handed (`AudioChunk::start_ms`, with
/// word offsets absolutized from it), so we set the chunk's `start_ms` to the
/// requested `start_ms` and the returned segments land on the meeting timeline
/// directly.
fn transcribe_pcm_window_blocking(
    pcm: &[f32],
    backend: &mut dyn minutist_common::AsrBackend,
    start_ms: u64,
    end_ms: u64,
) -> AppResult<Vec<Segment>> {
    let range = runner::pcm_window_for_excluding_range(pcm, start_ms, end_ms).ok_or_else(|| {
        AppError::InvalidInput {
            context: format!(
                "relisten window [{start_ms}, {end_ms}) ms is outside the recorded audio"
            ),
        }
    })?;

    // The clamp may shorten the window (a window straddling a pause stops at the
    // kept-region boundary); the chunk's `end_ms` reflects the actual slice.
    let slice_len_ms = (range.len() as u64 * 1000) / 16_000;
    let chunk = minutist_common::AudioChunk {
        samples: pcm[range].to_vec(),
        sample_rate: 16_000,
        start_ms,
        end_ms: start_ms + slice_len_ms,
    };

    backend.transcribe_chunk(&chunk)
}

/// Length-relative timeout budget for a diarize-only pass (no re-ASR split).
///
/// The offline sherpa `compute` is a single uninterruptible FFI call with no
/// progress callback, so a true per-progress watchdog isn't available at that
/// boundary; instead we bound it by wall-clock relative to the recording
/// length: ≈1× real-time, floored at `FLOOR_SECS` (so short meetings still get
/// a sane minimum) and capped at `CAP_SECS`. A normal diarization runs well
/// under real-time, so this only fires on a pathologically slow or wedged pass.
///
/// The production re-diarize pass now also re-ASRs split sub-clips (#0015 phase
/// 4), so it budgets with [`retranscribe_timeout`] (ASR is the slow part) rather
/// than this diarize-only curve. This curve is retained as the documented
/// diarize-compute baseline its `timeout_helpers_clamp_to_documented_bounds`
/// test guards.
#[cfg_attr(not(test), allow(dead_code))]
fn diarize_timeout(recording_duration_ms: u64) -> Duration {
    const FLOOR_SECS: u64 = 120; // 2 min
    const CAP_SECS: u64 = 600; // 10 min
    let secs = (recording_duration_ms / 1000).clamp(FLOOR_SECS, CAP_SECS);
    Duration::from_secs(secs)
}

/// Length-relative timeout budget for an offline re-transcribe.
///
/// Like [`diarize_timeout`] but sized for ASR, which re-runs the model over the
/// full audio and is slower than diarization: ~3x real-time, floored at 5 min,
/// capped at 6 hours. Deliberately generous so a legitimate long re-transcribe
/// is not cut short; the bound exists so a wedged ASR run cannot hold the
/// offline claim (and block the next recording) *forever*, not so it can only
/// run for as long as a short meeting needs. A flat 30-minute cap (the
/// original value) is well under 3x real-time for anything past ~10 minutes of
/// audio, so on modest hardware (e.g. an integrated GPU) it guaranteed a
/// permanent timeout — not a rare "wedged" case, but every sufficiently long
/// recording, forever (`election`'s F4a releases the claim for immediate
/// retry on any failure, so this repeats indefinitely rather than giving up).
/// Confirmed live: a 7151454 ms (~119 min) recording retried every ~30-45 min
/// for 2.5+ hours before this was raised.
///
/// `None` (duration unknown, e.g. a meeting whose authoritative metadata
/// hasn't synced in yet — see [`recording_duration_for_budget`]) sizes to the
/// cap, not the floor: an unknown duration must not be assumed to be the
/// shortest possible one, which would guarantee a timeout on any real
/// recording long enough to need it. The tradeoff: `claim_offline`'s single
/// global slot means this also grants the full cap to a genuinely tiny or
/// corrupt recording whose duration reads as unknown for an unrelated reason
/// (e.g. a crash-recovered meeting with no transcript segments to derive a
/// duration from) — accepted because that case is rare and fails fast rather
/// than hangs, while an unbounded starvation loop on a real long recording is
/// neither rare nor self-limiting.
fn retranscribe_timeout(recording_duration_ms: Option<u64>) -> Duration {
    const FLOOR_SECS: u64 = 300; // 5 min
    const CAP_SECS: u64 = 21_600; // 6 hours
    let Some(recording_duration_ms) = recording_duration_ms else {
        return Duration::from_secs(CAP_SECS);
    };
    let secs = (recording_duration_ms / 1000 * 3).clamp(FLOOR_SECS, CAP_SECS);
    Duration::from_secs(secs)
}

/// Translate a meeting's stored `duration_ms` into the `Option<u64>`
/// [`retranscribe_timeout`] expects: `0` is never a real recording's
/// duration, only [`notes_crdt::MeetingFolder::ensure`]'s placeholder or a
/// crash-recovery synthesis with no transcript segments to derive one from —
/// both mean "unknown," not "zero-length." This translation lives at the call
/// site (not inside `retranscribe_timeout` itself) so the special case is
/// visible in the type signature callers pass through, not a hidden sentinel
/// buried in a shared helper.
fn recording_duration_for_budget(duration_ms: u64) -> Option<u64> {
    (duration_ms != 0).then_some(duration_ms)
}

/// Length-relative timeout budget for a single `relisten_section` window (S2).
///
/// `transcribe_pcm_window` re-runs ASR over a BOUNDED span, not the whole
/// recording, so its budget is relative to the requested window length
/// (`end_ms - start_ms`) rather than the recording duration. Like
/// [`retranscribe_timeout`] it allows ~3x real-time but with a much smaller
/// floor/cap (a re-listen is meant to be a quick spot-check, and — unlike a
/// re-transcribe — it does NOT hold the offline claim, but an MCP/bridged caller
/// could still pin a `spawn_blocking` thread + the second ASR model's memory
/// indefinitely on a wedged decode). On timeout the call returns
/// `AppError::Inference` cleanly; the abandoned `spawn_blocking` thread's result
/// is discarded (tokio cannot cancel it).
fn relisten_timeout(window_ms: u64) -> Duration {
    const FLOOR_SECS: u64 = 60; // 1 min (covers model build + a short window)
    const CAP_SECS: u64 = 300; // 5 min
    let secs = (window_ms / 1000 * 3).clamp(FLOOR_SECS, CAP_SECS);
    Duration::from_secs(secs)
}

/// The #0075 loss-guard predicate for the AUTOMATIC post-stop reprocess.
///
/// `true` when `fresh` carries less than `1 / AUTO_REPROCESS_MIN_TEXT_RATIO`
/// of `live`'s text size (Unicode scalar count — CJK-safe, unlike word
/// counts). An empty/whitespace-only live transcript never trips the guard
/// (nothing substantive to preserve); an empty fresh transcript against a
/// substantive live transcript always trips it.
///
/// Pure + total: no I/O, no claim, no model.
fn auto_reprocess_is_degraded(live: &[Segment], fresh: &[Segment]) -> bool {
    let live_len = transcript_text_len(live);
    if live_len == 0 {
        return false;
    }
    // Multiplication form: exact for every live_len (a division form loses
    // precision for small transcripts — e.g. live_len 3 would make ANY fresh
    // text pass), and saturating so no overflow is possible.
    transcript_text_len(fresh).saturating_mul(AUTO_REPROCESS_MIN_TEXT_RATIO) < live_len
}

/// Total visible text size of a transcript: the count of non-whitespace
/// Unicode scalars across all segment texts. Unicode-aware, so CJK text
/// (no spaces between words) compares meaningfully.
fn transcript_text_len(segments: &[Segment]) -> usize {
    segments
        .iter()
        .map(|s| s.text.chars().filter(|c| !c.is_whitespace()).count())
        .sum()
}

#[cfg(test)]
mod reprocess_loss_guard_tests {
    //! Pure unit tests for the #0075 loss-guard predicate: empty fresh, much
    //! shorter fresh, normal output, CJK text, and the empty-live edge cases.

    use minutist_common::Segment;

    fn segs(texts: &[&str]) -> Vec<Segment> {
        texts
            .iter()
            .enumerate()
            .map(|(i, text)| Segment {
                start_ms: (i as u64) * 1000,
                end_ms: (i as u64) * 1000 + 900,
                text: text.to_string(),
                speaker_id: None,
                confidence: None,
                words: Vec::new(),
                shared_speakers: Vec::new(),
                asr: None,
            })
            .collect()
    }

    /// An EMPTY (or whitespace-only) fresh transcript against a substantive
    /// live transcript is always degraded (#0075's empty-segment case).
    #[test]
    fn empty_fresh_against_substantive_live_is_degraded() {
        let live = segs(&["one two three four five six seven eight"]);
        assert!(super::auto_reprocess_is_degraded(&live, &[]));
        let wordless = segs(&["", "   ", "\t\n"]);
        assert!(super::auto_reprocess_is_degraded(&live, &wordless));
        // A tiny (1–3 scalar) live transcript is still protected: empty fresh
        // (0 * 4 = 0 < live_len) trips the guard.
        for tiny in [segs(&["a"]), segs(&["ab"]), segs(&["abc"])] {
            assert!(super::auto_reprocess_is_degraded(&tiny, &[]));
        }
    }

    /// A MUCH SHORTER fresh transcript trips the guard: `fresh_len * 4 <
    /// live_len` (the guard's saturating-multiply form).
    #[test]
    fn much_shorter_fresh_is_degraded() {
        // 4 × 10-char segments = exactly 40 visible scalars in live.
        let live = segs(&["abcdefghij", "klmnopqrst", "uvwxyzabcd", "efghijklmn"]);
        assert_eq!(super::transcript_text_len(&live), 40);
        // 7 < 40/4 → degraded (7 * 4 = 28 < 40).
        let fresh = segs(&["stop.um"]);
        assert_eq!(super::transcript_text_len(&fresh), 7);
        assert!(super::auto_reprocess_is_degraded(&live, &fresh));
        // Exactly at the boundary (10 * 4 == 40) is NOT degraded.
        let at_boundary = segs(&["abcdefghij"]);
        assert!(!super::auto_reprocess_is_degraded(&live, &at_boundary));
    }

    /// NORMAL output never trips the guard: fresh text comparable to (or
    /// greater than — a genuine repair of dropped live text) the live text.
    #[test]
    fn normal_or_greater_fresh_is_not_degraded() {
        let live = segs(&["the quick brown fox jumps over the lazy dog"]);
        let same = segs(&["the quick brown fox leaps over the lazy dog"]);
        assert!(!super::auto_reprocess_is_degraded(&live, &same));
        // ~2x shorter → not degraded (well above 1/4).
        let half = segs(&["the quick brown fox"]);
        assert!(!super::auto_reprocess_is_degraded(&live, &half));
        // MORE text — the live pass fell behind and the reprocess repaired it.
        let more = segs(&["the quick brown fox jumps over the lazy dog and then sleeps"]);
        assert!(!super::auto_reprocess_is_degraded(&live, &more));
    }

    /// CJK text (no spaces between words) is measured by Unicode scalars, so
    /// a collapsed CJK re-transcription trips the guard just like an English
    /// one (a word-count guard would see one "word" and miss it).
    #[test]
    fn cjk_text_is_measured() {
        // 今天の会議について多くの議題を議論しました。参加者も多かった。 = 31 scalars.
        let live = segs(&["今天の会議について多くの議題を議論しました。参加者も多かった。"]);
        assert_eq!(super::transcript_text_len(&live), 31);
        // 会議終了 = 4 scalars; 4 * 4 = 16 < 31 → degraded.
        let fresh_tiny = segs(&["会議終了"]);
        assert!(super::auto_reprocess_is_degraded(&live, &fresh_tiny));
        // Comparable CJK output (22 scalars; 22 * 4 = 88 >= 31) → not degraded.
        let fresh_ok = segs(&["本日、会議について多くの議題を議論しました。"]);
        assert!(!super::auto_reprocess_is_degraded(&live, &fresh_ok));
    }

    /// An EMPTY live transcript never trips the guard: there is no substantive
    /// live text to preserve, so the fresh transcript always wins.
    #[test]
    fn empty_live_never_trips_the_guard() {
        let fresh = segs(&["recovered text after the live pass produced nothing"]);
        assert!(!super::auto_reprocess_is_degraded(&[], &fresh));
        assert!(!super::auto_reprocess_is_degraded(&[], &[]));
    }

    /// Whitespace-only live text counts as no substantive text.
    #[test]
    fn whitespace_only_live_never_trips_the_guard() {
        let live = segs(&["   ", "\t"]);
        assert!(!super::auto_reprocess_is_degraded(&live, &[]));
    }
}

/// The `ModelDescriptor` recorded in `metadata.json` after a diarization pass.
///
/// Identifies the bundled segmentation model (the diarizer is a two-model
/// pipeline; the segmentation model is the diarizer's primary identity for the
/// `MeetingMeta.diarizer` field). The `version` mirrors the manifest id.
fn diarizer_descriptor() -> ModelDescriptor {
    ModelDescriptor {
        name: minutist_common::model_for_purpose(
            minutist_common::ModelPurpose::DiarizeSegmentation,
        )
        .id
        .0
        .as_str()
        .to_string(),
        quantisation: None,
        version: minutist_common::model_for_purpose(
            minutist_common::ModelPurpose::DiarizeSegmentation,
        )
        .id
        .0
        .as_str()
        .to_string(),
    }
}

/// The ASR `ModelDescriptor` for a transcript, derived from the per-segment
/// `Segment.asr` provenance the ASR run stamped.
///
/// `Some` only when every segment carries provenance naming the same bundled
/// manifest model. Mixed model ids, any unstamped segment, an empty transcript,
/// or an id absent from the bundled catalogue yield `None`; the caller then
/// clears any prior stamp. `name` is the manifest id; `version` is the SHA-256
/// of the model's weights file as declared in the manifest. No quantisation is
/// recorded.
pub(crate) fn transcript_asr_model(segments: &[Segment]) -> Option<ModelDescriptor> {
    let mut stamps = segments
        .iter()
        .map(|segment| segment.asr.as_ref().map(|asr| asr.model_id.as_str()));
    let first = stamps.next()??;
    if !stamps.all(|stamp| stamp == Some(first)) {
        return None;
    }
    let entry = minutist_common::bundled_model(&ModelId::from(first)).ok()?;
    let weights = entry.runtime.as_ref()?.weights.as_str();
    let file = entry.files.iter().find(|file| file.filename == weights)?;
    Some(ModelDescriptor {
        name: entry.id.0.clone(),
        quantisation: None,
        version: file.sha256.clone(),
    })
}

/// Field-wise equality for an optional [`ModelDescriptor`] (the type has no `PartialEq`).
fn same_descriptor(a: Option<&ModelDescriptor>, b: Option<&ModelDescriptor>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            a.name == b.name && a.quantisation == b.quantisation && a.version == b.version
        }
        _ => false,
    }
}

/// Load the voiceprint gallery for the §2.5 prune-veto pass.
///
/// Calls `VoiceprintStore::all(model_id)` and returns the result as a plain Vec
/// so the spawn_blocking thread can own it without a DB handle. Returns an empty
/// Vec when the store is `None` (enrolment not enabled or store not open) or on
/// any read error (best-effort — a gallery read failure degrades to no-veto, not
/// a hard error).
async fn load_voiceprint_gallery(
    store: Option<&persistence::VoiceprintStore>,
    meeting_id: MeetingId,
) -> Vec<persistence::StoredVoiceprint> {
    let Some(store) = store else {
        return Vec::new();
    };
    match store
        .all(
            minutist_common::model_for_purpose(minutist_common::ModelPurpose::DiarizeEmbedding)
                .id
                .0
                .as_str(),
        )
        .await
    {
        Ok(gallery) => gallery,
        Err(e) => {
            tracing::warn!(
                target: "orchestrator",
                meeting_id = %meeting_id.0,
                error = %e,
                "prune-veto: gallery load failed (best-effort); skipping veto pass"
            );
            Vec::new()
        }
    }
}

// ---------------------------------------------------------------------------
// Test-construction seam
//
// Every test-only entry point into `Orchestrator` lives in this one
// `impl` block, under this one `cfg` gate, so there is exactly one place
// that grants tests access not available in production: starting from
// pre-built streams instead of a real capture device, swapping in a stub
// `AsrBackend`, or reaching into diarization/retranscription/settings
// internals directly. None of it compiles into a release binary.
// ---------------------------------------------------------------------------

#[cfg(any(test, feature = "test-source"))]
impl Orchestrator {
    /// Test-only constructor that accepts pre-built `AudioStreams` instead of
    /// opening a real capture device.
    ///
    /// The caller provides streams (e.g. from `DummyAudioSource::generate_streams`);
    /// the orchestrator opens a `MeetingWriter` and spawns the runner directly.
    ///
    /// This bypasses `AudioCaptureManager` entirely so tests don't need a
    /// real microphone or cpal.
    pub async fn start_with_streams(
        &self,
        streams: audio_capture::AudioStreams,
    ) -> AppResult<MeetingId> {
        // Scoped exactly as the production `start()` path: the lock is released
        // before the `build_live_diarizer` await below, so it never blocks other
        // async callers for the duration of that (potential) model load.
        let meeting_id = MeetingId::new();
        {
            let mut guard = self.inner.lock().await;
            let started_at_ms = transition_start(&mut guard.state, meeting_id)?;
            let started_at = DateTime::<Utc>::from_timestamp_millis(started_at_ms as i64)
                .unwrap_or_else(Utc::now);
            guard.started_at = Some(started_at);
        }

        let audio_format = AudioFormat {
            codec: "opus".into(),
            sample_rate: 16_000,
            channels: 1,
            bitrate_kbps: Some(32),
        };

        let writer = match MeetingWriter::open(&self.persistence_root, meeting_id, audio_format) {
            Ok(w) => w,
            Err(e) => {
                self.inner.lock().await.state = InternalState::Idle;
                return Err(e);
            }
        };

        let asr_config = self.asr_config();
        // Phase B: build the live diarizer (gated on diarization_enabled +
        // local model availability), exactly as the production `start()` path.
        let online_diarizer = self
            .build_live_diarizer(self.settings.current().diarization_enabled)
            .await;
        // The test-source path uses the lazy worker-init path; prewarm is a
        // production-startup concern, so no prewarmed backend is threaded here.
        let runner_handle = runner::spawn_runner(
            streams,
            writer,
            self.event_tx.clone(),
            Arc::clone(&self.model_registry),
            meeting_id,
            asr_config,
            online_diarizer,
            None,
        );

        let new_state = {
            let mut guard = self.inner.lock().await;
            guard.runner = Some(runner_handle);
            // No AudioCaptureManager to store (guard.capture stays None).
            guard.state.as_public()
        };
        self.emit(AppEvent::StateChanged { state: new_state });

        tracing::info!(
            target: "orchestrator",
            meeting_id = %meeting_id.0,
            "recording started (test-source path)"
        );

        Ok(meeting_id)
    }

    /// Test-only constructor that accepts pre-built `AudioStreams` **and** a
    /// pre-built `AsrBackend` stub.
    ///
    /// This allows integration tests to inject a fake ASR backend (returning
    /// canned `Segment`s) without needing a 1 GB model file. The pipeline
    /// wiring (VAD → Accumulator → flush dispatch → worker) runs for real.
    ///
    /// `online_diarizer` lets a test drive the Phase-B live-labelling path with a
    /// real `OnlineDiarizer` (env-gated positive case) or `None` (the always-on
    /// regression guard proving transcription is unchanged when live diarization
    /// is off).
    ///
    /// Available only under the `test-source` feature.
    pub async fn start_with_streams_and_backend(
        &self,
        streams: audio_capture::AudioStreams,
        backend: Box<dyn minutist_common::AsrBackend + Send>,
        online_diarizer: Option<Arc<OnlineDiarizer>>,
    ) -> AppResult<MeetingId> {
        let mut guard = self.inner.lock().await;
        let meeting_id = MeetingId::new();
        let started_at_ms = transition_start(&mut guard.state, meeting_id)?;

        let started_at =
            DateTime::<Utc>::from_timestamp_millis(started_at_ms as i64).unwrap_or_else(Utc::now);
        guard.started_at = Some(started_at);

        let audio_format = AudioFormat {
            codec: "opus".into(),
            sample_rate: 16_000,
            channels: 1,
            bitrate_kbps: Some(32),
        };

        let writer = match MeetingWriter::open(&self.persistence_root, meeting_id, audio_format) {
            Ok(w) => w,
            Err(e) => {
                guard.state = InternalState::Idle;
                return Err(e);
            }
        };

        let runner_handle = runner::spawn_runner_with_backend(
            streams,
            writer,
            self.event_tx.clone(),
            Arc::clone(&self.model_registry),
            meeting_id,
            backend,
            online_diarizer,
        );
        guard.runner = Some(runner_handle);

        let new_state = guard.state.as_public();
        self.emit(AppEvent::StateChanged { state: new_state });

        tracing::info!(
            target: "orchestrator",
            meeting_id = %meeting_id.0,
            "recording started (test-source + stub backend path)"
        );

        Ok(meeting_id)
    }

    /// Offline re-transcribe driven by a caller-supplied [`AsrBackend`] stub,
    /// mirroring [`Self::start_with_streams_and_backend`] for the offline path.
    ///
    /// This is the stub-injectable seam for the offline re-transcribe pipeline:
    /// it decodes the meeting's `audio.opus` to pause-INCLUDING PCM via
    /// `persistence::reader::read_audio_pcm` and drives the **same**
    /// `runner::re_transcribe_buffer` machinery the production
    /// [`Self::re_transcribe`] uses (real Silero VAD + the batched-VAD
    /// accumulator + `transcribe_one_flush`), but with the injected `backend`
    /// instead of a production model backend. It then rewrites `transcript.json`
    /// and refreshes the index row exactly as the production path does
    /// ([`Self::finalise_retranscribe`]).
    ///
    /// This lets a DEFAULT-suite test exercise the whole offline path —
    /// real VAD over a real-speech fixture, `transcript.json` rewrite,
    /// `AppEvent::TranscriptSegment` emission, and index-excerpt refresh —
    /// without a ~1 GB ASR model.
    ///
    /// Honours the same `Idle`-only invariant as the production path.
    ///
    /// Available only under the `test-source` feature.
    pub async fn re_transcribe_with_backend(
        &self,
        index: &MeetingIndex,
        meeting_id: MeetingId,
        backend: Box<dyn minutist_common::AsrBackend + Send>,
    ) -> AppResult<()> {
        // Same atomic claim/release as the production path (TIMELINE-DRIFT #5).
        self.claim_offline(meeting_id).await?;
        let result = self
            .re_transcribe_with_backend_claimed(index, meeting_id, backend)
            .await;
        self.release_offline().await;
        result
    }

    /// The `re_transcribe_with_backend` body, run while the offline claim is
    /// held (so the claim is released on every exit path).
    async fn re_transcribe_with_backend_claimed(
        &self,
        index: &MeetingIndex,
        meeting_id: MeetingId,
        backend: Box<dyn minutist_common::AsrBackend + Send>,
    ) -> AppResult<()> {
        let meeting_dir = self.persistence_root.join(meeting_id.0.to_string());
        let segments = self
            .re_transcribe_segments_with_backend(meeting_id, &meeting_dir, backend)
            .await?;
        self.finalise_retranscribe(index, meeting_id, &meeting_dir, segments)
            .await
    }

    /// Stub-backend mirror of [`Self::re_transcribe_segments`]: decode + VAD +
    /// ASR (via the injected `backend`) → the FRESH segment list, WITHOUT
    /// persisting or finalising. Shared by [`Self::re_transcribe_with_backend`]
    /// and the [`Self::reprocess_with_inputs`] test seam so the model-free
    /// reprocess test drives the SAME re-transcribe → diarize composition the
    /// production [`Self::reprocess`] does.
    async fn re_transcribe_segments_with_backend(
        &self,
        meeting_id: MeetingId,
        meeting_dir: &std::path::Path,
        backend: Box<dyn minutist_common::AsrBackend + Send>,
    ) -> AppResult<Vec<Segment>> {
        let event_tx = self.event_tx.clone();
        let meeting_dir_for_blocking = meeting_dir.to_path_buf();

        tokio::task::spawn_blocking(move || -> AppResult<Vec<Segment>> {
            let pcm = persistence::read_audio_pcm(&meeting_dir_for_blocking)?.pcm;
            let mut backend = backend;
            runner::re_transcribe_buffer(&pcm, backend.as_mut(), &event_tx, meeting_id)
        })
        .await
        .map_err(|e| AppError::Internal {
            context: format!("re_transcribe_with_backend spawn_blocking join failed: {e}"),
        })?
    }

    /// Offline re-diarize driven by caller-supplied turns + re-ASR backend,
    /// mirroring [`Self::re_transcribe_with_backend`] for the diarization path.
    ///
    /// This is the stub-injectable seam for the re-diarize + #0015-phase-4 split
    /// pipeline: it drives the **same** [`Self::rediarize_inner`] →
    /// [`diarize_split_merge`] core the production [`Self::rediarize`] uses
    /// (decode PCM + transcript → `overlay_speakers` → merge → re-ASR split →
    /// re-merge → `transcript.json` rewrite + `metadata.json` `{ speaker_count,
    /// diarizer }` update → index `upsert` → `AppEvent::DiarizationComplete`), but
    /// with caller-supplied `turns` + `config` instead of a real
    /// `SherpaDiarizer::compute_turns`, and a caller-supplied `backend`
    /// (`Some(stub)` to exercise the split, `None` to assert keep-whole). This
    /// lets the DEFAULT test suite cover the whole split with NO sherpa model and
    /// NO Qwen GGUF.
    ///
    /// Honours the same `Idle`-only invariant as the production path.
    ///
    /// Available only under the `test-source` feature.
    pub async fn rediarize_with_split_inputs(
        &self,
        index: &MeetingIndex,
        meeting_id: MeetingId,
        turns: Vec<SpeakerTurn>,
        backend: Option<Box<dyn minutist_common::AsrBackend + Send>>,
        config: diarizer::DiarizerConfig,
    ) -> AppResult<()> {
        // Same atomic claim/release as the production path (TIMELINE-DRIFT #5).
        self.claim_offline(meeting_id).await?;
        let result = self
            .rediarize_inner(
                index,
                meeting_id,
                DiarizationJob::Stub {
                    turns,
                    backend,
                    config,
                },
            )
            .await;
        self.release_offline().await;
        result
    }

    /// Model-free reprocess driven by stub inputs (#0015 phase 5).
    ///
    /// The stub-injectable seam for [`Self::reprocess`]: it takes ONE
    /// `claim_offline`/`release_offline` and drives the SAME re-transcribe →
    /// diarize/split/merge → finalise-once composition [`Self::reprocess_claimed`]
    /// uses, but with stub inputs instead of real models:
    /// - `asr_backend` re-transcribes (via `runner::re_transcribe_buffer`, real
    ///   VAD + accumulator) → the FRESH segment list, which is persisted so the
    ///   diarize step reads it;
    /// - `turns` + `split_backend` + `config` drive the diarize/split via the
    ///   `DiarizationJob::Stub` path, finalising ONCE
    ///   ([`Self::finalise_diarization`] — transcript + `speaker_count` + diarizer
    ///   + `speaker_names` clear) and refreshing the index row.
    ///
    /// `mode` selects the #0075 loss guard exactly as production
    /// ([`ReprocessMode::Automatic`] preserves the live transcript when the
    /// fresh text collapses far below it; [`ReprocessMode::Explicit`] never
    /// consults the ratio), and the returned [`ReprocessOutcome`] tells the
    /// caller which text won.
    ///
    /// No `Idle` window opens between the two sub-steps (a concurrent op is
    /// rejected until the single release), exactly as production. This is the seam
    /// the order + one-claim + names-cleared + loss-guard tests use — no real ASR
    /// model, no sherpa model, no Qwen GGUF.
    ///
    /// Available only under the `test-source` feature.
    pub async fn reprocess_with_inputs(
        &self,
        index: &MeetingIndex,
        meeting_id: MeetingId,
        asr_backend: Box<dyn minutist_common::AsrBackend + Send>,
        turns: Vec<SpeakerTurn>,
        split_backend: Option<Box<dyn minutist_common::AsrBackend + Send>>,
        config: diarizer::DiarizerConfig,
        mode: ReprocessMode,
    ) -> AppResult<ReprocessOutcome> {
        // ONE claim for the whole serial pass, exactly as production `reprocess`.
        self.claim_offline(meeting_id).await?;
        let result = self
            .reprocess_with_inputs_claimed(
                index,
                meeting_id,
                asr_backend,
                turns,
                split_backend,
                config,
                mode,
            )
            .await;
        self.release_offline().await;
        result
    }

    /// The `reprocess_with_inputs` body, run while the SINGLE offline claim is
    /// held — the model-free mirror of [`Self::reprocess_claimed`], including
    /// the #0075 loss guard.
    async fn reprocess_with_inputs_claimed(
        &self,
        index: &MeetingIndex,
        meeting_id: MeetingId,
        asr_backend: Box<dyn minutist_common::AsrBackend + Send>,
        turns: Vec<SpeakerTurn>,
        split_backend: Option<Box<dyn minutist_common::AsrBackend + Send>>,
        config: diarizer::DiarizerConfig,
        mode: ReprocessMode,
    ) -> AppResult<ReprocessOutcome> {
        let meeting_dir = self.persistence_root.join(meeting_id.0.to_string());

        // §2.6 snapshot: capture old speaker_names + transcript BEFORE the
        // re-transcribe overwrites transcript.json. Mirrors `reprocess_claimed`.
        let pre_snapshot = self
            .capture_reprocess_snapshot(meeting_id, &meeting_dir)
            .await;

        // (a) Re-transcribe FIRST via the stub backend (no finalise).
        let segments = self
            .re_transcribe_segments_with_backend(meeting_id, &meeting_dir, asr_backend)
            .await?;

        // ASR provenance of the fresh transcript, stamped into metadata only once
        // the whole reprocess succeeds (see `stamp_asr_model`).
        let asr_model = transcript_asr_model(&segments);

        // (b) #0075 loss guard — AUTOMATIC mode only, mirroring
        // `reprocess_claimed`: read the current (live) transcript (a failed
        // read errors, never swallowed, on this path); when the fresh text
        // collapsed far below it, keep the live text for diarization instead
        // of replacing it. Explicit mode skips the guard.
        let (segments_to_write, outcome) = match mode {
            ReprocessMode::Automatic => {
                let dir = meeting_dir.clone();
                let live =
                    tokio::task::spawn_blocking(move || persistence::read_transcript(&dir))
                        .await
                        .map_err(|e| AppError::Internal {
                            context: format!(
                                "reprocess_with_inputs current-transcript read join failed: {e}"
                            ),
                        })??;
                if auto_reprocess_is_degraded(&live, &segments) {
                    tracing::warn!(
                        target: "orchestrator",
                        meeting_id = %meeting_id.0,
                        live_chars = transcript_text_len(&live),
                        fresh_chars = transcript_text_len(&segments),
                        "auto post-stop reprocess produced drastically less text than the \
                         live transcript (#0075); keeping the live transcript and \
                         re-diarizing it instead of replacing it"
                    );
                    (live, ReprocessOutcome::PreservedLiveText)
                } else {
                    (segments, ReprocessOutcome::Fresh)
                }
            }
            ReprocessMode::Explicit => (segments, ReprocessOutcome::Fresh),
        };

        // (b2) Persist the chosen transcript so the diarize funnel reads it.
        let meeting_dir_for_write = meeting_dir.clone();
        tokio::task::spawn_blocking(move || -> AppResult<()> {
            persistence::write_transcript(&meeting_dir_for_write, &segments_to_write)
        })
        .await
        .map_err(|e| AppError::Internal {
            context: format!("reprocess_with_inputs transcript write join failed: {e}"),
        })??;

        // (c) Diarize/split/merge over the chosen transcript, finalise ONCE.
        // Stub path (test-only): no gallery for the veto pass.
        self.rediarize_inner_with_snapshot_and_gallery(
            index,
            meeting_id,
            DiarizationJob::Stub {
                turns,
                backend: split_backend,
                config,
            },
            pre_snapshot,
            Vec::new(),
        )
        .await?;

        // (d) Stamp the ASR provenance ONLY when the fresh transcript won
        // (#0075) — a preserved-live-text pass keeps the live text's existing
        // provenance.
        if outcome == ReprocessOutcome::Fresh {
            self.stamp_asr_model(meeting_id, asr_model).await?;
        }
        Ok(outcome)
    }

    /// Borrow the orchestrator's `SettingsHandle` so a test can flip a setting
    /// (e.g. `diarization_enabled`) on the same handle `stop()` reads.
    ///
    /// `test_orchestrator` builds the handle internally; this accessor lets the
    /// W3 on-stop test enable diarization without a parallel handle.
    /// Available only under the `test-source` feature (or in `#[cfg(test)]`).
    pub fn settings_handle_for_test(&self) -> &SettingsHandle {
        &self.settings
    }

    /// `transcribe_pcm_window` driven by a caller-supplied [`AsrBackend`] stub,
    /// mirroring [`Self::re_transcribe_with_backend`] for the relisten path.
    ///
    /// Decodes the meeting's `audio.opus` to pause-INCLUDING PCM, applies the
    /// SAME pause-clock window mapping ([`runner::pcm_window_for_excluding_range`])
    /// the production path uses, and runs the injected `backend` over the slice —
    /// without a ~1 GB ASR model. Read-only (no claim, no transcript rewrite),
    /// exactly like the production method.
    ///
    /// Available only under the `test-source` feature.
    pub async fn transcribe_pcm_window_with_backend(
        &self,
        meeting_id: MeetingId,
        start_ms: u64,
        end_ms: u64,
        backend: Box<dyn minutist_common::AsrBackend + Send>,
    ) -> AppResult<Vec<Segment>> {
        if end_ms <= start_ms {
            return Err(AppError::InvalidInput {
                context: format!(
                    "relisten window end_ms ({end_ms}) must exceed start_ms ({start_ms})"
                ),
            });
        }
        let meeting_dir = self.persistence_root.join(meeting_id.0.to_string());
        tokio::task::spawn_blocking(move || -> AppResult<Vec<Segment>> {
            let pcm = persistence::read_audio_pcm(&meeting_dir)?.pcm;
            let mut backend = backend;
            transcribe_pcm_window_blocking(&pcm, backend.as_mut(), start_ms, end_ms)
        })
        .await
        .map_err(|e| AppError::Internal {
            context: format!("transcribe_pcm_window_with_backend spawn_blocking join failed: {e}"),
        })?
    }
}

#[cfg(test)]
mod asr_model_stamp_tests {
    use super::transcript_asr_model;
    use minutist_common::{model_for_purpose, AsrProvenance, ModelPurpose, Segment};

    fn segment(model_id: Option<&str>) -> Segment {
        Segment {
            start_ms: 0,
            end_ms: 1_000,
            text: "hello".into(),
            speaker_id: None,
            confidence: None,
            words: Vec::new(),
            shared_speakers: Vec::new(),
            asr: model_id.map(|id| AsrProvenance {
                model_id: id.into(),
                user_language: None,
                routing_language: None,
                requested_language: None,
                detected_language: None,
            }),
        }
    }

    /// The manifest SHA-256 of a bundled model's weights file: the expected `version`.
    fn weights_sha256(purpose: ModelPurpose) -> String {
        let entry = model_for_purpose(purpose);
        let weights = &entry
            .runtime
            .as_ref()
            .expect("ASR model declares runtime")
            .weights;
        entry
            .files
            .iter()
            .find(|file| &file.filename == weights)
            .expect("weights file is listed in files")
            .sha256
            .clone()
    }

    #[test]
    fn single_stamped_model_yields_manifest_descriptor() {
        let id = model_for_purpose(ModelPurpose::ParakeetUltra).id.0.clone();
        let model = transcript_asr_model(&[segment(Some(&id)), segment(Some(&id))])
            .expect("a single stamped model is recorded");
        assert_eq!(model.name, id);
        assert_eq!(model.version, weights_sha256(ModelPurpose::ParakeetUltra));
        assert_ne!(model.version, id);
        assert!(model.quantisation.is_none());
    }

    #[test]
    fn mixed_models_are_omitted() {
        let qwen = model_for_purpose(ModelPurpose::Qwen06b).id.0.clone();
        let parakeet = model_for_purpose(ModelPurpose::ParakeetUltra).id.0.clone();
        assert!(transcript_asr_model(&[segment(Some(&qwen)), segment(Some(&parakeet))]).is_none());
    }

    #[test]
    fn partially_unstamped_transcript_is_omitted() {
        let id = model_for_purpose(ModelPurpose::ParakeetUltra).id.0.clone();
        assert!(transcript_asr_model(&[segment(Some(&id)), segment(None)]).is_none());
    }

    #[test]
    fn empty_or_fully_unstamped_transcript_is_omitted() {
        assert!(transcript_asr_model(&[]).is_none());
        assert!(transcript_asr_model(&[segment(None)]).is_none());
    }

    #[test]
    fn id_absent_from_catalogue_is_omitted() {
        assert!(transcript_asr_model(&[segment(Some("not-a-bundled-model"))]).is_none());
    }
}
