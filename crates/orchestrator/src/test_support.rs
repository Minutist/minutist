//! Test utilities for `orchestrator` tests.
//!
//! Gated behind `#[cfg(any(test, feature = "test-source"))]` so this code
//! never ships in production builds.
//!
//! Provides helpers to build a test `Orchestrator` with a tempdir-backed
//! persistence root, a default `SettingsHandle`, and a minimal `ModelRegistry`
//! backed by an empty manifest (no real models; ASR is skipped during tests).
//!
//! Also provides the `FlushBackpressureHarness` for directly exercising the
//! drop-oldest flush queue path without needing a real VAD model.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use minutist_common::{
    AppError, AppEvent, AppResult, AsrBackend, AsrProvenance, AudioChunk, AudioFormat, MeetingId,
    MeetingMeta, Segment,
};
use model_registry::ModelRegistry;
use persistence::MeetingWriter;
use settings::{JsonFileStore, SettingsHandle};
use tokio::sync::broadcast;

use crate::runner::{dispatch_flush_pub, FlushPayload, FlushQueue};
use crate::Orchestrator;

/// Load the shared real-speech fixture (mono, 16 kHz) as `f32` samples.
///
/// The single loader for `tests/fixtures/librispeech_0.wav`, used across the
/// gated real-audio integration suites (reprocess, transcription, voiceprint
/// enrolment/matching, timeline coherence, ...) so the WAV-reading logic and
/// the mono/16 kHz assertions exist in exactly one place.
pub fn load_fixture_wav() -> Vec<f32> {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/librispeech_0.wav");
    let mut reader = hound::WavReader::open(&fixture)
        .unwrap_or_else(|e| panic!("cannot open {fixture:?}: {e}"));
    let spec = reader.spec();
    assert_eq!(spec.channels, 1, "fixture must be mono");
    assert_eq!(spec.sample_rate, 16_000, "fixture must be 16 kHz");
    reader
        .samples::<i16>()
        .map(|s| s.map(|v| v as f32 / i16::MAX as f32))
        .collect::<Result<_, _>>()
        .expect("reading samples")
}

/// Build a finalised meeting folder under `root` via the production
/// `MeetingWriter`, with `metadata.json` seeded from the given `title` /
/// `seed_names` and `transcript.json` seeded from `segments`.
///
/// The single meeting-fixture builder for the gated real-audio integration
/// suites. Pass `&[]` for `segments` to seed an empty transcript.json (the
/// common case for tests that write their own transcript later), and `&[]`
/// for `seed_names` when the test doesn't need pre-existing speaker names.
pub fn build_meeting(
    root: &Path,
    title: &str,
    samples: &[f32],
    segments: &[Segment],
    seed_names: &[(&str, &str)],
) -> MeetingId {
    let meeting_id = MeetingId::new();
    let format = AudioFormat {
        codec: "opus".into(),
        sample_rate: 16_000,
        channels: 1,
        bitrate_kbps: Some(32),
    };

    let mut writer = MeetingWriter::open(root, meeting_id, format.clone()).expect("open writer");
    writer.push_samples(samples).expect("push samples");

    let mut speaker_names = std::collections::BTreeMap::new();
    for (k, v) in seed_names {
        speaker_names.insert((*k).to_string(), (*v).to_string());
    }

    let meta = MeetingMeta {
        uuid: meeting_id,
        title: title.to_string(),
        started_at: "2026-06-02T09:00:00Z".to_string(),
        ended_at: Some("2026-06-02T09:00:06Z".to_string()),
        duration_ms: (samples.len() as u64 * 1000) / 16_000,
        speaker_count: 0,
        audio_format: format,
        asr_model: None,
        llm_model: None,
        diarizer: None,
        speaker_names,
        notes_format: 0,
        processing: Default::default(),
        collection_id: None,
        recording_started: true,
        deletion: Default::default(),
        pauses: None,
        app_version: "0.0.0".into(),
    };
    let folder = writer.finalise(meta).expect("finalise");

    std::fs::write(
        folder.path().join("transcript.json"),
        serde_json::to_vec_pretty(segments).unwrap(),
    )
    .expect("write transcript.json");

    meeting_id
}

/// Build an `Orchestrator` suitable for unit tests.
///
/// Uses a caller-supplied `persistence_root` so tests can use `tempfile`.
/// The `ModelRegistry` is initialised with an empty manifest and a tempdir
/// cache root — no models are present, so ASR is skipped during test runs.
pub fn test_orchestrator(persistence_root: PathBuf) -> Orchestrator {
    // Create a settings store that has no file (uses defaults).
    let settings_path = persistence_root.join(".test_settings.json");
    let store = JsonFileStore::new(settings_path);
    let handle =
        SettingsHandle::new(store).expect("test SettingsHandle construction should not fail");

    // Build a ModelRegistry with an empty manifest. The empty manifest means
    // list_models() returns [] and ensure() will return ModelNotFound, causing
    // the ASR worker to skip transcription. This is the correct test behaviour:
    // no real model present → no transcript segments → recording still finalises.
    let model_cache = persistence_root.join(".test_model_cache");
    let (event_tx, _) = broadcast::channel::<AppEvent>(256);
    let registry = ModelRegistry::new(model_cache, Vec::new(), event_tx)
        .expect("test ModelRegistry construction should not fail");
    let registry = Arc::new(registry);

    Orchestrator::new(handle, persistence_root, registry)
}

// ---------------------------------------------------------------------------
// Backpressure harness — direct flush queue access for tests
// ---------------------------------------------------------------------------

/// Harness for testing the drop-oldest backpressure behaviour of the flush
/// queue without going through the full VAD pipeline.
///
/// Lets tests push `FlushPayload`s directly and observe `ErrorOccurred` events.
pub struct FlushBackpressureHarness {
    flush_queue: FlushQueue,
    event_tx: broadcast::Sender<AppEvent>,
    meeting_id: MeetingId,
}

impl Default for FlushBackpressureHarness {
    fn default() -> Self {
        Self::new()
    }
}

impl FlushBackpressureHarness {
    /// Create a new harness with a fresh flush queue and event bus.
    pub fn new() -> Self {
        let (event_tx, _) = broadcast::channel::<AppEvent>(256);
        Self {
            flush_queue: FlushQueue::new(),
            event_tx,
            meeting_id: MeetingId::new(),
        }
    }

    /// Subscribe to the event bus to observe `ErrorOccurred` events.
    pub fn subscribe(&self) -> broadcast::Receiver<AppEvent> {
        self.event_tx.subscribe()
    }

    /// Dispatch one flush payload to the queue.
    ///
    /// If the queue is full, drops the oldest pending flush and flags the
    /// transcript incomplete (log-only WARN; the drop is not surfaced as an event).
    pub fn dispatch(&self, start_ms: u64) {
        let payload = FlushPayload {
            samples: vec![0.0f32; 480],
            vad_segments: vec![(start_ms, start_ms + 500)],
            speaker_ids: vec![None],
            meeting_id: self.meeting_id,
        };
        dispatch_flush_pub(&self.flush_queue, payload);
    }

    /// Return the current queue length.
    pub fn queue_len(&self) -> usize {
        self.flush_queue
            .deque
            .lock()
            .expect("mutex poisoned")
            .len()
    }

    /// Return the `start_ms` values of all pending payloads (oldest first).
    pub fn queued_start_ms(&self) -> Vec<u64> {
        self.flush_queue
            .deque
            .lock()
            .expect("mutex poisoned")
            .iter()
            .map(|p| p.vad_segments[0].0)
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Stub AsrBackend for non-gated pipeline tests
// ---------------------------------------------------------------------------

/// A minimal `AsrBackend` stub that returns a single canned `Segment` per call.
///
/// Used by `pipeline_stub_test` to exercise the full orchestrator pipeline
/// (VAD → Accumulator → flush dispatch → ASR worker → TranscriptSegment event
/// + transcript.json) without a real model.
pub struct StubAsrBackend {
    /// Text to include in each returned segment.
    pub canned_text: String,
    /// Optional artificial delay to simulate slow inference (for backpressure tests).
    pub delay_ms: u64,
}

impl StubAsrBackend {
    /// Model id stamped into every segment's `asr` provenance.
    pub const MODEL_ID: &str = "stub-asr";

    /// Create a stub that returns `text` in every segment with no artificial delay.
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            canned_text: text.into(),
            delay_ms: 0,
        }
    }

    /// Create a stub with an artificial per-call delay (for backpressure tests).
    pub fn with_delay(text: impl Into<String>, delay_ms: u64) -> Self {
        Self {
            canned_text: text.into(),
            delay_ms,
        }
    }
}

impl AsrBackend for StubAsrBackend {
    fn transcribe_chunk(&mut self, chunk: &AudioChunk) -> AppResult<Vec<Segment>> {
        if self.delay_ms > 0 {
            std::thread::sleep(std::time::Duration::from_millis(self.delay_ms));
        }
        Ok(vec![Segment {
            start_ms: chunk.start_ms,
            end_ms: chunk.end_ms,
            text: self.canned_text.clone(),
            speaker_id: None,
            confidence: None,
            words: vec![],
            shared_speakers: Vec::new(),
            asr: Some(AsrProvenance {
                model_id: StubAsrBackend::MODEL_ID.into(),
                user_language: None,
                routing_language: None,
                requested_language: None,
                detected_language: None,
            }),
        }])
    }
}

// ---------------------------------------------------------------------------
// Error-returning stub — drives the Err(e) → ErrorOccurred path
// ---------------------------------------------------------------------------

/// An `AsrBackend` stub that always returns `Err(AppError::Inference { .. })`.
///
/// Used to verify that the ASR worker emits `AppEvent::ErrorOccurred` on a
/// backend error and that the pipeline continues (subsequent `Ok` flushes still
/// produce `TranscriptSegment` events).
pub struct FailingAsrBackend {
    /// After `fail_count` failing calls, subsequent calls succeed and return
    /// `ok_text`. Set to `usize::MAX` for an always-failing backend.
    pub fail_count: usize,
    calls: usize,
    pub ok_text: String,
}

impl FailingAsrBackend {
    /// Create a backend that always fails.
    pub fn always_failing() -> Self {
        Self {
            fail_count: usize::MAX,
            calls: 0,
            ok_text: String::new(),
        }
    }

    /// Create a backend that fails for the first `fail_count` calls, then
    /// succeeds with `ok_text`.
    pub fn fail_then_succeed(fail_count: usize, ok_text: impl Into<String>) -> Self {
        Self {
            fail_count,
            calls: 0,
            ok_text: ok_text.into(),
        }
    }
}

impl AsrBackend for FailingAsrBackend {
    fn transcribe_chunk(&mut self, chunk: &AudioChunk) -> AppResult<Vec<Segment>> {
        let call = self.calls;
        self.calls += 1;
        if call < self.fail_count {
            Err(AppError::Inference {
                backend: "stub-failing".into(),
                context: format!("stub error on call {call}"),
            })
        } else {
            Ok(vec![Segment {
                start_ms: chunk.start_ms,
                end_ms: chunk.end_ms,
                text: self.ok_text.clone(),
                speaker_id: None,
                confidence: None,
                words: vec![],
                shared_speakers: Vec::new(),
                asr: None,
            }])
        }
    }
}

// ---------------------------------------------------------------------------
// Panicking stub — drives the catch_unwind path
// ---------------------------------------------------------------------------

/// An `AsrBackend` stub that panics inside `transcribe_chunk`.
///
/// Used to verify that the `catch_unwind` wrapper in the ASR worker catches
/// the panic, emits `AppEvent::ErrorOccurred`, and allows the worker to
/// continue (and `stop()` to return `Ok`).
///
/// After `panic_count` panicking calls, subsequent calls succeed and return
/// `ok_text`. Set `panic_count` to `usize::MAX` for an always-panicking backend.
pub struct PanickingAsrBackend {
    pub panic_count: usize,
    calls: usize,
    pub ok_text: String,
}

impl PanickingAsrBackend {
    /// Create a backend that always panics.
    pub fn always_panicking() -> Self {
        Self {
            panic_count: usize::MAX,
            calls: 0,
            ok_text: String::new(),
        }
    }

    /// Create a backend that panics for the first `panic_count` calls, then
    /// succeeds with `ok_text`.
    pub fn panic_then_succeed(panic_count: usize, ok_text: impl Into<String>) -> Self {
        Self {
            panic_count,
            calls: 0,
            ok_text: ok_text.into(),
        }
    }
}

impl AsrBackend for PanickingAsrBackend {
    fn transcribe_chunk(&mut self, chunk: &AudioChunk) -> AppResult<Vec<Segment>> {
        let call = self.calls;
        self.calls += 1;
        if call < self.panic_count {
            panic!("stub panic on call {call}");
        }
        Ok(vec![Segment {
            start_ms: chunk.start_ms,
            end_ms: chunk.end_ms,
            text: self.ok_text.clone(),
            speaker_id: None,
            confidence: None,
            words: vec![],
            shared_speakers: Vec::new(),
            asr: None,
        }])
    }
}
