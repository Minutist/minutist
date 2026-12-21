//! Integration tests for the Phase 4 offline `Orchestrator::re_transcribe`.
//!
//! 1. **save → drop → open round-trip** (DEFAULT suite, no model).
//! 2. **`re_transcribe` over the LibriSpeech fixture** (GATED on
//!    `MINUTIST_TC_QWEN_PATH` and/or `MINUTIST_TC_COHERE_NANO_PATH`): records a
//!    real-speech meeting so `audio.opus` exists, re-runs transcription
//!    offline, and asserts `transcript.json` is rewritten with real text and
//!    provenance for the staged model, an `AppEvent::TranscriptSegment` is
//!    emitted, the index excerpt is refreshed, and the rewrite survives a
//!    fresh reload with text and provenance intact. Cohere Nano rewrites must
//!    also carry native word timing.
//! 3. **`re_transcribe` refuses during a live recording** (DEFAULT suite).
//! 4. **`re_transcribe_with_backend`, stub ASR** (DEFAULT suite, no model).
//! 5. **`transcribe_pcm_window_with_backend`, stub ASR** (DEFAULT suite).
//!
//! Model staging is shared with `transcription_e2e.rs` via `asr::stage_model`.

use std::path::Path;
use std::time::{Duration, Instant};

use audio_capture::{AudioFrameBatch, AudioStreams};
use minutist_common::{AppError, AppEvent, AudioFormat, MeetingId, MeetingMeta, Segment};
use orchestrator::test_support::{
    build_meeting, load_fixture_wav, test_orchestrator, StubAsrBackend,
};
use persistence::MeetingIndex;
use tokio::sync::{broadcast, mpsc};

use asr::{e2e_orchestrator, model_env_vars, stage_model};

#[path = "support/asr.rs"]
mod asr;

// ---------------------------------------------------------------------------
// Synthetic meeting folder (no audio) for the save → open round-trip
// ---------------------------------------------------------------------------

/// Write a synthetic meeting folder (`metadata.json` + `transcript.json`) under
/// `root`, returning its id. Mirrors the on-disk layout `persistence` produces.
fn write_synthetic_meeting(root: &Path, title: &str, first_text: &str) -> MeetingId {
    let meeting_id = MeetingId::new();
    let folder = root.join(meeting_id.0.to_string());
    std::fs::create_dir_all(&folder).expect("create meeting folder");

    let meta = MeetingMeta {
        uuid: meeting_id,
        title: title.to_string(),
        started_at: "2026-06-02T10:00:00Z".to_string(),
        ended_at: Some("2026-06-02T10:30:00Z".to_string()),
        duration_ms: 1_800_000,
        speaker_count: 1,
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
        notes_format: 0,
        processing: Default::default(),
        collection_id: None,
        recording_started: true,
        deletion: Default::default(),
        app_version: "0.0.0".into(),
    };
    std::fs::write(
        folder.join("metadata.json"),
        serde_json::to_vec_pretty(&meta).unwrap(),
    )
    .expect("write metadata.json");

    let segments = vec![Segment {
        start_ms: 0,
        end_ms: 1_000,
        text: first_text.to_string(),
        speaker_id: None,
        confidence: None,
        words: Vec::new(),
        shared_speakers: Vec::new(),
        asr: None,
    }];
    std::fs::write(
        folder.join("transcript.json"),
        serde_json::to_vec_pretty(&segments).unwrap(),
    )
    .expect("write transcript.json");

    meeting_id
}

// ---------------------------------------------------------------------------
// 1. save → drop → open round-trip (DEFAULT suite)
// ---------------------------------------------------------------------------

/// A meeting written to disk, after the writing orchestrator state is dropped,
/// is reopened to a `MeetingState` that matches what was written. This is the
/// `open_meeting` restore guarantee at the persistence layer (no model needed).
#[tokio::test]
async fn saved_meeting_reopens_to_matching_state() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().to_path_buf();

    let meeting_id = {
        // Build an orchestrator over this root, then drop it — the meeting state
        // must survive the orchestrator going away (it lives on disk).
        let _orch = test_orchestrator(root.clone());
        write_synthetic_meeting(&root, "Launch sync", "hello world")
    }; // _orch dropped here

    // Reopen via the `open_meeting` backing (`read_meeting_state`).
    let meeting_dir = root.join(meeting_id.0.to_string());
    let state = persistence::read_meeting_state(&meeting_dir).expect("read_meeting_state");

    assert_eq!(state.meta.uuid, meeting_id);
    assert_eq!(state.meta.title, "Launch sync");
    assert_eq!(state.transcript.len(), 1);
    assert_eq!(state.transcript[0].text, "hello world");
    assert!(state.notes.is_none(), "no notes saved → None");
}

// ---------------------------------------------------------------------------
// 3. re_transcribe refuses during a live recording (DEFAULT suite)
// ---------------------------------------------------------------------------

/// `re_transcribe` must refuse with `AppError::InvalidInput` when the recorder
/// is not `Idle` (a live recording holds the ASR model). Uses the no-model test
/// orchestrator + an in-memory index; no audio device required.
#[tokio::test]
async fn re_transcribe_refused_while_recording() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().to_path_buf();
    let orch = test_orchestrator(root.clone());

    // A synthetic meeting to point re_transcribe at (it should never be touched).
    let meeting_id = write_synthetic_meeting(&root, "Busy", "original");

    let index = MeetingIndex::open(":memory:")
        .await
        .expect("open in-memory index");

    // Drive the orchestrator into a non-Idle state with a live (empty) stream.
    let (sample_tx, sample_rx) = mpsc::channel::<AudioFrameBatch>(8);
    let (_meter_tx, meter_rx) = mpsc::channel(8);
    let streams = AudioStreams {
        samples: sample_rx,
        meter: meter_rx,
    };
    let _recording_id = orch
        .start_with_streams(streams)
        .await
        .expect("start recording");

    // re_transcribe must refuse while not Idle.
    let err = orch
        .re_transcribe(&index, meeting_id)
        .await
        .expect_err("re_transcribe must be refused while recording");
    assert!(
        matches!(err, AppError::InvalidInput { .. }),
        "expected InvalidInput, got {err:?}"
    );

    // The meeting's transcript must be untouched.
    let meeting_dir = root.join(meeting_id.0.to_string());
    let transcript = persistence::read_transcript(&meeting_dir).expect("read transcript");
    assert_eq!(transcript.len(), 1);
    assert_eq!(transcript[0].text, "original");

    // Tidy up: dropping the sender ends the stream; stop the recording.
    drop(sample_tx);
    let _ = orch.stop().await;
}

// ---------------------------------------------------------------------------
// 2. re_transcribe over the LibriSpeech fixture (GATED)
// ---------------------------------------------------------------------------

/// Record a real-speech meeting, then re-transcribe it offline — once per
/// gated real model. The no-op skip path is what CI runs.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "model-gated: set MINUTIST_TC_QWEN_PATH and/or MINUTIST_TC_COHERE_NANO_PATH"]
async fn re_transcribe_rewrites_transcript_over_fixture() {
    let _ = tracing_subscriber::fmt::try_init();

    let models = model_env_vars();
    if models.is_empty() {
        eprintln!(
            "skipping re_transcribe_rewrites_transcript_over_fixture; neither \
             MINUTIST_TC_QWEN_PATH nor MINUTIST_TC_COHERE_NANO_PATH is set"
        );
        return;
    }

    for model in models {
        run_retranscribe_for_model(&model).await;
    }
}

async fn run_retranscribe_for_model(model: &asr::GatedModel) {
    let model_id = model.id();
    eprintln!("running re-transcribe fixture against {model_id:?}");

    assert!(model.path.exists(), "model path missing: {:?}", model.path);

    let dir = tempfile::tempdir().expect("tempdir");
    let persistence_root = dir.path().join("meetings");
    std::fs::create_dir_all(&persistence_root).expect("create persistence root");
    let model_cache = dir.path().join("models");

    let manifest_entry = stage_model(model, &model_cache);

    let (orch, mut event_rx) = e2e_orchestrator(
        persistence_root.clone(),
        model_cache,
        manifest_entry,
        model.selection,
    )
    .await;

    orch.ensure_model(&model_id)
        .await
        .expect("ensure_model must succeed with pre-staged files");

    // -- Record a real-speech meeting so audio.opus exists. --
    let clip = load_fixture_wav();
    let mut samples = Vec::with_capacity(clip.len() * 6);
    for _ in 0..6 {
        samples.extend_from_slice(&clip);
    }
    let (streams, _feeder) = asr_feed(samples);
    let _meeting_id = orch
        .start_with_streams(streams)
        .await
        .expect("start_with_streams");

    // Wait for the live pipeline to emit at least one transcript segment, then
    // stop and finalise so audio.opus + transcript.json are on disk.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(90);
    let mut got_live_segment = false;
    while tokio::time::Instant::now() < deadline {
        match event_rx.try_recv() {
            Ok(AppEvent::TranscriptSegment { .. }) => {
                got_live_segment = true;
                break;
            }
            Ok(_) => {}
            Err(broadcast::error::TryRecvError::Empty) => {
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
            Err(broadcast::error::TryRecvError::Lagged(_)) => {}
            Err(broadcast::error::TryRecvError::Closed) => break,
        }
    }
    assert!(
        got_live_segment,
        "live pipeline must emit a transcript segment for {model_id:?}"
    );

    let meta = orch.stop().await.expect("stop recording");
    let meeting_id = meta.uuid;
    let meeting_dir = persistence_root.join(meeting_id.0.to_string());
    assert!(
        meeting_dir.join("audio.opus").exists(),
        "audio.opus must exist for re_transcribe to decode"
    );

    // Capture the live transcript, then deliberately corrupt transcript.json so
    // we can prove re_transcribe REWRITES it.
    let live_transcript = persistence::read_transcript(&meeting_dir).expect("read live transcript");
    assert!(
        !live_transcript.is_empty(),
        "live transcript must be non-empty"
    );
    assert!(
        live_transcript
            .iter()
            .filter(|s| !s.text.trim().is_empty())
            .all(|s| s.asr.as_ref().is_some_and(|a| a.model_id == model_id.0)),
        "live transcript segments must carry the staged model's provenance \
         before the offline rewrite"
    );
    std::fs::write(
        meeting_dir.join("transcript.json"),
        serde_json::to_vec_pretty(&Vec::<Segment>::new()).unwrap(),
    )
    .expect("overwrite transcript.json with []");

    // Drain any backlog so we can observe re_transcribe's fresh events.
    while event_rx.try_recv().is_ok() {}

    // -- Re-transcribe offline. --
    let index = MeetingIndex::open(":memory:").await.expect("open index");
    index
        .rebuild_from_disk(&persistence_root)
        .await
        .expect("seed index");

    orch.re_transcribe(&index, meeting_id)
        .await
        .expect("re_transcribe must succeed with the staged model");

    // transcript.json must have been rewritten with real segments.
    let rewritten = persistence::read_transcript(&meeting_dir).expect("read rewritten transcript");
    assert!(
        !rewritten.is_empty(),
        "re_transcribe must rewrite transcript.json with at least one segment"
    );
    assert!(
        rewritten.iter().any(|s| !s.text.trim().is_empty()),
        "rewritten transcript must carry real text"
    );
    assert!(
        rewritten
            .iter()
            .filter(|s| !s.text.trim().is_empty())
            .all(|s| s.asr.as_ref().is_some_and(|a| a.model_id == model_id.0)),
        "re_transcribe must persist the staged model's ASR provenance on every \
         text-bearing segment; got: {rewritten:?}"
    );

    // Native word timing must survive the offline end-of-stream flush
    // (Cohere Nano only).
    if model.emits_native_word_timing() {
        assert!(
            rewritten.iter().any(|s| !s.words.is_empty()),
            "Cohere Nano emits word-level timestamps; the offline rewrite must \
             carry at least one segment with native word timing"
        );
        for (i, seg) in rewritten.iter().enumerate() {
            for (j, word) in seg.words.iter().enumerate() {
                assert!(
                    word.end_ms >= word.start_ms,
                    "rewritten segment[{i}].words[{j}] has end_ms ({}) < \
                     start_ms ({})",
                    word.end_ms,
                    word.start_ms
                );
            }
        }
    }

    // At least one TranscriptSegment event must have been emitted by re_transcribe.
    let mut got_retranscribe_event = false;
    let drain_deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < drain_deadline {
        match event_rx.try_recv() {
            Ok(AppEvent::TranscriptSegment {
                meeting_id: mid, ..
            }) => {
                assert_eq!(mid, meeting_id, "event meeting_id must match");
                got_retranscribe_event = true;
                break;
            }
            Ok(_) => {}
            Err(broadcast::error::TryRecvError::Empty) => break,
            Err(_) => break,
        }
    }
    assert!(
        got_retranscribe_event,
        "re_transcribe must emit at least one AppEvent::TranscriptSegment"
    );

    // The index excerpt must reflect the refreshed transcript.
    let rows = index.list_meetings().await.expect("list");
    let row = rows.iter().find(|r| r.id == meeting_id).expect("indexed");
    assert!(row.excerpt.is_some(), "index excerpt must be refreshed");

    // -- Reload: the rewritten transcript survives a fresh read from disk,
    //    with text and the staged model's provenance intact. --
    let state = persistence::read_meeting_state(&meeting_dir)
        .expect("read_meeting_state after re-transcribe");
    assert_eq!(
        state.transcript.len(),
        rewritten.len(),
        "reloaded transcript must match the rewritten transcript.json"
    );
    for (i, seg) in state.transcript.iter().enumerate() {
        assert_eq!(
            seg.text, rewritten[i].text,
            "reloaded segment[{i}] text must survive the reload"
        );
        if !seg.text.trim().is_empty() {
            assert_eq!(
                seg.asr.as_ref().map(|a| a.model_id.as_str()),
                Some(model_id.0.as_str()),
                "reloaded segment[{i}] must keep the staged model's provenance"
            );
        }
    }
}

/// Chunk real-speech samples into 100 ms batches and feed them as an
/// `AudioStreams`; dropping the feeder signals end-of-stream.
fn asr_feed(samples: Vec<f32>) -> (AudioStreams, tokio::task::JoinHandle<()>) {
    let (sample_tx, sample_rx) = mpsc::channel::<AudioFrameBatch>(256);
    let (_meter_tx, meter_rx) = mpsc::channel(64);
    let streams = AudioStreams {
        samples: sample_rx,
        meter: meter_rx,
    };
    let handle = tokio::task::spawn_blocking(move || {
        let sample_rate = 16_000u64;
        let mut start_ms = 0u64;
        for chunk in samples.chunks(1600) {
            let duration_ms = (chunk.len() as u64 * 1000) / sample_rate;
            let batch = AudioFrameBatch {
                samples: chunk.to_vec(),
                start_ms,
                end_ms: start_ms + duration_ms,
            };
            if sample_tx.blocking_send(batch).is_err() {
                break;
            }
            start_ms += duration_ms;
        }
    });
    (streams, handle)
}

// ---------------------------------------------------------------------------
// 4. re_transcribe_with_backend over the LibriSpeech fixture, stub ASR
//    (DEFAULT suite — no model env vars)
// ---------------------------------------------------------------------------

/// Offline re-transcribe with a stub ASR backend over a real-speech fixture.
///
/// This test ALWAYS runs — it is NOT gated on any env var. It exercises the
/// full offline path (decode → real Silero VAD → batched-VAD accumulator →
/// `transcribe_one_flush` → `write_transcript` → index upsert) with a stub
/// backend, so the model-free CI suite covers everything scenario 2 gates on a
/// real model.
///
/// Verifies:
/// 1. `transcript.json` is rewritten with the stub text (was emptied first).
/// 2. At least one `AppEvent::TranscriptSegment` is emitted for the meeting.
/// 3. The index excerpt is refreshed to the new first segment.
#[tokio::test(flavor = "multi_thread")]
async fn re_transcribe_with_stub_backend_rewrites_transcript_over_fixture() {
    let _ = tracing_subscriber::fmt::try_init();

    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().to_path_buf();

    // A no-model test orchestrator is sufficient: the stub backend is injected,
    // so the registry is never consulted for an ASR model.
    let orch = test_orchestrator(root.clone());
    let mut event_rx = orch.subscribe_events();

    // Real speech, repeated so the VAD reliably yields ≥1 segment (the same
    // approach the gated fixture test uses).
    let clip = load_fixture_wav();
    let mut samples = Vec::with_capacity(clip.len() * 4);
    for _ in 0..4 {
        samples.extend_from_slice(&clip);
    }

    let meeting_id = build_meeting(&root, "Stub re-transcribe", &samples, &[], &[]);

    // transcript.json starts empty.
    let meeting_dir = root.join(meeting_id.0.to_string());
    let before = persistence::read_transcript(&meeting_dir).expect("read transcript before");
    assert!(before.is_empty(), "transcript.json must start empty");

    // Seed an in-memory index from disk (excerpt is None while transcript empty).
    let index = MeetingIndex::open(":memory:").await.expect("open index");
    index
        .rebuild_from_disk(&root)
        .await
        .expect("seed index from disk");
    let seeded = index.list_meetings().await.expect("list seeded");
    let seeded_row = seeded
        .iter()
        .find(|r| r.id == meeting_id)
        .expect("seeded row");
    assert!(
        seeded_row.excerpt.is_none(),
        "index excerpt must be None before re-transcribe (transcript empty)"
    );

    // Run the offline re-transcribe with the stub backend.
    let stub = Box::new(StubAsrBackend::new("stub transcript text"));
    orch.re_transcribe_with_backend(&index, meeting_id, stub)
        .await
        .expect("re_transcribe_with_backend must succeed");

    // 1. transcript.json rewritten with the stub text.
    let rewritten = persistence::read_transcript(&meeting_dir).expect("read transcript after");
    assert!(
        !rewritten.is_empty(),
        "re_transcribe must rewrite transcript.json with at least one segment"
    );
    assert!(
        rewritten.iter().any(|s| s.text.contains("stub")),
        "rewritten transcript must carry the stub text; got: {rewritten:?}"
    );
    assert!(
        rewritten
            .iter()
            .all(|s| s.asr.as_ref().map(|a| a.model_id.as_str()) == Some(StubAsrBackend::MODEL_ID)),
        "re_transcribe_with_backend must persist the backend's ASR provenance"
    );

    // 2. At least one TranscriptSegment event for this meeting was emitted.
    let mut got_event = false;
    loop {
        match event_rx.try_recv() {
            Ok(AppEvent::TranscriptSegment {
                meeting_id: mid,
                segment,
            }) => {
                assert_eq!(mid, meeting_id, "event meeting_id must match");
                if segment.text.contains("stub") {
                    got_event = true;
                }
            }
            Ok(_) => {}
            Err(broadcast::error::TryRecvError::Empty) => break,
            Err(broadcast::error::TryRecvError::Lagged(_)) => continue,
            Err(broadcast::error::TryRecvError::Closed) => break,
        }
    }
    assert!(
        got_event,
        "re_transcribe_with_backend must emit at least one AppEvent::TranscriptSegment \
         (check the Silero VAD model at resources/silero/silero_vad_v4.onnx)"
    );

    // 3. Index excerpt refreshed to the new first segment.
    let rows = index.list_meetings().await.expect("list after");
    let row = rows.iter().find(|r| r.id == meeting_id).expect("indexed");
    assert!(
        row.excerpt.as_deref().is_some_and(|e| e.contains("stub")),
        "index excerpt must be refreshed to the rewritten transcript; got: {:?}",
        row.excerpt
    );
}

// ---------------------------------------------------------------------------
// 5. transcribe_pcm_window_with_backend over the fixture, stub ASR
//    (DEFAULT suite — no model env vars; Phase 9 `relisten_section` backing)
// ---------------------------------------------------------------------------

/// `Orchestrator::transcribe_pcm_window` (driven via the `*_with_backend`
/// test seam) re-runs ASR over a bounded window and returns the segments WITHOUT
/// rewriting `transcript.json` — proving it is a read-only compute op. It also
/// does NOT take the offline claim (it runs without any `Idle` gate handshake).
///
/// This ALWAYS runs (no env gate): the stub backend stands in for the ASR model,
/// and the real Silero VAD is not on this path (the window is fed to the backend
/// as one chunk).
#[tokio::test(flavor = "multi_thread")]
async fn transcribe_pcm_window_returns_segments_without_rewriting_transcript() {
    let _ = tracing_subscriber::fmt::try_init();

    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().to_path_buf();
    let orch = test_orchestrator(root.clone());

    // ~2 s of real speech so the decoded PCM has content to slice.
    let clip = load_fixture_wav();
    let mut samples = Vec::with_capacity(clip.len() * 2);
    for _ in 0..2 {
        samples.extend_from_slice(&clip);
    }
    let meeting_id = build_meeting(&root, "Relisten window", &samples, &[], &[]);
    let meeting_dir = root.join(meeting_id.0.to_string());

    // transcript.json starts empty; the window re-listen must NOT change it.
    let before = persistence::read_transcript(&meeting_dir).expect("read transcript before");
    assert!(before.is_empty(), "transcript.json must start empty");

    // A window inside the recording (no pause present → single kept region).
    let stub = Box::new(StubAsrBackend::new("relisten text"));
    let segments = orch
        .transcribe_pcm_window_with_backend(meeting_id, 200, 800, stub)
        .await
        .expect("transcribe_pcm_window_with_backend must succeed");

    assert!(
        !segments.is_empty(),
        "the window must transcribe to at least one segment"
    );
    assert!(
        segments.iter().all(|s| s.text.contains("relisten")),
        "returned segments must carry the stub text; got: {segments:?}"
    );
    assert!(
        segments
            .iter()
            .all(|s| s.asr.as_ref().map(|a| a.model_id.as_str()) == Some(StubAsrBackend::MODEL_ID)),
        "returned window segments must carry the backend's ASR provenance; got: {segments:?}"
    );
    // The returned segments sit on the requested window (the chunk start was
    // 200 ms), proving the timestamps are mapped onto the meeting timeline.
    assert!(
        segments.first().map(|s| s.start_ms).unwrap_or(0) >= 200,
        "segment start must be at/after the requested window start"
    );

    // Read-only: transcript.json untouched (still empty).
    let after = persistence::read_transcript(&meeting_dir).expect("read transcript after");
    assert!(
        after.is_empty(),
        "transcribe_pcm_window must NOT rewrite transcript.json"
    );

    // The recorder is still Idle (no claim taken / released cycle wedged it).
    assert!(matches!(
        orch.state().await,
        minutist_common::RecordingState::Idle
    ));
}
