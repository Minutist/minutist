//! End-to-end integration test for the live transcription pipeline.
//!
//! Exercises the full path:
//!   → `asr-transcribe-cpp` → transcript events → persistence::transcript.json
//!
//! Gated on real model GGUFs: `MINUTIST_TC_QWEN_PATH` (legacy Qwen) and/or
//! `MINUTIST_TC_COHERE_NANO_PATH` (Cohere Nano via the production Auto
//! route). Each set env var runs the pipeline against that model with its own
//! isolated cache; when none is set the test emits a diagnostic and returns
//! (the no-op path CI runs).
//!
//! The `ModelRegistry` is pointed at a tempdir; see `asr::stage_model` for how
//! the bundled catalogue entry is staged with the env-var GGUF.

use std::time::{Duration, Instant};

use audio_capture::{AudioFrameBatch, AudioStreams};
use minutist_common::{AppEvent, Segment};
use orchestrator::test_support::load_fixture_wav;
use tokio::sync::mpsc;

use asr::{e2e_orchestrator, model_env_vars, stage_model};

#[path = "support/asr.rs"]
mod asr;

// ---------------------------------------------------------------------------
// Real-speech fixture helpers
// ---------------------------------------------------------------------------

/// Build `AudioStreams` from pre-loaded samples, chunked into `batch_size`
/// sample batches. The feeder runs on a blocking task; dropping its sender
/// signals end-of-stream to the runner.
///
/// The pipeline runs audio through the real Silero VAD, which only emits
/// speech segments for genuine speech — a synthetic sine tone is rejected,
/// so the accumulator would never fill. Callers must feed real speech
/// (`load_fixture_wav`).
fn samples_to_streams(
    samples: Vec<f32>,
    batch_size: usize,
) -> (AudioStreams, tokio::task::JoinHandle<()>) {
    let (sample_tx, sample_rx) = mpsc::channel::<AudioFrameBatch>(256);
    let (_meter_tx, meter_rx) = mpsc::channel(64);

    let streams = AudioStreams {
        samples: sample_rx,
        meter: meter_rx,
    };

    let handle = tokio::task::spawn_blocking(move || {
        let sample_rate = 16_000u64;
        let mut start_ms = 0u64;
        for chunk in samples.chunks(batch_size) {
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
// End-to-end test
// ---------------------------------------------------------------------------

/// Full pipeline: real-speech streams → orchestrator → VAD → ASR → transcript,
/// run once per gated real model. Verifies, per model:
/// 1. At least one `AppEvent::TranscriptSegment` within 90 s.
/// 2. The meeting folder contains `audio.opus`, `metadata.json`, and
///    `transcript.json` after stop.
/// 3. `transcript.json` parses as `Vec<Segment>`, ≥1 segment, with
///    monotonically-increasing `start_ms` and non-empty text.
/// 4. Every text-bearing segment carries provenance for the staged model id —
///    live and after a fresh reload from disk.
/// 5. For Cohere Nano, at least one segment surviving the final flush carries
///    native word timing (`words` non-empty, `end_ms >= start_ms`).
#[tokio::test(flavor = "multi_thread")]
#[ignore = "model-gated: set MINUTIST_TC_QWEN_PATH and/or MINUTIST_TC_COHERE_NANO_PATH"]
async fn live_pipeline_emits_transcript_segment_and_writes_transcript_json() {
    let _ = tracing_subscriber::fmt::try_init();

    let models = model_env_vars();
    if models.is_empty() {
        eprintln!(
            "skipping transcription_e2e; neither MINUTIST_TC_QWEN_PATH nor \
             MINUTIST_TC_COHERE_NANO_PATH is set"
        );
        return;
    }

    for model in models {
        run_live_pipeline_for_model(&model).await;
    }
}

async fn run_live_pipeline_for_model(model: &asr::GatedModel) {
    let model_id = model.id();
    eprintln!("running live-pipeline e2e against {model_id:?}");

    assert!(model.path.exists(), "model GGUF missing: {:?}", model.path);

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

    // Fast path: files present + hash verified, so ensure never downloads.
    orch.ensure_model(&model_id)
        .await
        .expect("ensure_model must succeed with pre-staged files");

    // ~35 s of real speech so a size-triggered flush fires mid-stream rather
    // than only the on-stop flush.
    let clip = load_fixture_wav();
    let mut samples = Vec::with_capacity(clip.len() * 6);
    for _ in 0..6 {
        samples.extend_from_slice(&clip);
    }
    // 1600 samples = 100 ms at 16 kHz.
    let (streams, _feeder) = samples_to_streams(samples, 1600);

    let start_instant = Instant::now();
    let meeting_id = orch
        .start_with_streams(streams)
        .await
        .expect("start_with_streams");

    // Wait up to 90 s for at least one TranscriptSegment event (covers cold
    // model load plus CPU inference).
    let deadline = tokio::time::Instant::now() + Duration::from_secs(90);
    let mut got_transcript_event = false;
    let mut first_segment_latency: Option<Duration> = None;

    while tokio::time::Instant::now() < deadline {
        match event_rx.try_recv() {
            Ok(AppEvent::TranscriptSegment {
                meeting_id: mid, ..
            }) => {
                assert_eq!(
                    mid, meeting_id,
                    "TranscriptSegment meeting_id must match the active recording"
                );
                first_segment_latency = Some(start_instant.elapsed());
                got_transcript_event = true;
                break;
            }
            Ok(_) => {}
            Err(tokio::sync::broadcast::error::TryRecvError::Empty) => {
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
            Err(tokio::sync::broadcast::error::TryRecvError::Lagged(n)) => {
                tracing::warn!(target: "test", lagged = n, "e2e subscriber lagged");
            }
            Err(tokio::sync::broadcast::error::TryRecvError::Closed) => break,
        }
    }

    assert!(
        got_transcript_event,
        "expected at least one AppEvent::TranscriptSegment within 90 s for \
         {model_id:?}; the pipeline may have failed to flush or the ASR inference timed out"
    );

    eprintln!(
        "E2E first-segment latency for {model_id:?} (start → first \
         TranscriptSegment, incl. cold model load): {:?}",
        first_segment_latency.expect("latency set when event received")
    );

    // -- Stop the recording and verify on-disk artefacts. --
    let meta = orch.stop().await.expect("stop recording");
    let meeting_dir = persistence_root.join(meta.uuid.0.to_string());

    assert!(meeting_dir.exists(), "meeting directory must exist");

    let audio_path = meeting_dir.join("audio.opus");
    assert!(
        audio_path.exists(),
        "audio.opus must exist in meeting folder"
    );
    assert!(
        std::fs::metadata(&audio_path).unwrap().len() > 0,
        "audio.opus must not be empty"
    );

    let meta_path = meeting_dir.join("metadata.json");
    assert!(
        meta_path.exists(),
        "metadata.json must exist in meeting folder"
    );

    let transcript_path = meeting_dir.join("transcript.json");
    assert!(
        transcript_path.exists(),
        "transcript.json must exist after a recording that produced at least \
         one TranscriptSegment event"
    );

    let transcript_json = std::fs::read_to_string(&transcript_path).expect("read transcript.json");
    let segments: Vec<Segment> =
        serde_json::from_str(&transcript_json).expect("transcript.json must parse as Vec<Segment>");

    assert!(
        !segments.is_empty(),
        "transcript.json must contain at least one segment"
    );

    let mut prev_start = 0u64;
    for (i, seg) in segments.iter().enumerate() {
        assert!(
            seg.start_ms >= prev_start,
            "segment[{i}].start_ms ({}) must be >= segment[{}].start_ms ({})",
            seg.start_ms,
            i.saturating_sub(1),
            prev_start
        );
        prev_start = seg.start_ms;
    }

    assert!(
        segments.iter().any(|s| !s.text.trim().is_empty()),
        "at least one segment must have non-empty text"
    );

    // -- Provenance: every text-bearing segment names the staged model. --
    for (i, seg) in segments.iter().enumerate() {
        if seg.text.trim().is_empty() {
            continue;
        }
        let provenance = seg
            .asr
            .as_ref()
            .unwrap_or_else(|| panic!("segment[{i}] must carry ASR provenance"));
        assert_eq!(
            provenance.model_id, model_id.0,
            "segment[{i}] provenance must name the staged model {model_id:?}"
        );
    }

    // -- Native timing survives the final flush (Cohere Nano only). --
    if model.emits_native_word_timing() {
        assert!(
            segments.iter().any(|s| !s.words.is_empty()),
            "Cohere Nano emits word-level timestamps; transcript.json must \
             contain at least one segment with native word timing after the \
             final flush"
        );
        for (i, seg) in segments.iter().enumerate() {
            for (j, word) in seg.words.iter().enumerate() {
                assert!(
                    word.end_ms >= word.start_ms,
                    "segment[{i}].words[{j}] has end_ms ({}) < start_ms ({})",
                    word.end_ms,
                    word.start_ms
                );
            }
        }
    }

    // -- Reload: the meeting reopens from disk with transcript, text and
    //    provenance intact. --
    let state =
        persistence::read_meeting_state(&meeting_dir).expect("read_meeting_state after recording");
    assert_eq!(
        state.transcript.len(),
        segments.len(),
        "reloaded transcript must match transcript.json"
    );
    for (i, seg) in state.transcript.iter().enumerate() {
        assert_eq!(
            seg.text, segments[i].text,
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
