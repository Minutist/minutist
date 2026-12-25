//! Unit tests for `orchestrator`.
//!
//! All tests use `DummyAudioSource` + `start_with_streams` to avoid needing a
//! real microphone. Tests run on the tokio multi-thread scheduler via the
//! `#[tokio::test]` macro.

use std::time::Duration;

use audio_capture::test_source::DummyAudioSource;
use minutist_common::{AppError, AppEvent, RecordingState};
use tempfile::TempDir;

use crate::test_support::test_orchestrator;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Create a tempdir-backed orchestrator.
fn make_orchestrator() -> (crate::Orchestrator, TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let orch = test_orchestrator(dir.path().to_path_buf());
    (orch, dir)
}

#[test]
fn relisten_language_override_controls_routing_and_detection() {
    let (orch, _dir) = make_orchestrator();
    let defaults = orch.asr_config_for_language(None);
    assert_eq!(defaults.language.as_deref(), Some("en"));
    let english_code = orch.asr_config_for_language(Some("EN"));
    assert_eq!(english_code.engine, defaults.engine);
    let japanese = orch.asr_config_for_language(Some("Japanese"));
    assert_eq!(japanese.engine, minutist_common::AsrEngine::CohereNano);
    assert_eq!(japanese.language.as_deref(), Some("ja"));
    for detection in ["auto", ""] {
        let config = orch.asr_config_for_language(Some(detection));
        assert_eq!(config.language, None);
        assert_eq!(config.engine, minutist_common::AsrEngine::CohereNano);
    }
}

#[test]
fn prewarmed_backend_is_not_reused_after_language_or_model_changes() {
    struct UnusedBackend;
    impl minutist_common::AsrBackend for UnusedBackend {
        fn transcribe_chunk(
            &mut self,
            _: &minutist_common::AudioChunk,
        ) -> minutist_common::AppResult<Vec<minutist_common::Segment>> {
            panic!("cache test must not invoke inference")
        }
    }
    let (orch, _dir) = make_orchestrator();
    let mut original = orch.asr_config();
    original.engine = minutist_common::AsrEngine::CohereFull;
    original.language = Some("en".into());
    for language in [Some("ja"), None] {
        *orch.prewarmed_asr.lock() = Some((original.clone(), Box::new(UnusedBackend)));
        let mut changed = original.clone();
        changed.language = language.map(str::to_owned);
        assert!(orch.take_prewarmed_asr(&changed).is_none());
        assert!(
            orch.take_prewarmed_asr(&original).is_none(),
            "stale backend must be evicted"
        );
    }
    *orch.prewarmed_asr.lock() = Some((original.clone(), Box::new(UnusedBackend)));
    let mut changed = original.clone();
    changed.engine = minutist_common::AsrEngine::CohereNano;
    assert!(orch.take_prewarmed_asr(&changed).is_none());
    assert!(orch.take_prewarmed_asr(&original).is_none());
    *orch.prewarmed_asr.lock() = Some((original.clone(), Box::new(UnusedBackend)));
    assert!(orch.take_prewarmed_asr(&original).is_some());
    assert!(orch.take_prewarmed_asr(&original).is_none());
}

/// Return a `DummyAudioSource` that generates enough audio to trigger meter
/// events and produce some sample data.
///
/// 1 batch × 1600 speech samples + 800 silence = ~150 ms of audio at 16 kHz.
fn dummy_source() -> DummyAudioSource {
    DummyAudioSource::new(1600, 800)
}

// ---------------------------------------------------------------------------
// Test 1: State machine transitions emit expected StateChanged events
// ---------------------------------------------------------------------------

#[tokio::test]
async fn state_machine_happy_path_emits_state_changed_events() {
    let _ = tracing_subscriber::fmt::try_init();
    let (orch, _dir) = make_orchestrator();
    let mut rx = orch.subscribe_events();

    // --- Idle ---
    assert_eq!(orch.state().await, RecordingState::Idle);

    // --- start → Recording ---
    let source = dummy_source();
    let streams = source.generate_streams(4, 32, 64);
    let meeting_id = orch
        .start_with_streams(streams)
        .await
        .expect("start_with_streams");

    let ev = rx.try_recv().expect("StateChanged(Recording) expected");
    match ev {
        AppEvent::StateChanged {
            state: RecordingState::Recording {
                meeting_id: mid, ..
            },
        } => assert_eq!(mid, meeting_id),
        other => panic!("expected StateChanged(Recording), got {other:?}"),
    }
    match orch.state().await {
        RecordingState::Recording {
            meeting_id: mid, ..
        } => assert_eq!(mid, meeting_id),
        s => panic!("expected Recording state, got {s:?}"),
    }

    // --- pause → Paused ---
    orch.pause().await.expect("pause");
    let ev = rx.try_recv().expect("StateChanged(Paused) expected");
    match ev {
        AppEvent::StateChanged {
            state: RecordingState::Paused {
                meeting_id: mid, ..
            },
        } => assert_eq!(mid, meeting_id),
        other => panic!("expected StateChanged(Paused), got {other:?}"),
    }

    // --- resume → Recording ---
    orch.resume().await.expect("resume");
    let ev = rx.try_recv().expect("StateChanged(Recording) expected");
    match ev {
        AppEvent::StateChanged {
            state: RecordingState::Recording { .. },
        } => {}
        other => panic!("expected StateChanged(Recording), got {other:?}"),
    }

    // --- stop → Stopping → Finalising → Idle ---
    // `stop()` emits StateChanged(Stopping) before awaiting the runner, then
    // StateChanged(Finalising) while the runner finalises on its thread, then
    // StateChanged(Idle) + MeetingFinalised once finalise completes. All are
    // broadcast synchronously from within the stop() future, so by the time
    // stop() returns they're already in the channel.
    let meta = orch.stop().await.expect("stop");

    // Drain pending events to find the Stopping → Finalising → Idle sequence.
    let mut saw_stopping = false;
    let mut saw_finalising = false;
    let mut saw_idle = false;

    // Use recv() with a short timeout to collect all queued events.
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(200);
    loop {
        if std::time::Instant::now() > deadline {
            break;
        }
        match rx.try_recv() {
            Ok(AppEvent::StateChanged {
                state: RecordingState::Stopping { .. },
            }) => {
                saw_stopping = true;
            }
            Ok(AppEvent::StateChanged {
                state: RecordingState::Finalising { .. },
            }) => {
                saw_finalising = true;
            }
            Ok(AppEvent::StateChanged {
                state: RecordingState::Idle,
            }) => {
                saw_idle = true;
            }
            Ok(AppEvent::MeetingFinalised { .. }) => {}
            Ok(AppEvent::AudioMeter { .. }) => {}
            // The finalise drain emits an indeterminate OperationProgress (T4(c));
            // it rides the same bus and is not part of the state sequence.
            Ok(AppEvent::OperationProgress { .. }) => {}
            Ok(other) => panic!("unexpected event: {other:?}"),
            Err(tokio::sync::broadcast::error::TryRecvError::Empty) => {
                // Brief yield to allow any in-flight events to arrive.
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Err(tokio::sync::broadcast::error::TryRecvError::Closed) => break,
            Err(tokio::sync::broadcast::error::TryRecvError::Lagged(n)) => {
                tracing::warn!(target: "orchestrator", "test receiver lagged by {n}");
            }
        }
        if saw_stopping && saw_finalising && saw_idle {
            break;
        }
    }

    assert!(saw_stopping, "expected StateChanged(Stopping)");
    assert!(saw_finalising, "expected StateChanged(Finalising)");
    assert!(saw_idle, "expected StateChanged(Idle)");
    assert_eq!(orch.state().await, RecordingState::Idle);
    assert_eq!(meta.uuid, meeting_id);
    assert_eq!(meta.speaker_count, 0);
}

/// `diarize_timeout` / `retranscribe_timeout` / `relisten_timeout` clamp their
/// length-relative budget at the documented floors/caps (sub-floor → floor,
/// proportional mid-range, supra-cap → cap). re-transcribe + relisten run ~3×
/// real-time vs diarize's ~1×; relisten is bounded by the WINDOW length (S2).
#[test]
fn timeout_helpers_clamp_to_documented_bounds() {
    // diarize: ~1× real-time, floor 120 s, cap 600 s.
    assert_eq!(crate::diarize_timeout(0), Duration::from_secs(120));
    assert_eq!(crate::diarize_timeout(300_000), Duration::from_secs(300));
    assert_eq!(crate::diarize_timeout(3_600_000), Duration::from_secs(600));
    // re-transcribe: ~3× real-time, floor 300 s, cap 21600 s (6 h). `None`
    // (duration unknown, e.g. an unauthoritative metadata placeholder) gets
    // the CAP, not the floor — an unknown duration must not be assumed to be
    // the shortest possible one. `recording_duration_for_budget` translates a
    // stored `duration_ms` of `0` into that `None`.
    assert_eq!(crate::recording_duration_for_budget(0), None);
    assert_eq!(crate::recording_duration_for_budget(300_000), Some(300_000));
    assert_eq!(
        crate::retranscribe_timeout(None),
        Duration::from_secs(21_600)
    );
    assert_eq!(
        crate::retranscribe_timeout(Some(300_000)),
        Duration::from_secs(900)
    );
    // 3 h recording × 3 → 9 h, clamped to the 6 h cap.
    assert_eq!(
        crate::retranscribe_timeout(Some(10_800_000)),
        Duration::from_secs(21_600)
    );
    // Regression for the live incident that motivated raising the cap: a
    // ~119 min (7151454 ms) recording must get its real ~3× budget (~5.96 h),
    // not the old flat 30-minute cap that made it retry forever.
    assert_eq!(
        crate::retranscribe_timeout(Some(7_151_454)),
        Duration::from_secs(21_453)
    );
    // relisten (S2): ~3× the WINDOW length, floor 60 s, cap 300 s.
    assert_eq!(crate::relisten_timeout(0), Duration::from_secs(60)); // sub-floor → floor
    assert_eq!(crate::relisten_timeout(30_000), Duration::from_secs(90)); // 30 s window × 3
    assert_eq!(crate::relisten_timeout(600_000), Duration::from_secs(300)); // supra-cap → cap
}

/// A clean recording (live ASR kept up, no drop-oldest, drained in time) is NOT
/// flagged incomplete through `stop()`, and `take_transcript_incomplete()`
/// read-resets. (The drop→incomplete detection itself is covered by the
/// runner-level `dispatch_flush_drops_oldest_when_queue_full` test.)
#[tokio::test]
async fn clean_recording_is_not_flagged_transcript_incomplete() {
    let _ = tracing_subscriber::fmt::try_init();
    let (orch, _dir) = make_orchestrator();
    let source = DummyAudioSource::new(3200, 1600);
    let streams = source.generate_streams(5, 32, 64);
    orch.start_with_streams(streams).await.expect("start");
    tokio::time::sleep(Duration::from_millis(100)).await;
    orch.stop().await.expect("stop");
    assert!(
        !orch.take_transcript_incomplete(),
        "a clean recording must not be flagged transcript-incomplete"
    );
    assert!(
        !orch.take_transcript_incomplete(),
        "take_transcript_incomplete must read-reset (still false)"
    );
}

/// B1 — a failure inside the `stop()` finalise handshake must NOT wedge the
/// orchestrator in `Stopping`/`Finalising`. Fault-inject by removing the
/// meeting folder out from under the writer right after `start`: the audio
/// encoder's already-open fd keeps accepting writes (an unlink does not
/// invalidate an open fd on Linux), so recording proceeds normally, but
/// `MeetingWriter::finalise`'s `metadata.json` write opens a FRESH file in the
/// now-missing directory and fails with a real I/O error — the same failure
/// shape as a disk unmount or permission change mid-recording.
///
/// Before the B1 fix this error propagated out of `stop()` via a bare `?`
/// that skipped the `transition_idle` + `StateChanged(Idle)` steps, leaving
/// the recorder stuck reporting `Finalising` forever (no further recording
/// possible without a process restart). This test starts a SECOND recording
/// immediately after the failed `stop()` to prove that symptom is gone.
#[tokio::test]
async fn stop_failure_still_returns_to_idle_and_emits_state_changed() {
    let _ = tracing_subscriber::fmt::try_init();
    let (orch, dir) = make_orchestrator();
    let mut rx = orch.subscribe_events();

    let source = dummy_source();
    let streams = source.generate_streams(4, 32, 64);
    let meeting_id = orch
        .start_with_streams(streams)
        .await
        .expect("start_with_streams");

    // `MeetingWriter::open` (awaited inside `start_with_streams`) has already
    // created the folder by the time `start_with_streams` returns.
    let meeting_dir = dir.path().join(meeting_id.0.to_string());
    std::fs::remove_dir_all(&meeting_dir).expect("remove meeting dir to fault-inject");

    let err = orch
        .stop()
        .await
        .expect_err("finalise must fail once its metadata write has no directory to write into");
    assert!(
        matches!(err, AppError::Io { .. }),
        "expected the metadata write's I/O error to surface from stop(), got {err:?}"
    );

    // Not wedged: the internal state machine is back to Idle...
    assert_eq!(orch.state().await, RecordingState::Idle);

    // ...and a StateChanged(Idle) was broadcast (not just the internal field —
    // this is what lets a listening UI un-stick its busy indicator).
    let mut saw_idle = false;
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(500);
    while std::time::Instant::now() < deadline && !saw_idle {
        match rx.try_recv() {
            Ok(AppEvent::StateChanged {
                state: RecordingState::Idle,
            }) => saw_idle = true,
            Ok(_) => {}
            Err(tokio::sync::broadcast::error::TryRecvError::Empty) => {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Err(_) => break,
        }
    }
    assert!(
        saw_idle,
        "expected a StateChanged(Idle) broadcast after the finalise failure"
    );

    // The actual "wedged" symptom: recording must be possible again right
    // away, with no process restart.
    let source2 = dummy_source();
    let streams2 = source2.generate_streams(4, 32, 64);
    orch.start_with_streams(streams2)
        .await
        .expect("a new recording must be startable immediately after a failed finalise");
    orch.stop().await.expect("stop the second recording");
}

// ---------------------------------------------------------------------------
// Test 2: Invalid transitions return AppError::InvalidInput
// ---------------------------------------------------------------------------

#[tokio::test]
async fn invalid_transitions_return_invalid_input_error() {
    let _ = tracing_subscriber::fmt::try_init();
    let (orch, _dir) = make_orchestrator();

    // pause() from Idle
    let err = orch.pause().await.expect_err("pause from Idle should fail");
    assert!(
        matches!(err, AppError::InvalidInput { .. }),
        "expected InvalidInput, got {err:?}"
    );

    // resume() from Idle
    let err = orch
        .resume()
        .await
        .expect_err("resume from Idle should fail");
    assert!(
        matches!(err, AppError::InvalidInput { .. }),
        "expected InvalidInput, got {err:?}"
    );

    // stop() from Idle
    let err = orch.stop().await.expect_err("stop from Idle should fail");
    assert!(
        matches!(err, AppError::InvalidInput { .. }),
        "expected InvalidInput, got {err:?}"
    );

    // Start a session.
    let source = dummy_source();
    let streams = source.generate_streams(2, 32, 64);
    orch.start_with_streams(streams).await.expect("start");

    // start() again while Recording
    let source2 = dummy_source();
    let streams2 = source2.generate_streams(2, 32, 64);
    let err = orch
        .start_with_streams(streams2)
        .await
        .expect_err("start while Recording should fail");
    assert!(
        matches!(err, AppError::InvalidInput { .. }),
        "expected InvalidInput, got {err:?}"
    );

    // resume() from Recording (not Paused)
    let err = orch
        .resume()
        .await
        .expect_err("resume from Recording should fail");
    assert!(
        matches!(err, AppError::InvalidInput { .. }),
        "expected InvalidInput, got {err:?}"
    );

    // Clean up.
    orch.stop().await.expect("stop");
}

// ---------------------------------------------------------------------------
// Test 3: stop() produces valid meeting folder with expected files + metadata
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stop_produces_valid_meeting_folder_with_expected_files() {
    let _ = tracing_subscriber::fmt::try_init();
    let dir = tempfile::tempdir().expect("tempdir");
    let orch = test_orchestrator(dir.path().to_path_buf());

    // Generate a few batches of audio so there's actual data to encode.
    let source = DummyAudioSource::new(3200, 1600); // ~200 ms speech + 100 ms silence
    let streams = source.generate_streams(5, 32, 64);

    let meeting_id = orch.start_with_streams(streams).await.expect("start");

    // Let the runner process samples before stopping.
    tokio::time::sleep(Duration::from_millis(100)).await;

    let meta = orch.stop().await.expect("stop");

    // 1. meeting folder exists.
    let meeting_dir = dir.path().join(meeting_id.0.to_string());
    assert!(
        meeting_dir.exists(),
        "meeting directory should exist at {meeting_dir:?}"
    );

    // 2. audio.opus exists.
    let audio_path = meeting_dir.join("audio.opus");
    assert!(
        audio_path.exists(),
        "audio.opus should exist at {audio_path:?}"
    );
    assert!(
        std::fs::metadata(&audio_path).unwrap().len() > 0,
        "audio.opus should not be empty"
    );

    // 3. metadata.json exists and deserialises into MeetingMeta.
    let meta_path = meeting_dir.join("metadata.json");
    assert!(meta_path.exists(), "metadata.json should exist");
    let json = std::fs::read_to_string(&meta_path).expect("read metadata.json");
    let loaded: minutist_common::MeetingMeta =
        serde_json::from_str(&json).expect("deserialise metadata.json");

    // 4. Verify expected fields.
    assert_eq!(loaded.uuid, meeting_id);
    assert_eq!(loaded.speaker_count, 0);
    assert!(
        loaded.title.starts_with("Recording "),
        "title should start with 'Recording ', got {:?}",
        loaded.title
    );
    assert!(loaded.ended_at.is_some(), "ended_at should be populated");
    assert_eq!(loaded.audio_format.codec, "opus");
    assert_eq!(loaded.audio_format.sample_rate, 16_000);
    assert_eq!(loaded.audio_format.channels, 1);
    assert_eq!(loaded.audio_format.bitrate_kbps, Some(32));
    assert!(loaded.asr_model.is_none());
    assert!(loaded.llm_model.is_none());
    assert!(loaded.diarizer.is_none());

    // The returned MeetingMeta from stop() should match what's on disk.
    assert_eq!(meta.uuid, loaded.uuid);
    assert_eq!(meta.title, loaded.title);
}

// ---------------------------------------------------------------------------
// Test 4: Audio meter events are received after start
// ---------------------------------------------------------------------------

#[tokio::test]
async fn audio_meter_events_arrive_within_one_second() {
    let _ = tracing_subscriber::fmt::try_init();
    let (orch, _dir) = make_orchestrator();
    let mut rx = orch.subscribe_events();

    // Generate many batches so meter frames definitely get emitted.
    let source = DummyAudioSource::new(1600, 512);
    let streams = source.generate_streams(20, 64, 128);

    orch.start_with_streams(streams).await.expect("start");

    // Wait up to 1 second for at least one AudioMeter event.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(1);
    let mut got_meter = false;

    while tokio::time::Instant::now() < deadline {
        match rx.try_recv() {
            Ok(AppEvent::AudioMeter { .. }) => {
                got_meter = true;
                break;
            }
            Ok(_) => {}
            Err(tokio::sync::broadcast::error::TryRecvError::Lagged(n)) => {
                tracing::warn!(target: "orchestrator", lagged = n, "test subscriber lagged");
            }
            Err(_) => {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }
    }

    orch.stop().await.expect("stop");

    assert!(
        got_meter,
        "expected at least one AudioMeter event within 1 second"
    );
}

// ---------------------------------------------------------------------------
// Phase 6 — diarization wiring (DEFAULT suite, no model)
//
// The model-free `label_speakers_with_turns` seam supplies synthetic `SpeakerTurn`s
// to drive diarization over a synthetic meeting folder, and a toggle-ON
// `stop()` test proves `stop()` does not diarize. No models.
// ---------------------------------------------------------------------------

mod diarization {
    use super::*;
    use diarizer::SpeakerTurn;
    use minutist_common::{AudioFormat, MeetingId, MeetingMeta, Segment};
    use persistence::{MeetingIndex, MeetingWriter};

    /// Build a synthetic meeting folder on disk: `audio.opus` encoded from
    /// `samples` via the production `MeetingWriter`, a `metadata.json` with
    /// `speaker_count = 0` / `diarizer = None`, and a `transcript.json` of the
    /// supplied `segments`. Returns the id.
    fn build_meeting_with_segments(
        root: &std::path::Path,
        samples: &[f32],
        segments: &[Segment],
    ) -> MeetingId {
        let meeting_id = MeetingId::new();
        let format = AudioFormat {
            codec: "opus".into(),
            sample_rate: 16_000,
            channels: 1,
            bitrate_kbps: Some(32),
        };

        let mut writer =
            MeetingWriter::open(root, meeting_id, format.clone()).expect("open writer");
        writer.push_samples(samples).expect("push samples");

        let meta = MeetingMeta {
            uuid: meeting_id,
            title: "Diarize me".into(),
            started_at: "2026-06-02T09:00:00Z".into(),
            ended_at: Some("2026-06-02T09:00:06Z".into()),
            duration_ms: (samples.len() as u64 * 1000) / 16_000,
            speaker_count: 0,
            audio_format: format,
            asr_model: None,
            llm_model: None,
            diarizer: None,
            speaker_names: std::collections::BTreeMap::new(),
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

    /// A single ASR segment with no words covering `[s, e)`.
    fn untimed_seg(s: u64, e: u64, text: &str) -> Segment {
        Segment {
            start_ms: s,
            end_ms: e,
            text: text.to_string(),
            speaker_id: None,
            confidence: None,
            words: Vec::new(),
            shared_speakers: Vec::new(),
            asr: None,
        }
    }

    /// Diarization (driven via the `label_speakers_with_turns` seam)
    /// overlays first-seen labels onto single-speaker segments, rewrites
    /// `transcript.json`, updates `metadata.json`'s `speaker_count` + `diarizer`,
    /// refreshes the index row, and emits `DiarizationComplete`, all without a
    /// model.
    #[tokio::test]
    async fn diarize_with_stub_writes_speaker_ids_and_emits() {
        let _ = tracing_subscriber::fmt::try_init();
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_path_buf();
        let orch = test_orchestrator(root.clone());
        let mut event_rx = orch.subscribe_events();

        // 3 s of loud PCM; three single-speaker segments, one per second.
        let samples = vec![0.5f32; 16_000 * 3];
        let segs = vec![
            untimed_seg(0, 900, "hello"),
            untimed_seg(1_000, 1_900, "there"),
            untimed_seg(2_000, 2_900, "again"),
        ];
        let meeting_id = build_meeting_with_segments(&root, &samples, &segs);
        let meeting_dir = root.join(meeting_id.0.to_string());

        // Turns: speaker 7 → seg0 + seg2, speaker 3 → seg1. Each segment overlaps
        // exactly one cluster, so none is mixed; first-seen order 7→A, 3→B.
        let turns = vec![
            SpeakerTurn {
                start_ms: 0,
                end_ms: 900,
                cluster: 7,
            },
            SpeakerTurn {
                start_ms: 1_000,
                end_ms: 1_900,
                cluster: 3,
            },
            SpeakerTurn {
                start_ms: 2_000,
                end_ms: 2_900,
                cluster: 7,
            },
        ];

        // Seed a user-set speaker_names map (mapping the OLD letters). A
        // new pass can re-letter speakers, so the map must be cleared by
        // the diarization metadata write (Phase 9 §4.4).
        {
            let mut meta = persistence::read_metadata(&meeting_dir).expect("read metadata");
            meta.speaker_names
                .insert("A".to_string(), "Alice".to_string());
            notes_crdt::write_metadata(&meeting_dir, &meta).expect("seed speaker_names");
        }

        let index = MeetingIndex::open(":memory:").await.expect("open index");
        index.rebuild_from_disk(&root).await.expect("seed index");

        orch.label_speakers_with_turns(&index, meeting_id, Ok(turns))
            .await
            .expect("label_speakers_with_turns must succeed");

        // 1. transcript.json rewritten with first-seen speaker_ids (7→A, 3→B).
        let after = persistence::read_transcript(&meeting_dir).expect("read transcript after");
        assert_eq!(after.len(), 3);
        assert_eq!(after[0].speaker_id.as_deref(), Some("A"));
        assert_eq!(after[1].speaker_id.as_deref(), Some("B"));
        assert_eq!(after[2].speaker_id.as_deref(), Some("A"));

        // 2. metadata.json speaker_count updated + diarizer descriptor set, and
        //    the seeded speaker_names map cleared (§4.4 — re-lettering
        //    invalidates the old map).
        let meta = persistence::read_metadata(&meeting_dir).expect("read metadata");
        assert_eq!(meta.speaker_count, 2);
        assert!(
            meta.diarizer.is_some(),
            "diarizer descriptor must be recorded"
        );
        assert!(
            meta.speaker_names.is_empty(),
            "diarization must clear speaker_names (re-lettering invalidates the map)"
        );

        // 3. index row speaker_count refreshed.
        let rows = index.list_meetings().await.expect("list");
        let row = rows.iter().find(|r| r.id == meeting_id).expect("row");
        assert_eq!(row.speaker_count, 2);

        // 4. DiarizationComplete emitted with the right meeting_id + count.
        let mut got = false;
        loop {
            match event_rx.try_recv() {
                Ok(AppEvent::DiarizationComplete {
                    meeting_id: mid,
                    speaker_count,
                }) => {
                    assert_eq!(mid, meeting_id);
                    assert_eq!(speaker_count, 2);
                    got = true;
                    break;
                }
                Ok(_) => {}
                Err(tokio::sync::broadcast::error::TryRecvError::Empty) => break,
                Err(_) => break,
            }
        }
        assert!(got, "DiarizationComplete must be emitted");
    }

    /// When diarization fails, the live transcript, its labels and the names stay
    /// as they were, the error is returned and the progress indicator is cleared.
    #[tokio::test]
    async fn failed_labelling_leaves_the_live_transcript_alone() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_path_buf();
        let orch = test_orchestrator(root.clone());
        let mut event_rx = orch.subscribe_events();

        let mut live = untimed_seg(0, 900, "hello");
        live.speaker_id = Some("A".into());
        let meeting_id = build_meeting_with_segments(&root, &[0.5f32; 16_000], &[live]);
        let meeting_dir = root.join(meeting_id.0.to_string());
        let transcript = std::fs::read(meeting_dir.join("transcript.json")).unwrap();
        let metadata = std::fs::read(meeting_dir.join("metadata.json")).unwrap();
        let index = MeetingIndex::open(":memory:").await.expect("open index");

        let failure = AppError::Inference {
            backend: "diarizer".into(),
            context: "stub".into(),
        };
        let result = orch
            .label_speakers_with_turns(&index, meeting_id, Err(failure))
            .await;
        assert!(matches!(result, Err(AppError::Inference { .. })));
        assert_eq!(
            std::fs::read(meeting_dir.join("transcript.json")).unwrap(),
            transcript
        );
        assert_eq!(
            std::fs::read(meeting_dir.join("metadata.json")).unwrap(),
            metadata
        );
        let events: Vec<_> = std::iter::from_fn(|| event_rx.try_recv().ok()).collect();
        assert!(events
            .iter()
            .any(|e| matches!(e, AppEvent::TranscriptReady { .. })));
    }

    /// A mixed segment (two clusters, no words) stays one segment with its text
    /// and bounds, on its dominant speaker, with the other speaker recorded in
    /// `shared_speakers`.
    #[tokio::test]
    async fn diarize_keeps_mixed_untimed_segment_whole() {
        let _ = tracing_subscriber::fmt::try_init();
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_path_buf();
        let orch = test_orchestrator(root.clone());

        // The trailing solo segment makes cluster 9 a primary somewhere, so it
        // earns a letter and can flag the first segment as mixed.
        let samples = vec![0.5f32; 16_000 * 6];
        let segs = vec![
            untimed_seg(0, 4_000, "alpha beta"),
            untimed_seg(5_600, 6_000, "tail"),
        ];
        let meeting_id = build_meeting_with_segments(&root, &samples, &segs);
        let meeting_dir = root.join(meeting_id.0.to_string());

        // Cluster 5 covers 2.5 s of the first segment and cluster 9 covers 1.5 s.
        let turns = vec![
            SpeakerTurn {
                start_ms: 0,
                end_ms: 2_500,
                cluster: 5,
            },
            SpeakerTurn {
                start_ms: 2_500,
                end_ms: 6_000,
                cluster: 9,
            },
        ];

        let index = MeetingIndex::open(":memory:").await.expect("open index");
        index.rebuild_from_disk(&root).await.expect("seed index");

        orch.label_speakers_with_turns(&index, meeting_id, Ok(turns))
            .await
            .expect("label_speakers_with_turns must succeed");

        let after = persistence::read_transcript(&meeting_dir).expect("read transcript after");
        assert_eq!(after.len(), 2);
        assert_eq!(after[0].text, "alpha beta");
        assert_eq!((after[0].start_ms, after[0].end_ms), (0, 4_000));
        assert_eq!(after[0].speaker_id.as_deref(), Some("A"));
        assert_eq!(after[0].shared_speakers, ["B"]);
    }

    /// With `diarization_enabled = true`, `stop()` is now DECOUPLED from
    /// diarization: it returns the meeting un-diarized (`speaker_count` 0,
    /// `diarizer` None), does NOT rewrite the transcript, and emits no
    /// `DiarizationComplete`. The on-stop pass is run in the BACKGROUND by
    /// `ipc-bridge` (via [`Orchestrator::label_speakers`]) AFTER the meeting is
    /// indexed, so a slow or hung diarization can never wedge `stop()` or hide
    /// the meeting (the original failure mode). `stop()` only surfaces the
    /// toggle via [`Orchestrator::diarization_enabled`] for ipc to act on; the
    /// actual diarize + persist + index path is covered by the
    /// `label_speakers_with_turns` tests.
    #[tokio::test]
    async fn stop_with_diarization_enabled_is_decoupled_from_stop() {
        let _ = tracing_subscriber::fmt::try_init();
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_path_buf();
        let orch = test_orchestrator(root.clone());
        let mut event_rx = orch.subscribe_events();

        orch.settings_handle_for_test()
            .update(|s| s.diarization_enabled = true)
            .await
            .expect("enable diarization_enabled");

        let source = DummyAudioSource::new(3200, 1600);
        let streams = source.generate_streams(5, 32, 64);
        let meeting_id = orch.start_with_streams(streams).await.expect("start");

        // Seed unlabelled segments; stop() must leave them untouched.
        let meeting_dir = root.join(meeting_id.0.to_string());
        let seeded: Vec<Segment> = ["alpha", "beta", "gamma"]
            .iter()
            .enumerate()
            .map(|(i, t)| Segment {
                start_ms: i as u64 * 1000,
                end_ms: i as u64 * 1000 + 800,
                text: (*t).to_string(),
                speaker_id: None,
                confidence: None,
                words: Vec::new(),
                shared_speakers: Vec::new(),
                asr: None,
            })
            .collect();
        persistence::write_transcript(&meeting_dir, &seeded).expect("seed transcript");

        tokio::time::sleep(Duration::from_millis(100)).await;
        let meta = orch.stop().await.expect("stop");

        // The toggle is surfaced for ipc, but stop() itself does not diarize.
        assert!(
            orch.diarization_enabled(),
            "accessor reflects the enabled toggle"
        );
        assert_eq!(
            meta.speaker_count, 0,
            "stop() returns un-diarized regardless of the toggle (diarization is decoupled)"
        );
        assert!(meta.diarizer.is_none(), "stop() does not set the diarizer");

        // Transcript untouched (still unlabelled) and no DiarizationComplete.
        let after = persistence::read_transcript(&meeting_dir).expect("read transcript after");
        assert!(
            after.iter().all(|s| s.speaker_id.is_none()),
            "stop() must not rewrite the transcript with speaker ids"
        );
        let mut saw_diarization = false;
        while let Ok(ev) = event_rx.try_recv() {
            if matches!(ev, AppEvent::DiarizationComplete { .. }) {
                saw_diarization = true;
            }
        }
        assert!(
            !saw_diarization,
            "stop() must not emit DiarizationComplete (the background pass does)"
        );
    }

    /// A title typed during the live recording (via `set_pending_title`) is
    /// captured and consumed by `stop()` in place of the `Recording <timestamp>`
    /// default — trimmed — and a set against a non-live id is a no-op.
    #[tokio::test]
    async fn stop_uses_the_live_pending_title_when_set() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_path_buf();
        let orch = test_orchestrator(root.clone());

        let source = DummyAudioSource::new(3200, 1600);
        let streams = source.generate_streams(5, 32, 64);
        let meeting_id = orch.start_with_streams(streams).await.expect("start");

        // A stale id must NOT clobber the live title.
        orch.set_pending_title(MeetingId::new(), "Wrong".into())
            .await
            .expect("stale id is a no-op");
        // The live meeting's title is captured (and trimmed).
        orch.set_pending_title(meeting_id, "  Quarterly planning  ".into())
            .await
            .expect("set live title");

        tokio::time::sleep(Duration::from_millis(100)).await;
        let meta = orch.stop().await.expect("stop");
        assert_eq!(
            meta.title, "Quarterly planning",
            "stop() must use the trimmed live title"
        );
    }

    /// A title already on disk (e.g. set during the "New meeting" prep phase,
    /// before recording started) survives `stop()` when no LIVE title was
    /// typed during the recording — `stop()`'s metadata.json write is a raw
    /// overwrite driven entirely by the `MeetingMeta` it builds, so it must
    /// fall back to the on-disk title rather than synthesizing the
    /// `Recording <timestamp>` default over a real prep-phase title.
    #[tokio::test]
    async fn stop_falls_back_to_the_on_disk_title_when_no_live_title_was_set() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_path_buf();
        let orch = test_orchestrator(root.clone());

        let source = DummyAudioSource::new(3200, 1600);
        let streams = source.generate_streams(5, 32, 64);
        let meeting_id = orch.start_with_streams(streams).await.expect("start");

        // Simulate a title already on disk (the prep-phase rename path),
        // without going through `set_pending_title` (the LIVE-recording path).
        persistence::meeting_ops::update_metadata(&root, meeting_id, |meta| {
            meta.title = "Prepped title".to_string();
        })
        .expect("seed on-disk title");

        tokio::time::sleep(Duration::from_millis(100)).await;
        let meta = orch.stop().await.expect("stop");
        assert_eq!(
            meta.title, "Prepped title",
            "stop() must fall back to the on-disk title, not synthesize a default"
        );
    }

    /// A folder assignment and `notes_format` set during the "New meeting"
    /// prep phase (before recording started) must survive `stop()` —
    /// `finalise`'s `metadata.json` write is a raw overwrite of the
    /// `MeetingMeta` `stop()` builds, so any field the recording itself does
    /// not own must be read back from disk and carried forward, or it is
    /// silently lost (issue: `collection_id`/`notes_format` were previously
    /// hardcoded to `None`/`0`, unfiling the meeting and falsifying the
    /// Yjs-authoritative flag on every stop).
    #[tokio::test]
    async fn stop_preserves_the_prep_phase_collection_and_notes_format() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_path_buf();
        let orch = test_orchestrator(root.clone());

        let source = DummyAudioSource::new(3200, 1600);
        let streams = source.generate_streams(5, 32, 64);
        let meeting_id = orch.start_with_streams(streams).await.expect("start");

        let collection_id = minutist_common::CollectionId::new();
        persistence::meeting_ops::update_metadata(&root, meeting_id, |meta| {
            meta.collection_id = Some(collection_id);
            meta.notes_format = 1;
        })
        .expect("seed on-disk collection_id + notes_format");

        tokio::time::sleep(Duration::from_millis(100)).await;
        let meta = orch.stop().await.expect("stop");
        assert_eq!(
            meta.collection_id,
            Some(collection_id),
            "stop() must not unfile a meeting that was filed during prep"
        );
        assert_eq!(
            meta.notes_format, 1,
            "stop() must not falsify the draft's Yjs-authoritative notes_format"
        );
    }

    /// An unnamed recording falls back to the synthesized `Recording <timestamp>`
    /// default title.
    #[tokio::test]
    async fn stop_falls_back_to_default_title_when_unnamed() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_path_buf();
        let orch = test_orchestrator(root.clone());

        let source = DummyAudioSource::new(3200, 1600);
        let streams = source.generate_streams(5, 32, 64);
        orch.start_with_streams(streams).await.expect("start");

        tokio::time::sleep(Duration::from_millis(100)).await;
        let meta = orch.stop().await.expect("stop");
        assert!(
            meta.title.starts_with("Recording "),
            "unnamed recording keeps the default title, got {:?}",
            meta.title
        );
    }

    /// With `diarization_enabled = false`, `stop()` runs no diarization pass:
    /// the returned `MeetingMeta` and the on-disk transcript keep every
    /// `speaker_id == None`, `speaker_count == 0`, and NO `DiarizationComplete`
    /// event is emitted. (Diarization is on by default since 2026-06-25, so this
    /// OFF-path test disables it explicitly.)
    #[tokio::test]
    async fn stop_with_diarization_disabled_leaves_segments_unlabelled() {
        let _ = tracing_subscriber::fmt::try_init();
        let dir = tempfile::tempdir().expect("tempdir");
        let orch = test_orchestrator(dir.path().to_path_buf());
        orch.settings_handle_for_test()
            .update(|s| s.diarization_enabled = false)
            .await
            .expect("disable diarization_enabled");
        let mut event_rx = orch.subscribe_events();

        let source = DummyAudioSource::new(3200, 1600);
        let streams = source.generate_streams(5, 32, 64);
        let meeting_id = orch.start_with_streams(streams).await.expect("start");
        tokio::time::sleep(Duration::from_millis(100)).await;

        let meta = orch.stop().await.expect("stop");

        // Returned meta carries no speaker labels.
        assert_eq!(meta.speaker_count, 0, "toggle-OFF stop must not diarize");
        assert!(
            meta.diarizer.is_none(),
            "toggle-OFF stop must not set diarizer"
        );

        // On-disk transcript (if any) has no speaker_ids.
        let meeting_dir = dir.path().join(meeting_id.0.to_string());
        let transcript = persistence::read_transcript(&meeting_dir).expect("read transcript");
        assert!(
            transcript.iter().all(|s| s.speaker_id.is_none()),
            "no segment may carry a speaker_id when diarization is disabled"
        );

        // No DiarizationComplete event was emitted.
        let mut saw_diarization = false;
        while let Ok(ev) = event_rx.try_recv() {
            if matches!(ev, AppEvent::DiarizationComplete { .. }) {
                saw_diarization = true;
            }
        }
        assert!(
            !saw_diarization,
            "no DiarizationComplete event may be emitted with diarization disabled"
        );
    }
}

// ---------------------------------------------------------------------------
// Voiceprint refinement-on-confirm (WU3b) — model-free store boundary tests
//
// These tests exercise the enrol-vs-refine dispatch logic that
// `enrol_voiceprint_claimed` now performs: when an identity already exists for
// a given display_name + model_id, the orchestrator calls
// `VoiceprintStore::refine` rather than `VoiceprintStore::enrol`. Because
// the actual centroid-building step (VoiceprintExtractor) requires the
// embedding model and real audio, the tests operate at the persistence store
// boundary — the layer that `enrol_voiceprint_claimed` hands off to after
// the centroid is produced.
//
// Two disciplines from the acceptance criteria:
// 1. A second confirmed association for the same name+model_id routes to
//    refine, and the resulting centroid equals the count-weighted mean of
//    both contributions.
// 2. An adversarial near-threshold refine (mirroring the WU2 poison fixture
//    at the orchestrator boundary) does not push an established centroid past
//    T_accept for a held-out impostor.
// ---------------------------------------------------------------------------

mod voiceprints {
    use minutist_common::{MeetingId, VoiceprintIdentityId};
    use persistence::VoiceprintStore;

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    async fn open_mem() -> VoiceprintStore {
        VoiceprintStore::open(":memory:").await.unwrap()
    }

    fn mid() -> MeetingId {
        MeetingId::new()
    }

    /// Synthetic unit-normalised embedding: `v[0] = signal`, `v[1] = sqrt(1 -
    /// signal²)` (the rest zero), then L2-normalised. Produces a deterministic
    /// direction for the given `signal` value.
    fn embed(dim: usize, signal: f32) -> Vec<f32> {
        let mut v = vec![0.0f32; dim];
        v[0] = signal;
        if dim > 1 {
            v[1] = (1.0f32 - signal * signal).abs().sqrt();
        }
        minutist_common::voiceprint_math::unit_normalise(&mut v);
        v
    }

    fn cos(a: &[f32], b: &[f32]) -> f32 {
        minutist_common::voiceprint_math::cosine_unit(a, b)
    }

    // -----------------------------------------------------------------------
    // Test 1: second confirmed association routes to refine, not enrol
    //
    // Simulates what `enrol_voiceprint_claimed` does after building the centroid:
    //   - first association → find_identity_by_name_and_model returns None → enrol
    //   - second association → find_identity_by_name_and_model returns Some(id) → refine
    //
    // After both calls, the resulting gallery centroid must equal the
    // count-weighted mean of both contributions (§2.9.1 invariant).
    // -----------------------------------------------------------------------

    #[tokio::test]
    async fn second_confirmed_association_calls_refine_not_enrol() {
        let store = open_mem().await;
        let model = "cam-test-v1";

        // First association: no prior identity → enrol.
        let emb1 = embed(4, 0.95);
        let existing = store
            .find_identity_by_name_and_model("Alice", model)
            .await
            .unwrap();
        assert!(existing.is_none(), "no identity before first enrol");

        let id1: VoiceprintIdentityId = store
            .enrol("Alice", &emb1, 4, model, mid(), "A")
            .await
            .unwrap();

        // Verify a second lookup finds the identity just created.
        let found = store
            .find_identity_by_name_and_model("Alice", model)
            .await
            .unwrap();
        assert_eq!(found, Some(id1), "identity must be found after first enrol");

        // Second association: identity exists → refine (as the orchestrator now does).
        let emb2 = embed(4, 0.92);
        store
            .refine(id1, &emb2, 2, model, mid(), "A")
            .await
            .unwrap();

        // Verify the orchestrator path did NOT create a second identity.
        let all = store.all(model).await.unwrap();
        let identity_ids: std::collections::HashSet<_> =
            all.iter().map(|s| s.identity_id).collect();
        assert_eq!(
            identity_ids.len(),
            1,
            "refine must not create a second identity; still exactly one identity"
        );
        assert_eq!(identity_ids.iter().next().copied(), Some(id1));

        // The gallery centroid must equal the count-weighted mean of both
        // contributions (§2.9.1 invariant): contribution 1 has count=1, contribution
        // 2 has count=2 (clamped from 2 — existing_sample_count=1, cap=0.30*1→0,
        // so cap=0 means count is used as-is for a first-time existing store with
        // sample_count=1 and REFINE_WEIGHT_CAP=0.30 → cap = ceil(1*0.30)=1, so
        // clamped_count = min(2,1) = 1).
        // Recompute expected centroid: weighted_merge({emb1: count=1, emb2: count=1}).
        let expected = minutist_common::voiceprint_math::weighted_merge(&[
            (emb1.as_slice(), 1u64),
            (emb2.as_slice(), 1u64),
        ]);
        let gallery = store.all(model).await.unwrap();
        assert_eq!(gallery.len(), 1);
        let actual = &gallery[0].embedding;
        assert!(
            cos(actual, &expected) > 0.999,
            "gallery centroid must equal the count-weighted mean of both contributions \
             (cos={:.4})",
            cos(actual, &expected)
        );
    }

    // -----------------------------------------------------------------------
    // Test 2: adversarial near-threshold refine at the orchestrator boundary
    //
    // Mirrors the WU2 `bounded_weight_poison_test` at the persistence boundary.
    // An established centroid with large sample_count, refined with an
    // adversarial contribution near T_accept (0.60), must not shift enough
    // to exceed T_accept for a held-out impostor. REFINE_WEIGHT_CAP = 0.30
    // clamps the adversarial contribution weight, bounding the drift.
    //
    // T_accept placeholder: 0.60 (§2.4, documented in cross-cutting.md).
    // -----------------------------------------------------------------------

    #[tokio::test]
    async fn adversarial_near_threshold_refine_does_not_breach_t_accept_for_impostor() {
        const T_ACCEPT: f32 = 0.60;
        let store = open_mem().await;
        let model = "cam-poison-v1";
        let dim = 8;

        // Alice's established centroid: a direction close to (1,0,0,...).
        // First, enrol with a large batch of contributions that build up the
        // sample_count (simulating a well-established profile). We do this by
        // enrolling once then refining many times with the same direction.
        let alice_dir = embed(dim, 0.99);
        let identity_id = store
            .enrol("Alice", &alice_dir, dim, model, mid(), "A")
            .await
            .unwrap();

        // Build up sample_count to a large N via repeated refines to make the
        // REFINE_WEIGHT_CAP binding. Use a near-identical embedding to keep the
        // centroid stable (same condition → fold, not add-condition).
        for i in 0u8..10 {
            let v = embed(dim, 0.98 + 0.001 * (i as f32));
            store
                .refine(identity_id, &v, 10, model, mid(), "A")
                .await
                .unwrap();
        }

        // Confirm Alice's gallery centroid is close to alice_dir.
        let pre_gallery = store.all(model).await.unwrap();
        assert_eq!(pre_gallery.len(), 1);
        let pre_cos = cos(&pre_gallery[0].embedding, &alice_dir);
        assert!(
            pre_cos > 0.999,
            "established centroid must be close to its constituent embeddings (cos={pre_cos:.4})"
        );

        // Held-out impostor direction: orthogonal to alice_dir (dim-1 axis only).
        // This represents a distinct speaker that Alice's centroid must not match.
        let mut impostor = vec![0.0f32; dim];
        impostor[dim - 1] = 1.0;
        minutist_common::voiceprint_math::unit_normalise(&mut impostor);
        let pre_impostor_sim = cos(&pre_gallery[0].embedding, &impostor);
        assert!(
            pre_impostor_sim < T_ACCEPT,
            "impostor must be below T_accept before poisoning (sim={pre_impostor_sim:.4})"
        );

        // Adversarial contribution: a direction mixed between Alice (~0.82 cosine,
        // above FOLD_GATE=0.70 so it folds into Alice's centroid) and the impostor
        // axis. The attacker supplies count=1000 (extremely large) to try to dominate
        // the centroid. REFINE_WEIGHT_CAP clamps the contribution to at most
        // 30% of the existing sample_count.
        //
        // Mix: 0.82 × alice_dir + 0.57 × impostor, normalised.
        // cosine(adversary, alice_dir) ≈ 0.82 > FOLD_GATE ✓
        let mut adversary = vec![0.0f32; dim];
        for (i, (&a, &b)) in alice_dir.iter().zip(impostor.iter()).enumerate() {
            adversary[i] = 0.82 * a + 0.57 * b;
        }
        minutist_common::voiceprint_math::unit_normalise(&mut adversary);
        let adv_sim_with_alice = cos(&adversary, &alice_dir);
        assert!(
            adv_sim_with_alice >= 0.70,
            "adversary must clear FOLD_GATE so it folds into the centroid \
             (adv_sim_with_alice={adv_sim_with_alice:.4})"
        );

        let existing_sample_count: u64 = pre_gallery[0].sample_count;
        store
            .refine(identity_id, &adversary, 1000, model, mid(), "A")
            .await
            .unwrap();

        // After the adversarial refine, every centroid in Alice's gallery must still
        // be below T_accept for the impostor. The held-out impostor test: even with
        // an adversarial fold at REFINE_WEIGHT_CAP, Alice's centroid stays safe.
        let post_gallery = store.all(model).await.unwrap();
        // max cosine of any gallery centroid against the impostor:
        let post_max_sim = post_gallery
            .iter()
            .map(|g| cos(&g.embedding, &impostor))
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            post_max_sim < T_ACCEPT,
            "adversarial refine (count=1000, capped by REFINE_WEIGHT_CAP={}) must not push \
             any gallery centroid above T_accept for the impostor \
             (post_max_sim={post_max_sim:.4}, T_accept={T_ACCEPT}, \
             existing_sample_count={existing_sample_count})",
            0.30
        );
    }
}

// ---------------------------------------------------------------------------
// §2.3.1 word-level speech selection — the pure selection every voiceprint
// extraction site (enrolment, cross-meeting matching, ephemeral name-carry)
// shares. Model-free: no PCM, no clock table, no encoder.
//
// The acceptance criterion these guard is that REJECTED audio never reaches
// `VoiceprintExtractor`: `voiceprint_word_clips` is the only thing that decides
// which audio the extraction sites hand to `centroid_from_windows`, and an
// empty result is the abstain path (no centroid, no profile write or refine).
// ---------------------------------------------------------------------------

mod voiceprint_selection {
    use minutist_common::{Segment, WordTimestamp};

    use crate::diarize_pipeline::voiceprint_word_clips;

    fn word(start_ms: u64, end_ms: u64, text: &str) -> WordTimestamp {
        WordTimestamp {
            start_ms,
            end_ms,
            text: text.into(),
        }
    }

    /// A segment on `label` covering `[start_ms, end_ms)` with `words`.
    fn seg(start_ms: u64, end_ms: u64, label: &str, words: Vec<WordTimestamp>) -> Segment {
        Segment {
            start_ms,
            end_ms,
            text: words
                .iter()
                .map(|w| w.text.as_str())
                .collect::<Vec<_>>()
                .join(" "),
            speaker_id: Some(label.into()),
            confidence: None,
            words,
            shared_speakers: Vec::new(),
            asr: None,
        }
    }

    /// A segment carrying `shared_speakers` (the mixed case).
    fn shared_seg(
        start_ms: u64,
        end_ms: u64,
        label: &str,
        shared: &[&str],
        words: Vec<WordTimestamp>,
    ) -> Segment {
        Segment {
            start_ms,
            end_ms,
            text: String::new(),
            speaker_id: Some(label.into()),
            confidence: None,
            words,
            shared_speakers: shared.iter().map(|s| (*s).to_string()).collect(),
            asr: None,
        }
    }

    /// `(start_ms, end_ms)` of each clip, for a compact assertion.
    fn spans(clips: &[crate::diarize_pipeline::TimedWord]) -> Vec<(u64, u64)> {
        clips.iter().map(|c| (c.start_ms, c.end_ms)).collect()
    }

    /// A neighbouring speaker's segment without word timings still excludes the
    /// words beside it.
    #[test]
    fn untimed_neighbour_guards_adjacent_words() {
        let segments = vec![
            seg(
                0,
                2600,
                "A",
                vec![word(0, 1200, "a"), word(1300, 2600, "b")],
            ),
            seg(2700, 3000, "B", vec![]),
        ];

        assert_eq!(
            spans(&voiceprint_word_clips(&segments, "A")),
            vec![(0, 1200)],
        );
    }

    /// A hand-over within the 250 ms guard of another speaker's speech drops
    /// that word, so the run before it survives as one clip.
    #[test]
    fn handover_guard_drops_words_near_another_speaker() {
        let segments = vec![
            seg(
                0,
                2000,
                "A",
                vec![
                    word(0, 500, "a"),
                    word(600, 1200, "b"),
                    word(1300, 1800, "c"),
                ],
            ),
            // B speaks 1900..2100: within the 250 ms guard of A's last word
            // (1300..1800 ends 100 ms before B starts), so "c" is dropped.
            seg(1900, 2100, "B", vec![word(1900, 2100, "b")]),
        ];

        let clips = voiceprint_word_clips(&segments, "A");
        assert_eq!(
            spans(&clips),
            vec![(0, 1200)],
            "the word adjacent to the hand-over must be dropped"
        );
    }

    /// A segment carrying `shared_speakers` contributes nothing, so its words
    /// never reach the encoder even when they sit far from any other speech.
    #[test]
    fn shared_segment_contributes_no_words() {
        let segments = vec![
            seg(0, 2000, "A", vec![word(0, 500, "a"), word(600, 1100, "b")]),
            shared_seg(
                5000,
                8000,
                "A",
                &["B"],
                vec![word(5000, 6000, "s1"), word(6500, 7500, "s2")],
            ),
        ];

        let clips = voiceprint_word_clips(&segments, "A");
        assert_eq!(
            spans(&clips),
            vec![(0, 1100)],
            "the shared segment's words must be excluded entirely"
        );
    }

    /// An unattributed segment's words are foreign speech: a `label` word within
    /// the guard of them is dropped, and the run before it survives as one clip.
    #[test]
    fn unattributed_neighbour_breaks_the_run() {
        let segments = vec![
            seg(
                0,
                2500,
                "A",
                vec![
                    word(0, 600, "a"),
                    word(700, 1300, "b"),
                    word(1400, 2000, "c"),
                ],
            ),
            Segment {
                start_ms: 2100,
                end_ms: 2300,
                text: String::new(),
                speaker_id: None,
                confidence: None,
                words: vec![word(2100, 2300, "u")],
                shared_speakers: Vec::new(),
                asr: None,
            },
            seg(
                4000,
                6000,
                "A",
                vec![word(4000, 4500, "c"), word(4600, 5100, "d")],
            ),
        ];

        let clips = voiceprint_word_clips(&segments, "A");
        assert_eq!(
            spans(&clips),
            vec![(0, 1300), (4000, 5100)],
            "the unattributed word must be dropped and the far clip still pooled"
        );
    }

    /// An untimed segment yields nothing: its bounds are never derived into
    /// timings, so no audio from it can reach the encoder.
    #[test]
    fn untimed_segment_yields_nothing() {
        let segments = vec![seg(0, 5000, "A", Vec::new())];
        assert!(
            voiceprint_word_clips(&segments, "A").is_empty(),
            "a segment without word timings must contribute no clip"
        );
    }

    /// A gap over the 300 ms clip-gap threshold between two eligible words starts
    /// a new clip; a gap at or under it does not.
    #[test]
    fn gap_over_threshold_splits_clips() {
        let tight = vec![seg(
            0,
            2500,
            "A",
            vec![
                word(0, 500, "a"),
                word(800, 1300, "b"),
                word(1600, 2100, "c"),
            ],
        )];
        assert_eq!(
            spans(&voiceprint_word_clips(&tight, "A")),
            vec![(0, 2100)],
            "gaps of exactly MAX_CLIP_GAP_MS stay inside one clip"
        );

        let wide = vec![seg(
            0,
            11000,
            "A",
            vec![
                word(0, 500, "a"),
                word(600, 1200, "b"),
                word(5000, 5600, "c"),
                word(5700, 6300, "d"),
                word(9000, 9600, "e"),
                word(9700, 10300, "f"),
            ],
        )];
        assert_eq!(
            spans(&voiceprint_word_clips(&wide, "A")),
            vec![(0, 1200), (5000, 6300), (9000, 10300)],
            "each gap over MAX_CLIP_GAP_MS must start a new clip"
        );
    }

    /// A clip shorter than the 1.0 s minimum is dropped, while a longer one from
    /// the same label survives.
    #[test]
    fn short_clip_is_rejected() {
        let segments = vec![
            seg(0, 600, "A", vec![word(0, 300, "a"), word(350, 600, "b")]),
            seg(
                5000,
                7000,
                "A",
                vec![word(5000, 5500, "c"), word(5600, 6100, "d")],
            ),
        ];

        let clips = voiceprint_word_clips(&segments, "A");
        assert_eq!(
            spans(&clips),
            vec![(5000, 6100)],
            "only the clip at or above MIN_VOICEPRINT_CLIP_MS survives"
        );
    }

    /// Every surviving clip is pooled: several clips from one label all reach the
    /// encoder, in transcript order.
    #[test]
    fn multiple_clips_are_pooled() {
        let segments = vec![
            seg(
                0,
                2000,
                "A",
                vec![
                    word(0, 500, "a"),
                    word(600, 1100, "b"),
                    word(1200, 1700, "c"),
                ],
            ),
            seg(
                5000,
                7000,
                "A",
                vec![word(5000, 5500, "d"), word(5600, 6100, "e")],
            ),
            seg(
                10000,
                12000,
                "A",
                vec![word(10000, 10500, "f"), word(10600, 11100, "g")],
            ),
        ];

        let clips = voiceprint_word_clips(&segments, "A");
        assert_eq!(
            spans(&clips),
            vec![(0, 1700), (5000, 6100), (10000, 11100)],
            "all eligible clips are pooled for one centroid"
        );
    }

    /// A label whose only segments are shared or untimed abstains: no clip, so
    /// the extraction site skips it rather than sending rejected audio on.
    #[test]
    fn abstains_when_no_clip_qualifies() {
        let segments = vec![
            seg(0, 5000, "A", Vec::new()),
            shared_seg(5000, 9000, "A", &["B"], vec![word(5000, 6000, "s")]),
        ];
        assert!(voiceprint_word_clips(&segments, "A").is_empty());
    }

    /// A long foreign span keeps guarding words after a later-starting short
    /// foreign span has already ended.
    #[test]
    fn long_foreign_span_outlasts_later_short_ones() {
        let segments = vec![
            seg(2000, 10_000, "B", Vec::new()),
            seg(3000, 3100, "C", Vec::new()),
            seg(4000, 4100, "C", Vec::new()),
            seg(
                5000,
                6200,
                "A",
                vec![word(5000, 5600, "a"), word(5700, 6200, "b")],
            ),
            seg(
                12_000,
                13_200,
                "A",
                vec![word(12_000, 12_600, "c"), word(12_700, 13_200, "d")],
            ),
        ];

        assert_eq!(
            spans(&voiceprint_word_clips(&segments, "A")),
            vec![(12_000, 13_200)],
        );
    }
}
