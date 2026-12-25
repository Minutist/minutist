//! Timeline-coherence regression tests for the TIMELINE-DRIFT cluster.
//!
//! These exercise the pause-EXCLUDING-timeline contract end to end
//! (`architecture/cross-cutting.md` — "Notes paragraph-anchor clock"):
//!
//! - **Coherence (#1 + #3 + #4):** a meeting recorded WITH a pause produces live
//!   `Segment::start_ms` on the pause-EXCLUDING capture clock. Re-transcribing
//!   the same meeting (decoding the pause-INCLUDING `audio.opus`) must produce
//!   timestamps on that SAME timeline — i.e. the offline pre-skip trim (#1), VAD
//!   re-alignment (#3), and pause-exclusion (#4) together keep the offline
//!   transcript anchored where the live one was.
//! - **Offline-op claim race (#5):** two concurrent `re_transcribe` calls — only
//!   one runs; the other is rejected with `AppError::InvalidInput`.
//! - **Stop-from-Paused flush (#6):** stopping while paused still flushes the
//!   end-of-stream VAD segment, so the last utterance is not lost.
//!
//! All tests run in the DEFAULT suite (no model env vars): the live + offline
//! paths use the real Silero VAD over the committed LibriSpeech fixture with a
//! `StubAsrBackend`, whose returned `Segment::start_ms` equals the VAD chunk
//! start — so the timeline math is asserted directly, model-free.

use std::sync::Arc;
use std::time::Duration;

use audio_capture::{AudioFrameBatch, AudioStreams};
use minutist_common::{AppError, Segment};
use orchestrator::test_support::{
    build_meeting, load_fixture_wav, test_orchestrator, StubAsrBackend,
};
use persistence::MeetingIndex;
use tokio::sync::mpsc;

const SAMPLE_RATE: u64 = 16_000;
/// 100 ms batch, matching the live capture forwarder's granularity.
const BATCH_SAMPLES: usize = 1600;

#[tokio::test]
async fn playback_reports_a_recovered_prefix_until_audio_is_replaced() {
    let dir = tempfile::tempdir().unwrap();
    let orch = test_orchestrator(dir.path().to_owned());
    let id = build_meeting(dir.path(), "Recovered", &load_fixture_wav(), &[], &[]);
    let folder = dir.path().join(id.0.to_string());
    let path = folder.join("audio.opus");
    let bytes = std::fs::read(&path).unwrap();
    let eos = bytes.windows(4).rposition(|w| w == b"OggS").unwrap();
    std::fs::write(&path, &bytes[..eos]).unwrap();
    for start in [500, 1000] {
        let (wav, incomplete) = orch
            .extract_segment_wav(id, start, start + 400)
            .await
            .unwrap();
        assert!(incomplete);
        assert!(wav.starts_with(b"RIFF") && wav.len() > 44);
    }
    assert!(
        persistence::read_meeting_state(&folder)
            .unwrap()
            .audio_incomplete
    );
    std::fs::write(&path, bytes).unwrap();
    let (_, incomplete) = orch.extract_segment_wav(id, 500, 900).await.unwrap();
    assert!(!incomplete);
    assert!(
        !persistence::read_meeting_state(&folder)
            .unwrap()
            .audio_incomplete
    );
}

fn live_streams() -> (
    mpsc::Sender<AudioFrameBatch>,
    mpsc::Sender<minutist_common::AudioMeterFrame>,
    AudioStreams,
) {
    let (sample_tx, sample_rx) = mpsc::channel::<AudioFrameBatch>(256);
    let (meter_tx, meter_rx) = mpsc::channel(64);
    (
        sample_tx,
        meter_tx,
        AudioStreams {
            samples: sample_rx,
            meter: meter_rx,
        },
    )
}

/// Feed `samples` to the runner as 100 ms batches whose `start_ms` runs on the
/// supplied pause-EXCLUDING clock beginning at `clock_ms`. Returns the clock
/// value one past the last fed sample (so the caller can continue contiguously
/// after a pause).
async fn feed_pause_excluding(
    tx: &mpsc::Sender<AudioFrameBatch>,
    samples: &[f32],
    mut clock_ms: u64,
) -> u64 {
    for chunk in samples.chunks(BATCH_SAMPLES) {
        let dur_ms = (chunk.len() as u64 * 1000) / SAMPLE_RATE;
        let batch = AudioFrameBatch {
            samples: chunk.to_vec(),
            start_ms: clock_ms,
            end_ms: clock_ms + dur_ms,
        };
        tx.send(batch).await.expect("send batch");
        clock_ms += dur_ms;
        // Pace lightly so the runner drains as it would live.
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    clock_ms
}

// ---------------------------------------------------------------------------
// Coherence: live pause-EXCLUDING timestamps == re-transcribed timestamps
// (TIMELINE-DRIFT #1 + #3 + #4)
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn paused_meeting_retranscribe_matches_live_pause_excluding_timeline() {
    let _ = tracing_subscriber::fmt::try_init();

    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().to_path_buf();

    // The two cases that silence alone cannot tell apart: a PAUSE shorter than
    // the 4 s inference floor (real wall-clock, so the encoder pads silence into
    // audio.opus while the fed capture clock stays contiguous), here in the middle
    // of speech, then natural quiet longer than it, which the clock counts.
    let clip = load_fixture_wav();
    let (block_a, rest) = clip.split_at(3 * SAMPLE_RATE as usize);
    let quiet = vec![0.0f32; 5 * SAMPLE_RATE as usize];
    let block_b: Vec<f32> = [rest, &quiet, &clip, &clip].concat();
    const PAUSE_WALL_MS: u64 = 1_500;

    // ----- LIVE PASS -----
    let orch = test_orchestrator(root.clone());
    let (sample_tx, _meter_tx, streams) = live_streams();

    let stub = Box::new(StubAsrBackend::new("coherence stub text"));
    let meeting_id = orch
        .start_with_streams_and_backend(streams, stub, None)
        .await
        .expect("start_with_streams_and_backend");

    // Pre-pause block at clock 0.
    let clock_after_a = feed_pause_excluding(&sample_tx, block_a, 0).await;

    // Pause → wall-clock elapses (encoder pads ~PAUSE_WALL_MS of silence) →
    // resume. The capture clock does NOT advance during the pause.
    orch.pause().await.expect("pause");
    tokio::time::sleep(Duration::from_millis(PAUSE_WALL_MS)).await;
    orch.resume().await.expect("resume");

    // Post-pause block continues CONTIGUOUSLY on the pause-excluding clock.
    let _ = feed_pause_excluding(&sample_tx, &block_b, clock_after_a).await;

    drop(sample_tx);
    tokio::time::sleep(Duration::from_millis(100)).await;
    let _meta = orch.stop().await.expect("stop");
    assert!(
        !orch.take_transcript_incomplete(),
        "everything was transcribed live"
    );

    // The live transcript timestamps are the ground truth (pause-EXCLUDING).
    let meeting_dir = root.join(meeting_id.0.to_string());
    let live: Vec<Segment> =
        persistence::read_transcript(&meeting_dir).expect("read live transcript");
    assert!(
        live.len() >= 2,
        "live recording must yield ≥2 segments (one per speech block); got {}",
        live.len()
    );
    let pause_ms = (block_a.len() as u64 * 1000) / SAMPLE_RATE;
    assert!(
        live.iter()
            .all(|s| s.end_ms <= pause_ms + 50 || s.start_ms >= pause_ms),
        "no live row may span the pause at {pause_ms} ms: {live:?}"
    );
    let quiet_end_ms = (clip.len() as u64 * 1000) / SAMPLE_RATE + 5_000;
    let after_quiet = |segments: &[Segment]| -> u64 {
        segments
            .iter()
            .map(|s| s.start_ms)
            .find(|&start| start >= quiet_end_ms - 500)
            .unwrap_or_else(|| panic!("no segment after the quiet: {segments:?}"))
    };
    let live_start = after_quiet(&live);

    // Playing that live row gives the audio fed at its transcript time.
    let (wav, _) = orch
        .extract_segment_wav(meeting_id, live_start, live_start + 1_500)
        .await
        .expect("play the live row");
    let played: Vec<f32> = wav[44..]
        .chunks_exact(2)
        .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32_767.0)
        .collect();
    let fed = [block_a, &block_b].concat();
    let fed = &fed[(live_start * SAMPLE_RATE / 1000) as usize..][..played.len()];
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    let similarity = dot(&played, fed) / (dot(&played, &played) * dot(fed, fed)).sqrt();
    assert!(similarity > 0.8, "played audio does not match: {similarity}");

    // ----- OFFLINE RE-TRANSCRIBE PASS -----
    let index = MeetingIndex::open(":memory:").await.expect("open index");
    index.rebuild_from_disk(&root).await.expect("seed index");

    let stub2 = Box::new(StubAsrBackend::new("coherence stub text"));
    orch.re_transcribe_with_backend(&index, meeting_id, stub2)
        .await
        .expect("re_transcribe_with_backend");

    let offline: Vec<Segment> =
        persistence::read_transcript(&meeting_dir).expect("read offline transcript");
    assert!(!offline.is_empty(), "re_transcribe must produce segments");

    // Segment counts and split points can differ between the passes, because the
    // live path batches by arrival time. The clock must not: speech after the
    // pause and the quiet starts at the same time in both.
    const TOL_MS: u64 = 100;
    let offline_start = after_quiet(&offline);
    assert!(
        live_start.abs_diff(offline_start) <= TOL_MS,
        "live {live_start} ms, offline {offline_start} ms; live={:?} offline={:?}",
        live.iter().map(|s| (s.start_ms, s.end_ms)).collect::<Vec<_>>(),
        offline.iter().map(|s| (s.start_ms, s.end_ms)).collect::<Vec<_>>(),
    );
    assert!(
        live[0].start_ms.abs_diff(offline[0].start_ms) <= TOL_MS,
        "the speech before the pause must start at the same time in both"
    );
}

// ---------------------------------------------------------------------------
// #5: two concurrent re_transcribe — exactly one runs, the other InvalidInput
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn two_concurrent_re_transcribe_only_one_runs() {
    let _ = tracing_subscriber::fmt::try_init();

    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().to_path_buf();

    // Real speech so the VAD produces work and the offline op takes long enough
    // for the two calls to overlap.
    let clip = load_fixture_wav();
    let mut samples = Vec::new();
    for _ in 0..4 {
        samples.extend_from_slice(&clip);
    }
    let meeting_id = build_meeting(&root, "Concurrency", &samples, &[], &[]);

    let orch = Arc::new(test_orchestrator(root.clone()));
    let index = Arc::new(MeetingIndex::open(":memory:").await.expect("open index"));
    index.rebuild_from_disk(&root).await.expect("seed");

    // Launch two re_transcribe calls concurrently on the SAME meeting. The
    // offline claim must let exactly one through; the other gets InvalidInput.
    let o1 = Arc::clone(&orch);
    let i1 = Arc::clone(&index);
    let o2 = Arc::clone(&orch);
    let i2 = Arc::clone(&index);

    let h1 = tokio::spawn(async move {
        let stub = Box::new(StubAsrBackend::new("op-1"));
        o1.re_transcribe_with_backend(&i1, meeting_id, stub).await
    });
    let h2 = tokio::spawn(async move {
        let stub = Box::new(StubAsrBackend::new("op-2"));
        o2.re_transcribe_with_backend(&i2, meeting_id, stub).await
    });

    let r1 = h1.await.expect("join 1");
    let r2 = h2.await.expect("join 2");

    let oks = [&r1, &r2].iter().filter(|r| r.is_ok()).count();
    let invalid = [&r1, &r2]
        .iter()
        .filter(|r| matches!(r, Err(AppError::InvalidInput { .. })))
        .count();

    assert_eq!(
        oks, 1,
        "exactly one concurrent re_transcribe must succeed; r1={r1:?} r2={r2:?}"
    );
    assert_eq!(
        invalid, 1,
        "the losing concurrent re_transcribe must be rejected with InvalidInput; r1={r1:?} r2={r2:?}"
    );

    // After both settle, the recorder is Idle again (the claim was released) —
    // a subsequent re_transcribe must succeed.
    let stub = Box::new(StubAsrBackend::new("op-3"));
    orch.re_transcribe_with_backend(&index, meeting_id, stub)
        .await
        .expect("recorder must be Idle again after the concurrent ops settle");
}

// ---------------------------------------------------------------------------
// #6: stop while Paused still flushes the end-of-stream VAD segment
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn stop_while_paused_flushes_last_utterance() {
    let _ = tracing_subscriber::fmt::try_init();

    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().to_path_buf();

    let orch = test_orchestrator(root.clone());
    let (sample_tx, _meter_tx, streams) = live_streams();

    let stub = Box::new(StubAsrBackend::new("paused-stop utterance"));
    let meeting_id = orch
        .start_with_streams_and_backend(streams, stub, None)
        .await
        .expect("start");

    // Feed a single block of real speech. With hangover not yet exhausted at the
    // feed end, the VAD segment is still IN PROGRESS — only the end-of-stream
    // flush closes it. We then pause and stop WITHOUT resuming: the stop must
    // still run the VAD flush + accumulator drain so the utterance is captured.
    let clip = load_fixture_wav();
    let _ = feed_pause_excluding(&sample_tx, &clip, 0).await;

    // Pause, then stop FROM the paused state (no resume). `pause()` is
    // awaited and the runner drains pre-pause audio before pausing, so no
    // grace period is needed; the in-progress segment is closed by the
    // end-of-stream flush in stop's finalise (0070).
    orch.pause().await.expect("pause");

    // Stop while paused.
    drop(sample_tx);
    let _meta = orch.stop().await.expect("stop while paused");

    // The last utterance must be in transcript.json — the paused-stop path ran
    // the end-of-stream flush (TIMELINE-DRIFT #6). Before the fix this was lost.
    let meeting_dir = root.join(meeting_id.0.to_string());
    let transcript: Vec<Segment> =
        persistence::read_transcript(&meeting_dir).expect("read transcript");
    assert!(
        transcript.iter().any(|s| s.text.contains("paused-stop")),
        "stop-from-Paused must flush the in-progress VAD segment; transcript was {transcript:?}"
    );
}

/// The capture stream can close before stop, for example when the audio device
/// goes away. Pause and resume are still accepted, and stop finalises.
#[tokio::test(flavor = "multi_thread")]
async fn pause_after_capture_closes_still_finalises() {
    for resume in [false, true] {
        let dir = tempfile::tempdir().expect("tempdir");
        let orch = test_orchestrator(dir.path().to_owned());
        let (sample_tx, _meter_tx, streams) = live_streams();
        let meeting_id = orch
            .start_with_streams_and_backend(
                streams,
                Box::new(StubAsrBackend::new("before the device closed")),
                None,
            )
            .await
            .expect("start");
        feed_pause_excluding(&sample_tx, &load_fixture_wav(), 0).await;

        // Let the runner take every batch and see the closed channel before the
        // pause command arrives.
        while sample_tx.capacity() < sample_tx.max_capacity() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        drop(sample_tx);
        tokio::time::sleep(Duration::from_millis(300)).await;

        orch.pause().await.expect("pause");
        if resume {
            orch.resume().await.expect("resume");
        }
        orch.stop().await.expect("stop");

        let folder = dir.path().join(meeting_id.0.to_string());
        let audio = persistence::read_audio_pcm(&folder).expect("decode audio.opus");
        assert!(!audio.truncated, "resume {resume}: audio has no end marker");
        let transcript: Vec<Segment> =
            persistence::read_transcript(&folder).expect("read transcript");
        assert!(transcript.iter().any(|s| s.text.contains("before the device")));
    }
}

// ---------------------------------------------------------------------------
// Queued pre-pause audio reaches persistence (0016) + transcript (0070)
// ---------------------------------------------------------------------------

/// Enqueue the full fixture UNPACED (no per-batch sleep) — 59 batches of
/// 1600 samples, well inside the 256-slot channel, so every send completes
/// without blocking and all audio is queued before the pause command. Then
/// pause and stop WITHOUT resuming, keeping the sender alive until after
/// stop. Deterministic: whichever path consumes each batch (main loop or
/// the runner's pre-pause drain), every fed sample must reach the writer.
#[tokio::test(flavor = "multi_thread")]
async fn queued_pre_pause_audio_reaches_persistence_and_transcript() {
    let _ = tracing_subscriber::fmt::try_init();

    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().to_path_buf();

    let orch = test_orchestrator(root.clone());
    let (sample_tx, _meter_tx, streams) = live_streams();

    let stub = Box::new(StubAsrBackend::new("pre-pause utterance"));
    let meeting_id = orch
        .start_with_streams_and_backend(streams, stub, None)
        .await
        .expect("start");

    let clip = load_fixture_wav();
    let mut clock_ms = 0u64;
    for chunk in clip.chunks(BATCH_SAMPLES) {
        let dur_ms = (chunk.len() as u64 * 1000) / SAMPLE_RATE;
        sample_tx
            .send(AudioFrameBatch {
                samples: chunk.to_vec(),
                start_ms: clock_ms,
                end_ms: clock_ms + dur_ms,
            })
            .await
            .expect("send batch");
        clock_ms += dur_ms;
    }
    let fed_ms = clock_ms;

    // Pause, then stop while paused. The sender stays alive: neither stop nor
    // the assertions may depend on end-of-stream.
    orch.pause().await.expect("pause");
    let _meta = orch.stop().await.expect("stop while paused");

    // Pause pads to 20 ms, EOS adds one frame, then OpusHead trims the 6.5 ms
    // encoder lookahead.
    let meeting_dir = root.join(meeting_id.0.to_string());
    let pcm = persistence::read_audio_pcm(&meeting_dir)
        .expect("decode audio.opus")
        .pcm;
    let padded_ms = fed_ms.div_ceil(20) * 20 + 20;
    assert_eq!(pcm.len() as u64, padded_ms * SAMPLE_RATE / 1000 - 104);

    // The pre-pause audio also reached the VAD and the transcript: the stub
    // utterance must be in transcript.json.
    let transcript: Vec<Segment> =
        persistence::read_transcript(&meeting_dir).expect("read transcript");
    assert!(
        transcript.iter().any(|s| s.text.contains("pre-pause")),
        "pre-pause audio must produce a transcript segment; was {transcript:?}"
    );
}
