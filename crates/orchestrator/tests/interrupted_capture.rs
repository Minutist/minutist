//! Real process-kill recovery test for interrupted-capture self-heal.
//!
//! A child process (this same test binary, re-executed with a role env var
//! and the meetings dir passed through its OWN environment — never
//! `set_var`) starts a recording through the real orchestrator with the
//! committed test audio source and a stub ASR backend, feeds a few seconds
//! of audio, writes a ready marker, then parks. The parent waits for the
//! marker, SIGKILLs the child (the crudest possible crash: no flush, no
//! finalise), then runs the recovery path a restarted app uses:
//! `MeetingIndex::reconcile_orphans` + `persistence::read_audio_pcm` +
//! `read_meeting_state`, and finally an `Orchestrator` reprocess over the
//! recovered meeting through the stub-injectable `reprocess_with_inputs`
//! seam (the production `reprocess` needs a real ASR model, which the
//! test registry deliberately does not carry — same seam `reprocess.rs`
//! uses).
//!
//! Assertions:
//! - the meeting is recovered into the index (row present, metadata.json on
//!   disk);
//! - the audio decodes with `truncated == true` and a length at least
//!   (audio fed − 1.5 s) — the encoder flushes Ogg pages once per second
//!   (`PAGE_FLUSH_GRANULE`), so the child records well over 3 s before the
//!   parent signals;
//! - `read_meeting_state(..).audio_incomplete` is true;
//! - `duration_ms` is NOT fabricated (stays 0 — the recovery path must not
//!   invent a duration for a partial recording);
//! - the stub-driven reprocess yields a non-empty transcript and
//!   `audio_incomplete` stays true afterwards.

#![cfg(unix)]

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use audio_capture::{AudioFrameBatch, AudioStreams};
use diarizer::{DiarizerConfig, SpeakerTurn};
use minutist_common::MeetingId;
use orchestrator::test_support::{load_fixture_wav, test_orchestrator, StubAsrBackend};
use persistence::MeetingIndex;
use tokio::sync::mpsc;

const SAMPLE_RATE: u64 = 16_000;
/// 100 ms batch, matching the live capture forwarder's granularity.
const BATCH_SAMPLES: usize = 1600;

/// Env vars the parent passes to the re-executed child. The parent's own
/// environment is never touched (`set_var` is forbidden — it would leak the
/// child role into the parent process and every other test in the binary).
const ROLE_ENV: &str = "MINUTIST_ITC_ROLE";
const MEETINGS_ENV: &str = "MINUTIST_ITC_MEETINGS";
const MARKER_ENV: &str = "MINUTIST_ITC_MARKER";

/// How long the parent waits for the child's ready marker before failing.
const READY_TIMEOUT: Duration = Duration::from_secs(120);

// ---------------------------------------------------------------------------
// The test
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn killed_recording_is_recovered_by_orphan_reconcile() {
    // The re-executed child branches here and never reaches the parent logic.
    if std::env::var(ROLE_ENV).as_deref() == Ok("child") {
        child_record_then_park().await;
        return;
    }

    let _ = tracing_subscriber::fmt::try_init();

    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().to_path_buf();
    let marker_path = root.join("child_ready.marker");

    // --- Spawn the child: the same test binary, filtered to this test, with
    // the role + paths passed through the child's OWN environment. ---
    let exe = std::env::current_exe().expect("current_exe");
    let mut child = Command::new(exe)
        .arg("--exact")
        .arg("killed_recording_is_recovered_by_orphan_reconcile")
        .arg("--nocapture")
        .env(ROLE_ENV, "child")
        .env(MEETINGS_ENV, &root)
        .env(MARKER_ENV, &marker_path)
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("spawn child test binary");

    // --- Wait for the ready marker (child has fed the audio and the encoder
    // has flushed its per-second Ogg pages). ---
    let meeting_id = wait_for_marker(&mut child, &marker_path).await;

    // --- SIGKILL: no flush, no finalise, no cleanup — a real crash. ---
    Command::new("kill")
        .args(["-9", &child.id().to_string()])
        .status()
        .expect("run kill -9");
    let status = child.wait().expect("wait for killed child");
    assert!(
        !status.success(),
        "the SIGKILLed child must not report success: {status:?}"
    );

    // --- Recovery: exactly what a restarted app runs. ---
    let index = MeetingIndex::open(":memory:").await.expect("open index");
    let recovered = index
        .reconcile_orphans(&root)
        .await
        .expect("reconcile_orphans");
    assert!(
        recovered >= 1,
        "the killed meeting must be recovered into the index; reconcile indexed {recovered}"
    );

    let folder = root.join(meeting_id.0.to_string());
    assert!(
        folder.join("metadata.json").exists(),
        "recovery must leave a metadata.json for the meeting"
    );
    assert!(
        index.get(meeting_id).await.expect("index get").is_some(),
        "the killed meeting must appear in the index after reconcile"
    );

    // Audio decodes as a truncated prefix (the kill dropped the EOS page).
    let clip = load_fixture_wav();
    let decoded = persistence::read_audio_pcm(&folder).expect("decode truncated prefix");
    assert!(
        decoded.truncated,
        "a SIGKILLed recording must decode as a truncated prefix, not a complete stream"
    );
    let fed_samples = clip.len();
    let min_samples = fed_samples as f64 - 1.5 * SAMPLE_RATE as f64;
    assert!(
        decoded.pcm.len() as f64 >= min_samples,
        "decoded {} samples is below the expected >= {} (fed {fed_samples} minus 1.5 s); \
         the encoder flushes an Ogg page per second, so a >3 s recording must keep most of it",
        decoded.pcm.len(),
        min_samples,
    );

    // State: the incomplete flag is set and the duration is NOT fabricated.
    let state = persistence::read_meeting_state(&folder).expect("read_meeting_state");
    assert!(
        state.audio_incomplete,
        "audio_incomplete must be true for a truncated recovery"
    );
    assert_eq!(
        state.meta.duration_ms, 0,
        "duration must stay unknown (0) for a partial recording — never fabricated from \
         the truncated prefix"
    );

    // --- Reprocess over the recovered meeting (stub seam for `reprocess`). ---
    let orch = test_orchestrator(root.clone());
    let stub = Box::new(StubAsrBackend::new("recovered stub text"));
    let total_ms = (fed_samples as u64 * 1000) / SAMPLE_RATE;
    let turns = vec![SpeakerTurn {
        start_ms: 0,
        end_ms: total_ms,
        cluster: 1,
    }];
    orch.reprocess_with_inputs(
        &index,
        meeting_id,
        stub,
        turns,
        None,
        label_only_config(),
        orchestrator::ReprocessMode::Explicit,
    )
        .await
        .expect("reprocess over the recovered meeting");

    let transcript = persistence::read_transcript(&folder).expect("read transcript");
    assert!(
        !transcript.is_empty(),
        "reprocess must yield a non-empty transcript from the stub"
    );
    assert!(
        transcript
            .iter()
            .any(|s| s.text.contains("recovered stub text")),
        "the reprocess transcript must come from the stub backend: {transcript:?}"
    );

    // The incomplete flag survives reprocessing, and the duration is still 0.
    let state_after = persistence::read_meeting_state(&folder).expect("read state after reprocess");
    assert!(
        state_after.audio_incomplete,
        "reprocess must not clear the audio_incomplete flag"
    );
    assert_eq!(
        state_after.meta.duration_ms, 0,
        "reprocess must not fabricate a duration for a truncated recording"
    );
}

// ---------------------------------------------------------------------------
// Child side
// ---------------------------------------------------------------------------

/// The re-executed child: start a real recording through the orchestrator,
/// feed the committed speech fixture as 100 ms batches (well over the 3 s
/// the per-second Ogg-page flush cadence needs), signal readiness via the
/// marker file, then park until the parent SIGKILLs the process.
async fn child_record_then_park() {
    let root = PathBuf::from(std::env::var(MEETINGS_ENV).expect("meetings dir via env"));
    let marker_path = PathBuf::from(std::env::var(MARKER_ENV).expect("marker path via env"));

    let orch = test_orchestrator(root.clone());
    let (sample_tx, _meter_tx, streams) = live_streams();
    let stub = Box::new(StubAsrBackend::new("child stub"));
    let meeting_id = orch
        .start_with_streams_and_backend(streams, stub, None)
        .await
        .expect("child: start recording");

    let clip = load_fixture_wav();
    feed_100ms_batches(&sample_tx, &clip).await;
    // Signal readiness only once the encoder has actually flushed what was
    // fed: the encoder wraps the file in a BufWriter and flushes an Ogg page
    // once per second of audio, so `audio.opus` growing to its expected size
    // (and then going quiet) is the marker that the per-second flushes have
    // reached disk. A fixed sleep would race the drain loop's VAD-model
    // startup and let the parent kill the child before most audio landed.
    let audio_path = root.join(meeting_id.0.to_string()).join("audio.opus");
    // A few seconds of 32 kbps Opus is well over this; the header-only file is
    // a few hundred bytes, so this floor separates "no audio encoded yet" from
    // "audio flushed".
    wait_until_audio_stable(&audio_path, 1024, 3, Duration::from_secs(60)).await;

    std::fs::write(&marker_path, meeting_id.0.to_string()).expect("child: write ready marker");

    // Park mid-recording until the parent kills us.
    tokio::time::sleep(Duration::from_secs(3600)).await;
}

// ---------------------------------------------------------------------------
// Shared harness (mirrors timeline_coherence.rs)
// ---------------------------------------------------------------------------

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

/// Feed `samples` as 100 ms batches on a contiguous capture clock, paced
/// lightly so the runner drains as it would live.
async fn feed_100ms_batches(tx: &mpsc::Sender<AudioFrameBatch>, samples: &[f32]) {
    let mut clock_ms = 0u64;
    for chunk in samples.chunks(BATCH_SAMPLES) {
        let dur_ms = (chunk.len() as u64 * 1000) / SAMPLE_RATE;
        let batch = AudioFrameBatch {
            samples: chunk.to_vec(),
            start_ms: clock_ms,
            end_ms: clock_ms + dur_ms,
        };
        tx.send(batch).await.expect("send batch");
        clock_ms += dur_ms;
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

/// Wait until `audio.opus` has grown past `min_bytes` AND its size has stayed
/// unchanged for `stable_checks` consecutive polls (each 200 ms), or `timeout`
/// elapses. The encoder flushes an Ogg page once per second of audio, so a size
/// that stops growing means the per-second flushes have caught up with
/// everything fed. The `min_bytes` floor matters: during the drain loop's
/// one-time VAD-model load, `audio.opus` sits at header-only size and would
/// otherwise read as "stable" before a single audio frame was encoded — so we
/// require real audio on disk before counting stability.
async fn wait_until_audio_stable(
    audio_path: &Path,
    min_bytes: u64,
    stable_checks: u32,
    timeout: Duration,
) {
    let poll_ms = 200u64;
    let deadline = Instant::now() + timeout;
    let mut last_len: Option<u64> = None;
    let mut stable = 0u32;
    while Instant::now() < deadline {
        let len = std::fs::metadata(audio_path).map(|m| m.len()).ok();
        let past_floor = len.is_some_and(|l| l >= min_bytes);
        match (len, last_len, past_floor) {
            (Some(l), Some(prev), true) if l == prev => {
                stable += 1;
                if stable >= stable_checks {
                    return;
                }
            }
            _ => stable = 0,
        }
        last_len = len;
        tokio::time::sleep(Duration::from_millis(poll_ms)).await;
    }
    // Timed out waiting for stability — proceed anyway; the parent's ready
    // marker wait and the decode assertions will surface any shortfall.
}

/// Poll for the child's ready marker (with timeout, and detecting an early
/// child exit), returning the meeting id the child wrote into it.
async fn wait_for_marker(child: &mut Child, marker_path: &Path) -> MeetingId {
    let deadline = Instant::now() + READY_TIMEOUT;
    loop {
        if marker_path.is_file() {
            let text = std::fs::read_to_string(marker_path).expect("read ready marker");
            let text = text.trim();
            assert!(!text.is_empty(), "ready marker must carry the meeting id");
            // `MeetingId` has no FromStr; round-trip through serde (transparent
            // over a hyphenated lowercase UUID), the same path the folder
            // readers use to resolve stored ids.
            let id: MeetingId = serde_json::from_str(&format!("\"{text}\""))
                .expect("parse meeting id from ready marker");
            return id;
        }
        match child.try_wait() {
            Ok(Some(status)) => {
                panic!("child exited before writing the ready marker: {status:?}")
            }
            Ok(None) => {}
            Err(e) => panic!("child try_wait failed: {e}"),
        }
        if Instant::now() >= deadline {
            panic!("child never wrote the ready marker within {READY_TIMEOUT:?}");
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// A `DiarizerConfig` with only the multi-speaker flag active (no prune/cap),
/// so `overlay_speakers` labels every segment by its dominant cluster — the
/// same label-only config `reprocess.rs` uses for its stub turns.
fn label_only_config() -> DiarizerConfig {
    DiarizerConfig {
        num_clusters: None,
        cluster_threshold: 0.75,
        min_duration_on: 0.0,
        min_duration_off: 0.0,
        min_cluster_share: 0.0,
        min_cluster_segments: 0,
        max_speakers: None,
        multi_speaker_min_share: 0.30,
    }
}
