//! Integration tests for the #0015-phase-5 offline `Orchestrator::reprocess` —
//! the merged re-transcribe + diarize one-shot under a SINGLE offline claim.
//!
//! Model-free (DEFAULT suite), apart from the gated end-to-end run at the end of
//! this file: driven through the `reprocess_with_inputs`
//! test-source seam, which composes the SAME re-transcribe → diarize/split/merge
//! → finalise-once path the production `reprocess` uses, but with a stub ASR
//! backend (for the re-transcribe step) and stub `SpeakerTurn`s (for the
//! diarize step). The real Silero VAD (vendored at
//! `resources/silero/silero_vad_v4.onnx`) drives the re-transcribe segmentation
//! over a committed real-speech fixture, so no ASR or diarization model is required.
//!
//! Coverage (WU3):
//! 1. **One claim / release, no `Idle` window between the sub-steps.** While a
//!    `reprocess` is in flight (held open by a slow stub ASR), a concurrent
//!    offline op is rejected with `AppError::InvalidInput` — the claim spans the
//!    WHOLE pass, so no gap opens between re-transcribe and diarize.
//! 2. **Order: re-transcribe FIRST, then split + label.** The final
//!    `transcript.json` carries the FRESH re-transcribed text AND is
//!    speaker-labelled, and the STALE seed text is gone — proving the fresh
//!    transcript was written, then diarized (not diarize-first then clobbered by
//!    a re-transcribe finalise, the lost-update the verifiers flagged).
//! 3. **`speaker_names` cleared.** A reprocess always diarizes, so a seeded
//!    `speaker_names` map is cleared every run (accept-and-warn product default).
//!
//! When diarization fails, fresh text is saved with the previous labels and
//! names; kept live text is left alone.
//!
//! The gated run drives the production `reprocess` with real models:
//!
//! ```text
//! MINUTIST_TC_COHERE_NANO_PATH=/path/to/cohere-nano.gguf \
//! MINUTIST_DIARIZE_MODEL_PATH=/path/to/nemotron-3-diarization.gguf \
//! cargo test -p orchestrator --test reprocess -- --ignored
//! ```

use std::sync::Arc;

use diarizer::SpeakerTurn;
use minutist_common::{
    model_for_purpose, AppError, AppEvent, AppResult, AsrBackend, AudioChunk, ModelManifestEntry,
    ModelPurpose, Segment,
};
use orchestrator::test_support::{build_meeting, load_fixture_wav, test_orchestrator};
use orchestrator::{ReprocessMode, ReprocessOutcome};
use persistence::MeetingIndex;

#[path = "support/asr.rs"]
mod asr;

// ---------------------------------------------------------------------------
// Stub backends + fixture helpers
// ---------------------------------------------------------------------------

/// A stub ASR backend returning canned text per chunk, with an optional
/// per-call delay so a test can hold the re-transcribe step open long enough to
/// race a concurrent offline op against the single claim.
struct DelayingStubBackend {
    text: String,
    delay_ms: u64,
}

impl AsrBackend for DelayingStubBackend {
    fn transcribe_chunk(&mut self, chunk: &AudioChunk) -> AppResult<Vec<Segment>> {
        if self.delay_ms > 0 {
            std::thread::sleep(std::time::Duration::from_millis(self.delay_ms));
        }
        Ok(vec![Segment {
            start_ms: chunk.start_ms,
            end_ms: chunk.end_ms,
            text: self.text.clone(),
            speaker_id: None,
            confidence: None,
            words: Vec::new(),
            shared_speakers: Vec::new(),
            asr: None,
        }])
    }
}

struct SingleTextBackend(Option<String>);

impl AsrBackend for SingleTextBackend {
    fn transcribe_chunk(&mut self, chunk: &AudioChunk) -> AppResult<Vec<Segment>> {
        Ok(self
            .0
            .take()
            .map(|text| stale_seg(chunk.start_ms, chunk.end_ms, &text))
            .into_iter()
            .collect())
    }
}

/// A single stale ASR segment (no word timestamps) covering `[s, e)`.
fn stale_seg(s: u64, e: u64, text: &str) -> Segment {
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

/// Real speech repeated so the VAD reliably yields several segments.
fn fixture_samples() -> Vec<f32> {
    let clip = load_fixture_wav();
    let mut samples = Vec::with_capacity(clip.len() * 4);
    for _ in 0..4 {
        samples.extend_from_slice(&clip);
    }
    samples
}

/// One turn covering the whole recording on a single cluster, so every
/// re-transcribed segment is labelled "A" (the order test only needs labels to
/// be assigned over the FRESH transcript, not a split).
fn single_cluster_turns(samples: &[f32]) -> Vec<SpeakerTurn> {
    let total_ms = (samples.len() as u64 * 1000) / 16_000;
    vec![SpeakerTurn {
        start_ms: 0,
        end_ms: total_ms,
        cluster: 1,
    }]
}

// ---------------------------------------------------------------------------
// 1. ONE claim / release — no Idle window between re-transcribe and diarize
// ---------------------------------------------------------------------------

/// A `reprocess` holds a SINGLE offline claim for the WHOLE serial pass —
/// re-transcribe THEN diarize — with no `Idle` window between the sub-steps.
///
/// Proven two ways. (1) Exactly-one-of-two: two concurrent `reprocess` calls on
/// the same meeting are launched; the offline claim lets exactly one through and
/// rejects the other with `AppError::InvalidInput`. Were there an `Idle` window
/// between the re-transcribe and diarize sub-steps, the loser could slip in and
/// BOTH could succeed (and race the transcript). (2) The losing op observes the
/// claim held while the winner is mid-pass; the slow stub ASR keeps the winner's
/// claim held across multiple flushes, so the rejection is not a one-instant
/// coincidence. After both settle, the recorder is `Idle` again.
#[tokio::test(flavor = "multi_thread")]
async fn reprocess_holds_one_claim_with_no_idle_window() {
    let _ = tracing_subscriber::fmt::try_init();
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().to_path_buf();
    let orch = Arc::new(test_orchestrator(root.clone()));

    let samples = fixture_samples();
    let stale = vec![stale_seg(0, 1_000, "STALE")];
    let meeting_id = build_meeting(&root, "Reprocess me", &samples, &stale, &[]);

    let index = Arc::new(MeetingIndex::open(":memory:").await.expect("open index"));
    index.rebuild_from_disk(&root).await.expect("seed index");

    // Two concurrent reprocess calls on the SAME meeting. A per-flush delay keeps
    // each winner's single claim held across the whole re-transcribe + diarize
    // pass, so the two calls genuinely overlap.
    let o1 = Arc::clone(&orch);
    let i1 = Arc::clone(&index);
    let s1 = samples.clone();
    let h1 = tokio::spawn(async move {
        o1.reprocess_with_inputs(
            &i1,
            meeting_id,
            Box::new(DelayingStubBackend {
                text: "op-1".into(),
                delay_ms: 50,
            }),
            Ok(single_cluster_turns(&s1)),
            ReprocessMode::Explicit,
        )
        .await
    });
    let o2 = Arc::clone(&orch);
    let i2 = Arc::clone(&index);
    let s2 = samples.clone();
    let h2 = tokio::spawn(async move {
        o2.reprocess_with_inputs(
            &i2,
            meeting_id,
            Box::new(DelayingStubBackend {
                text: "op-2".into(),
                delay_ms: 50,
            }),
            Ok(single_cluster_turns(&s2)),
            ReprocessMode::Explicit,
        )
        .await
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
        "exactly one concurrent reprocess must hold the single claim; r1={r1:?} r2={r2:?}"
    );
    assert_eq!(
        invalid, 1,
        "the losing concurrent reprocess must be rejected (no Idle window mid-pass); \
         r1={r1:?} r2={r2:?}"
    );

    // After both settle, the recorder is Idle again — a fresh reprocess is accepted.
    orch.reprocess_with_inputs(
        &index,
        meeting_id,
        Box::new(DelayingStubBackend {
            text: "op-3".into(),
            delay_ms: 0,
        }),
        Ok(single_cluster_turns(&samples)),
        ReprocessMode::Explicit,
    )
    .await
    .expect("a reprocess after release must be accepted (claim freed)");
}

// ---------------------------------------------------------------------------
// 2. ORDER — re-transcribe FIRST, then split + label (lost-update guard)
// ---------------------------------------------------------------------------

/// The final transcript reflects the RE-TRANSCRIBED text labelled by the diarize
/// step — not the stale seed, and not an un-labelled re-transcribe. This guards
/// the diarize-first lost-update: had diarize run first and re-transcribe
/// finalised last, the labels would be gone (clobbered) and/or the text stale.
#[tokio::test(flavor = "multi_thread")]
async fn reprocess_retranscribes_then_labels_not_diarize_first() {
    let _ = tracing_subscriber::fmt::try_init();
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().to_path_buf();
    let orch = test_orchestrator(root.clone());

    let samples = fixture_samples();
    // Seed a STALE transcript whose text must NOT survive the reprocess.
    let stale = vec![
        stale_seg(0, 1_000, "STALE-TEXT"),
        stale_seg(1_000, 2_000, "STALE-TEXT"),
    ];
    let meeting_id = build_meeting(&root, "Reprocess me", &samples, &stale, &[]);
    let meeting_dir = root.join(meeting_id.0.to_string());

    let index = MeetingIndex::open(":memory:").await.expect("open index");
    index.rebuild_from_disk(&root).await.expect("seed index");

    let asr = Box::new(DelayingStubBackend {
        text: "FRESH-TEXT".into(),
        delay_ms: 0,
    });

    orch.reprocess_with_inputs(
        &index,
        meeting_id,
        asr,
        Ok(single_cluster_turns(&samples)),
        ReprocessMode::Explicit,
    )
    .await
    .expect("reprocess must succeed");

    let after = persistence::read_transcript(&meeting_dir).expect("read transcript after");
    assert!(!after.is_empty(), "reprocess must rewrite the transcript");

    // The stale seed text is gone (the fresh transcript replaced it BEFORE the
    // diarize step read it).
    assert!(
        after.iter().all(|s| !s.text.contains("STALE")),
        "stale seed text must be replaced by the re-transcribe; got {after:?}"
    );
    // The fresh re-transcribed text survives the final (diarize) write — i.e. the
    // diarize step ran OVER the fresh transcript, then finalised once.
    assert!(
        after.iter().any(|s| s.text.contains("FRESH-TEXT")),
        "re-transcribed text must survive the diarize finalise; got {after:?}"
    );
    // Every segment is speaker-labelled "A" (single cluster) — the labels written
    // by the diarize step are present, NOT clobbered by a trailing re-transcribe
    // finalise (the diarize-first lost-update).
    assert!(
        after.iter().all(|s| s.speaker_id.as_deref() == Some("A")),
        "diarize labels must be present on the fresh transcript; got {after:?}"
    );

    // metadata: speaker_count + diarizer descriptor written by the single finalise.
    let meta = persistence::read_metadata(&meeting_dir).expect("read metadata");
    assert_eq!(
        meta.speaker_count, 1,
        "single cluster → one labelled speaker"
    );
    assert!(
        meta.diarizer.is_some(),
        "the diarizer descriptor must be recorded"
    );
}

// ---------------------------------------------------------------------------
// 3. speaker_names cleared on every reprocess (accept-and-warn default)
// ---------------------------------------------------------------------------

/// A reprocess always diarizes, so a user-seeded `speaker_names` map is cleared
/// by the single `finalise_diarization` write — the accepted product default
/// (the durable fix is embedding-anchored retention, #0003).
#[tokio::test(flavor = "multi_thread")]
async fn reprocess_clears_speaker_names() {
    let _ = tracing_subscriber::fmt::try_init();
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().to_path_buf();
    let orch = test_orchestrator(root.clone());

    let samples = fixture_samples();
    let stale = vec![stale_seg(0, 1_000, "STALE")];
    // Seed a user-assigned name on the OLD letter scheme.
    let meeting_id = build_meeting(&root, "Reprocess me", &samples, &stale, &[("A", "Alice")]);
    let meeting_dir = root.join(meeting_id.0.to_string());

    // Sanity: the seed is present before reprocess.
    let before = persistence::read_metadata(&meeting_dir).expect("read metadata before");
    assert_eq!(
        before.speaker_names.get("A").map(String::as_str),
        Some("Alice")
    );

    let index = MeetingIndex::open(":memory:").await.expect("open index");
    index.rebuild_from_disk(&root).await.expect("seed index");

    // Single cluster → no split; the reprocess still diarizes, so it clears names.
    orch.reprocess_with_inputs(
        &index,
        meeting_id,
        Box::new(DelayingStubBackend {
            text: "fresh".into(),
            delay_ms: 0,
        }),
        Ok(single_cluster_turns(&samples)),
        ReprocessMode::Explicit,
    )
    .await
    .expect("reprocess must succeed");

    let after = persistence::read_metadata(&meeting_dir).expect("read metadata after");
    assert!(
        after.speaker_names.is_empty(),
        "reprocess must clear speaker_names (re-lettering invalidates the old map); got {:?}",
        after.speaker_names
    );
}

// ---------------------------------------------------------------------------
// 4. #0075 loss guard — AUTOMATIC preserves a collapsed fresh transcript
// ---------------------------------------------------------------------------

/// Stamp the live pass's ASR provenance into the meeting metadata, so a
/// preserved-live-text pass can be shown to KEEP the live transcript's stamp
/// (never re-stamp from the degraded fresh text), and a Fresh outcome's stamp
/// is shown to replace it. The descriptor name is deliberately not a
/// bundled-model id, matching what the stub backend produces
/// (`transcript_asr_model` cannot resolve it → the stamp is `None`).
fn seed_asr_model(root: &std::path::Path, meeting_id: minutist_common::MeetingId) {
    persistence::meeting_ops::update_metadata(root, meeting_id, |m| {
        m.asr_model = Some(minutist_common::ModelDescriptor {
            name: "live-stub-asr".to_string(),
            quantisation: None,
            version: "live-seed".to_string(),
        });
    })
    .expect("seed asr_model");
}

/// AUTOMATIC + a normal (comparable-size) fresh re-transcribe: the guard never
/// trips — the fresh text REPLACES the live text and the outcome is `Fresh`.
/// The live transcript carried a provenance stamp; the fresh pass owns the
/// transcript now, so the stamp is cleared (the stub backend carries no
/// resolvable provenance) rather than kept or re-stamped from the degraded
/// comparison.
#[tokio::test(flavor = "multi_thread")]
async fn automatic_normal_fresh_replaces_and_reports_fresh() {
    let _ = tracing_subscriber::fmt::try_init();
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().to_path_buf();
    let orch = test_orchestrator(root.clone());

    let samples = fixture_samples();
    let live = vec![stale_seg(0, 1_000, "alpha beta gamma delta")];
    let meeting_id = build_meeting(&root, "Loss guard", &samples, &live, &[]);
    let meeting_dir = root.join(meeting_id.0.to_string());
    seed_asr_model(&root, meeting_id);

    let index = MeetingIndex::open(":memory:").await.expect("open index");
    index.rebuild_from_disk(&root).await.expect("seed index");

    let outcome = orch
        .reprocess_with_inputs(
            &index,
            meeting_id,
            Box::new(DelayingStubBackend {
                text: "one two three four five six seven eight nine".into(),
                delay_ms: 0,
            }),
            Ok(single_cluster_turns(&samples)),
            ReprocessMode::Automatic,
        )
        .await
        .expect("reprocess must succeed");

    assert_eq!(outcome, ReprocessOutcome::Fresh);

    // The fresh text replaced the live text.
    let after = persistence::read_transcript(&meeting_dir).expect("read transcript after");
    assert!(
        after.iter().any(|s| s.text.contains("one two three")),
        "comparable-size fresh text must replace the live transcript; got {after:?}"
    );
    assert!(
        after.iter().all(|s| !s.text.contains("alpha")),
        "the live text must be gone after a Fresh outcome; got {after:?}"
    );

    // Fresh won: the transcript's own provenance is stamped (None here — the
    // stub backend carries no resolvable ASR provenance), so the seeded live
    // stamp is cleared rather than kept.
    let meta = persistence::read_metadata(&meeting_dir).expect("read metadata after");
    assert!(
        meta.asr_model.is_none(),
        "a Fresh outcome must stamp from the fresh transcript, keeping no stale \
         live provenance; got {:?}",
        meta.asr_model
    );
}

/// AUTOMATIC + a drastically shorter fresh re-transcribe (#0075): the guard
/// trips — `PreservedLiveText`. The persisted transcript is the LIVE text
/// (re-diarized in place of the fresh text, which is discarded), and metadata
/// provenance keeps the LIVE pass's stamp instead of being re-stamped from the
/// degraded fresh text.
#[tokio::test(flavor = "multi_thread")]
async fn automatic_drastically_shorter_fresh_preserves_live_text() {
    let _ = tracing_subscriber::fmt::try_init();
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().to_path_buf();
    let orch = test_orchestrator(root.clone());

    let samples = fixture_samples();
    let live = vec![stale_seg(0, 1_000, "alpha beta gamma delta")];
    let meeting_id = build_meeting(&root, "Loss guard", &samples, &live, &[]);
    let meeting_dir = root.join(meeting_id.0.to_string());
    seed_asr_model(&root, meeting_id);

    let index = MeetingIndex::open(":memory:").await.expect("open index");
    index.rebuild_from_disk(&root).await.expect("seed index");

    let outcome = orch
        .reprocess_with_inputs(
            &index,
            meeting_id,
            Box::new(SingleTextBackend(Some("um".into()))),
            Ok(single_cluster_turns(&samples)),
            ReprocessMode::Automatic,
        )
        .await
        .expect("reprocess must succeed");

    assert_eq!(
        outcome,
        ReprocessOutcome::PreservedLiveText,
        "a 1-vs-19-char fresh transcript must trip the guard"
    );

    // The LIVE text was preserved (and re-diarized); the degraded fresh text
    // ("um") never landed.
    let after = persistence::read_transcript(&meeting_dir).expect("read transcript after");
    assert!(
        after.iter().any(|s| s.text.contains("alpha")),
        "the preserved live text must survive the guard; got {after:?}"
    );
    assert!(
        after.iter().all(|s| !s.text.contains("um")),
        "degraded fresh segments must be discarded, not merged into the \
         preserved live transcript; got {after:?}"
    );

    // Preserved-live provenance: the live pass's stamp is kept; nothing is
    // stamped from the discarded fresh text.
    let meta = persistence::read_metadata(&meeting_dir).expect("read metadata after");
    assert_eq!(
        meta.asr_model.as_ref().map(|d| d.name.as_str()),
        Some("live-stub-asr"),
        "a PreservedLiveText outcome must keep the live transcript's provenance; \
         got {:?}",
        meta.asr_model
    );
}

/// AUTOMATIC + a THRESHOLD-BOUNDARY fresh re-transcribe: the guard is strictly
/// less-than (`fresh*4 < live`), so fresh text at exactly `live/4` does NOT
/// trip it. Both sides of the boundary are consumer-visible here: just below →
/// the live text is preserved, exactly at → the fresh text wins.
///
/// Text sizes are counted in non-whitespace Unicode scalars (CJK-safe), so
/// these ASCII strings are exact: live = 24 chars, boundary = 6, below = 5.
#[tokio::test(flavor = "multi_thread")]
async fn automatic_threshold_boundary_decides_preserve_or_replace() {
    let _ = tracing_subscriber::fmt::try_init();
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().to_path_buf();

    // --- Just below the boundary: live=24, fresh=5 → 5*4 < 24 → degraded ---
    let orch = test_orchestrator(root.clone());
    let samples = fixture_samples();
    let live = vec![stale_seg(0, 1_000, "aaaa bbbb cccc dddd eeee ffff")];
    let below_id = build_meeting(&root, "Boundary below", &samples, &live, &[]);
    let below_dir = root.join(below_id.0.to_string());
    let index = MeetingIndex::open(":memory:").await.expect("open index");
    index.rebuild_from_disk(&root).await.expect("seed index");

    let below_outcome = orch
        .reprocess_with_inputs(
            &index,
            below_id,
            Box::new(SingleTextBackend(Some("abcde".into()))),
            Ok(single_cluster_turns(&samples)),
            ReprocessMode::Automatic,
        )
        .await
        .expect("reprocess must succeed");

    assert_eq!(
        below_outcome,
        ReprocessOutcome::PreservedLiveText,
        "fresh text strictly below live/4 must trip the guard"
    );
    let below_after = persistence::read_transcript(&below_dir).expect("read transcript after");
    assert!(
        below_after.iter().all(|s| !s.text.contains("abcde")),
        "just-below-boundary fresh text must be discarded; got {below_after:?}"
    );
    assert!(
        below_after.iter().any(|s| s.text.contains("aaaa")),
        "just-below-boundary live text must be preserved; got {below_after:?}"
    );

    // --- Exactly at the boundary: live=24, fresh=6 → 6*4 == 24, NOT < 24 ---
    let at_id = build_meeting(&root, "Boundary at", &samples, &live, &[]);
    let at_dir = root.join(at_id.0.to_string());

    let at_outcome = orch
        .reprocess_with_inputs(
            &index,
            at_id,
            Box::new(SingleTextBackend(Some("abcdef".into()))),
            Ok(single_cluster_turns(&samples)),
            ReprocessMode::Automatic,
        )
        .await
        .expect("reprocess must succeed");

    assert_eq!(
        at_outcome,
        ReprocessOutcome::Fresh,
        "fresh text at exactly live/4 must NOT trip the (strictly-less) guard"
    );
    let at_after = persistence::read_transcript(&at_dir).expect("read transcript after");
    assert!(
        at_after.iter().all(|s| !s.text.contains("aaaa")),
        "at-boundary fresh text must replace the live text; got {at_after:?}"
    );
    assert!(
        at_after.iter().any(|s| s.text.contains("abcdef")),
        "at-boundary fresh text must be persisted; got {at_after:?}"
    );
}

/// AUTOMATIC + an EMPTY fresh re-transcribe against a substantive live
/// transcript (#0075's empty-segment case): the guard always trips —
/// `PreservedLiveText` — and the live text survives re-diarization.
///
/// The wordless fresh stub still produces segments (one per VAD segment, empty
/// text), which is the exact degraded shape: non-empty segment list, zero text.
#[tokio::test(flavor = "multi_thread")]
async fn automatic_empty_fresh_preserves_live_text() {
    let _ = tracing_subscriber::fmt::try_init();
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().to_path_buf();
    let orch = test_orchestrator(root.clone());

    let samples = fixture_samples();
    let live = vec![stale_seg(0, 1_000, "alpha beta gamma delta")];
    let meeting_id = build_meeting(&root, "Loss guard", &samples, &live, &[]);
    let meeting_dir = root.join(meeting_id.0.to_string());
    seed_asr_model(&root, meeting_id);

    let index = MeetingIndex::open(":memory:").await.expect("open index");
    index.rebuild_from_disk(&root).await.expect("seed index");

    let outcome = orch
        .reprocess_with_inputs(
            &index,
            meeting_id,
            Box::new(DelayingStubBackend {
                text: String::new(),
                delay_ms: 0,
            }),
            Ok(single_cluster_turns(&samples)),
            ReprocessMode::Automatic,
        )
        .await
        .expect("reprocess must succeed");

    assert_eq!(
        outcome,
        ReprocessOutcome::PreservedLiveText,
        "an empty fresh transcript must always trip the guard against live text"
    );

    let after = persistence::read_transcript(&meeting_dir).expect("read transcript after");
    assert!(
        after.iter().any(|s| s.text.contains("alpha")),
        "the live text must survive an empty fresh re-transcribe; got {after:?}"
    );

    let meta = persistence::read_metadata(&meeting_dir).expect("read metadata after");
    assert_eq!(
        meta.asr_model.as_ref().map(|d| d.name.as_str()),
        Some("live-stub-asr"),
        "an empty fresh transcript must not re-stamp metadata provenance"
    );
}

/// AUTOMATIC + a CJK live transcript + empty fresh: the guard's text size is a
/// Unicode scalar count (CJK has no inter-word spaces), so a live CJK transcript
/// is recognized as substantive and preserved — a word-count guard would score
/// this live text as ZERO words and silently replace it.
#[tokio::test(flavor = "multi_thread")]
async fn automatic_cjk_live_text_is_preserved_not_word_counted() {
    let _ = tracing_subscriber::fmt::try_init();
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().to_path_buf();
    let orch = test_orchestrator(root.clone());

    let samples = fixture_samples();
    let live = vec![stale_seg(0, 1_000, "你好世界这是实时转写的文本内容")];
    let meeting_id = build_meeting(&root, "Loss guard CJK", &samples, &live, &[]);
    let meeting_dir = root.join(meeting_id.0.to_string());

    let index = MeetingIndex::open(":memory:").await.expect("open index");
    index.rebuild_from_disk(&root).await.expect("seed index");

    let outcome = orch
        .reprocess_with_inputs(
            &index,
            meeting_id,
            Box::new(DelayingStubBackend {
                text: String::new(),
                delay_ms: 0,
            }),
            Ok(single_cluster_turns(&samples)),
            ReprocessMode::Automatic,
        )
        .await
        .expect("reprocess must succeed");

    assert_eq!(
        outcome,
        ReprocessOutcome::PreservedLiveText,
        "a CJK live transcript is substantive text the guard must preserve"
    );

    let after = persistence::read_transcript(&meeting_dir).expect("read transcript after");
    assert!(
        after.iter().any(|s| s.text.contains("你好")),
        "the CJK live text must survive the empty fresh re-transcribe; got {after:?}"
    );
}

/// AUTOMATIC + a very short live transcript (2 chars) + empty fresh: the
/// multiplication-form threshold makes ANY fresh text trip the guard
/// (`0*4 < 2`), and the live text is preserved — no precision loss from a
/// division form (which would round `2/4` to 0 and let everything through).
#[tokio::test(flavor = "multi_thread")]
async fn automatic_very_short_live_text_is_still_protected() {
    let _ = tracing_subscriber::fmt::try_init();
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().to_path_buf();
    let orch = test_orchestrator(root.clone());

    let samples = fixture_samples();
    let live = vec![stale_seg(0, 1_000, "好的")];
    let meeting_id = build_meeting(&root, "Loss guard short", &samples, &live, &[]);
    let meeting_dir = root.join(meeting_id.0.to_string());

    let index = MeetingIndex::open(":memory:").await.expect("open index");
    index.rebuild_from_disk(&root).await.expect("seed index");

    let outcome = orch
        .reprocess_with_inputs(
            &index,
            meeting_id,
            Box::new(DelayingStubBackend {
                text: String::new(),
                delay_ms: 0,
            }),
            Ok(single_cluster_turns(&samples)),
            ReprocessMode::Automatic,
        )
        .await
        .expect("reprocess must succeed");

    assert_eq!(
        outcome,
        ReprocessOutcome::PreservedLiveText,
        "even a 2-char live transcript must protect against an empty fresh pass"
    );

    let after = persistence::read_transcript(&meeting_dir).expect("read transcript after");
    assert!(
        after.iter().any(|s| s.text.contains("好的")),
        "the very short live text must be preserved; got {after:?}"
    );
}

/// AUTOMATIC + a FAILED live-transcript read (a corrupt `transcript.json` that
/// fails to deserialise): the pass errors instead of silently overwriting the
/// meeting — with the live text unreadable there is nothing to compare the
/// fresh text against, so the guard must not let the reprocess replace
/// anything. The existing on-disk state is untouched, the offline claim is
/// released, and a later reprocess is accepted again.
#[tokio::test(flavor = "multi_thread")]
async fn automatic_unreadable_live_transcript_errors_without_overwriting() {
    let _ = tracing_subscriber::fmt::try_init();
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().to_path_buf();
    let orch = test_orchestrator(root.clone());

    let samples = fixture_samples();
    let live = vec![stale_seg(0, 1_000, "alpha beta gamma delta")];
    let meeting_id = build_meeting(&root, "Loss guard corrupt", &samples, &live, &[]);
    let meeting_dir = root.join(meeting_id.0.to_string());

    // Corrupt the live transcript so the guard's read fails (a deserialise
    // error, deterministically — unlike an unreadable path, which depends on
    // the process's permissions).
    std::fs::write(meeting_dir.join("transcript.json"), b"{ not json")
        .expect("corrupt transcript.json");

    let index = MeetingIndex::open(":memory:").await.expect("open index");
    index.rebuild_from_disk(&root).await.expect("seed index");

    let result = orch
        .reprocess_with_inputs(
            &index,
            meeting_id,
            Box::new(DelayingStubBackend {
                text: "one two three four five six seven eight nine".into(),
                delay_ms: 0,
            }),
            Ok(single_cluster_turns(&samples)),
            ReprocessMode::Automatic,
        )
        .await;

    assert!(
        matches!(result, Err(AppError::Internal { .. })),
        "a failed live-transcript read must error, not silently replace; got {result:?}"
    );

    // Nothing was overwritten: the (corrupt) live state is exactly as left.
    let on_disk = std::fs::read_to_string(meeting_dir.join("transcript.json")).expect("read file");
    assert_eq!(
        on_disk, "{ not json",
        "the failed pass must not touch the transcript"
    );

    // The claim was released on the error path: a fresh meeting with a healthy
    // transcript reprocesses normally afterwards.
    let healthy = vec![stale_seg(0, 1_000, "live words here now")];
    let healthy_id = build_meeting(&root, "After error", &samples, &healthy, &[]);
    let healthy_outcome = orch
        .reprocess_with_inputs(
            &index,
            healthy_id,
            Box::new(DelayingStubBackend {
                text: "one two three four five six seven eight nine".into(),
                delay_ms: 0,
            }),
            Ok(single_cluster_turns(&samples)),
            ReprocessMode::Automatic,
        )
        .await
        .expect("the claim must be released after the failed pass");
    assert_eq!(healthy_outcome, ReprocessOutcome::Fresh);
}

/// EXPLICIT mode never consults the ratio, even for the SAME drastically
/// shorter fresh text the Automatic guard rejects: the user asked for a redo
/// and accepts whatever the re-transcribe produces — the fresh text replaces
/// the live text and the outcome is `Fresh`.
#[tokio::test(flavor = "multi_thread")]
async fn explicit_drastically_shorter_fresh_replaces_and_reports_fresh() {
    let _ = tracing_subscriber::fmt::try_init();
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().to_path_buf();
    let orch = test_orchestrator(root.clone());

    let samples = fixture_samples();
    let live = vec![stale_seg(0, 1_000, "alpha beta gamma delta")];
    let meeting_id = build_meeting(&root, "Loss guard explicit", &samples, &live, &[]);
    let meeting_dir = root.join(meeting_id.0.to_string());

    let index = MeetingIndex::open(":memory:").await.expect("open index");
    index.rebuild_from_disk(&root).await.expect("seed index");

    let outcome = orch
        .reprocess_with_inputs(
            &index,
            meeting_id,
            Box::new(DelayingStubBackend {
                text: "um".into(),
                delay_ms: 0,
            }),
            Ok(single_cluster_turns(&samples)),
            ReprocessMode::Explicit,
        )
        .await
        .expect("reprocess must succeed");

    assert_eq!(
        outcome,
        ReprocessOutcome::Fresh,
        "Explicit must always report Fresh — the guard never applies"
    );

    let after = persistence::read_transcript(&meeting_dir).expect("read transcript after");
    assert!(
        after.iter().any(|s| s.text.contains("um")),
        "Explicit must persist the fresh text whatever its size; got {after:?}"
    );
    assert!(
        after.iter().all(|s| !s.text.contains("alpha")),
        "Explicit must replace the live text, not preserve it; got {after:?}"
    );
}

// ---------------------------------------------------------------------------
// Failed diarization
// ---------------------------------------------------------------------------

/// When the speakers cannot be identified, an explicit reprocess still saves the
/// fresh text, with the previous labels and names, and reports the failure.
#[tokio::test(flavor = "multi_thread")]
async fn failed_diarization_keeps_fresh_text_and_previous_speakers() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().to_path_buf();
    let orch = test_orchestrator(root.clone());
    let samples = fixture_samples();
    let end_ms = samples.len() as u64 / 16;
    let mut live = stale_seg(0, end_ms, "live words");
    live.speaker_id = Some("B".into());
    let meeting_id = build_meeting(&root, "No model", &samples, &[live], &[("B", "Bob")]);
    let meeting_dir = root.join(meeting_id.0.to_string());
    let index = MeetingIndex::open(":memory:").await.expect("open index");

    let failure = || AppError::ModelLoad {
        model_id: "diarizer".into(),
        context: "offline".into(),
    };
    let err = orch
        .reprocess_with_inputs(
            &index,
            meeting_id,
            Box::new(SingleTextBackend(Some("fresh words".into()))),
            Err(failure()),
            ReprocessMode::Explicit,
        )
        .await
        .expect_err("the failure must be reported");
    assert!(matches!(err, AppError::ModelLoad { .. }), "{err:?}");

    let rows = persistence::read_transcript(&meeting_dir).expect("read transcript");
    assert!(rows.iter().any(|s| s.text == "fresh words"), "{rows:?}");
    assert!(rows.iter().all(|s| s.speaker_id.as_deref() == Some("B")));
    let meta = persistence::read_metadata(&meeting_dir).expect("read metadata");
    assert_eq!(meta.speaker_names.get("B").map(String::as_str), Some("Bob"));
    assert_eq!(meta.speaker_count, 1);
}

/// When the live text is kept and the speakers cannot be identified, nothing
/// changes on disk and the progress indicator is cleared.
#[tokio::test(flavor = "multi_thread")]
async fn failed_diarization_leaves_kept_live_text_alone() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().to_path_buf();
    let orch = test_orchestrator(root.clone());
    let samples = fixture_samples();
    let live = stale_seg(0, samples.len() as u64 / 16, "a long live transcript to keep");
    let meeting_id = build_meeting(&root, "Kept", &samples, &[live], &[("A", "Alice")]);
    let transcript = root.join(meeting_id.0.to_string()).join("transcript.json");
    let before = std::fs::read(&transcript).expect("read transcript");
    let index = MeetingIndex::open(":memory:").await.expect("open index");
    let mut events = orch.subscribe_events();

    orch.reprocess_with_inputs(
        &index,
        meeting_id,
        Box::new(SingleTextBackend(Some("um".into()))),
        Err(AppError::Cancelled),
        ReprocessMode::Automatic,
    )
    .await
    .expect_err("the failure must be reported");

    assert_eq!(std::fs::read(&transcript).expect("read transcript"), before);
    let mut cleared = false;
    while let Ok(event) = events.try_recv() {
        cleared |= matches!(event, AppEvent::TranscriptReady { .. });
    }
    assert!(cleared, "TranscriptReady must clear the indicator");
}

// ---------------------------------------------------------------------------
// Gated end-to-end reprocess with real models
// ---------------------------------------------------------------------------

/// Stage the diarization GGUF under its bundled catalogue entry.
fn stage_diarizer(model_path: &std::path::Path, cache_dir: &std::path::Path) -> ModelManifestEntry {
    let entry = model_for_purpose(ModelPurpose::Diarize).clone();
    let weights = entry
        .runtime
        .as_ref()
        .expect("diarization entry declares a runtime")
        .weights
        .clone();
    let model_cache = cache_dir.join("diarize").join(&entry.id.0);
    std::fs::create_dir_all(&model_cache).expect("create model cache dir");
    let target = model_cache.join(weights);
    if std::fs::hard_link(model_path, &target).is_err() {
        std::fs::copy(model_path, &target).expect("copy diarization model");
    }
    entry
}

/// A committed 16 kHz mono diarizer fixture as f32 PCM.
fn diarizer_fixture(filename: &str) -> Vec<f32> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../diarizer/tests/fixtures")
        .join(filename);
    hound::WavReader::open(&path)
        .unwrap_or_else(|e| panic!("cannot open {path:?}: {e}"))
        .samples::<i16>()
        .map(|s| s.expect("read sample") as f32 / i16::MAX as f32)
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "model-gated: set MINUTIST_TC_COHERE_NANO_PATH + MINUTIST_DIARIZE_MODEL_PATH"]
async fn reprocess_labels_the_speakers_of_real_audio() {
    let _ = tracing_subscriber::fmt::try_init();
    let diarize_path = std::env::var_os("MINUTIST_DIARIZE_MODEL_PATH").filter(|v| !v.is_empty());
    let (Some(asr_path), Some(diarize_path)) = (asr::model_path(), diarize_path) else {
        eprintln!("skipping: set MINUTIST_TC_COHERE_NANO_PATH and MINUTIST_DIARIZE_MODEL_PATH");
        return;
    };

    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().join("meetings");
    std::fs::create_dir_all(&root).expect("create persistence root");
    let cache = dir.path().join("models");
    let manifest = vec![
        asr::stage_model(&asr_path, &cache),
        stage_diarizer(std::path::Path::new(&diarize_path), &cache),
    ];
    let (orch, _events) = asr::e2e_orchestrator(root.clone(), cache, manifest);
    orch.ensure_model(&asr::model_id())
        .await
        .expect("staged ASR model");
    let index = MeetingIndex::open(":memory:").await.expect("open index");

    for (fixture, speakers) in [
        ("two_speakers_synth.wav", 2),
        ("single_speaker_control.wav", 1),
    ] {
        let meeting_id = build_meeting(&root, fixture, &diarizer_fixture(fixture), &[], &[]);
        let meeting_dir = root.join(meeting_id.0.to_string());

        orch.reprocess(&index, meeting_id, ReprocessMode::Explicit)
            .await
            .expect("reprocess with real models");

        let rows = persistence::read_transcript(&meeting_dir).expect("read transcript");
        assert!(rows.iter().any(|s| s.speaker_id.is_some()), "{rows:?}");
        let meta = persistence::read_metadata(&meeting_dir).expect("read metadata");
        assert_eq!(meta.speaker_count, speakers, "{fixture}");
        assert!(meta.diarizer.is_some());

        // Labelling the stored text again gives the same speakers and words.
        let text = |rows: &[Segment]| -> String {
            rows.iter()
                .flat_map(|s| s.text.split_whitespace())
                .collect::<Vec<_>>()
                .join(" ")
        };
        orch.label_speakers(&index, meeting_id)
            .await
            .expect("label with the real model");
        let labelled = persistence::read_transcript(&meeting_dir).expect("read transcript");
        assert_eq!(text(&labelled), text(&rows));
        let meta = persistence::read_metadata(&meeting_dir).expect("read metadata");
        assert_eq!(meta.speaker_count, speakers, "{fixture} labelled");
    }
}
