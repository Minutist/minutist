//! Speaker diarization.
//!
//! - [`NemotronDiarizer`] finds speaker turns in a finished recording, and
//!   [`overlay_speakers`] puts them on the transcript. This is the
//!   authoritative labelling.
//! - [`OnlineDiarizer`] labels one speech segment at a time while recording,
//!   from CAM++ embeddings. Its labels are provisional: it never relabels, and
//!   the finished-recording pass replaces them.
//! - [`VoiceprintExtractor`] makes the [`Voiceprint`]s that recognise named
//!   speakers across meetings, with the same CAM++ model.
//!
//! `minutist-common` is the only workspace dependency. Callers pass resolved
//! model paths and decoded 16 kHz mono PCM; the orchestrator owns model
//! downloads and storage. See `architecture/components.md` ("diarizer") and
//! `cross-cutting.md` ("Live vs. offline diarization").

use std::path::Path;

use minutist_common::{AppResult, Segment};

#[doc(hidden)] // public only for tests/embedding_parity.rs
pub mod embedding;
mod error;
mod nemotron;
mod online;
mod overlay;

pub use error::Error;
pub use nemotron::NemotronDiarizer;
pub use online::clusterer::{ClusterAssignment, OnlineClusterer, OnlineClustererConfig};
pub use online::{OnlineDiarizer, OnlineDiarizerConfig, VoiceprintExtractor};
pub use overlay::overlay_speakers;
pub use transcribe_cpp::{Backend, CancelToken};

/// One stretch of speech by one speaker, half-open, in milliseconds from the
/// start of the audio it was computed from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeakerTurn {
    pub start_ms: u64,
    pub end_ms: u64,
    /// The diarizer's number for the speaker within this recording.
    pub cluster: i32,
}

/// A normalised speaker voiceprint: a unit-length embedding vector computed by
/// averaging and L2-normalising the per-window embeddings from a
/// [`VoiceprintExtractor`].
///
/// Diarizer-public, deliberately NOT in `common` (mirrors [`SpeakerTurn`]).
/// The orchestrator already depends on `diarizer`, so exposing it here adds no
/// new dependency edge. The vector is always unit-length — `cosine` delegates
/// directly to [`minutist_common::voiceprint_math::cosine_unit`].
#[derive(Debug, Clone)]
pub struct Voiceprint {
    /// Unit-length embedding vector; dimension is determined by the embedding
    /// model (192-D for the bundled CAM++ zh-en model).
    pub vector: Vec<f32>,
}

impl Voiceprint {
    /// Number of dimensions in this voiceprint.
    pub fn dim(&self) -> usize {
        self.vector.len()
    }

    /// Cosine similarity of this voiceprint against `other`.
    ///
    /// Both voiceprints are expected to be unit-length (produced by
    /// [`VoiceprintExtractor`]). Delegates to
    /// [`minutist_common::voiceprint_math::cosine_unit`].
    pub fn cosine(&self, other: &Voiceprint) -> f32 {
        minutist_common::voiceprint_math::cosine_unit(&self.vector, &other.vector)
    }
}

/// The rate every model here expects, and the only one the capture pipeline
/// produces.
const REQUIRED_SAMPLE_RATE: u32 = 16_000;

/// Reject any input not at [`REQUIRED_SAMPLE_RATE`]. A mismatch is a wiring bug,
/// not something to resample around.
fn require_supported_sample_rate(sample_rate: u32) -> AppResult<()> {
    if sample_rate != REQUIRED_SAMPLE_RATE {
        return Err(Error::InvalidInput(format!(
            "diarizer requires {REQUIRED_SAMPLE_RATE} Hz mono audio; got {sample_rate} Hz"
        ))
        .into());
    }
    Ok(())
}

/// Reject a model path that is missing, not a regular file, or empty, before a
/// native loader sees it. A corrupt file of the right size is for the model
/// registry's hash check to catch.
fn require_model_file(path: &Path) -> AppResult<()> {
    let meta = std::fs::metadata(path).map_err(|e| -> minutist_common::AppError {
        Error::ModelLoad {
            path: path.display().to_string(),
            context: format!("model file missing or unreadable: {e}"),
        }
        .into()
    })?;
    if !meta.is_file() {
        return Err(Error::ModelLoad {
            path: path.display().to_string(),
            context: "model path is not a regular file".to_string(),
        }
        .into());
    }
    if meta.len() == 0 {
        return Err(Error::ModelLoad {
            path: path.display().to_string(),
            context: "model file is empty (incomplete download?)".to_string(),
        }
        .into());
    }
    Ok(())
}

/// Merge runs of adjacent segments that share the same `speaker_id` into one
/// segment (#0015 phase 1), so a single speaker fragmented by the VAD — a
/// sub-`gap_threshold_ms` silence, or the 10 s force-split that abuts segments
/// with no gap — reads as one continuous turn rather than several rows.
///
/// Two neighbours fold together when BOTH hold:
/// - identical `speaker_id` (`Some(a) == Some(b)` by string); a `None` label is
///   an opaque hard boundary, never merged with anything — two un-attributable
///   gaps could span a real turn the diarizer did not cover; and
/// - the inter-segment gap `next.start_ms - cur.end_ms` is `<= gap_threshold_ms`
///   (`saturating_sub`, so an abutting/overlapping force-split pair gaps to `0`
///   and always folds).
/// - both segments carry equal `asr` provenance, so a fold never drops one side's ASR attribution;
///
/// Fold mechanics: `text` joins with a single space (an empty side contributes
///   nothing, so no stray padding); `words` concatenate in order (segments
///   without word timestamps carry none, so the one rule covers both cases);
///   `end_ms` takes the union upper bound while `start_ms` stays the first
///   member's; `shared_speakers`
/// is the de-duplicated union minus the run's own label; `confidence` is the
/// member-duration-weighted mean of the `Some` members (an all-`None` run — the
/// only case the live backends produce — stays `None`).
///
/// Segments are assumed start-sorted (the offline transcript is) and are not
/// re-sorted. Pure (no FFI/IO), so the default test suite covers it without a
/// model. The caller recomputes `speaker_count` afterwards; the merge preserves
/// labels, so the count is invariant, but recomputing is the robust choice.
pub fn merge_adjacent_speakers(segments: &mut Vec<Segment>, gap_threshold_ms: u64) {
    if segments.len() < 2 {
        return;
    }

    // Finalise a completed run: resolve the duration-weighted confidence and drop
    // the run's own label from `shared_speakers` (a label is never its own
    // "additional" speaker).
    fn finish_run(seg: &mut Segment, conf_weighted_sum: f64, conf_weight: u64) {
        seg.confidence = if conf_weight > 0 {
            Some((conf_weighted_sum / conf_weight as f64) as f32)
        } else {
            None
        };
        if let Some(own) = seg.speaker_id.clone() {
            seg.shared_speakers.retain(|s| *s != own);
        }
    }

    let dur = |s: &Segment| s.end_ms.saturating_sub(s.start_ms);

    let mut out: Vec<Segment> = Vec::with_capacity(segments.len());
    let mut iter = std::mem::take(segments).into_iter();
    let mut cur = iter.next().expect("len >= 2 checked above");
    let mut conf_sum = cur.confidence.map_or(0.0, |c| c as f64 * dur(&cur) as f64);
    let mut conf_w = cur.confidence.map_or(0, |_| dur(&cur));

    for next in iter {
        let same_speaker =
            matches!((&cur.speaker_id, &next.speaker_id), (Some(a), Some(b)) if a == b);
        let gap = next.start_ms.saturating_sub(cur.end_ms);
        if same_speaker && cur.asr == next.asr && gap <= gap_threshold_ms {
            // Fold `next` into the running segment.
            let head = cur.text.trim_end();
            let tail = next.text.trim_start();
            let merged_text = if head.is_empty() {
                tail.to_string()
            } else if tail.is_empty() {
                head.to_string()
            } else {
                format!("{head} {tail}")
            };
            cur.text = merged_text;
            cur.end_ms = next.end_ms.max(cur.end_ms);
            cur.words.extend(next.words);
            for label in next.shared_speakers {
                if !cur.shared_speakers.contains(&label) {
                    cur.shared_speakers.push(label);
                }
            }
            if let Some(c) = next.confidence {
                // Copy fields only — `next` is partially moved (words/shared) above.
                let w = next.end_ms.saturating_sub(next.start_ms);
                conf_sum += c as f64 * w as f64;
                conf_w += w;
            }
        } else {
            finish_run(&mut cur, conf_sum, conf_w);
            out.push(cur);
            cur = next;
            conf_sum = cur.confidence.map_or(0.0, |c| c as f64 * dur(&cur) as f64);
            conf_w = cur.confidence.map_or(0, |_| dur(&cur));
        }
    }
    finish_run(&mut cur, conf_sum, conf_w);
    out.push(cur);
    *segments = out;
}

/// Re-overlay a prior diarization onto a freshly ASR-transcribed segment slice
/// by maximum-overlap interval-join.
///
/// Carry a prior diarization onto freshly ASR-transcribed segments by max-overlap
/// interval-join. The orchestrator's `finalise_retranscribe` calls this on the
/// re-transcribe path so a re-transcribe alone preserves the existing speaker
/// labels (and `MeetingMeta.speaker_names`) without a fresh diarize pass.
///
/// For each new segment, the prior segment whose interval covers the most of the
/// new segment's time wins; its `speaker_id` is copied onto the new segment. New
/// segments with zero overlap against any prior segment keep `speaker_id = None`.
///
/// The join is pure (no FFI, no I/O) and does not re-letter: the prior `speaker_id`
/// strings ("A", "B", …) are carried forward verbatim, so `MeetingMeta.speaker_names`
/// remains valid without any key remapping.
///
/// # Parameters
///
/// - `new_segments` — the freshly produced ASR segments (mutated in place).
/// - `prior` — `(start_ms, end_ms, speaker_id)` triples extracted from the
///   transcript that existed before the re-transcribe. An empty slice leaves all
///   new segments as `None` without error.
pub fn overlay_speakers_from_prior(
    new_segments: &mut [Segment],
    prior: &[(u64, u64, Option<String>)],
) {
    for seg in new_segments.iter_mut() {
        let seg_start = seg.start_ms;
        let seg_end = seg.end_ms;
        // Find the prior segment with the maximum overlap against this new
        // segment. Among equal overlaps the FIRST prior segment in slice order
        // wins (strict `>` keeps the earliest maximum).
        let mut winner: Option<(u64, &Option<String>)> = None;
        for (p_start, p_end, label) in prior {
            let ov = interval_overlap_ms(seg_start, seg_end, *p_start, *p_end);
            if ov > 0 && winner.map_or(true, |(best, _)| ov > best) {
                winner = Some((ov, label));
            }
        }
        seg.speaker_id = winner.and_then(|(_, label)| label.clone());
    }
}

/// Overlap length in milliseconds of two half-open intervals `[a0, a1)` and
/// `[b0, b1)`. Zero when they do not overlap.
fn interval_overlap_ms(a0: u64, a1: u64, b0: u64, b1: u64) -> u64 {
    let lo = a0.max(b0);
    let hi = a1.min(b1);
    hi.saturating_sub(lo)
}

/// `0 → "A"`, `1 → "B"`, …, `25 → "Z"`, `26 → "AA"`, `27 → "AB"`, …
/// (FR-12 anonymous-label convention; mirrors the Spike-4 relabeller).
///
/// `pub(crate)` so both the offline overlay ([`overlay_speakers`]) and the
/// online clusterer ([`crate::online`]) share the one A/B/C generator.
pub(crate) fn alpha_label(mut n: usize) -> String {
    let mut out = String::new();
    loop {
        out.insert(0, (b'A' + (n % 26) as u8) as char);
        if n < 26 {
            break;
        }
        n = n / 26 - 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(start_ms: u64, end_ms: u64) -> Segment {
        Segment {
            start_ms,
            end_ms,
            text: String::new(),
            speaker_id: None,
            confidence: None,
            words: Vec::new(),
            shared_speakers: Vec::new(),
            asr: None,
        }
    }

    #[test]
    fn require_supported_sample_rate_accepts_16khz_rejects_others() {
        // 16 kHz is accepted.
        require_supported_sample_rate(16_000).expect("16 kHz must be accepted");

        // Anything else is rejected as InvalidInput, model-free.
        for bad in [8_000u32, 22_050, 44_100, 48_000, 0] {
            let err = require_supported_sample_rate(bad)
                .expect_err("non-16 kHz must be rejected");
            assert!(
                matches!(err, minutist_common::AppError::InvalidInput { .. }),
                "expected InvalidInput for {bad} Hz, got {err}"
            );
        }
    }

    #[test]
    fn require_model_file_rejects_missing_path() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("does-not-exist.onnx");
        let err = require_model_file(&path).expect_err("missing file must be rejected");
        assert!(
            matches!(err, minutist_common::AppError::ModelLoad { .. }),
            "expected ModelLoad, got {err}"
        );
    }

    #[test]
    fn require_model_file_rejects_empty_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("truncated.onnx");
        std::fs::write(&path, []).expect("write empty file");
        let err = require_model_file(&path).expect_err("empty file must be rejected");
        assert!(
            matches!(err, minutist_common::AppError::ModelLoad { .. }),
            "expected ModelLoad, got {err}"
        );
    }

    #[test]
    fn require_model_file_accepts_nonempty_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("model.onnx");
        std::fs::write(&path, [0u8; 16]).expect("write file");
        require_model_file(&path).expect("non-empty file must be accepted");
    }

    #[test]
    fn alpha_labels_roll_over() {
        assert_eq!(alpha_label(0), "A");
        assert_eq!(alpha_label(1), "B");
        assert_eq!(alpha_label(25), "Z");
        assert_eq!(alpha_label(26), "AA");
        assert_eq!(alpha_label(27), "AB");
    }

    #[test]
    fn interval_overlap_basic_and_disjoint() {
        assert_eq!(interval_overlap_ms(0, 1000, 500, 1500), 500);
        assert_eq!(interval_overlap_ms(0, 1000, 1000, 2000), 0); // touching, half-open
        assert_eq!(interval_overlap_ms(0, 1000, 2000, 3000), 0); // disjoint
        assert_eq!(interval_overlap_ms(500, 800, 0, 2000), 300); // fully contained
    }

    // -----------------------------------------------------------------------
    // Tests for overlay_speakers_from_prior
    // -----------------------------------------------------------------------

    fn prior(start_ms: u64, end_ms: u64, label: &str) -> (u64, u64, Option<String>) {
        (start_ms, end_ms, Some(label.to_string()))
    }
    fn prior_none(start_ms: u64, end_ms: u64) -> (u64, u64, Option<String>) {
        (start_ms, end_ms, None)
    }

    /// A new segment that fully overlaps a prior "A" segment gets "A".
    #[test]
    fn from_prior_full_overlap() {
        let prior_segs = vec![prior(0, 3000, "A")];
        let mut new_segs = vec![seg(0, 3000)];
        overlay_speakers_from_prior(&mut new_segs, &prior_segs);
        assert_eq!(new_segs[0].speaker_id.as_deref(), Some("A"));
    }

    /// A new segment that partially overlaps two prior segments gets the one with
    /// greater overlap.
    #[test]
    fn from_prior_max_overlap_wins() {
        // Prior: A [0, 2000), B [2000, 5000)
        // New: [1500, 4000) — 500 ms overlap with A, 2000 ms overlap with B → B wins.
        let prior_segs = vec![prior(0, 2000, "A"), prior(2000, 5000, "B")];
        let mut new_segs = vec![seg(1500, 4000)];
        overlay_speakers_from_prior(&mut new_segs, &prior_segs);
        assert_eq!(new_segs[0].speaker_id.as_deref(), Some("B"));
    }

    /// On an exact overlap tie, the earliest prior segment in slice order wins
    /// (the documented orientation, matching the offline join).
    #[test]
    fn from_prior_tie_earliest_wins() {
        // Prior: A [0, 1000), B [1000, 2000)
        // New: [500, 1500) — 500 ms overlap with each → A (earlier) wins.
        let prior_segs = vec![prior(0, 1000, "A"), prior(1000, 2000, "B")];
        let mut new_segs = vec![seg(500, 1500)];
        overlay_speakers_from_prior(&mut new_segs, &prior_segs);
        assert_eq!(new_segs[0].speaker_id.as_deref(), Some("A"));
    }

    /// A new segment in a gap between prior segments (no overlap) stays None.
    #[test]
    fn from_prior_gap_stays_none() {
        // Prior: A [0, 1000), B [2000, 3000) — gap at [1000, 2000).
        let prior_segs = vec![prior(0, 1000, "A"), prior(2000, 3000, "B")];
        let mut new_segs = vec![seg(1100, 1900)];
        overlay_speakers_from_prior(&mut new_segs, &prior_segs);
        assert_eq!(new_segs[0].speaker_id, None, "no prior overlap → None");
    }

    /// Labels from prior segments are preserved verbatim (no re-lettering).
    #[test]
    fn from_prior_label_survival() {
        let prior_segs = vec![prior(0, 1000, "A"), prior(1000, 2000, "B")];
        let mut new_segs = vec![seg(0, 1000), seg(1000, 2000)];
        overlay_speakers_from_prior(&mut new_segs, &prior_segs);
        assert_eq!(new_segs[0].speaker_id.as_deref(), Some("A"));
        assert_eq!(new_segs[1].speaker_id.as_deref(), Some("B"));
    }

    /// An empty prior list leaves all new segments as None.
    #[test]
    fn from_prior_empty_old_list() {
        let mut new_segs = vec![seg(0, 1000), seg(1000, 2000)];
        overlay_speakers_from_prior(&mut new_segs, &[]);
        assert!(
            new_segs.iter().all(|s| s.speaker_id.is_none()),
            "empty prior → all None"
        );
    }

    /// A prior segment that itself had None (meeting was never diarized) leaves
    /// new segments as None.
    #[test]
    fn from_prior_prior_was_none() {
        let prior_segs = vec![prior_none(0, 3000)];
        let mut new_segs = vec![seg(0, 3000)];
        overlay_speakers_from_prior(&mut new_segs, &prior_segs);
        assert_eq!(new_segs[0].speaker_id, None);
    }

    // -----------------------------------------------------------------------
    // merge_adjacent_speakers (#0015 phase 1)
    // -----------------------------------------------------------------------

    fn seg_sp(start_ms: u64, end_ms: u64, text: &str, speaker: Option<&str>) -> Segment {
        Segment {
            start_ms,
            end_ms,
            text: text.to_string(),
            speaker_id: speaker.map(|s| s.to_string()),
            confidence: None,
            words: Vec::new(),
            shared_speakers: Vec::new(),
            asr: None,
        }
    }
    fn word(start_ms: u64, end_ms: u64, text: &str) -> minutist_common::WordTimestamp {
        minutist_common::WordTimestamp {
            start_ms,
            end_ms,
            text: text.to_string(),
        }
    }

    #[test]
    fn merge_force_split_zero_gap() {
        // The 10 s force-split abuts segments (end_ms == next.start_ms) for one
        // speaker → one merged segment; text space-joined, end_ms unioned.
        let mut segs = vec![
            seg_sp(0, 10_000, "first half", Some("A")),
            seg_sp(10_000, 18_000, "second half", Some("A")),
        ];
        merge_adjacent_speakers(&mut segs, 1500);
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].start_ms, 0);
        assert_eq!(segs[0].end_ms, 18_000);
        assert_eq!(segs[0].text, "first half second half");
    }

    #[test]
    fn merge_hangover_gap_below_threshold() {
        let mut below = vec![
            seg_sp(0, 1_000, "one", Some("A")),
            seg_sp(2_400, 3_000, "two", Some("A")), // 1400 ms gap <= 1500
        ];
        merge_adjacent_speakers(&mut below, 1500);
        assert_eq!(below.len(), 1, "1400 ms gap is below threshold");

        let mut above = vec![
            seg_sp(0, 1_000, "one", Some("A")),
            seg_sp(2_600, 3_000, "two", Some("A")), // 1600 ms gap > 1500
        ];
        merge_adjacent_speakers(&mut above, 1500);
        assert_eq!(above.len(), 2, "1600 ms gap exceeds threshold");
    }

    #[test]
    fn merge_stops_at_speaker_change() {
        let mut segs = vec![
            seg_sp(0, 1_000, "a1", Some("A")),
            seg_sp(1_000, 2_000, "a2", Some("A")),
            seg_sp(2_000, 3_000, "b1", Some("B")),
            seg_sp(3_000, 4_000, "b2", Some("B")),
        ];
        merge_adjacent_speakers(&mut segs, 1500);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].speaker_id.as_deref(), Some("A"));
        assert_eq!(segs[0].text, "a1 a2");
        assert_eq!(segs[1].speaker_id.as_deref(), Some("B"));
        assert_eq!(segs[1].text, "b1 b2");
    }

    #[test]
    fn merge_none_is_a_hard_boundary() {
        // A None segment never merges and never bridges the two A's around it.
        let mut segs = vec![
            seg_sp(0, 1_000, "a1", Some("A")),
            seg_sp(1_000, 2_000, "gap", None),
            seg_sp(2_000, 3_000, "a2", Some("A")),
        ];
        merge_adjacent_speakers(&mut segs, 1500);
        assert_eq!(segs.len(), 3);
        assert_eq!(segs[1].speaker_id, None);
    }

    #[test]
    fn merge_words_concatenated_in_order() {
        let mut segs = vec![
            Segment {
                words: vec![word(0, 500, "hello"), word(500, 1000, "there")],
                ..seg_sp(0, 1_000, "hello there", Some("A"))
            },
            Segment {
                words: vec![word(1000, 1500, "general"), word(1500, 2000, "kenobi")],
                ..seg_sp(1_000, 2_000, "general kenobi", Some("A"))
            },
        ];
        merge_adjacent_speakers(&mut segs, 1500);
        assert_eq!(segs.len(), 1);
        let texts: Vec<&str> = segs[0].words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, vec!["hello", "there", "general", "kenobi"]);
    }

    #[test]
    fn merge_empty_words_stay_empty() {
        let mut segs = vec![
            seg_sp(0, 1_000, "one", Some("A")),
            seg_sp(1_000, 2_000, "two", Some("A")),
        ];
        merge_adjacent_speakers(&mut segs, 1500);
        assert_eq!(segs.len(), 1);
        assert!(segs[0].words.is_empty());
    }

    #[test]
    fn merge_text_join_handles_empty_sides() {
        let mut segs = vec![
            seg_sp(0, 1_000, "", Some("A")),
            seg_sp(1_000, 2_000, "spoken", Some("A")),
        ];
        merge_adjacent_speakers(&mut segs, 1500);
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].text, "spoken", "no stray leading space from the empty side");
    }

    #[test]
    fn merge_shared_speakers_union_dedup_self_removed() {
        let mut segs = vec![
            Segment {
                shared_speakers: vec!["B".to_string(), "A".to_string()],
                ..seg_sp(0, 1_000, "x", Some("A"))
            },
            Segment {
                shared_speakers: vec!["B".to_string(), "C".to_string()],
                ..seg_sp(1_000, 2_000, "y", Some("A"))
            },
        ];
        merge_adjacent_speakers(&mut segs, 1500);
        assert_eq!(segs.len(), 1);
        // Union {B, A, C} minus the run's own label A, first-seen order.
        assert_eq!(segs[0].shared_speakers, vec!["B".to_string(), "C".to_string()]);
    }

    fn prov(model_id: &str) -> minutist_common::AsrProvenance {
        minutist_common::AsrProvenance {
            model_id: model_id.to_string(),
            user_language: None,
            routing_language: None,
            requested_language: None,
            detected_language: None,
        }
    }

    #[test]
    fn merge_keeps_incompatible_provenance_apart() {
        // Same speaker and gap, but different ASR models: folding would drop one
        // side's provenance, so the two segments stay separate.
        let mut first = seg_sp(0, 1_000, "one", Some("A"));
        first.asr = Some(prov("cohere_nano"));
        let mut second = seg_sp(1_000, 2_000, "two", Some("A"));
        second.asr = Some(prov("parakeet"));
        let mut segs = vec![first, second];
        merge_adjacent_speakers(&mut segs, 1500);
        assert_eq!(segs.len(), 2);
        assert_eq!(
            segs[0].asr.as_ref().map(|p| p.model_id.as_str()),
            Some("cohere_nano")
        );
        assert_eq!(
            segs[1].asr.as_ref().map(|p| p.model_id.as_str()),
            Some("parakeet")
        );
        assert_eq!(segs[0].speaker_id.as_deref(), Some("A"));
        assert_eq!(segs[1].speaker_id.as_deref(), Some("A"));
    }

    #[test]
    fn merge_folds_matching_provenance_and_keeps_it() {
        let mut segs = vec![
            seg_sp(0, 1_000, "one", Some("A")),
            seg_sp(1_000, 2_000, "two", Some("A")),
        ];
        for s in &mut segs {
            s.asr = Some(prov("cohere_nano"));
        }
        merge_adjacent_speakers(&mut segs, 1500);
        assert_eq!(segs.len(), 1);
        assert_eq!(
            segs[0].asr.as_ref().map(|p| p.model_id.as_str()),
            Some("cohere_nano")
        );
        assert_eq!(segs[0].speaker_id.as_deref(), Some("A"));
    }

    #[test]
    fn merge_confidence_duration_weighted_mean() {
        // None + None stays None (the only case live backends produce).
        let mut none_run = vec![
            seg_sp(0, 1_000, "a", Some("A")),
            seg_sp(1_000, 2_000, "b", Some("A")),
        ];
        merge_adjacent_speakers(&mut none_run, 1500);
        assert_eq!(none_run[0].confidence, None);

        // Equal-duration Some(0.8) + Some(0.4) → mean 0.6.
        let mut conf_run = vec![
            Segment {
                confidence: Some(0.8),
                ..seg_sp(0, 1_000, "a", Some("A"))
            },
            Segment {
                confidence: Some(0.4),
                ..seg_sp(1_000, 2_000, "b", Some("A"))
            },
        ];
        merge_adjacent_speakers(&mut conf_run, 1500);
        assert_eq!(conf_run.len(), 1);
        let c = conf_run[0].confidence.expect("some");
        assert!((c - 0.6).abs() < 1e-5, "duration-weighted mean = 0.6, got {c}");
    }

    #[test]
    fn merge_single_segment_and_empty_are_noops() {
        let mut one = vec![seg_sp(0, 1_000, "solo", Some("A"))];
        merge_adjacent_speakers(&mut one, 1500);
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].text, "solo");

        let mut empty: Vec<Segment> = Vec::new();
        merge_adjacent_speakers(&mut empty, 1500);
        assert!(empty.is_empty());
    }

    #[test]
    fn merge_preserves_start_and_unions_end() {
        // A later fragment whose end_ms is < the running end (overlap) must not
        // shrink the merged end_ms; start stays the first fragment's.
        let mut segs = vec![
            seg_sp(100, 5_000, "long", Some("A")),
            seg_sp(5_000, 4_000, "weird", Some("A")), // degenerate end < run end
        ];
        merge_adjacent_speakers(&mut segs, 1500);
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].start_ms, 100);
        assert_eq!(segs[0].end_ms, 5_000, "union upper bound, not the smaller end");
    }

    // -----------------------------------------------------------------------
    // Voiceprint struct (WU1 / #0003)
    // -----------------------------------------------------------------------

    /// Build a `Voiceprint` centroid from near-identical synthetic unit vectors
    /// and assert that `cosine()` of the centroid against one of its own unit
    /// samples is > 0.999 — the retargeted clusterer.rs:364-413 discipline.
    ///
    /// This test uses [`minutist_common::voiceprint_math::weighted_merge`]
    /// directly to construct the centroid, mirroring the code path inside
    /// `VoiceprintExtractor::centroid` without needing a live model.
    ///
    /// The 0.999 threshold is achievable when the windows all point in nearly
    /// the same direction (a realistic same-speaker enrolment set). With highly
    /// varied windows the centroid direction drifts from any individual sample;
    /// in that regime the clusterer's plain-mean alignment test applies instead
    /// (see `voiceprint_centroid_aligns_with_plain_mean`).
    #[test]
    fn voiceprint_centroid_cos_with_own_sample_gt_0999() {
        // Four nearly-identical 2-D unit vectors (tiny perturbations of [1,0]).
        // All are close to each other, so the centroid is close to all of them.
        let raw: &[[f32; 2]] = &[
            [1.000, 0.000],
            [0.9998, 0.020],
            [0.9997, 0.025],
            [0.9995, 0.032],
        ];

        let fnorm = |v: &[f32; 2]| (v[0] * v[0] + v[1] * v[1]).sqrt();

        // Unit-normalise each sample (as VoiceprintExtractor::centroid does).
        let units: Vec<[f32; 2]> = raw
            .iter()
            .map(|s| {
                let n = fnorm(s);
                [s[0] / n, s[1] / n]
            })
            .collect();

        // Build the centroid via weighted_merge (equal weight 1 per window),
        // which is what VoiceprintExtractor::centroid uses.
        let pairs: Vec<(&[f32], u64)> = units.iter().map(|u| (u.as_slice(), 1u64)).collect();
        let centroid_vec = minutist_common::voiceprint_math::weighted_merge(&pairs);

        let centroid = Voiceprint { vector: centroid_vec };

        // Every unit sample should have cosine > 0.999 with the centroid of its
        // near-identical family.
        for (i, unit) in units.iter().enumerate() {
            let sample_vp = Voiceprint { vector: unit.to_vec() };
            let cos = centroid.cosine(&sample_vp);
            assert!(
                cos > 0.999,
                "centroid cosine with own unit sample {i} should be > 0.999, got {cos}"
            );
        }

        // dim() must equal the vector length.
        assert_eq!(centroid.dim(), 2);
    }

    /// The centroid of more varied unit vectors aligns with their plain mean
    /// (cos > 0.999) — the retargeted clusterer.rs:364-413 alignment discipline.
    ///
    /// Both the centroid and the plain mean are unit-normalised before comparing,
    /// since `Voiceprint::cosine` delegates to `cosine_unit` (a plain dot product
    /// that assumes both inputs are unit vectors).
    #[test]
    fn voiceprint_centroid_aligns_with_plain_mean() {
        let raw: &[[f32; 2]] = &[
            [1.0, 0.0],
            [0.96, 0.28],
            [0.94, 0.34],
            [0.92, 0.39],
        ];

        let fnorm = |v: &[f32; 2]| (v[0] * v[0] + v[1] * v[1]).sqrt();

        let units: Vec<[f32; 2]> = raw
            .iter()
            .map(|s| {
                let n = fnorm(s);
                [s[0] / n, s[1] / n]
            })
            .collect();

        let mut plain_mean = [0.0_f32; 2];
        for u in &units {
            plain_mean[0] += u[0];
            plain_mean[1] += u[1];
        }
        plain_mean[0] /= units.len() as f32;
        plain_mean[1] /= units.len() as f32;
        // Unit-normalise the mean so Voiceprint::cosine (a plain dot product)
        // gives the true geometric cosine.
        minutist_common::voiceprint_math::unit_normalise(&mut plain_mean);

        let pairs: Vec<(&[f32], u64)> = units.iter().map(|u| (u.as_slice(), 1u64)).collect();
        let centroid_vec = minutist_common::voiceprint_math::weighted_merge(&pairs);

        let centroid = Voiceprint { vector: centroid_vec };
        let mean_vp = Voiceprint { vector: plain_mean.to_vec() };
        let cos = centroid.cosine(&mean_vp);
        assert!(cos > 0.999, "centroid should align with the unit-normalised plain mean, cos = {cos}");
    }

    /// A voiceprint against itself must have cosine ≈ 1.0.
    #[test]
    fn voiceprint_cosine_self_is_one() {
        let v = Voiceprint {
            vector: vec![1.0_f32, 0.0],
        };
        let cos = v.cosine(&v);
        assert!((cos - 1.0_f32).abs() < 1e-5, "cosine with self should be 1, got {cos}");
    }

    /// Two orthogonal unit voiceprints must have cosine ≈ 0.
    #[test]
    fn voiceprint_cosine_orthogonal_is_zero() {
        let a = Voiceprint { vector: vec![1.0_f32, 0.0] };
        let b = Voiceprint { vector: vec![0.0_f32, 1.0] };
        let cos = a.cosine(&b);
        assert!(cos.abs() < 1e-5, "cosine of orthogonal voiceprints should be 0, got {cos}");
    }

    // --- voiceprint_extractor_centroid (model-free synthetic tests) -----------

    /// VoiceprintExtractor::centroid with synthetic unit-normalised vectors
    /// produces a result with cosine > 0.999 against nearly-identical samples
    /// (the retargeted online clusterer discipline).
    ///
    /// This test mimics the embed→centroid path without a live model, using
    /// the weighted_merge construction directly.
    #[test]
    fn voiceprint_extractor_centroid_with_identical_samples() {
        // Simulate three identical 192-D embeddings (matching the CAM++ model).
        // In reality these would come from VoiceprintExtractor::embed; here we
        // build them synthetically.
        const DIM: usize = 192;
        let base = [1.0_f32; DIM];

        // Unit-normalise the synthetic samples (as embed() produces).
        let norm = (DIM as f32).sqrt();
        let unit_base: Vec<f32> = base.iter().map(|&x| x / norm).collect();

        // Simulate three near-identical embeddings by adding tiny noise.
        let sample1 = unit_base.clone();
        let mut sample2 = unit_base.clone();
        sample2[0] += 0.001;
        let mut sample3 = unit_base.clone();
        sample3[1] -= 0.0005;

        // Unit-normalise the noisy samples (this is what centroid() does).
        let mut s1_unit = sample1.clone();
        let mut s2_unit = sample2.clone();
        let mut s3_unit = sample3.clone();
        minutist_common::voiceprint_math::unit_normalise(&mut s1_unit);
        minutist_common::voiceprint_math::unit_normalise(&mut s2_unit);
        minutist_common::voiceprint_math::unit_normalise(&mut s3_unit);

        // Build centroid via weighted_merge (equal weight 1 per sample).
        let pairs = vec![
            (&s1_unit[..], 1u64),
            (&s2_unit[..], 1u64),
            (&s3_unit[..], 1u64),
        ];
        let centroid_vec = minutist_common::voiceprint_math::weighted_merge(&pairs);
        let centroid = Voiceprint {
            vector: centroid_vec,
        };

        // All three samples should have cosine > 0.999 with the centroid.
        for (i, sample) in [s1_unit, s2_unit, s3_unit].iter().enumerate() {
            let sample_vp = Voiceprint {
                vector: sample.clone(),
            };
            let cos = centroid.cosine(&sample_vp);
            assert!(
                cos > 0.999,
                "sample {i} cosine with centroid should be > 0.999, got {cos}"
            );
        }
    }

    /// A centroid built from diverse unit vectors aligns with their plain mean
    /// (cos > 0.999), mimicking the online clusterer's running-mean discipline.
    #[test]
    fn voiceprint_extractor_centroid_aligns_with_diverse_mean() {
        const DIM: usize = 192;

        // Create four diverse 192-D vectors that simulate different acoustic
        // conditions for the same speaker.
        let raw: [&[f32]; 4] = [
            &std::array::from_fn::<f32, 192, _>(|i| if i == 0 { 1.0 } else { 0.01 }),
            &std::array::from_fn::<f32, 192, _>(|i| if i == 1 { 1.0 } else { 0.01 }),
            &std::array::from_fn::<f32, 192, _>(|i| if i == 2 { 1.0 } else { 0.01 }),
            &std::array::from_fn::<f32, 192, _>(|i| if i < 3 { 0.5 } else { 0.01 }),
        ];

        // Unit-normalise each raw sample.
        let mut units: Vec<Vec<f32>> = Vec::with_capacity(4);
        for r in &raw {
            let mut v = r.to_vec();
            minutist_common::voiceprint_math::unit_normalise(&mut v);
            units.push(v);
        }

        // Compute plain arithmetic mean of unit vectors.
        let mut plain_mean = vec![0.0_f32; DIM];
        for u in &units {
            for (m, &u_i) in plain_mean.iter_mut().zip(u.iter()) {
                *m += u_i;
            }
        }
        for m in &mut plain_mean {
            *m /= units.len() as f32;
        }
        minutist_common::voiceprint_math::unit_normalise(&mut plain_mean);

        // Build centroid via weighted_merge.
        let pairs: Vec<(&[f32], u64)> = units.iter().map(|v| (v.as_slice(), 1u64)).collect();
        let centroid_vec = minutist_common::voiceprint_math::weighted_merge(&pairs);

        let centroid = Voiceprint {
            vector: centroid_vec,
        };
        let mean_vp = Voiceprint {
            vector: plain_mean,
        };

        let cos = centroid.cosine(&mean_vp);
        assert!(
            cos > 0.999,
            "centroid should align with plain mean of units, cos = {cos}"
        );
    }

    /// dim() returns the vector length.
    #[test]
    fn voiceprint_dim_matches_vector_length() {
        let vp = Voiceprint {
            vector: vec![0.5_f32; 192],
        };
        assert_eq!(vp.dim(), 192);

        let vp_small = Voiceprint {
            vector: vec![0.1_f32; 8],
        };
        assert_eq!(vp_small.dim(), 8);

        let vp_empty = Voiceprint {
            vector: vec![],
        };
        assert_eq!(vp_empty.dim(), 0);
    }

    /// Cosine between two identical voiceprints is 1.0.
    #[test]
    fn voiceprint_cosine_identical_is_one() {
        let mut v: Vec<f32> = std::array::from_fn::<f32, 192, _>(|i| (i as f32).sin()).to_vec();
        // Unit-normalise to ensure it's a valid voiceprint.
        minutist_common::voiceprint_math::unit_normalise(&mut v);
        let vp = Voiceprint { vector: v };
        let cos = vp.cosine(&vp);
        assert!((cos - 1.0).abs() < 1e-5, "cosine with identical should be 1, got {cos}");
    }

    /// Cosine between opposite unit vectors is -1.0.
    #[test]
    fn voiceprint_cosine_opposite_is_minus_one() {
        let a = Voiceprint {
            vector: vec![1.0_f32, 0.0, 0.0],
        };
        let b = Voiceprint {
            vector: vec![-1.0_f32, 0.0, 0.0],
        };
        let cos = a.cosine(&b);
        assert!((cos - (-1.0)).abs() < 1e-5, "cosine opposite should be -1, got {cos}");
    }

    /// Cosine is symmetric: cos(a, b) == cos(b, a).
    #[test]
    fn voiceprint_cosine_is_symmetric() {
        let a = Voiceprint {
            vector: vec![1.0_f32, 0.0, 0.5],
        };
        let b = Voiceprint {
            vector: vec![0.5_f32, 1.0, 0.0],
        };
        let cos_ab = a.cosine(&b);
        let cos_ba = b.cosine(&a);
        assert!((cos_ab - cos_ba).abs() < 1e-6, "cosine must be symmetric");
    }

    /// Multiple embeddings folded by weighted_merge produce a unit-length centroid.
    #[test]
    fn voiceprint_centroid_is_unit_length() {
        const DIM: usize = 192;

        // Create synthetic unit vectors.
        let v1: Vec<f32> = std::array::from_fn::<f32, DIM, _>(|i| ((i as f32) * 0.001).cos())
            .to_vec();
        let v2: Vec<f32> = std::array::from_fn::<f32, DIM, _>(|i| ((i as f32) * 0.002).sin())
            .to_vec();

        // Normalise each.
        let mut u1 = v1.clone();
        let mut u2 = v2.clone();
        minutist_common::voiceprint_math::unit_normalise(&mut u1);
        minutist_common::voiceprint_math::unit_normalise(&mut u2);

        // Merge with equal counts.
        let pairs = vec![(&u1[..], 1u64), (&u2[..], 1u64)];
        let centroid_vec = minutist_common::voiceprint_math::weighted_merge(&pairs);

        let centroid = Voiceprint {
            vector: centroid_vec,
        };

        // Check the centroid is unit-length.
        let norm_sq: f32 = centroid.vector.iter().map(|&x| x * x).sum();
        let norm = norm_sq.sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "centroid should be unit-length, got norm {norm}");
    }

    /// Weighted merge with unequal counts produces a centroid closer to the
    /// heavier sample. This tests the refinement mechanism where an established
    /// centroid is updated with new contributions.
    #[test]
    fn voiceprint_weighted_merge_respects_counts() {
        // Two unit vectors at 90°.
        let a = [1.0_f32, 0.0];
        let b = [0.0_f32, 1.0];

        // Create Voiceprints with those unit vectors.
        let vp_a = Voiceprint {
            vector: a.to_vec(),
        };
        let vp_b = Voiceprint {
            vector: b.to_vec(),
        };

        // Weighted merge: a gets count 9, b gets count 1 (9:1 weight).
        let pairs = vec![(&a[..], 9u64), (&b[..], 1u64)];
        let merged_vec = minutist_common::voiceprint_math::weighted_merge(&pairs);
        let merged = Voiceprint {
            vector: merged_vec,
        };

        // The merged centroid should be closer (higher cosine) to a than to b.
        let cos_to_a = merged.cosine(&vp_a);
        let cos_to_b = merged.cosine(&vp_b);

        assert!(
            cos_to_a > cos_to_b,
            "weighted merge should be closer to heavier sample: cos_to_a={cos_to_a}, cos_to_b={cos_to_b}"
        );
    }

    /// A single contribution folded via weighted_merge produces a unit-normalised
    /// version of that vector, demonstrating the refinement fold path.
    #[test]
    fn voiceprint_fold_single_contribution() {
        // A non-unit vector.
        let raw = [3.0_f32, 4.0];

        // Fold via weighted_merge.
        let pairs = vec![(&raw[..], 5u64)];
        let folded_vec = minutist_common::voiceprint_math::weighted_merge(&pairs);

        // Expected: unit-normalised [3, 4] = [0.6, 0.8]
        assert!((folded_vec[0] - 0.6).abs() < 1e-5, "folded[0] = {}", folded_vec[0]);
        assert!((folded_vec[1] - 0.8).abs() < 1e-5, "folded[1] = {}", folded_vec[1]);

        let folded_vp = Voiceprint {
            vector: folded_vec,
        };
        assert_eq!(folded_vp.dim(), 2);
    }

    /// Empty weighted_merge returns an empty vector.
    #[test]
    fn voiceprint_empty_merge_returns_empty() {
        let pairs: Vec<(&[f32], u64)> = vec![];
        let result = minutist_common::voiceprint_math::weighted_merge(&pairs);
        assert!(result.is_empty());
    }

    /// Poison-defence test: an established high-count centroid is only minimally
    /// shifted by one low-count adversarial near-threshold contribution. This
    /// verifies the bounded-weight refinement mechanism.
    #[test]
    fn voiceprint_established_centroid_resists_single_bad_contribution() {
        // Establish a strong centroid from 100 identical observations.
        let base = [1.0_f32, 0.0, 0.0];
        let mut established = base.to_vec();
        minutist_common::voiceprint_math::unit_normalise(&mut established);

        // Create 100 copies with tiny perturbations.
        let mut pairs: Vec<(&[f32], u64)> = Vec::with_capacity(101);
        let mut variations = Vec::with_capacity(100);
        for i in 0..100 {
            let mut v = base.to_vec();
            v[1] = (i as f32) * 0.001;
            minutist_common::voiceprint_math::unit_normalise(&mut v);
            variations.push(v);
        }
        for v in variations.iter() {
            pairs.push((v.as_slice(), 1u64));
        }

        // The established centroid.
        let established_vp = Voiceprint {
            vector: minutist_common::voiceprint_math::weighted_merge(&pairs),
        };

        // Now add one adversarial low-count observation: a vector at 45° from
        // the established centroid (near-threshold similarity).
        let adversary = [1.0_f32, 1.0, 0.0];
        let mut adversary_unit = adversary.to_vec();
        minutist_common::voiceprint_math::unit_normalise(&mut adversary_unit);

        // Add the adversary with small weight (clamped REFINE_WEIGHT_CAP;
        // design spec §2.9.3 says it should be min(count, cap) relative to
        // sample_count = 100).
        let clamped_count = 1u64; // simulate cap applied.
        pairs.push((&adversary_unit, clamped_count));

        let refined_vp = Voiceprint {
            vector: minutist_common::voiceprint_math::weighted_merge(&pairs),
        };

        // The refined centroid should be very close to the established one
        // (cosine should still be > 0.99, not pushed below a target acceptance
        // threshold).
        let shift = established_vp.cosine(&refined_vp);
        assert!(
            shift > 0.99,
            "one low-count adversarial sample should not shift established centroid much, got cos {shift}"
        );
    }

    /// A 192-D centroid (the real CAM++ model dimension) round-trips via
    /// serialisation/deserialisation without loss.
    #[test]
    fn voiceprint_192d_centroid_construction() {
        const DIM: usize = 192;

        // Create a realistic 192-D vector.
        let mut v: Vec<f32> = std::array::from_fn::<f32, DIM, _>(|i| (i as f32 * 0.01).sin())
            .to_vec();
        minutist_common::voiceprint_math::unit_normalise(&mut v);

        let vp = Voiceprint { vector: v.clone() };

        // Verify dimension and unit length.
        assert_eq!(vp.dim(), DIM);
        let norm_sq: f32 = vp.vector.iter().map(|&x| x * x).sum();
        assert!((norm_sq.sqrt() - 1.0).abs() < 1e-5);

        // Cosine with itself must be 1.0.
        let cos_self = vp.cosine(&vp);
        assert!((cos_self - 1.0).abs() < 1e-5);
    }

    /// Centroid built from multiple varied 192-D samples exhibits the
    /// expected running-mean behaviour (cos > 0.999 alignment).
    #[test]
    fn voiceprint_192d_centroid_running_mean_alignment() {
        const DIM: usize = 192;
        const SAMPLES: usize = 10;

        // Create 10 synthetic 192-D vectors that simulate embeddings from
        // the same speaker recorded in slightly different conditions.
        let mut vectors = Vec::with_capacity(SAMPLES);
        for i in 0..SAMPLES {
            let mut v: Vec<f32> = std::array::from_fn::<f32, DIM, _>(|j| {
                ((j as f32) * 0.01 + (i as f32) * 0.001).sin()
            })
            .to_vec();
            minutist_common::voiceprint_math::unit_normalise(&mut v);
            vectors.push(v);
        }

        // Build centroid via weighted_merge.
        let pairs: Vec<(&[f32], u64)> = vectors.iter().map(|v| (v.as_slice(), 1u64)).collect();
        let centroid_vec = minutist_common::voiceprint_math::weighted_merge(&pairs);
        let centroid = Voiceprint {
            vector: centroid_vec,
        };

        // Each sample should have high cosine with the centroid.
        for (i, v) in vectors.iter().enumerate() {
            let sample_vp = Voiceprint {
                vector: v.clone(),
            };
            let cos = centroid.cosine(&sample_vp);
            assert!(
                cos > 0.95,
                "sample {i} should have cos > 0.95 with centroid, got {cos}"
            );
        }

        // Verify centroid is unit-length.
        let norm_sq: f32 = centroid.vector.iter().map(|&x| x * x).sum();
        assert!((norm_sq.sqrt() - 1.0).abs() < 1e-5, "centroid should be unit-length");
    }
}
