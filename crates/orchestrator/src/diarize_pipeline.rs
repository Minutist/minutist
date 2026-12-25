//! The offline diarization pipeline.
//!
//! Turns the diarizer's [`SpeakerTurn`]s plus the ASR transcript into
//! speaker-lettered [`Segment`]s: overlays labels and collapses adjacent
//! same-speaker fragments. [`overlay_and_merge`] is the entry point. The
//! module also holds the transcript-timeline helpers used to carry speaker names
//! across passes and to select audio for voiceprints.
//!
//! Stays inside `orchestrator` rather than the `diarizer` crate because it is
//! genuinely an orchestration layer: it reads `persistence` and drives
//! `orchestrator`'s own pause-clock helpers
//! (`runner::read_audio_regions` et al.). `diarizer` itself stays free of
//! `persistence` (see `architecture/components.md`, "diarizer").

use diarizer::SpeakerTurn;
use minutist_common::{AppResult, Segment};

use crate::runner;

/// #0015 phase 1 merge threshold: a same-speaker inter-segment gap up to this
/// many ms is rejoined into one segment. Kept strictly below the live
/// accumulator's `MAX_GAP_MS` (3 s) and far below `PAUSE_MIN_MS` (4 s) so a merge
/// never bridges a region the timeline treats as a pause; it comfortably covers
/// the 720 ms VAD hangover and the zero-gap 10 s force-split.
const MERGE_GAP_MS: u64 = 1500;

/// Minimum Jaccard temporal overlap required between a fresh cluster's total
/// speech span and an old named cluster's total speech span for the
/// timeline-coherence fallback in `apply_ephemeral_remap` to accept the name
/// transfer. A value of 0.50 means the intersection must cover more than half the
/// union of the two spans.
///
/// **Placeholder — WU6 calibrates** this alongside the cosine thresholds once a
/// multi-session corpus is available. It is intentionally named as a constant
/// (not a magic literal) so WU6 can swap the value without changing call sites.
pub(crate) const TIMELINE_JACCARD_THRESHOLD: f64 = 0.50;

/// Total duration of non-overlapping speech attributed to `label` in `segments` (ms).
///
/// Sums the duration of every segment whose `speaker_id == label`. Does not
/// de-duplicate overlapping time ranges (the diarizer produces non-overlapping
/// segments per label in practice, so this is exact for the use case).
pub(crate) fn total_speech_ms(segments: &[Segment], label: &str) -> u64 {
    segments
        .iter()
        .filter(|s| s.speaker_id.as_deref() == Some(label))
        .map(|s| s.end_ms.saturating_sub(s.start_ms))
        .sum()
}

/// Jaccard temporal overlap between the speech spans of `new_label` (in
/// `new_segs`) and `old_label` (in `old_segs`).
///
/// Only time where both transcripts have a speaker label counts, so rows one
/// transcript leaves without a speaker do not lower the score. Each label's
/// `[start_ms, end_ms)` coverage is clipped to the labelled coverage of the
/// other transcript, then the result is `intersection / union`. Returns `0.0`
/// when either clipped set is empty, or when less than half of the new label's
/// speech has an old label to compare with: a few labelled rows must not name a
/// speaker for the whole meeting.
pub(crate) fn timeline_jaccard(
    new_segs: &[Segment],
    new_label: &str,
    old_segs: &[Segment],
    old_label: &str,
) -> f64 {
    /// Sorted, non-overlapping coverage of the segments whose speaker passes `keep`.
    fn coverage(segs: &[Segment], keep: impl Fn(&str) -> bool) -> Vec<(u64, u64)> {
        let mut ivs: Vec<(u64, u64)> = segs
            .iter()
            .filter(|s| s.speaker_id.as_deref().is_some_and(&keep) && s.end_ms > s.start_ms)
            .map(|s| (s.start_ms, s.end_ms))
            .collect();
        ivs.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::new();
        for (lo, hi) in ivs {
            match merged.last_mut() {
                Some((_, prev_hi)) if lo <= *prev_hi => {
                    if hi > *prev_hi {
                        *prev_hi = hi;
                    }
                }
                _ => merged.push((lo, hi)),
            }
        }
        merged
    }

    /// Time covered by both sets: sorted two-pointer scan.
    fn intersect(a: &[(u64, u64)], b: &[(u64, u64)]) -> Vec<(u64, u64)> {
        let mut out = Vec::new();
        let (mut ai, mut bi) = (0, 0);
        while ai < a.len() && bi < b.len() {
            let (alo, ahi) = a[ai];
            let (blo, bhi) = b[bi];
            let lo = alo.max(blo);
            let hi = ahi.min(bhi);
            if hi > lo {
                out.push((lo, hi));
            }
            if ahi < bhi {
                ai += 1;
            } else {
                bi += 1;
            }
        }
        out
    }

    fn total(ivs: &[(u64, u64)]) -> u64 {
        ivs.iter().map(|(a, b)| b - a).sum()
    }

    let new_all = coverage(new_segs, |l| l == new_label);
    let new_ivs = intersect(&new_all, &coverage(old_segs, |_| true));
    let old_ivs = intersect(
        &coverage(old_segs, |l| l == old_label),
        &coverage(new_segs, |_| true),
    );
    if new_ivs.is_empty() || old_ivs.is_empty() || 2 * total(&new_ivs) < total(&new_all) {
        return 0.0;
    }

    let intersection = total(&intersect(&new_ivs, &old_ivs));
    let union = total(&new_ivs) + total(&old_ivs) - intersection;
    intersection as f64 / union as f64
}

/// Distinct-label count over the segments (`speaker_id` first-seen order).
///
/// The merge preserves labels, but recomputing from the final list is robust and
/// self-documenting — never trust an upstream count after the list has been
/// transformed.
fn distinct_label_count(segments: &[Segment]) -> u32 {
    let mut seen: Vec<&str> = Vec::new();
    for seg in segments {
        if let Some(label) = seg.speaker_id.as_deref() {
            if !seen.contains(&label) {
                seen.push(label);
            }
        }
    }
    seen.len() as u32
}

/// Label and merge the transcript: the model-free core.
///
/// [`diarizer::overlay_speakers`] labels the segments from `turns`, then
/// [`diarizer::merge_adjacent_speakers`] collapses VAD/force-split fragments.
pub(crate) fn overlay_and_merge(turns: &[SpeakerTurn], segments: Vec<Segment>) -> (Vec<Segment>, u32) {
    let mut segments = diarizer::overlay_speakers(turns, segments);
    // Collapse fragments so a turn reads as one row (#0015 phase 1).
    diarizer::merge_adjacent_speakers(&mut segments, MERGE_GAP_MS);
    let count = distinct_label_count(&segments);
    (segments, count)
}

/// §2.3.1 word-level speech selection for voiceprint extraction.
///
/// Replaces the old segment-level filter (a whole segment qualified when
/// `speaker_id == label`, `shared_speakers` was empty and it lasted at least
/// 1 s, and then the segment's ENTIRE audio reached the encoder). The word-level
/// selection below decides WHICH audio is eligible, so a mixed, hand-over or
/// overlapping passage can no longer ride along inside an otherwise clean
/// segment. Every "segments → PCM windows → centroid" extraction site uses it:
/// enrolment, cross-meeting matching, and ephemeral name-carry matching.

/// Minimum duration of one word-level clip handed to the speaker encoder
/// (§2.3.1): long enough that a single short interjection does not distort a
/// speaker's average embedding. Replaces the old whole-segment minimum.
const MIN_VOICEPRINT_CLIP_MS: u64 = 1000;

/// How close a word must be to speech attributed to ANOTHER speaker (or to an
/// unattributed / shared segment's words) for it to be dropped as a hand-over
/// or overlap hazard. Measured as the distance from the word to the nearest
/// such interval; a word inside it is never embedded.
const HANDOVER_GUARD_MS: u64 = 250;

/// Largest silent gap (ms) a clip may span: two eligible words further apart
/// than this start a new clip, so a clip is never bridged across a pause.
const MAX_CLIP_GAP_MS: u64 = 300;

/// One word's span on the pause-EXCLUDING clock. The clip mapper maps each
/// selected clip through the pause-excl → incl clock table by these bounds.
#[derive(Clone, Copy)]
pub(crate) struct TimedWord {
    pub(crate) start_ms: u64,
    pub(crate) end_ms: u64,
}

/// Word timings of every `label`-owned, non-shared segment of `segments`.
///
/// A segment with no `words` contributes nothing and never has its bounds
/// derived into timings: an untimed segment cannot be attributed per word, so
/// it yields no audio. A segment whose `speaker_id` is another label, or which
/// carries `shared_speakers`, is skipped whole.
fn label_words(segments: &[Segment], label: &str) -> Vec<TimedWord> {
    let mut out = Vec::new();
    for seg in segments {
        if seg.speaker_id.as_deref() != Some(label) || !seg.shared_speakers.is_empty() {
            continue;
        }
        for w in &seg.words {
            out.push(TimedWord {
                start_ms: w.start_ms,
                end_ms: w.end_ms.max(w.start_ms),
            });
        }
    }
    out
}

/// Every span of speech NOT owned by `label` alone: the words of other
/// speakers', unattributed and shared segments, or the whole segment when it
/// carries no word timings. These only exclude audio; the hand-over guard keeps
/// an eligible word away from them.
fn foreign_word_spans(segments: &[Segment], label: &str) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    for seg in segments {
        let owned_exclusively =
            seg.speaker_id.as_deref() == Some(label) && seg.shared_speakers.is_empty();
        if owned_exclusively {
            continue;
        }
        if seg.words.is_empty() {
            out.push((seg.start_ms, seg.end_ms));
            continue;
        }
        out.extend(
            seg.words
                .iter()
                .map(|w| (w.start_ms, w.end_ms.max(w.start_ms))),
        );
    }
    out
}

/// Index over foreign spans answering "does a word lie within
/// [`HANDOVER_GUARD_MS`] of any of them?" in O(log N).
struct GuardIndex {
    /// `(start_ms, max end_ms over this and every earlier-starting span)`,
    /// sorted by start. The running max keeps a long span visible past
    /// later-starting spans that end sooner.
    spans: Vec<(u64, u64)>,
}

impl GuardIndex {
    fn new(mut spans: Vec<(u64, u64)>) -> Self {
        spans.sort_unstable();
        let mut max_end = 0;
        for (_, end) in &mut spans {
            max_end = max_end.max(*end);
            *end = max_end;
        }
        Self { spans }
    }

    /// True when `w` lies within [`HANDOVER_GUARD_MS`] of some span. Words may
    /// be queried in any order.
    fn rejects(&self, w: &TimedWord) -> bool {
        let reach = w.end_ms.saturating_add(HANDOVER_GUARD_MS);
        let n = self.spans.partition_point(|&(start, _)| start < reach);
        n.checked_sub(1)
            .is_some_and(|i| w.start_ms < self.spans[i].1.saturating_add(HANDOVER_GUARD_MS))
    }
}

/// Select the audio eligible to build `label`'s voiceprint: the word-level
/// clips of [`voiceprint_windows_for_label`].
///
/// Rules, in order:
/// 1. Only genuine word timings qualify. A segment without `words` contributes
///    nothing and its bounds are NEVER turned into timings.
/// 2. Only segments with `speaker_id == label` and no `shared_speakers`.
/// 3. A word lying within [`HANDOVER_GUARD_MS`] of speech attributed to another
///    speaker, or of an unattributed or shared segment's words, is dropped.
/// 4. Consecutive eligible words form one clip. A rejected word, or a gap over
///    [`MAX_CLIP_GAP_MS`], starts a new clip; clips are never bridged.
/// 5. A clip shorter than [`MIN_VOICEPRINT_CLIP_MS`] is dropped.
///
/// Returns the clips in transcript order; the caller maps each through the
/// pause-excl → incl clock table ([`voiceprint_windows_for_label`]). An empty
/// result is the abstain case: no centroid is built and no profile is written
/// or refined. Pure (no PCM, no clock table) so the selection itself is
/// unit-testable.
pub(crate) fn voiceprint_word_clips(segments: &[Segment], label: &str) -> Vec<TimedWord> {
    let words = label_words(segments, label);
    if words.is_empty() {
        return Vec::new();
    }
    let foreign = GuardIndex::new(foreign_word_spans(segments, label));

    let mut clips: Vec<TimedWord> = Vec::new();
    let mut current: Vec<TimedWord> = Vec::new();
    for w in &words {
        let rejected = foreign.rejects(w);
        let gap = current
            .last()
            .is_some_and(|last| w.start_ms.saturating_sub(last.end_ms) > MAX_CLIP_GAP_MS);
        if (rejected || gap) && !current.is_empty() {
            clips.push(close_run(&mut current));
        }
        if !rejected {
            current.push(*w);
        }
    }
    if !current.is_empty() {
        clips.push(close_run(&mut current));
    }
    clips.retain(|clip| clip.end_ms.saturating_sub(clip.start_ms) >= MIN_VOICEPRINT_CLIP_MS);
    clips
}

/// Close the run of consecutive eligible words as one clip: the run's first
/// word start and last word end.
fn close_run(run: &mut Vec<TimedWord>) -> TimedWord {
    let first = run.first().copied().expect("run is non-empty when closed");
    let last = run.last().copied().expect("run is non-empty when closed");
    run.clear();
    TimedWord {
        start_ms: first.start_ms,
        end_ms: last.end_ms,
    }
}

/// Map the word-level clips of [`voiceprint_word_clips`] through the pause-excl
/// → incl clock mapper against the caller's precomputed `regions`, collecting
/// the non-empty PCM windows.
///
/// `regions` comes from one [`runner::read_audio_regions`] for the whole
/// meeting, computed ONCE by the caller and shared across every label's
/// mapping — the O(samples) scan must not re-run per clip (B2). Every clip is
/// already word-attributed and at least [`MIN_VOICEPRINT_CLIP_MS`] long; a clip
/// the mapper cannot resolve (out of range, or fully inside a skipped pause) is
/// silently skipped, matching [`runner::excluding_range_to_pcm_slice`]'s
/// documented behaviour.
pub(crate) fn voiceprint_windows_for_label(
    pcm: &[f32],
    regions: &[runner::KeptRegion],
    segments: &[Segment],
    label: &str,
) -> Vec<Vec<f32>> {
    voiceprint_word_clips(segments, label)
        .iter()
        .filter_map(|clip| {
            let range = runner::excluding_range_to_pcm_slice(regions, clip.start_ms, clip.end_ms)?;
            let window = pcm[range].to_vec();
            (!window.is_empty()).then_some(window)
        })
        .collect()
}

/// Build a speaker centroid from non-empty PCM `windows`.
///
/// The common tail of every "segments/turns → PCM windows → centroid"
/// extraction site (voiceprint enrolment, cross-meeting matching, and ephemeral
/// name-carry matching) — those sites
/// differ only in how `windows` is gathered and in what they do with an
/// extraction `Err` (propagate vs. log-and-skip), both left to the caller.
/// The caller checks `windows.is_empty()` itself: the possible "no usable
/// audio" cases (the word-level selection abstained vs. every selected clip
/// mapping to nothing) log distinct messages at several call sites.
pub(crate) fn centroid_from_windows(
    extractor: &diarizer::VoiceprintExtractor,
    windows: &[Vec<f32>],
    sample_rate: u32,
) -> AppResult<(diarizer::Voiceprint, u64)> {
    let window_count = windows.len() as u64;
    let window_refs: Vec<&[f32]> = windows.iter().map(|w| w.as_slice()).collect();
    let centroid = extractor.centroid(&window_refs, sample_rate)?;
    Ok((centroid, window_count))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(start_ms: u64, label: Option<&str>) -> Segment {
        Segment {
            start_ms,
            end_ms: start_ms + 1000,
            text: "text".into(),
            speaker_id: label.map(str::to_string),
            confidence: None,
            words: Vec::new(),
            shared_speakers: Vec::new(),
            asr: None,
        }
    }

    #[test]
    fn jaccard_ignores_rows_the_old_transcript_left_unlabelled() {
        let old = [
            row(0, Some("A")),
            row(1000, None),
            row(2000, Some("A")),
            row(3000, None),
        ];
        let new = [0, 1000, 2000, 3000].map(|start| row(start, Some("B")));

        assert_eq!(timeline_jaccard(&new, "B", &old, "A"), 1.0);
    }

    #[test]
    fn jaccard_needs_enough_old_labels_to_compare_with() {
        let old = [row(0, Some("A")), row(1000, None), row(2000, None)];
        let new = [0, 1000, 2000].map(|start| row(start, Some("A")));

        assert_eq!(timeline_jaccard(&new, "A", &old, "A"), 0.0);
    }

    #[test]
    fn jaccard_keeps_different_speakers_below_the_threshold() {
        let old = [
            row(0, Some("A")),
            row(1000, None),
            row(2000, Some("B")),
            row(3000, Some("B")),
        ];
        let new = [
            row(0, Some("A")),
            row(1000, Some("A")),
            row(2000, Some("B")),
            row(3000, Some("B")),
        ];

        assert!(timeline_jaccard(&new, "B", &old, "A") < TIMELINE_JACCARD_THRESHOLD);
        assert!(timeline_jaccard(&new, "A", &old, "B") < TIMELINE_JACCARD_THRESHOLD);
    }
}

#[cfg(test)]
mod d0_baseline;
