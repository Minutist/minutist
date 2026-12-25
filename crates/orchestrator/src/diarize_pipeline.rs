//! Diarization split/merge/veto pipeline — shared by the user-triggered
//! re-diarize pass and the on-stop pass.
//!
//! Turns a [`SpeakerTurn`] list + ASR transcript into speaker-lettered
//! [`Segment`]s: overlays labels, collapses adjacent same-speaker fragments,
//! and applies the §2.5 prune-veto + #0023 library-informed merge when a
//! voiceprint gallery is available. [`run_diarization_blocking`] is the
//! entry point; everything else here is its decomposition.
//!
//! Stays inside `orchestrator` rather than the `diarizer` crate because it is
//! genuinely an orchestration layer: it reads `persistence` (audio + the
//! stored voiceprint gallery) and drives `orchestrator`'s own pause-clock
//! helpers (`runner::pause_excluding_segments` et al.) and voiceprint matcher
//! (`crate::matcher`). `diarizer` itself stays free of `persistence` (see
//! `architecture/components.md`, "diarizer"); this module is the
//! orchestrator-side caller that supplies those dependencies to `diarizer`'s
//! pure primitives (`overlay_speakers`, `merge_adjacent_speakers`).

use std::path::PathBuf;

use diarizer::SpeakerTurn;
use minutist_common::{AppError, AppResult, MeetingId, Segment};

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
/// transfer. A value of 0.50 means the intersection must cover at least half the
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
/// Computes the intersection and union of the two sets of `[start_ms, end_ms)`
/// intervals (as continuous coverage), then returns `intersection / union`.
/// Returns `0.0` when either set is empty or the union is zero.
///
/// Uses a merge-then-scan approach: each set of intervals is sorted and merged
/// into non-overlapping coverage; intersection and union are derived from the
/// merged representations.
pub(crate) fn timeline_jaccard(
    new_segs: &[Segment],
    new_label: &str,
    old_segs: &[Segment],
    old_label: &str,
) -> f64 {
    fn merged_intervals(segs: &[Segment], label: &str) -> Vec<(u64, u64)> {
        let mut ivs: Vec<(u64, u64)> = segs
            .iter()
            .filter(|s| s.speaker_id.as_deref() == Some(label) && s.end_ms > s.start_ms)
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

    let new_ivs = merged_intervals(new_segs, new_label);
    let old_ivs = merged_intervals(old_segs, old_label);
    if new_ivs.is_empty() || old_ivs.is_empty() {
        return 0.0;
    }

    // Compute total coverage of each set.
    let new_total: u64 = new_ivs.iter().map(|(a, b)| b - a).sum();
    let old_total: u64 = old_ivs.iter().map(|(a, b)| b - a).sum();

    // Intersection: sorted two-pointer scan.
    let mut intersection: u64 = 0;
    let mut ni = 0;
    let mut oi = 0;
    while ni < new_ivs.len() && oi < old_ivs.len() {
        let (nlo, nhi) = new_ivs[ni];
        let (olo, ohi) = old_ivs[oi];
        let lo = nlo.max(olo);
        let hi = nhi.min(ohi);
        if hi > lo {
            intersection += hi - lo;
        }
        if nhi < ohi {
            ni += 1;
        } else {
            oi += 1;
        }
    }

    let union = new_total + old_total - intersection;
    if union == 0 {
        0.0
    } else {
        intersection as f64 / union as f64
    }
}

/// How a diarization pass obtains its turns. Both variants converge on
/// [`overlay_and_merge`] (the model-free core).
///
/// `Production` carries the bundled `SherpaDiarizer`, whose `compute_turns` runs
/// on the decoded PCM on the blocking thread. `Stub` supplies the turns and
/// config directly, the seam the default suite uses with no `SherpaDiarizer`.
pub(crate) enum DiarizationJob {
    Production {
        diarizer: diarizer::SherpaDiarizer,
    },
    #[cfg(any(test, feature = "test-source"))]
    Stub {
        turns: Vec<SpeakerTurn>,
        config: diarizer::DiarizerConfig,
    },
}

/// Decode the meeting's PCM + transcript, resolve the turns + config from `job`,
/// and run the [`overlay_and_merge`] core, all on a `spawn_blocking` thread.
///
/// Returns the segments with `speaker_id` overlaid, the distinct speaker count,
/// and any vetoed-cluster names `(letter, display_name)` that the caller must
/// write to `speaker_names` after `finalise_diarization` clears the map.
///
/// `prune_veto_extractor` is `Some` when the embedding model is locally available;
/// `gallery` is the active-model voiceprint library. When either is absent, the
/// veto pass is skipped (graceful degradation — the prune runs normally). When
/// both are present, a second `VoiceprintExtractor` pass runs over each low-share
/// candidate cluster's PCM windows (after `compute_turns`, before `overlay_and_merge`)
/// to build a centroid and match against the gallery via `matcher::assign_identities`.
/// Accept-band matches (with the query-side noise guard) produce veto verdicts that
/// are passed into `overlay_and_merge` so those clusters survive the prune.
pub(crate) async fn run_diarization_blocking(
    meeting_dir: PathBuf,
    job: DiarizationJob,
    prune_veto_extractor: Option<diarizer::VoiceprintExtractor>,
    gallery: Vec<persistence::StoredVoiceprint>,
    meeting_id: MeetingId,
) -> AppResult<(Vec<Segment>, u32, Vec<(String, String)>)> {
    tokio::task::spawn_blocking(
        move || -> AppResult<(Vec<Segment>, u32, Vec<(String, String)>)> {
            // `persistence` owns the `audio.incomplete` sidecar marking when the
            // decode is a truncated prefix; the diarizer consumes the PCM as-is.
            let pcm = persistence::read_audio_pcm(&meeting_dir)?.pcm;
            let segments = persistence::read_transcript(&meeting_dir)?;

            let (turns, config): (Vec<SpeakerTurn>, diarizer::DiarizerConfig) = match job {
                DiarizationJob::Production { diarizer } => {
                    // `compute_turns` runs over the pause-INCLUDING PCM → turn ms are
                    // on the INCLUDING clock.
                    let turns = diarizer.compute_turns(&pcm, 16_000)?;
                    (turns, diarizer.config().clone())
                }
                #[cfg(any(test, feature = "test-source"))]
                DiarizationJob::Stub { turns, config } => (turns, config),
            };

            // §2.5 prune-veto + #0023 library-informed merge: when the embedding model
            // is available, run a single extractor pass over all clusters to build
            // centroids and match against the gallery. The pass produces:
            // - veto_verdicts: low-share clusters that match an enrolled identity (rescued
            //   from the prune), passed to overlay_and_merge as veto_ids.
            // - merge_map: (source→canonical) pairs for clusters that both match the same
            //   enrolled identity; passed to overlay_speakers so the prune/cap sees the
            //   combined speech mass.
            let (veto_verdicts, merge_map): (Vec<(i32, String)>, Vec<(i32, i32)>) =
                if let Some(extractor) = prune_veto_extractor {
                    compute_prune_veto_verdicts(
                        &turns, &pcm, &config, &extractor, &gallery, meeting_id,
                    )
                } else {
                    (Vec::new(), Vec::new())
                };

            Ok(overlay_and_merge(
                &turns,
                segments,
                &config,
                &veto_verdicts,
                &merge_map,
            ))
        },
    )
    .await
    .map_err(|e| AppError::Internal {
        context: format!("diarization spawn_blocking join failed: {e}"),
    })?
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

/// Label and merge the transcript: the blocking, model-free core.
///
/// [`diarizer::overlay_speakers`] labels the segments from `turns` (a segment
/// without word timestamps that spans several speakers is kept whole with
/// `shared_speakers` set), then [`diarizer::merge_adjacent_speakers`] collapses
/// VAD/force-split fragments.
///
/// `veto_verdicts` is a list of `(cluster_id, display_name)` pairs for low-share
/// clusters the orchestrator has vetoed from pruning (§2.5 prune-veto). Each
/// cluster in the list matched an enrolled voiceprint above `T_ACCEPT` (with the
/// query-side noise guard) and must survive the share prune + cap. After
/// `overlay_speakers` assigns letters, the cluster→letter map is used to convert
/// each vetoed cluster id to its final letter and collect `(letter, name)` pairs
/// returned as the third tuple element so the caller can write them to
/// `speaker_names` after `finalise_diarization` clears the map.
///
/// An empty `veto_verdicts` is the no-veto baseline (the prune runs normally).
///
/// `merge_map` is a slice of `(source, canonical)` pairs from the library-informed
/// merge pass (#0023). An empty slice is the no-merge baseline.
fn overlay_and_merge(
    turns: &[SpeakerTurn],
    segments: Vec<Segment>,
    config: &diarizer::DiarizerConfig,
    veto_verdicts: &[(i32, String)],
    merge_map: &[(i32, i32)],
) -> (Vec<Segment>, u32, Vec<(String, String)>) {
    // Extract cluster ids for the veto; names are resolved below once the
    // cluster→letter map is available.
    let veto_ids: Vec<i32> = veto_verdicts.iter().map(|(id, _)| *id).collect();

    // Pass veto_ids (enrolled cluster rescue) and merge_map (same-identity cluster
    // unification, #0023), applied together in a single overlay pass.
    let (mut segments, _count, cluster_letters) =
        diarizer::overlay_speakers(turns, segments, config, &veto_ids, merge_map);

    // Collapse fragments so a turn reads as one row (#0015 phase 1).
    diarizer::merge_adjacent_speakers(&mut segments, MERGE_GAP_MS);
    let count = distinct_label_count(&segments);

    // Resolve vetoed cluster ids to their assigned letters so the caller can
    // write the pre-matched names to speaker_names after finalise_diarization clears
    // the map. Clusters that did not survive (e.g. were absent from the turns and
    // got no segments) are silently dropped — only present letters carry names.
    let veto_names: Vec<(String, String)> = veto_verdicts
        .iter()
        .filter_map(|(cluster_id, name)| {
            cluster_letters
                .iter()
                .find(|(cid, _)| *cid == *cluster_id)
                .map(|(_, letter)| (letter.clone(), name.clone()))
        })
        .collect();

    (segments, count, veto_names)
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
/// `regions` is one [`runner::pause_excluding_segments`] scan for the whole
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
/// extraction site (voiceprint enrolment, cross-meeting matching, ephemeral
/// name-carry matching, and the library-merge prune-veto pass) — those sites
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

/// Second embedding pass: compute prune-veto verdicts AND the library-informed
/// merge map in a single extractor pass.
///
/// Embeds every cluster from `turns` (not only low-share candidates) so that
/// `match_each_cluster` can detect when two clusters match the same enrolled
/// identity. The single extractor pass is reused for both outputs:
///
/// - **Veto verdicts** `Vec<(i32, String)>`: clusters that ARE low-share (would
///   be pruned) AND match an enrolled identity above the accept threshold. These
///   are returned as `(cluster_id, display_name)` pairs and forwarded to
///   `overlay_speakers` as `veto_ids`.
/// - **Merge map** `Vec<(i32, i32)>`: `(source, canonical)` pairs from the
///   library-informed merge pass (issue #0023). For each enrolled identity matched
///   by ≥2 clusters, the group merges: canonical = the member with the greatest
///   speech mass (tie-break: lowest cluster id). Non-canonical members become
///   sources. The invariant that only same-identity clusters share a canonical is
///   enforced here: groups are keyed by `identity_id`, so two different identities
///   can never share a canonical.
///
/// `veto_ids` and `merge_map` are derived from the SAME per-cluster match results;
/// no third extractor pass is added.
///
/// When the prune is not active, no cluster is at risk of pruning — veto verdicts
/// are skipped, but the merge pass still runs (a dominant cluster and another
/// cluster can both match the same identity even without a prune floor).
///
/// Errors in individual cluster embeddings are logged and skipped (best-effort).
fn compute_prune_veto_verdicts(
    turns: &[SpeakerTurn],
    pcm: &[f32],
    config: &diarizer::DiarizerConfig,
    extractor: &diarizer::VoiceprintExtractor,
    gallery: &[persistence::StoredVoiceprint],
    meeting_id: MeetingId,
) -> (Vec<(i32, String)>, Vec<(i32, i32)>) {
    use crate::matcher::{match_each_cluster, QueryCluster};

    if gallery.is_empty() {
        return (Vec::new(), Vec::new());
    }

    // Tally per-cluster total turn duration + turn count (pause-INCLUDING ms).
    // All clusters are tallied — not only low-share ones — because the merge pass
    // needs centroids for every cluster that might share an identity.
    let mut cluster_ids: Vec<i32> = Vec::new();
    let mut cluster_dur: Vec<u64> = Vec::new();
    let mut cluster_turn_count: Vec<usize> = Vec::new();
    for t in turns {
        let dur = t.end_ms.saturating_sub(t.start_ms);
        match cluster_ids.iter().position(|&id| id == t.cluster) {
            Some(i) => {
                cluster_dur[i] += dur;
                cluster_turn_count[i] += 1;
            }
            None => {
                cluster_ids.push(t.cluster);
                cluster_dur.push(dur);
                cluster_turn_count.push(1);
            }
        }
    }

    if cluster_ids.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let total_dur: u64 = cluster_dur.iter().sum();

    // Identify which clusters are low-share (would be pruned without a veto).
    let prune_active = config.min_cluster_share > 0.0 || config.min_cluster_segments > 0;
    let is_low_share: Vec<bool> = if prune_active {
        cluster_ids
            .iter()
            .enumerate()
            .map(|(i, _)| {
                let share = if total_dur > 0 {
                    cluster_dur[i] as f32 / total_dur as f32
                } else {
                    0.0
                };
                let below_share =
                    config.min_cluster_share > 0.0 && share < config.min_cluster_share;
                let below_count = config.min_cluster_segments > 0
                    && cluster_turn_count[i] < config.min_cluster_segments;
                below_share || below_count
            })
            .collect()
    } else {
        vec![false; cluster_ids.len()]
    };

    tracing::debug!(
        target: "orchestrator",
        meeting_id = %meeting_id.0,
        total_clusters = cluster_ids.len(),
        low_share_count = is_low_share.iter().filter(|&&b| b).count(),
        "library-merge/prune-veto: running embedding pass for all clusters"
    );

    // Embed every cluster (not only low-share ones) in one extractor pass.
    // Turns are on the pause-INCLUDING clock; PCM is pause-INCLUDING — no clock mapper.
    const SR: u32 = 16_000;
    let mut queries: Vec<QueryCluster> = Vec::new();

    for &cluster_id in &cluster_ids {
        let windows: Vec<Vec<f32>> = turns
            .iter()
            .filter(|t| t.cluster == cluster_id)
            .filter_map(|t| {
                let start_sample = (t.start_ms as usize * SR as usize) / 1000;
                let end_sample = (t.end_ms as usize * SR as usize) / 1000;
                if start_sample >= end_sample || end_sample > pcm.len() {
                    return None;
                }
                let window = pcm[start_sample..end_sample].to_vec();
                if window.is_empty() {
                    None
                } else {
                    Some(window)
                }
            })
            .collect();

        if windows.is_empty() {
            tracing::debug!(
                target: "orchestrator",
                meeting_id = %meeting_id.0,
                cluster_id,
                "library-merge/prune-veto: no usable PCM windows for cluster; skipping"
            );
            continue;
        }

        // The noise guard threshold (T_ACCEPT_NOISY vs T_ACCEPT) depends on
        // window_count; it is applied inside match_each_cluster via the
        // per-cluster QueryCluster below.
        let (centroid, window_count) = match centroid_from_windows(extractor, &windows, SR) {
            Ok(pair) => pair,
            Err(e) => {
                tracing::debug!(
                    target: "orchestrator",
                    meeting_id = %meeting_id.0,
                    cluster_id,
                    error = %e,
                    "library-merge/prune-veto: centroid extraction failed; skipping"
                );
                continue;
            }
        };

        queries.push(QueryCluster {
            label: cluster_id.to_string(),
            centroid: centroid.vector,
            window_count,
        });
    }

    if queries.is_empty() {
        return (Vec::new(), Vec::new());
    }

    // Per-cluster best-identity match (collisions allowed) for the merge pass.
    let per_cluster = match_each_cluster(&queries, gallery);

    // -------------------------------------------------------------------
    // Derive veto verdicts: low-share clusters with an accept-band match.
    // -------------------------------------------------------------------
    // `is_low_share` is indexed by cluster_ids; look up by cluster_id.
    let veto_verdicts: Vec<(i32, String)> = per_cluster
        .iter()
        .filter_map(|(label, matched)| {
            let (identity_id, _sim) = matched.as_ref()?;
            let cluster_id: i32 = label.parse().ok()?;
            // Only veto if this cluster is low-share (would be pruned).
            let idx = cluster_ids.iter().position(|&id| id == cluster_id)?;
            if !is_low_share[idx] {
                return None;
            }
            // Resolve display name from gallery.
            let display_name = gallery
                .iter()
                .find(|e| e.identity_id == *identity_id)
                .map(|e| e.display_name.clone())?;
            Some((cluster_id, display_name))
        })
        .collect();

    if !veto_verdicts.is_empty() {
        tracing::info!(
            target: "orchestrator",
            meeting_id = %meeting_id.0,
            vetoed_count = veto_verdicts.len(),
            "prune-veto: enrolled quiet speakers rescued from pruning"
        );
    }

    // -------------------------------------------------------------------
    // Derive merge map: group clusters by matched identity; emit
    // (source, canonical) pairs for non-canonical members of each group.
    //
    // Canonical = the group member with the greatest speech mass
    // (turn-duration sum from cluster_dur); tie-break = lowest cluster id.
    // Invariant: groups are keyed by identity_id, so only same-identity
    // clusters are ever merged.
    // -------------------------------------------------------------------
    use minutist_common::VoiceprintIdentityId;
    // Build identity → Vec<cluster_id> groups from accept-band matches.
    let mut identity_groups: Vec<(VoiceprintIdentityId, Vec<i32>)> = Vec::new();
    for (label, matched) in &per_cluster {
        let Some((identity_id, _)) = matched else {
            continue;
        };
        let cluster_id: i32 = match label.parse() {
            Ok(id) => id,
            Err(_) => continue,
        };
        match identity_groups.iter_mut().find(|(id, _)| id == identity_id) {
            Some((_, members)) => members.push(cluster_id),
            None => identity_groups.push((*identity_id, vec![cluster_id])),
        }
    }

    let mut merge_map: Vec<(i32, i32)> = Vec::new();
    for (_identity_id, members) in &identity_groups {
        if members.len() < 2 {
            // Single cluster matched this identity — nothing to merge.
            continue;
        }
        // Canonical = largest speech mass; tie-break = lowest cluster id.
        let canonical = *members
            .iter()
            .max_by(|&&a, &&b| {
                let dur_a = cluster_ids
                    .iter()
                    .position(|&id| id == a)
                    .map(|i| cluster_dur[i])
                    .unwrap_or(0);
                let dur_b = cluster_ids
                    .iter()
                    .position(|&id| id == b)
                    .map(|i| cluster_dur[i])
                    .unwrap_or(0);
                dur_a.cmp(&dur_b).then(b.cmp(&a)) // tie: lower id wins (b.cmp(&a) = a < b)
            })
            .expect("members is non-empty");
        for &source in members {
            if source != canonical {
                merge_map.push((source, canonical));
            }
        }
    }

    if !merge_map.is_empty() {
        tracing::info!(
            target: "orchestrator",
            meeting_id = %meeting_id.0,
            merge_count = merge_map.len(),
            "library-merge: merging same-identity diarizer clusters"
        );
    }

    (veto_verdicts, merge_map)
}

#[cfg(test)]
mod d0_baseline;
