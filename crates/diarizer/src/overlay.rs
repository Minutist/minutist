//! Speaker labels for transcript segments, from diarizer turns.

use minutist_common::{Segment, WordTimestamp};

use crate::{alpha_label, interval_overlap_ms, SpeakerTurn};

/// Shortest run of words that becomes its own row. Every longer minimum lowers
/// word accuracy on AMI; this one removes 11% of the rows for half a point.
const MIN_RUN_MS: u64 = 300;

/// Share of an untimed segment that a second speaker must cover to be listed in
/// `shared_speakers`.
const SHARED_MIN_SHARE: f64 = 0.30;

/// Consecutive words of one speaker: `words[start..end]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Run {
    speaker: i32,
    start: usize,
    end: usize,
}

/// Label `segments` from `turns`, which must be on the same clock.
///
/// A segment with timed words is split wherever the speaker changes, except
/// that runs shorter than [`MIN_RUN_MS`] join a neighbour. A segment without
/// timed words keeps the speaker who covers most of it. Segments that no turn
/// overlaps get no speaker. No text is added, lost or reordered.
///
/// Labels are `"A"`, `"B"`, … in order of first appearance in the output.
pub fn overlay_speakers(turns: &[SpeakerTurn], segments: Vec<Segment>) -> Vec<Segment> {
    let mut out: Vec<Segment> = Vec::with_capacity(segments.len());
    let mut speakers: Vec<Option<i32>> = Vec::with_capacity(segments.len());
    let mut shared: Vec<Vec<i32>> = Vec::with_capacity(segments.len());

    for mut seg in segments {
        seg.speaker_id = None;
        seg.shared_speakers = Vec::new();
        let near: Vec<SpeakerTurn> = turns
            .iter()
            .filter(|t| interval_overlap_ms(seg.start_ms, seg.end_ms, t.start_ms, t.end_ms) > 0)
            .copied()
            .collect();

        let runs = join_short_runs(&seg.words, speaker_runs(&seg.words, &near));
        let offsets = (runs.len() > 1)
            .then(|| word_offsets(&seg.text, &seg.words))
            .flatten();
        match (runs.as_slice(), offsets) {
            ([run], _) => {
                out.push(seg);
                speakers.push(Some(run.speaker));
                shared.push(Vec::new());
            }
            (runs, Some(offsets)) if !runs.is_empty() => {
                for (i, run) in runs.iter().enumerate() {
                    out.push(run_segment(&seg, run, &offsets, i == 0));
                    speakers.push(Some(run.speaker));
                    shared.push(Vec::new());
                }
            }
            _ => {
                let ranked = ranked_overlaps(&near, seg.start_ms, seg.end_ms);
                let floor =
                    SHARED_MIN_SHARE * seg.end_ms.saturating_sub(seg.start_ms) as f64;
                shared.push(
                    ranked
                        .iter()
                        .skip(1)
                        .filter(|(_, overlap)| *overlap as f64 >= floor)
                        .map(|&(speaker, _)| speaker)
                        .collect(),
                );
                out.push(seg);
                speakers.push(ranked.first().map(|&(speaker, _)| speaker));
            }
        }
    }

    let mut seen: Vec<i32> = Vec::new();
    for speaker in speakers.iter().flatten() {
        if !seen.contains(speaker) {
            seen.push(*speaker);
        }
    }
    let label = |speaker: i32| seen.iter().position(|s| *s == speaker).map(alpha_label);
    for ((seg, speaker), shared) in out.iter_mut().zip(speakers).zip(shared) {
        seg.speaker_id = speaker.and_then(label);
        seg.shared_speakers = shared.into_iter().filter_map(label).collect();
    }
    out
}

/// Total overlap per speaker with `[start_ms, end_ms)`, largest first, then
/// lowest speaker number.
fn ranked_overlaps(turns: &[SpeakerTurn], start_ms: u64, end_ms: u64) -> Vec<(i32, u64)> {
    let mut totals: Vec<(i32, u64)> = Vec::new();
    for turn in turns {
        let overlap = interval_overlap_ms(start_ms, end_ms, turn.start_ms, turn.end_ms);
        if overlap == 0 {
            continue;
        }
        match totals.iter_mut().find(|(speaker, _)| *speaker == turn.cluster) {
            Some((_, total)) => *total += overlap,
            None => totals.push((turn.cluster, overlap)),
        }
    }
    totals.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    totals
}

/// Group `words` into runs of one speaker. A word that several speakers cover
/// equally stays with the current speaker, as does a word that no turn covers;
/// uncovered words at the start join the first run. Empty when no word is
/// covered.
fn speaker_runs(words: &[WordTimestamp], turns: &[SpeakerTurn]) -> Vec<Run> {
    let mut runs: Vec<Run> = Vec::new();
    for (i, word) in words.iter().enumerate() {
        let ranked = ranked_overlaps(turns, word.start_ms, word.end_ms);
        let current = runs.last().map(|r| r.speaker);
        let best = ranked.first().map(|&(speaker, overlap)| {
            current
                .filter(|c| ranked.contains(&(*c, overlap)))
                .unwrap_or(speaker)
        });
        match (best.or(current), runs.last_mut()) {
            (Some(speaker), Some(run)) if run.speaker == speaker => run.end = i + 1,
            (Some(speaker), last) => {
                let start = if last.is_some() { i } else { 0 };
                runs.push(Run {
                    speaker,
                    start,
                    end: i + 1,
                });
            }
            (None, _) => {}
        }
    }
    runs
}

/// Repeatedly give the shortest run under [`MIN_RUN_MS`] to its longer
/// neighbour (the earlier one if equal).
fn join_short_runs(words: &[WordTimestamp], mut runs: Vec<Run>) -> Vec<Run> {
    let span = |r: &Run| words[r.end - 1].end_ms.saturating_sub(words[r.start].start_ms);
    while runs.len() > 1 {
        let i = (0..runs.len())
            .min_by_key(|&i| span(&runs[i]))
            .expect("more than one run");
        if span(&runs[i]) >= MIN_RUN_MS {
            break;
        }
        let to_next =
            i == 0 || (i + 1 < runs.len() && span(&runs[i + 1]) > span(&runs[i - 1]));
        runs[i].speaker = runs[if to_next { i + 1 } else { i - 1 }].speaker;
        runs.dedup_by(|next, run| {
            let same = next.speaker == run.speaker;
            if same {
                run.end = next.end;
            }
            same
        });
    }
    runs
}

/// Byte offset in `text` of each word, or `None` when the words do not appear
/// there in order. Text between the matches (words without timing, spacing) is
/// skipped. Where `text` uses spaces, a match may not start inside another word.
fn word_offsets(text: &str, words: &[WordTimestamp]) -> Option<Vec<usize>> {
    let spaced = text.contains(char::is_whitespace);
    let mut from = 0;
    words
        .iter()
        .map(|word| {
            let needle = word.text.trim();
            if needle.is_empty() {
                return None;
            }
            let offset = text[from..]
                .match_indices(needle)
                .map(|(i, _)| from + i)
                .find(|&at| {
                    let before = text[..at].chars().next_back();
                    at == from || !spaced || !before.is_some_and(char::is_alphanumeric)
                })?;
            from = offset + needle.len();
            Some(offset)
        })
        .collect()
}

/// The part of `seg` that `run` covers. The outer runs keep the segment's own
/// outer bounds and any text beyond the timed words.
fn run_segment(seg: &Segment, run: &Run, offsets: &[usize], first: bool) -> Segment {
    let last = run.end == seg.words.len();
    let text_start = if first { 0 } else { offsets[run.start] };
    let text_end = if last { seg.text.len() } else { offsets[run.end] };
    Segment {
        start_ms: if first {
            seg.start_ms
        } else {
            seg.words[run.start].start_ms
        },
        end_ms: if last {
            seg.end_ms
        } else {
            seg.words[run.end - 1].end_ms
        },
        text: seg.text[text_start..text_end].trim().to_string(),
        speaker_id: None,
        confidence: seg.confidence,
        words: seg.words[run.start..run.end].to_vec(),
        shared_speakers: Vec::new(),
        asr: seg.asr.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turn(start_ms: u64, end_ms: u64, cluster: i32) -> SpeakerTurn {
        SpeakerTurn {
            start_ms,
            end_ms,
            cluster,
        }
    }

    fn timed(text: &str, words: &[(u64, u64, &str)]) -> Segment {
        Segment {
            start_ms: words.first().map_or(0, |w| w.0),
            end_ms: words.last().map_or(1_000, |w| w.1),
            text: text.to_string(),
            speaker_id: Some("stale".into()),
            confidence: Some(0.5),
            words: words
                .iter()
                .map(|&(start_ms, end_ms, text)| WordTimestamp {
                    start_ms,
                    end_ms,
                    text: text.to_string(),
                })
                .collect(),
            shared_speakers: vec!["stale".into()],
            asr: None,
        }
    }

    fn untimed(start_ms: u64, end_ms: u64) -> Segment {
        Segment {
            start_ms,
            end_ms,
            ..timed("text", &[])
        }
    }

    fn rows(segments: &[Segment]) -> Vec<(Option<&str>, &str)> {
        segments
            .iter()
            .map(|s| (s.speaker_id.as_deref(), s.text.as_str()))
            .collect()
    }

    #[test]
    fn splits_at_every_speaker_change() {
        let turns = [turn(0, 1_000, 7), turn(1_000, 1_400, 2), turn(1_400, 9_000, 7)];
        let seg = timed(
            "One two. Yes! Three four.",
            &[
                (0, 500, "One"),
                (500, 1_000, "two."),
                (1_000, 1_400, "Yes!"),
                (1_400, 5_000, "Three"),
                (5_000, 9_000, "four."),
            ],
        );
        let out = overlay_speakers(&turns, vec![seg]);
        assert_eq!(
            rows(&out),
            [
                (Some("A"), "One two."),
                (Some("B"), "Yes!"),
                (Some("A"), "Three four."),
            ]
        );
        let bounds: Vec<_> = out.iter().map(|s| (s.start_ms, s.end_ms)).collect();
        assert_eq!(bounds, [(0, 1_000), (1_000, 1_400), (1_400, 9_000)]);
        assert_eq!(out.iter().map(|s| s.words.len()).sum::<usize>(), 5);
        assert!(out.iter().all(|s| s.shared_speakers.is_empty()));
    }

    #[test]
    fn a_run_under_the_minimum_joins_its_longer_neighbour() {
        let turns = [turn(0, 400, 1), turn(400, 699, 2), turn(699, 3_000, 3)];
        let words = [(0, 400, "a"), (400, 699, "b"), (699, 3_000, "c")];
        let out = overlay_speakers(&turns, vec![timed("a b c", &words)]);
        assert_eq!(rows(&out), [(Some("A"), "a"), (Some("B"), "b c")]);

        let turns = [turn(0, 400, 1), turn(400, 700, 2), turn(700, 3_000, 3)];
        let words = [(0, 400, "a"), (400, 700, "b"), (700, 3_000, "c")];
        let out = overlay_speakers(&turns, vec![timed("a b c", &words)]);
        assert_eq!(out.len(), 3);
    }

    #[test]
    fn overlapped_words_stay_with_the_current_speaker() {
        // Speaker 1 talks over the end of speaker 2's turn.
        let turns = [turn(0, 2_000, 2), turn(1_000, 4_000, 1)];
        let words = [(0, 1_000, "a"), (1_000, 2_000, "b"), (2_000, 4_000, "c")];
        let out = overlay_speakers(&turns, vec![timed("a b c", &words)]);
        assert_eq!(rows(&out), [(Some("A"), "a b"), (Some("B"), "c")]);
    }

    #[test]
    fn words_without_a_turn_join_a_neighbour() {
        let turns = [turn(1_000, 2_000, 1), turn(3_000, 4_000, 2)];
        let words = [
            (0, 1_000, "lead"),
            (1_000, 2_000, "a"),
            (2_000, 3_000, "gap"),
            (3_000, 4_000, "b"),
        ];
        let out = overlay_speakers(&turns, vec![timed("lead a gap b", &words)]);
        assert_eq!(rows(&out), [(Some("A"), "lead a gap"), (Some("B"), "b")]);
    }

    #[test]
    fn untimed_words_and_spacing_survive_a_split() {
        // "um", "he" and "end" have no timing; "he" is also inside "the".
        let turns = [turn(0, 1_000, 1), turn(1_000, 2_000, 2)];
        let text = "um  first he the second end";
        let words = [(0, 1_000, "first"), (1_000, 2_000, "second")];
        let out = overlay_speakers(&turns, vec![timed(text, &words)]);
        assert_eq!(
            rows(&out),
            [(Some("A"), "um  first he the"), (Some("B"), "second end")]
        );

        let words = [(0, 1_000, "the"), (1_000, 2_000, "he")];
        let out = overlay_speakers(&turns, vec![timed("the then he", &words)]);
        assert_eq!(rows(&out), [(Some("A"), "the then"), (Some("B"), "he")]);
    }

    #[test]
    fn splits_text_without_spaces() {
        let turns = [turn(0, 1_000, 1), turn(1_000, 2_000, 2)];
        let words = [(0, 500, "你"), (500, 1_000, "好"), (1_000, 2_000, "吗")];
        let out = overlay_speakers(&turns, vec![timed("你们好吗", &words)]);
        assert_eq!(rows(&out), [(Some("A"), "你们好"), (Some("B"), "吗")]);
    }

    #[test]
    fn keeps_a_segment_whole_when_its_words_are_not_in_the_text() {
        let turns = [turn(0, 1_200, 1), turn(1_200, 2_000, 2)];
        let words = [(0, 1_200, "alpha"), (1_200, 2_000, "beta")];
        let out = overlay_speakers(&turns, vec![timed("something else", &words)]);
        assert_eq!(rows(&out), [(Some("A"), "something else")]);
        // Speaker 2 has no row of its own, so there is no label to list.
        assert!(out[0].shared_speakers.is_empty());
    }

    #[test]
    fn untimed_segments_keep_the_main_speaker_and_list_the_others() {
        let turns = [turn(0, 700, 1), turn(700, 1_000, 2), turn(1_000, 2_000, 2)];
        let out = overlay_speakers(&turns, vec![untimed(0, 1_000), untimed(1_000, 2_000)]);
        assert_eq!(out[0].speaker_id.as_deref(), Some("A"));
        assert_eq!(out[0].shared_speakers, ["B"]);
        assert_eq!(out[1].speaker_id.as_deref(), Some("B"));

        let turns = [turn(0, 701, 1), turn(701, 2_000, 2)];
        let out = overlay_speakers(&turns, vec![untimed(0, 1_000), untimed(1_000, 2_000)]);
        assert!(out[0].shared_speakers.is_empty());
    }

    #[test]
    fn segments_no_turn_covers_have_no_speaker() {
        let words = [(5_000, 6_000, "alone")];
        let out = overlay_speakers(
            &[turn(0, 1_000, 1)],
            vec![timed("alone", &words), untimed(8_000, 9_000)],
        );
        assert!(out.iter().all(|s| s.speaker_id.is_none()));
        assert_eq!(out.len(), 2);
        assert!(overlay_speakers(&[], Vec::new()).is_empty());
    }
}
