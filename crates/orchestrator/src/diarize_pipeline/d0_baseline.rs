//! D0 baseline: the reprocess word-to-turn split over frozen ASR words and
//! diarizer turns.
//! Asserts text and timings survive, and reports rows and assigned words.
//!
//! Env-gated and `#[ignore]`d because the inputs are private recordings:
//!
//! - `MINUTIST_D0_WORDS`: `start_ms<TAB>end_ms<TAB>text`, one word per line in
//!   transcript order; `-1 -1` marks an untimed word.
//! - `MINUTIST_D0_TURNS`: `start_ms<TAB>end_ms<TAB>speaker_id`.
//!
//! ```text
//! cargo test -p orchestrator d0_baseline -- --ignored --nocapture
//! ```
//!
//! Output and assertion messages carry counts only, never transcript text.
//! Untimed words are placed in segment text but not in `Segment::words`, as
//! the ASR backend maps them.

use super::*;
use minutist_common::WordTimestamp;

/// A gap longer than this between timed words starts a new input segment.
const MAX_WORD_GAP_MS: u64 = 1000;
/// Longest input segment, standing in for the VAD force-split.
const MAX_SEGMENT_MS: u64 = 30_000;

struct InputWord {
    timing: Option<(u64, u64)>,
    text: String,
}

/// Non-empty lines of the file named by `var`, split into three tab fields.
fn read_tsv(var: &str) -> Vec<[String; 3]> {
    let path = std::env::var(var).unwrap_or_else(|_| panic!("{var} is not set"));
    let body = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{var}: {e}"));
    body.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(n, line)| {
            let mut fields = line.splitn(3, '\t').map(str::to_string);
            match (fields.next(), fields.next(), fields.next()) {
                (Some(a), Some(b), Some(c)) => [a, b, c],
                _ => panic!("{var} line {}: expected three tab fields", n + 1),
            }
        })
        .collect()
}

fn parse_ms(field: &str) -> u64 {
    field
        .trim()
        .parse()
        .unwrap_or_else(|_| panic!("timing field is not a non-negative integer"))
}

fn read_words() -> Vec<InputWord> {
    read_tsv("MINUTIST_D0_WORDS")
        .into_iter()
        .map(|[start, end, text]| {
            let untimed = start.trim() == "-1" && end.trim() == "-1";
            InputWord {
                timing: (!untimed).then(|| (parse_ms(&start), parse_ms(&end))),
                text,
            }
        })
        .collect()
}

/// Turns, with non-integer speaker ids numbered in first-seen order.
fn read_turns() -> Vec<SpeakerTurn> {
    let rows = read_tsv("MINUTIST_D0_TURNS");
    let numeric = rows.iter().all(|r| r[2].trim().parse::<i32>().is_ok());
    let mut names: Vec<String> = Vec::new();
    rows.into_iter()
        .map(|[start, end, speaker]| {
            let speaker = speaker.trim();
            let cluster = if numeric {
                speaker.parse().expect("checked numeric")
            } else {
                let index = names.iter().position(|n| n == speaker).unwrap_or_else(|| {
                    names.push(speaker.to_string());
                    names.len() - 1
                });
                index as i32
            };
            SpeakerTurn {
                start_ms: parse_ms(&start),
                end_ms: parse_ms(&end),
                cluster,
            }
        })
        .collect()
}

/// Group contiguous words into segments. Untimed words stay with the segment
/// open at their position (leading ones join the first).
fn build_segments(words: &[InputWord]) -> Vec<Segment> {
    fn empty() -> Segment {
        Segment {
            start_ms: 0,
            end_ms: 0,
            text: String::new(),
            speaker_id: None,
            confidence: None,
            words: Vec::new(),
            shared_speakers: Vec::new(),
            asr: None,
        }
    }

    let mut out: Vec<Segment> = Vec::new();
    let mut cur = empty();
    for word in words {
        if let Some((start_ms, end_ms)) = word.timing {
            let split = !cur.words.is_empty()
                && (start_ms.saturating_sub(cur.end_ms) > MAX_WORD_GAP_MS
                    || end_ms.saturating_sub(cur.start_ms) > MAX_SEGMENT_MS);
            if split {
                out.push(std::mem::replace(&mut cur, empty()));
            }
            if cur.words.is_empty() {
                cur.start_ms = start_ms;
            }
            cur.end_ms = cur.end_ms.max(end_ms);
            cur.words.push(WordTimestamp {
                start_ms,
                end_ms,
                text: word.text.clone(),
            });
        }
        if !cur.text.is_empty() {
            cur.text.push(' ');
        }
        cur.text.push_str(&word.text);
    }
    if !cur.text.is_empty() {
        out.push(cur);
    }
    out
}

#[test]
#[ignore = "needs MINUTIST_D0_WORDS and MINUTIST_D0_TURNS"]
fn d0_baseline_split_preserves_words_and_speaker_boundaries() {
    let words = read_words();
    let turns = read_turns();
    let segments = build_segments(&words);
    let segments_before = segments.len();

    let (out, _) = overlay_and_merge(&turns, segments);

    let (mut assigned, mut unassigned) = (0, 0);
    for seg in &out {
        let tokens = seg.text.split_whitespace().count();
        if seg.speaker_id.is_some() {
            assigned += tokens;
        } else {
            unassigned += tokens;
        }
    }

    let expected_tokens: Vec<&str> = words
        .iter()
        .flat_map(|w| w.text.split_whitespace())
        .collect();
    let actual_tokens: Vec<&str> = out.iter().flat_map(|s| s.text.split_whitespace()).collect();
    let expected_timed: Vec<(u64, u64, &str)> = words
        .iter()
        .filter_map(|w| w.timing.map(|(s, e)| (s, e, w.text.as_str())))
        .collect();
    let actual_timed: Vec<(u64, u64, &str)> = out
        .iter()
        .flat_map(|s| &s.words)
        .map(|w| (w.start_ms, w.end_ms, w.text.as_str()))
        .collect();

    println!("segments before: {segments_before}");
    println!("rows: {}", out.len());
    println!("words in: {}", expected_tokens.len());
    println!("words out: {}", actual_tokens.len());
    println!("untimed words in: {}", words.len() - expected_timed.len());
    println!("words assigned: {assigned}");
    println!("words unassigned: {unassigned}");

    assert!(
        actual_tokens == expected_tokens,
        "segment text lost, duplicated or reordered words"
    );
    assert!(
        actual_timed == expected_timed,
        "timed words were lost, duplicated, reordered or retimed"
    );
}
