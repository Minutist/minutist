//! ASR word allocation: maps one ASR transcript onto the VAD sub-segments it was
//! flushed from. Shared by the live and offline (re-transcribe) paths.
//!
//! Timed words (`WordTimestamp`) are mapped from the ASR's accumulator clock back
//! to the recording clock, so the Accumulator's capped silence padding is undone.
//! Untimed segments (engines without word timing) are split proportionally by
//! VAD duration. Every character of the ASR text lands in exactly one output
//! segment, and each output keeps the `AsrProvenance` of the text it carries.

use super::*;
use minutist_common::{AsrProvenance, WordTimestamp};

/// Words a VAD segment takes from a proportional split of `total_words`.
/// The last segment takes whatever remains, absorbing rounding.
fn proportional_take(
    total_words: usize,
    consumed: usize,
    seg_ms: u64,
    total_ms: u64,
    is_last: bool,
) -> usize {
    if total_words == 0 {
        0
    } else if is_last {
        total_words - consumed
    } else if total_ms == 0 {
        0
    } else {
        let proportion = seg_ms as f64 / total_ms as f64;
        let count = (proportion * total_words as f64).round() as usize;
        count.min(total_words - consumed)
    }
}

/// Allocate ASR output across the VAD sub-segments it was flushed from.
///
/// Returns one `Segment` per VAD segment in the common case. A VAD segment
/// receives more than one output only when text from distinct `AsrProvenance`
/// values lands in it; those outputs share the VAD bounds. A VAD segment with
/// no text is returned with empty text and `asr: None`.
pub(crate) fn allocate_asr_segments(
    chunk_segments: Vec<Segment>,
    vad_segments: &[(u64, u64)],
    speaker_ids: &[Option<String>],
) -> Vec<Segment> {
    if vad_segments.is_empty() {
        return Vec::new();
    }
    let n = vad_segments.len();
    let clock = Clock::new(vad_segments);
    let mut runs: Vec<Vec<Run>> = (0..n).map(|_| Vec::new()).collect();
    let mut cur = 0usize;

    if chunk_segments.iter().any(|s| !s.words.is_empty()) {
        for seg in &chunk_segments {
            if seg.words.is_empty() {
                let rs = clock.to_recording(seg.start_ms);
                let re = clock.to_recording(seg.end_ms);
                let (lo, hi) = untimed_range(vad_segments, rs, re, cur);
                distribute_tokens(&tokens_of(seg), vad_segments, lo, hi, &mut runs);
                cur = lo;
            } else {
                allocate_timed(seg, &clock, vad_segments, &mut runs, &mut cur);
            }
        }
    } else {
        let tokens: Vec<_> = chunk_segments.iter().flat_map(tokens_of).collect();
        distribute_tokens(&tokens, vad_segments, 0, n, &mut runs);
    }

    let mut out = Vec::with_capacity(n);
    for (vi, &(start_ms, end_ms)) in vad_segments.iter().enumerate() {
        let speaker_id = speaker_ids.get(vi).cloned().flatten();
        let before = out.len();
        for run in std::mem::take(&mut runs[vi]) {
            let text = run.text.trim().to_owned();
            if text.is_empty() && run.words.is_empty() {
                continue;
            }
            out.push(Segment {
                start_ms,
                end_ms,
                asr: if text.is_empty() { None } else { run.asr },
                text,
                speaker_id: speaker_id.clone(),
                confidence: None,
                words: run.words,
                shared_speakers: Vec::new(),
            });
        }
        if out.len() == before {
            out.push(Segment {
                start_ms,
                end_ms,
                text: String::new(),
                speaker_id,
                confidence: None,
                words: Vec::new(),
                shared_speakers: Vec::new(),
                asr: None,
            });
        }
    }
    out
}

/// Consecutive output text and words that share one `AsrProvenance`.
struct Run {
    asr: Option<AsrProvenance>,
    text: String,
    words: Vec<WordTimestamp>,
}

/// Returns the run for `asr` at the end of `runs`, starting a new one when the
/// provenance changes.
fn run_for<'a>(runs: &'a mut Vec<Run>, asr: Option<&AsrProvenance>) -> &'a mut Run {
    let same = matches!(runs.last(), Some(r) if r.asr.as_ref() == asr);
    if !same {
        runs.push(Run {
            asr: asr.cloned(),
            text: String::new(),
            words: Vec::new(),
        });
    }
    runs.last_mut().expect("run was just pushed when absent")
}

/// Appends raw transcript text that is already contiguous with the run's text.
fn push_raw(run: &mut Run, piece: &str) {
    run.text.push_str(piece);
}

/// Appends a whitespace-split token, separating it from the preceding text
/// unless either side is whitespace or CJK (which needs no separator).
fn push_token(run: &mut Run, token: &str) {
    if let (Some(last), Some(first)) = (run.text.chars().last(), token.chars().next()) {
        if !last.is_whitespace() && !first.is_whitespace() && !is_cjk(last) && !is_cjk(first) {
            run.text.push(' ');
        }
    }
    run.text.push_str(token);
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32,
        0x3040..=0x30FF   // Hiragana, Katakana
        | 0x3400..=0x4DBF // CJK Unified Ideographs Ext A
        | 0x4E00..=0x9FFF // CJK Unified Ideographs
        | 0xAC00..=0xD7AF // Hangul syllables
        | 0xF900..=0xFAFF // CJK Compatibility Ideographs
        | 0xFF00..=0xFFEF // Halfwidth/fullwidth forms
    )
}

/// Maps a timestamp on the ASR accumulator clock back to the recording clock.
///
/// The Accumulator places each VAD segment at `buf_start` and pads inter-segment
/// gaps with silence, capped at `MAX_GAP_MS`. Recording time is the VAD start plus
/// the offset within that span; times inside capped padding snap to the nearer
/// neighbouring segment boundary.
struct Clock {
    origin: i64,
    spans: Vec<Span>,
}

struct Span {
    buf_start: i64,
    buf_end: i64,
    rec_start: u64,
    rec_end: u64,
}

impl Clock {
    /// `vad_segments` must be non-empty.
    fn new(vad_segments: &[(u64, u64)]) -> Self {
        let origin = vad_segments[0].0 as i64;
        let mut buf_pos = 0i64;
        let spans = vad_segments
            .iter()
            .map(|&(s, e)| {
                let pad = ((s as i64 - origin) - buf_pos).clamp(0, MAX_GAP_MS as i64);
                let buf_start = buf_pos + pad;
                let buf_end = buf_start + e.saturating_sub(s) as i64;
                buf_pos = buf_end;
                Span {
                    buf_start,
                    buf_end,
                    rec_start: s,
                    rec_end: e,
                }
            })
            .collect();
        Self { origin, spans }
    }

    fn to_recording(&self, t: u64) -> u64 {
        let tb = t as i64 - self.origin;
        let idx = self.spans.partition_point(|sp| sp.buf_end <= tb);
        let Some(sp) = self.spans.get(idx) else {
            return self.spans.last().map_or(t, |last| last.rec_end);
        };
        if tb >= sp.buf_start {
            return sp.rec_start + (tb - sp.buf_start) as u64;
        }
        if idx == 0 {
            return sp.rec_start;
        }
        let prev = &self.spans[idx - 1];
        if tb - prev.buf_end <= sp.buf_start - tb {
            prev.rec_end
        } else {
            sp.rec_start
        }
    }
}

/// Index of the VAD segment that owns recording-clock time `mid`. Times in a
/// gap go to the nearer neighbour (ties to the earlier one).
fn locate(vad: &[(u64, u64)], mid: u64) -> usize {
    let idx = vad.partition_point(|&(_, e)| e <= mid);
    if idx == vad.len() {
        return vad.len() - 1;
    }
    if mid >= vad[idx].0 || idx == 0 {
        return idx;
    }
    let prev_end = vad[idx - 1].1;
    if mid - prev_end <= vad[idx].0 - mid {
        idx - 1
    } else {
        idx
    }
}

/// VAD range `[lo, hi)` an untimed segment spanning recording-clock `[rs, re)` is
/// split over. Never moves before `cur`, and always covers at least one segment.
fn untimed_range(vad: &[(u64, u64)], rs: u64, re: u64, cur: usize) -> (usize, usize) {
    let n = vad.len();
    let mut lo = vad.partition_point(|&(_, e)| e <= rs);
    let mut hi = vad.partition_point(|&(s, _)| s < re);
    if hi <= lo {
        lo = locate(vad, (rs + re) / 2);
        hi = lo + 1;
    }
    let lo = lo.max(cur).min(n - 1);
    (lo, hi.max(lo + 1).min(n))
}

/// Whitespace tokens of `seg`, each tagged with its provenance.
fn tokens_of(seg: &Segment) -> Vec<(Option<&AsrProvenance>, &str)> {
    seg.text
        .split_whitespace()
        .map(|t| (seg.asr.as_ref(), t))
        .collect()
}

/// Proportionally splits `tokens` across VAD segments `[lo, hi)` by duration.
fn distribute_tokens(
    tokens: &[(Option<&AsrProvenance>, &str)],
    vad: &[(u64, u64)],
    lo: usize,
    hi: usize,
    runs: &mut [Vec<Run>],
) {
    let total_ms: u64 = vad[lo..hi].iter().map(|&(s, e)| e.saturating_sub(s)).sum();
    let mut consumed = 0usize;
    for vi in lo..hi {
        let (s, e) = vad[vi];
        let take = proportional_take(
            tokens.len(),
            consumed,
            e.saturating_sub(s),
            total_ms,
            vi == hi - 1,
        );
        for &(asr, token) in &tokens[consumed..consumed + take] {
            push_token(run_for(&mut runs[vi], asr), token);
        }
        consumed += take;
    }
}

/// Places a timed segment's words and text onto VAD segments.
///
/// Each word is placed by the midpoint of its recording-clock span. Text is
/// aligned to the words in order: every matched word owns the text from the
/// previous match up to its own match, and the final match extends to the end
/// of the segment text, so no text is dropped. Text with no matching word goes
/// to the VAD segment of the first word.
fn allocate_timed(
    seg: &Segment,
    clock: &Clock,
    vad: &[(u64, u64)],
    runs: &mut [Vec<Run>],
    cur: &mut usize,
) {
    let asr = seg.asr.as_ref();
    let mut word_vi = Vec::with_capacity(seg.words.len());
    for w in &seg.words {
        let rs = clock.to_recording(w.start_ms);
        let re = clock.to_recording(w.end_ms);
        *cur = (*cur).max(locate(vad, (rs + re) / 2));
        let vi = *cur;
        word_vi.push(vi);
        run_for(&mut runs[vi], asr).words.push(WordTimestamp {
            start_ms: rs,
            end_ms: re,
            text: w.text.clone(),
        });
    }

    let text = seg.text.as_str();
    // (VAD index, byte start, byte end) into `text`.
    let mut pieces: Vec<(usize, usize, usize)> = Vec::new();
    let mut cursor = 0usize;
    for (w, &vi) in seg.words.iter().zip(&word_vi) {
        let needle = w.text.trim();
        if needle.is_empty() {
            continue;
        }
        if let Some(pos) = text[cursor..].find(needle) {
            let end = cursor + pos + needle.len();
            pieces.push((vi, cursor, end));
            cursor = end;
        }
    }
    if let Some(last) = pieces.last_mut() {
        last.2 = text.len();
    } else if !text.is_empty() {
        pieces.push((word_vi[0], 0, text.len()));
    }

    for (vi, start, end) in pieces {
        push_raw(run_for(&mut runs[vi], asr), &text[start..end]);
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    fn prov(model: &str) -> AsrProvenance {
        AsrProvenance {
            model_id: model.into(),
            user_language: None,
            routing_language: None,
            requested_language: None,
            detected_language: None,
        }
    }

    fn word(start_ms: u64, end_ms: u64, text: &str) -> WordTimestamp {
        WordTimestamp {
            start_ms,
            end_ms,
            text: text.into(),
        }
    }

    fn seg(
        start_ms: u64,
        end_ms: u64,
        text: &str,
        words: Vec<WordTimestamp>,
        asr: Option<AsrProvenance>,
    ) -> Segment {
        Segment {
            start_ms,
            end_ms,
            text: text.into(),
            speaker_id: None,
            confidence: None,
            words,
            shared_speakers: Vec::new(),
            asr,
        }
    }

    #[test]
    fn timed_words_split_across_vad_keep_timing_and_provenance() {
        let vad = [(0, 1000), (2000, 3000)];
        let chunk = vec![seg(
            0,
            2500,
            "Hello there, again.",
            vec![
                word(100, 400, "Hello"),
                word(500, 900, "there,"),
                word(2100, 2500, "again."),
            ],
            Some(prov("A")),
        )];
        let out = allocate_asr_segments(chunk, &vad, &[]);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].text, "Hello there,");
        assert_eq!((out[0].start_ms, out[0].end_ms), (0, 1000));
        assert_eq!(out[0].words.len(), 2);
        assert_eq!(
            (out[0].words[0].start_ms, out[0].words[0].end_ms),
            (100, 400)
        );
        assert_eq!(out[1].text, "again.");
        assert_eq!((out[1].start_ms, out[1].end_ms), (2000, 3000));
        assert_eq!(
            (out[1].words[0].start_ms, out[1].words[0].end_ms),
            (2100, 2500)
        );
        assert_eq!(out[0].asr, Some(prov("A")));
        assert_eq!(out[1].asr, Some(prov("A")));
    }

    #[test]
    fn cjk_text_is_split_without_inserting_spaces() {
        let vad = [(0, 1000), (1000, 2000)];
        let chunk = vec![seg(
            0,
            1800,
            "你好，世界。",
            vec![word(0, 500, "你好"), word(1200, 1800, "世界")],
            Some(prov("A")),
        )];
        let out = allocate_asr_segments(chunk, &vad, &[]);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].text, "你好");
        assert_eq!(out[1].text, "，世界。");
    }

    #[test]
    fn mismatched_word_text_loses_no_transcript_text() {
        let vad = [(0, 1000), (1000, 2000)];
        let chunk = vec![seg(
            0,
            1400,
            "Hello there friend",
            vec![
                word(0, 300, "Hello"),
                word(500, 800, "theree"),
                word(1100, 1400, "friend"),
            ],
            Some(prov("A")),
        )];
        let out = allocate_asr_segments(chunk, &vad, &[]);
        let joined: Vec<&str> = out
            .iter()
            .map(|s| s.text.as_str())
            .filter(|t| !t.is_empty())
            .collect();
        assert_eq!(joined.join(" "), "Hello there friend");
    }

    #[test]
    fn untimed_single_provenance_splits_proportionally() {
        let vad = [(0, 1000), (3000, 4000)];
        let chunk = vec![seg(
            0,
            4000,
            "alpha beta gamma delta",
            Vec::new(),
            Some(prov("A")),
        )];
        let out = allocate_asr_segments(chunk, &vad, &[]);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].text, "alpha beta");
        assert_eq!((out[0].start_ms, out[0].end_ms), (0, 1000));
        assert_eq!(out[1].text, "gamma delta");
        assert_eq!((out[1].start_ms, out[1].end_ms), (3000, 4000));
        assert_eq!(out[0].asr, Some(prov("A")));
        assert_eq!(out[1].asr, Some(prov("A")));
    }

    #[test]
    fn untimed_distinct_provenance_stays_with_its_text() {
        let vad = [(0, 1000), (1000, 2000)];
        let chunk = vec![
            seg(0, 1000, "one two", Vec::new(), Some(prov("A"))),
            seg(1000, 2000, "three four", Vec::new(), Some(prov("B"))),
        ];
        let out = allocate_asr_segments(chunk, &vad, &[]);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].text, "one two");
        assert_eq!(out[0].asr, Some(prov("A")));
        assert_eq!(out[1].text, "three four");
        assert_eq!(out[1].asr, Some(prov("B")));
    }

    #[test]
    fn word_times_inside_capped_gap_map_to_recording_clock() {
        // The 4 s gap is capped to 3 s of buffer padding, so buffer time 4100 is
        // recording time 5100 (5000 + 100 into the second VAD segment).
        let vad = [(0, 1000), (5000, 6000)];
        let chunk = vec![seg(
            0,
            4500,
            "one two",
            vec![word(0, 500, "one"), word(4100, 4500, "two")],
            Some(prov("A")),
        )];
        let out = allocate_asr_segments(chunk, &vad, &[]);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].text, "one");
        assert_eq!(out[1].text, "two");
        assert_eq!(
            (out[1].words[0].start_ms, out[1].words[0].end_ms),
            (5100, 5500)
        );
    }

    #[test]
    fn distinct_provenance_in_one_vad_yields_separate_segments() {
        let vad = [(0, 1000)];
        let chunk = vec![
            seg(0, 300, "hi", vec![word(0, 300, "hi")], Some(prov("A"))),
            seg(400, 600, "yo", vec![word(400, 600, "yo")], Some(prov("B"))),
        ];
        let out = allocate_asr_segments(chunk, &vad, &[]);
        assert_eq!(out.len(), 2);
        assert_eq!((out[0].start_ms, out[0].end_ms), (0, 1000));
        assert_eq!((out[1].start_ms, out[1].end_ms), (0, 1000));
        assert_eq!(out[0].asr, Some(prov("A")));
        assert_eq!(out[1].asr, Some(prov("B")));
    }
}
