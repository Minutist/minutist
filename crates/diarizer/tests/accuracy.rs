//! `NemotronDiarizer` on real speech, gated on the model:
//!
//!   MINUTIST_DIARIZE_MODEL_PATH=/path/to/Nemotron-3-Diarization-Q8_0.gguf \
//!   cargo test -p diarizer --test accuracy
//!
//! The fixtures are two LibriSpeech readers; see `fixtures/README.md`.

use std::path::{Path, PathBuf};

use diarizer::{overlay_speakers, Backend, NemotronDiarizer, SpeakerTurn};
use minutist_common::{AppError, Segment};

const SAMPLE_RATE: u32 = 16_000;
/// In both fixtures the first clip ends here and the second starts at
/// `GAP_END_MS`.
const A_END_MS: u64 = 5_000;
const GAP_END_MS: u64 = 5_400;
const SEGMENT_MS: u64 = 1_000;

fn open_diarizer(test: &str) -> Option<NemotronDiarizer> {
    let Some(path) = std::env::var_os("MINUTIST_DIARIZE_MODEL_PATH").filter(|s| !s.is_empty())
    else {
        eprintln!("skipping {test}: set MINUTIST_DIARIZE_MODEL_PATH to run");
        return None;
    };
    Some(NemotronDiarizer::open(&PathBuf::from(path), Backend::Auto).expect("open diarizer"))
}

fn read_pcm(name: &str) -> Vec<f32> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    let mut reader = hound::WavReader::open(&path).unwrap_or_else(|e| panic!("open {path:?}: {e}"));
    let spec = reader.spec();
    assert_eq!((spec.channels, spec.sample_rate), (1, SAMPLE_RATE));
    reader
        .samples::<i16>()
        .map(|s| s.map(|v| v as f32 / i16::MAX as f32))
        .collect::<Result<_, _>>()
        .expect("reading samples")
}

/// One-second untimed segments over the two clips, labelled from `turns`.
fn label_windows(turns: &[SpeakerTurn]) -> Vec<Segment> {
    let starts = (0..A_END_MS / SEGMENT_MS)
        .map(|i| i * SEGMENT_MS)
        .chain((0..A_END_MS / SEGMENT_MS).map(|i| GAP_END_MS + i * SEGMENT_MS));
    let segments = starts
        .map(|start_ms| Segment {
            start_ms,
            end_ms: start_ms + SEGMENT_MS,
            text: String::new(),
            speaker_id: None,
            confidence: None,
            words: Vec::new(),
            shared_speakers: Vec::new(),
            asr: None,
        })
        .collect();
    overlay_speakers(turns, segments)
}

fn labels(segments: &[Segment]) -> Vec<Option<&str>> {
    segments.iter().map(|s| s.speaker_id.as_deref()).collect()
}

#[test]
fn separates_two_speakers() {
    let Some(diarizer) = open_diarizer("separates_two_speakers") else {
        return;
    };
    let pcm = read_pcm("two_speakers_synth.wav");
    let turns = diarizer
        .compute_turns(&pcm, SAMPLE_RATE)
        .expect("diarize two speakers");

    assert!(turns.windows(2).all(|t| t[0].start_ms <= t[1].start_ms));
    let end_ms = pcm.len() as u64 * 1_000 / u64::from(SAMPLE_RATE);
    assert!(turns
        .iter()
        .all(|t| t.start_ms < t.end_ms && t.end_ms <= end_ms + 100));

    let segments = label_windows(&turns);
    let mut expected = vec![Some("A"); 5];
    expected.extend([Some("B"); 5]);
    assert_eq!(labels(&segments), expected);
}

#[test]
fn keeps_one_speaker_together() {
    let Some(diarizer) = open_diarizer("keeps_one_speaker_together") else {
        return;
    };
    let pcm = read_pcm("single_speaker_control.wav");
    let turns = diarizer
        .compute_turns(&pcm, SAMPLE_RATE)
        .expect("diarize one speaker");
    assert_eq!(labels(&label_windows(&turns)), vec![Some("A"); 10]);
}

#[test]
fn a_cancelled_pass_stops_and_an_empty_recording_has_no_turns() {
    let Some(diarizer) = open_diarizer("a_cancelled_pass_stops") else {
        return;
    };
    assert!(diarizer
        .compute_turns(&[], SAMPLE_RATE)
        .expect("empty recording")
        .is_empty());

    diarizer.cancel_token().cancel();
    let pcm = read_pcm("two_speakers_synth.wav");
    let result = diarizer.compute_turns(&pcm, SAMPLE_RATE);
    assert!(matches!(result, Err(AppError::Cancelled)), "{result:?}");
}
