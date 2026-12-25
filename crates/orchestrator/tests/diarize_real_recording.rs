//! Gated diagnostic: diarize a REAL recording and report its speaker and turn
//! counts beside the speaker count of the stored transcript.
//!
//! Gated on `MINUTIST_RECORDINGS_DIR` + `MINUTIST_DIARIZE_MODEL_PATH`; skips
//! cleanly otherwise. Run via:
//!   make test-integration-diarize ARGS=diarize_real_recording
//! (add `-- --nocapture` to see the counts).

use std::path::{Path, PathBuf};

use diarizer::NemotronDiarizer;
use minutist_common::Segment;
use persistence::read_audio_pcm;

fn env_ne(k: &str) -> Option<String> {
    std::env::var(k).ok().filter(|s| !s.is_empty())
}

/// First recording (lexicographic) with `audio.opus` + a `transcript.json`
/// holding >= 3 non-empty segments, the directory whose audio we diarize.
fn find_recording(dir: &str) -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    for d in dirs {
        if !d.join("audio.opus").is_file() {
            continue;
        }
        let Ok(bytes) = std::fs::read(d.join("transcript.json")) else {
            continue;
        };
        let Ok(segs) = serde_json::from_slice::<Vec<Segment>>(&bytes) else {
            continue;
        };
        if segs.iter().filter(|s| !s.text.trim().is_empty()).count() >= 3 {
            return Some(d);
        }
    }
    None
}

#[test]
#[ignore = "model-gated: set MINUTIST_RECORDINGS_DIR + MINUTIST_DIARIZE_MODEL_PATH"]
fn diarize_real_recording_speaker_count() {
    let (Some(recordings), Some(model)) = (
        env_ne("MINUTIST_RECORDINGS_DIR"),
        env_ne("MINUTIST_DIARIZE_MODEL_PATH"),
    ) else {
        eprintln!("skipping: set MINUTIST_RECORDINGS_DIR + MINUTIST_DIARIZE_MODEL_PATH");
        return;
    };

    // `MINUTIST_RECORDING_ID` targets a specific meeting; else auto-pick the first.
    let meeting = match env_ne("MINUTIST_RECORDING_ID") {
        Some(id) => {
            let p = Path::new(&recordings).join(&id);
            if !p.join("audio.opus").is_file() {
                eprintln!("MINUTIST_RECORDING_ID={id}: no audio.opus under {recordings}; skipping");
                return;
            }
            p
        }
        None => match find_recording(&recordings) {
            Some(m) => m,
            None => {
                eprintln!(
                    "no recording with audio.opus + usable transcript under {recordings}; skipping"
                );
                return;
            }
        },
    };
    let audio = read_audio_pcm(&meeting).expect("decode audio.opus").pcm;
    let segs: Vec<Segment> =
        serde_json::from_slice(&std::fs::read(meeting.join("transcript.json")).unwrap()).unwrap();

    let mut old: Vec<&String> = segs.iter().filter_map(|x| x.speaker_id.as_ref()).collect();
    old.sort();
    old.dedup();

    let diarizer = NemotronDiarizer::open(Path::new(&model), diarizer::Backend::Auto).expect("open diarizer");
    let turns = diarizer
        .compute_turns(&audio, 16_000)
        .expect("compute turns");
    let mut speakers: Vec<i32> = turns.iter().map(|t| t.cluster).collect();
    speakers.sort_unstable();
    speakers.dedup();

    eprintln!(
        "recording {:?}: {:.1}s audio, {} segments, {} speaker(s) stored; diarized {} speaker(s) \
         in {} turns",
        meeting.file_name().unwrap(),
        audio.len() as f32 / 16_000.0,
        segs.len(),
        old.len(),
        speakers.len(),
        turns.len()
    );
    assert!(!turns.is_empty(), "a recording with speech must yield turns");
}
