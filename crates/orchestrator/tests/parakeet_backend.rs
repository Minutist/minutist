//! Model-gated integration test: NVIDIA Parakeet TDT v3 via the production
//! [`asr_transcribe_cpp::ParakeetBackend`] on a real recording.
//!
//! Validates the transcribe.cpp production backend end to end: it loads the
//! pinned Q8 GGUF, transcribes 16 kHz mono audio, and provides native word
//! timestamps.
//!
//! Gated on env (skips otherwise):
//!   MINUTIST_TC_PARAKEET_PATH = parakeet-tdt-0.6b-v3-Q8_0.gguf
//!   MINUTIST_RECORDINGS_DIR   = the app meetings/ dir
//! Optional: MINUTIST_SPIKE_MEETING_ID (defaults to the known test recording).
//!
//! Run:
//!   cargo test -p orchestrator --test parakeet_backend -- --include-ignored --nocapture

use std::path::PathBuf;
use std::time::Instant;

use asr_transcribe_cpp::{Backend, ParakeetBackend, ParakeetConfig};
use minutist_common::{AsrBackend, AudioChunk};

const DEFAULT_MEETING: &str = "f63ed109-f492-476a-ad71-fed93ae64669";

fn is_cjk(s: &str) -> bool {
    s.chars().any(|c| {
        let u = c as u32;
        (0x4E00..=0x9FFF).contains(&u)
            || (0x3040..=0x30FF).contains(&u)
            || (0xAC00..=0xD7AF).contains(&u)
    })
}

#[test]
#[ignore = "model-gated: set MINUTIST_TC_PARAKEET_PATH + MINUTIST_RECORDINGS_DIR"]
fn parakeet_backend_transcribes_real_recording_with_timestamps() {
    let Some(model_path) = std::env::var("MINUTIST_TC_PARAKEET_PATH")
        .ok()
        .filter(|path| !path.is_empty())
    else {
        eprintln!("skip: set MINUTIST_TC_PARAKEET_PATH to the pinned Parakeet Q8 GGUF");
        return;
    };
    let Some(recordings) = std::env::var("MINUTIST_RECORDINGS_DIR")
        .ok()
        .filter(|s| !s.is_empty())
    else {
        eprintln!("skip: set MINUTIST_RECORDINGS_DIR");
        return;
    };
    let meeting_id = std::env::var("MINUTIST_SPIKE_MEETING_ID")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_MEETING.to_string());
    // Prefer the named meeting; otherwise any meeting folder with audio. A
    // recordings dir with no usable recording is a skip, not a failure —
    // this test needs real audio and cannot synthesize it.
    let named = PathBuf::from(&recordings).join(&meeting_id);
    let meeting_dir = if named.join("audio.opus").is_file() {
        named
    } else {
        let fallback = std::fs::read_dir(&recordings)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .find(|p| p.join("audio.opus").is_file());
        match fallback {
            Some(dir) => dir,
            None => {
                eprintln!("skip: no meeting with audio.opus under {recordings}");
                return;
            }
        }
    };

    // Decode to 16 kHz mono f32 (what Parakeet expects) via the app's reader.
    let samples = persistence::read_audio_pcm(&meeting_dir)
        .expect("read_audio_pcm")
        .pcm;
    let secs = samples.len() as f32 / 16_000.0;
    let chunk = AudioChunk {
        samples,
        sample_rate: 16_000,
        start_ms: 0,
        end_ms: (secs * 1000.0) as u64,
    };

    let mut config = ParakeetConfig::new(PathBuf::from(model_path));
    config.backend = Backend::Cpu;
    let mut backend = ParakeetBackend::new(config).expect("ParakeetBackend::new");

    let t0 = Instant::now();
    let segments = backend.transcribe_chunk(&chunk).expect("transcribe_chunk");
    let rtf = t0.elapsed().as_secs_f32() / secs.max(0.001);

    assert!(
        !segments.is_empty(),
        "Parakeet must return at least one segment"
    );
    let text = segments
        .iter()
        .map(|segment| segment.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    let words = segments
        .iter()
        .flat_map(|segment| segment.words.iter())
        .collect::<Vec<_>>();
    eprintln!(
        "RTF {rtf:.3}, {} words, any_cjk={}",
        words.len(),
        is_cjk(&text)
    );
    eprintln!("--- text ---\n{text}");
    for word in words.iter().take(15) {
        eprintln!(
            "  [{:6.2}-{:6.2}s] {}",
            word.start_ms as f32 / 1000.0,
            word.end_ms as f32 / 1000.0,
            word.text
        );
    }

    assert!(!text.trim().is_empty(), "non-empty transcript");
    assert!(!words.is_empty(), "per-word timestamps must be populated");
    assert!(!is_cjk(&text), "English recording must produce no CJK");
    assert!(
        rtf < 1.5,
        "expected near real-time on CPU, got RTF {rtf:.3}"
    );
    assert!(words.first().unwrap().start_ms <= words.last().unwrap().end_ms);
    assert!(words.last().unwrap().end_ms <= chunk.end_ms);
}
