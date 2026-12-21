//! Public `SpeechBackend` behaviour for the Cohere engine, with and without
//! language routing, against real models.
//!
//! Gated on `MINUTIST_TC_COHERE_PATH` (Cohere Transcribe 2 full Q8 GGUF),
//! `MINUTIST_TC_LID_PATH` (VoxLingua107 language-ID GGUF) and
//! `MINUTIST_TC_ULTRA_PATH` (Parakeet Ultra Q8 GGUF, the routing partner).
//!
//! Assertions stay structural (provenance presence, absent detected labels,
//! timestamp offsets, non-empty output) rather than exact transcript text.

use std::path::{Path, PathBuf};

use asr_transcribe_cpp::{Backend, RoutingConfig, SpeechBackend, SpeechConfig};
use minutist_common::{AsrBackend, AudioChunk, Segment};

const COHERE_ID: &str = "cohere-transcribe-2.0-q8_0";
const ULTRA_ID: &str = "parakeet-ultra-q8_0";

struct Paths {
    cohere: PathBuf,
    lid: PathBuf,
    ultra: PathBuf,
}

fn gated_paths() -> Option<Paths> {
    Some(Paths {
        cohere: std::env::var_os("MINUTIST_TC_COHERE_PATH")?.into(),
        lid: std::env::var_os("MINUTIST_TC_LID_PATH")?.into(),
        ultra: std::env::var_os("MINUTIST_TC_ULTRA_PATH")?.into(),
    })
}

fn config(paths: &Paths, language: Option<&str>, routed: bool) -> SpeechConfig {
    SpeechConfig {
        model_path: paths.cohere.clone(),
        model_id: COHERE_ID.into(),
        backend: Backend::Cpu,
        language: language.map(str::to_owned),
        routing: routed.then(|| RoutingConfig {
            lid_path: paths.lid.clone(),
            ultra_path: paths.ultra.clone(),
            ultra_id: ULTRA_ID.into(),
            ultra_backend: Backend::Cpu,
        }),
    }
}

fn load_librispeech_0() -> Vec<f32> {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/librispeech_0.wav");
    let mut reader =
        hound::WavReader::open(&fixture).unwrap_or_else(|e| panic!("cannot open {fixture:?}: {e}"));
    let spec = reader.spec();
    assert_eq!(spec.channels, 1, "fixture must be mono");
    assert_eq!(spec.sample_rate, 16_000, "fixture must be 16 kHz");
    reader
        .samples::<i16>()
        .map(|s| s.map(|v| v as f32 / i16::MAX as f32))
        .collect::<Result<_, _>>()
        .expect("reading samples")
}

fn chunk(pcm: &[f32], start_ms: u64) -> AudioChunk {
    let duration_ms = pcm.len() as u64 * 1000 / 16_000;
    AudioChunk {
        samples: pcm.to_vec(),
        sample_rate: 16_000,
        start_ms,
        end_ms: start_ms + duration_ms,
    }
}

fn assert_speech_present(segments: &[Segment], label: &str) {
    assert!(
        !segments.is_empty(),
        "{label}: speech must produce at least one segment"
    );
    assert!(
        segments.iter().all(|s| !s.text.trim().is_empty()),
        "{label}: every returned segment must carry text"
    );
}

#[test]
#[ignore = "requires MINUTIST_TC_COHERE_PATH, MINUTIST_TC_LID_PATH and MINUTIST_TC_ULTRA_PATH"]
fn auto_cohere_without_routing_reports_no_detected_language() {
    let Some(paths) = gated_paths() else {
        return;
    };
    let pcm = load_librispeech_0();

    let mut backend = SpeechBackend::new(config(&paths, None, false))
        .expect("cohere model must load without routing");
    let segments = backend
        .transcribe_chunk(&chunk(&pcm, 0))
        .expect("auto cohere transcription must succeed");

    assert_speech_present(&segments, "auto cohere");
    for seg in &segments {
        let asr = seg.asr.as_ref().expect("segment must carry ASR provenance");
        assert_eq!(
            asr.model_id, COHERE_ID,
            "provenance must name the cohere model"
        );
        assert_eq!(
            asr.detected_language, None,
            "cohere reports no language label, so none may be recorded as detected"
        );
    }
}

#[test]
#[ignore = "requires MINUTIST_TC_COHERE_PATH, MINUTIST_TC_LID_PATH and MINUTIST_TC_ULTRA_PATH"]
fn explicit_english_with_routing_reports_no_detected_language() {
    let Some(paths) = gated_paths() else {
        return;
    };
    let pcm = load_librispeech_0();

    let mut backend = SpeechBackend::new(config(&paths, Some("en"), true))
        .expect("cohere model with routing config must load");
    let segments = backend
        .transcribe_chunk(&chunk(&pcm, 0))
        .expect("explicit english transcription must succeed");

    assert_speech_present(&segments, "explicit english");
    for seg in &segments {
        let asr = seg.asr.as_ref().expect("segment must carry ASR provenance");
        assert_eq!(
            asr.user_language.as_deref(),
            Some("en"),
            "manual language must be recorded as the user's choice"
        );
        assert_eq!(
            asr.detected_language, None,
            "manual language bypasses identification, so no detected label may appear"
        );
    }
}

#[test]
#[ignore = "requires MINUTIST_TC_COHERE_PATH, MINUTIST_TC_LID_PATH and MINUTIST_TC_ULTRA_PATH"]
fn segment_times_are_absolute_to_the_recording_clock() {
    let Some(paths) = gated_paths() else {
        return;
    };
    let pcm = load_librispeech_0();
    // Offset well past zero so a chunk-relative timestamp would be obvious.
    let start_ms: u64 = 60_000;
    let input = chunk(&pcm, start_ms);

    let mut backend = SpeechBackend::new(config(&paths, None, false))
        .expect("cohere model must load without routing");
    let segments = backend
        .transcribe_chunk(&input)
        .expect("transcription must succeed");

    assert_speech_present(&segments, "absolute times");
    // Tolerance for decoder edge padding past the chunk end.
    let upper = input.end_ms + 1_000;
    for seg in &segments {
        assert!(
            seg.start_ms >= start_ms,
            "segment starts at {} before chunk start {start_ms}",
            seg.start_ms
        );
        assert!(
            seg.start_ms <= seg.end_ms && seg.end_ms <= upper,
            "segment {}..{} falls outside chunk {start_ms}..{}",
            seg.start_ms,
            seg.end_ms,
            input.end_ms
        );
        for word in &seg.words {
            assert!(
                word.start_ms >= start_ms && word.start_ms <= word.end_ms,
                "word {}..{} is not absolute to chunk start {start_ms}",
                word.start_ms,
                word.end_ms
            );
        }
    }
}

#[test]
#[ignore = "requires MINUTIST_TC_COHERE_PATH, MINUTIST_TC_LID_PATH and MINUTIST_TC_ULTRA_PATH"]
fn sequential_chunks_with_repeated_speech_are_not_dropped() {
    let Some(paths) = gated_paths() else {
        return;
    };
    let pcm = load_librispeech_0();

    let mut backend = SpeechBackend::new(config(&paths, None, true))
        .expect("cohere model with routing config must load");

    // Same speech in two back-to-back chunks: the second must not be
    // suppressed as a duplicate of the first or lost to backend state.
    let first_input = chunk(&pcm, 0);
    let first = backend
        .transcribe_chunk(&first_input)
        .expect("first chunk must transcribe");
    assert_speech_present(&first, "first chunk");

    let second_start = first_input.end_ms;
    let second = backend
        .transcribe_chunk(&chunk(&pcm, second_start))
        .expect("second chunk must transcribe");
    assert_speech_present(&second, "second chunk");
    for seg in &second {
        assert!(
            seg.start_ms >= second_start,
            "second-chunk segment starts at {} before its chunk start {second_start}",
            seg.start_ms
        );
    }
}

#[test]
#[ignore = "requires MINUTIST_TC_COHERE_PATH, MINUTIST_TC_LID_PATH and MINUTIST_TC_ULTRA_PATH"]
fn explicit_russian_with_routing_routes_to_ultra_without_a_hint() {
    let Some(paths) = gated_paths() else {
        return;
    };
    let pcm = load_librispeech_0();

    // Russian is Ultra-only: with routing the explicit language must build
    // the Ultra route, which decodes with no recogniser hint (status 10 on
    // any hint) and keeps the evidence in user_language alone.
    let mut backend = SpeechBackend::new(config(&paths, Some("ru"), true))
        .expect("routing config with an Ultra-supported language must load");
    let segments = backend
        .transcribe_chunk(&chunk(&pcm, 0))
        .expect("explicit russian transcription must succeed");

    assert_speech_present(&segments, "explicit russian");
    for seg in &segments {
        let asr = seg.asr.as_ref().expect("segment must carry ASR provenance");
        assert_eq!(
            asr.model_id, ULTRA_ID,
            "the explicit route must decode with Parakeet Ultra"
        );
        assert_eq!(
            asr.user_language.as_deref(),
            Some("ru"),
            "manual language must be recorded as the user's choice"
        );
        assert_eq!(
            asr.requested_language, None,
            "Ultra receives no recogniser hint, so none may be requested"
        );
    }
    assert!(
        segments.iter().any(|s| !s.words.is_empty()),
        "Ultra must produce native word timestamps"
    );
}
