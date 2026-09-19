//! `asr-transcribe-cpp`: NVIDIA Parakeet TDT v3 and Qwen3-ASR via
//! [`transcribe_cpp`], implementing [`minutist_common::AsrBackend`] for both.
//!
//! # Why one crate for two models
//!
//! `asr-parakeet` (sherpa-onnx) and `asr-runtime` (llama-cpp-2/mtmd) used to be
//! separate crates because those two runtimes shared nothing. `transcribe.cpp`
//! hosts both model families behind one C API, so the single-domain rationale
//! that justified the split no longer applies, so this crate replaces both. Two
//! backends, [`ParakeetBackend`] and [`QwenBackend`], both wrapping
//! [`transcribe_cpp::Model`]/[`transcribe_cpp::Session`] rather than one
//! generic struct: the two models have real behavioural differences (Parakeet
//! gets native word timestamps and no language hint; Qwen gets a language hint
//! and no timestamps) that a too-generic abstraction would hide.
//!
//! # Session lifetime
//!
//! Each backend loads its [`transcribe_cpp::Model`] once in `new` and holds one
//! [`transcribe_cpp::Session`] for the backend's lifetime, calling
//! [`transcribe_cpp::Session::run`] repeatedly: this is the crate's own
//! documented usage pattern (its quickstart example shows exactly this), not a
//! per-call reconstruction. `run` is a one-shot offline decode; nothing about
//! it requires a fresh session per call the way sherpa-onnx's stream object
//! did.
//!
//! # Segment boundaries are tighter than the old sherpa-onnx path
//!
//! `asr-parakeet` always claimed the whole chunk as one untrimmed segment
//! (sherpa's `transcribe()` had no segment-level timing, only per-token).
//! transcribe.cpp's own segmentation trims leading/trailing silence within
//! the buffer (verified directly: a chunk with ~240ms of leading silence
//! yields a segment starting at ~240ms, not 0). Callers that assumed a
//! Parakeet segment always spans the full requested chunk (there were none
//! inside this crate) should not carry that assumption forward.
//!
//! # What did not carry over from `asr-runtime`
//!
//! - **The `</asr_text>` wrapper strip**: `transcribe_cpp`'s `Transcript.text`
//!   is already the model's family-post-processed output with the wrapper
//!   removed (verified directly: `raw_text` carries the
//!   `language English<asr_text>…` wrapper, `text` does not).
//! - **The auto-language spurious-CJK retry guard**: it depended on comparing
//!   mean per-token log-probability between an auto-detect run and a
//!   forced-English retry. `transcribe_cpp::Transcript`/`Timings` expose no
//!   per-token logprob (only `load_ms`/`mel_ms`/`encode_ms`/`decode_ms`), so
//!   there is no equivalent signal to compare candidate runs by, so the guard's
//!   mechanism cannot be ported as designed, not merely "not yet needed".
//!
//! # What did carry over
//!
//! - **The degenerate-repetition output guard** ([`is_degenerate_repetition`]):
//!   pure post-processing on the decoded text, independent of which engine
//!   produced it, and cheap. `dup8` was measured low (0.000-0.015) but
//!   non-zero across this investigation's conditions; the guard is retained
//!   as a safety net against discontinuous/starved-audio decode loops, not
//!   because either engine emits gibberish here.
//!
//! # Language hint
//!
//! Both configs take `language: Option<String>` as an **ISO 639-1 code**
//! (what `transcribe_cpp::RunOptions::language` wants), not the full English
//! name `AsrRuntimeConfig` used. Mapping the `transcription_language` setting
//! (a full English name, e.g. `"Spanish"`) to a code is the caller's job (A4;
//! orchestrator wiring is out of scope here). `None` means auto-detect.
//!
//! License: the Parakeet model is CC-BY-4.0, distinct from the Apache-2.0
//! Qwen models; attribution is shipped in the About dialog.

use std::path::{Path, PathBuf};

use minutist_common::{AppError, AppResult, AsrBackend, AudioChunk, Segment, WordTimestamp};
use transcribe_cpp::{
    Backend, Model, ModelOptions, RunOptions, Session, TimestampKind, Transcript,
};

// ---------------------------------------------------------------------------
// Shared: model-file preflight (both backends load a single GGUF)
// ---------------------------------------------------------------------------

/// Reject a model file that is missing, not a regular file, or empty, before
/// handing it to `transcribe_cpp::Model::load_with`.
///
/// `transcribe_cpp`'s own errors (`ModelFileNotFound`, `ModelLoad`) already
/// cover a missing/corrupt file without the FFI-abort risk `asr-parakeet` and
/// `asr-runtime` guard against (this crate has no direct `unsafe` FFI calls of
/// its own); this preflight exists only to attach the manifest `model_id` to
/// the error before the crate's own generic message, matching this
/// workspace's `AppError::ModelLoad` shape.
fn require_model_file(path: &Path, model_id: &str) -> AppResult<()> {
    let meta = std::fs::metadata(path).map_err(|e| AppError::ModelLoad {
        model_id: model_id.into(),
        context: format!(
            "model file missing or unreadable at {}: {e}",
            path.display()
        ),
    })?;
    if !meta.is_file() {
        return Err(AppError::ModelLoad {
            model_id: model_id.into(),
            context: format!("model path is not a regular file: {}", path.display()),
        });
    }
    if meta.len() == 0 {
        return Err(AppError::ModelLoad {
            model_id: model_id.into(),
            context: format!(
                "model file is empty (incomplete download?): {}",
                path.display()
            ),
        });
    }
    Ok(())
}

/// Map a `transcribe_cpp::Error` encountered while loading a model to
/// `AppError::ModelLoad`.
fn map_load_error(model_id: &str, err: transcribe_cpp::Error) -> AppError {
    AppError::ModelLoad {
        model_id: model_id.into(),
        context: err.to_string(),
    }
}

/// Map a `transcribe_cpp::Error` encountered during `Session::run` to this
/// crate's `AppError` shape. `InputTooLong` and `Aborted` map to
/// `InvalidInput`/`Cancelled` (recoverable, caller-actionable); the rest map
/// to `Inference` (backend-internal failure) except `OutputTruncated`, which
/// is not an error path here; see [`run_chunk`].
fn map_run_error(backend: &str, err: transcribe_cpp::Error) -> AppError {
    use transcribe_cpp::Error as E;
    match err {
        E::InputTooLong(context) => AppError::InvalidInput { context },
        E::InvalidArgument(context) => AppError::InvalidInput { context },
        E::Nul(e) => AppError::InvalidInput {
            context: e.to_string(),
        },
        E::Aborted { .. } => AppError::Cancelled,
        E::Unsupported(context) => AppError::Unsupported { context },
        other => AppError::Inference {
            backend: backend.into(),
            context: other.to_string(),
        },
    }
}

/// Group `transcribe_cpp::Segment` rows (plus their `Word` children, matched
/// by `seg_index`) into `common::Segment`s, converting chunk-relative
/// millisecond offsets to recording-clock absolute ones. Applies the
/// degenerate-repetition guard to each segment's text independently.
///
/// `transcribe_cpp` always returns at least one segment spanning the whole
/// input when any text was decoded (verified directly for both families: a
/// timestamp-less Qwen run still returns one segment covering the full chunk;
/// a `Word`-timestamped Parakeet run returns one segment with its words
/// attached); no separate empty-segments fallback is needed.
fn map_transcript(engine: &str, chunk: &AudioChunk, transcript: &Transcript) -> Vec<Segment> {
    let abs = |ms: i64| chunk.start_ms.saturating_add(ms.max(0) as u64);

    let mut out = Vec::with_capacity(transcript.segments.len());
    for (idx, ts_seg) in transcript.segments.iter().enumerate() {
        let text = ts_seg.text.trim();
        if text.is_empty() {
            continue;
        }
        if is_degenerate_repetition(text) {
            tracing::warn!(
                target: "asr-transcribe-cpp",
                engine,
                start_ms = chunk.start_ms,
                end_ms = chunk.end_ms,
                text_chars = text.chars().count(),
                "dropping degenerate (repetition-runaway) ASR output; likely starved/discontinuous audio"
            );
            continue;
        }

        let words: Vec<WordTimestamp> = transcript
            .words
            .iter()
            .filter(|w| w.seg_index as usize == idx)
            .map(|w| WordTimestamp {
                start_ms: abs(w.t0_ms),
                end_ms: abs(w.t1_ms),
                text: w.text.clone(),
            })
            .collect();

        out.push(Segment {
            start_ms: abs(ts_seg.t0_ms),
            end_ms: abs(ts_seg.t1_ms).max(abs(ts_seg.t0_ms)),
            text: text.to_string(),
            speaker_id: None,
            confidence: None,
            words,
            shared_speakers: Vec::new(),
        });
    }
    out
}

/// Run one decode and map the result, logging length (never text: the
/// crash-capture ring buffer lifts log lines into a user-facing diagnostic
/// report, see `architecture/cross-cutting.md` "Crash capture").
///
/// `OutputTruncated` is not treated as a hard failure: the C API guarantees a
/// partial transcript on this path (`Error::partial`), and a chunk that hit
/// the generation budget still carries real transcribed content worth
/// keeping; dropping it entirely would lose more than emitting it does.
fn run_chunk(
    engine: &str,
    session: &mut Session,
    chunk: &AudioChunk,
    options: &RunOptions,
) -> AppResult<Vec<Segment>> {
    let transcript = match session.run(&chunk.samples, options) {
        Ok(t) => t,
        Err(transcribe_cpp::Error::OutputTruncated { partial, .. }) => {
            tracing::warn!(
                target: "asr-transcribe-cpp",
                engine,
                start_ms = chunk.start_ms,
                end_ms = chunk.end_ms,
                "decode hit the generation budget before end-of-stream; using the partial transcript"
            );
            match partial {
                Some(t) => *t,
                None => return Ok(vec![]),
            }
        }
        Err(e) => return Err(map_run_error(engine, e)),
    };

    let segments = map_transcript(engine, chunk, &transcript);
    tracing::debug!(
        target: "asr-transcribe-cpp",
        engine,
        start_ms = chunk.start_ms,
        end_ms = chunk.end_ms,
        segments = segments.len(),
        words = segments.iter().map(|s| s.words.len()).sum::<usize>(),
        "transcribed chunk"
    );
    Ok(segments)
}

// ---------------------------------------------------------------------------
// Degenerate-repetition guard (shared by both engines; ported unchanged from
// asr-parakeet; the logic is text-only and engine-agnostic)
// ---------------------------------------------------------------------------

/// Minimum word count before the single-word-runaway branch fires: short
/// utterances ("yeah yeah yeah") are legitimate even when one word dominates.
const REPEAT_MIN_WORDS: usize = 5;
/// Single-word runaway: one word accounting for more than this fraction of a
/// string of at least `REPEAT_MIN_WORDS` words is degenerate.
const SINGLE_WORD_DOMINANCE: f32 = 0.5;
/// Minimum word count before the repeated-phrase branch fires; a healthy
/// clause is rarely this long with so few distinct words.
const PHRASE_MIN_WORDS: usize = 8;
/// Repeated-phrase runaway: a distinct-word-to-total ratio below this (over at
/// least `PHRASE_MIN_WORDS` words) means a whole clause is looping even though
/// no single word dominates.
const PHRASE_DISTINCT_RATIO: f32 = 0.35;

/// Detect degenerate ASR output: a decode runaway that emits the same word or
/// phrase repeatedly. `true` means the segment should be dropped rather than
/// poured into the transcript (and thence the summary and RAG index).
fn is_degenerate_repetition(text: &str) -> bool {
    let words: Vec<String> = text
        .split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect();
    let total = words.len();
    if total < REPEAT_MIN_WORDS {
        return false;
    }

    let mut counts: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for w in &words {
        *counts.entry(w.as_str()).or_insert(0) += 1;
    }

    let max_count = counts.values().copied().max().unwrap_or(0);
    if (max_count as f32) / (total as f32) > SINGLE_WORD_DOMINANCE {
        return true;
    }

    if total >= PHRASE_MIN_WORDS && (counts.len() as f32) / (total as f32) < PHRASE_DISTINCT_RATIO {
        return true;
    }

    false
}

// ---------------------------------------------------------------------------
// Parakeet
// ---------------------------------------------------------------------------

/// Manifest id, used only in error context.
const PARAKEET_MODEL_ID: &str = "parakeet-tdt-0.6b-v3-q8_0";

/// Construction inputs for [`ParakeetBackend`].
#[derive(Debug, Clone)]
pub struct ParakeetConfig {
    /// Path to `parakeet-tdt-0.6b-v3-Q8_0.gguf`.
    pub model_path: PathBuf,
    /// Which compute backend to request. Per Q3 (see
    /// `ROADMAP_asr-transcribe-cpp-migration.md`), the caller passes
    /// [`Backend::Auto`] whenever a GPU probe found one, unconditionally and
    /// independent of the Qwen GPU-tier budget: Parakeet's footprint is too
    /// small to need the tiered gating built for the larger Qwen models.
    pub backend: Backend,
    /// CPU threads for ops that run on CPU; 0 = library default.
    pub n_threads: i32,
}

impl ParakeetConfig {
    pub fn new(model_path: impl Into<PathBuf>) -> Self {
        Self {
            model_path: model_path.into(),
            backend: Backend::Auto,
            n_threads: 0,
        }
    }
}

/// Parakeet TDT v3 backend. Loads the model and opens one session once.
pub struct ParakeetBackend {
    session: Session,
}

impl ParakeetBackend {
    pub fn new(config: ParakeetConfig) -> AppResult<Self> {
        require_model_file(&config.model_path, PARAKEET_MODEL_ID)?;

        let model = Model::load_with(
            &config.model_path,
            &ModelOptions {
                backend: config.backend,
                device: None,
            },
        )
        .map_err(|e| map_load_error(PARAKEET_MODEL_ID, e))?;

        tracing::info!(
            target: "asr-transcribe-cpp",
            model = %config.model_path.display(),
            backend = %model.backend(),
            "parakeet model loaded"
        );

        let session = model
            .session_with(&transcribe_cpp::SessionOptions {
                n_threads: config.n_threads,
                ..Default::default()
            })
            .map_err(|e| map_load_error(PARAKEET_MODEL_ID, e))?;

        Ok(Self { session })
    }
}

impl AsrBackend for ParakeetBackend {
    fn transcribe_chunk(&mut self, chunk: &AudioChunk) -> AppResult<Vec<Segment>> {
        if chunk.samples.is_empty() {
            return Ok(vec![]);
        }
        // Explicit Word, not Auto: Parakeet's `Capabilities.max_timestamp_kind`
        // reports `Token` (finer than `Word`), so an `Auto` request resolves to
        // Token and leaves `Transcript.words` empty (verified live). Requesting
        // `Word` explicitly gives clean native word rows with no BPE-aggregation
        // heuristic needed.
        let options = RunOptions {
            timestamps: TimestampKind::Word,
            ..Default::default()
        };
        run_chunk(PARAKEET_MODEL_ID, &mut self.session, chunk, &options)
    }
}

// ---------------------------------------------------------------------------
// Qwen
// ---------------------------------------------------------------------------

/// Construction inputs for [`QwenBackend`]. Unlike the old mtmd path, a
/// single GGUF is sufficient, no separate mmproj file (verified directly:
/// `Model::load_with` on the Qwen3-ASR GGUF alone transcribes real audio).
#[derive(Debug, Clone)]
pub struct QwenConfig {
    /// Path to the Qwen3-ASR GGUF (0.6B or 1.7B tier).
    pub model_path: PathBuf,
    /// Manifest id, used only in error context (distinguishes the 0.6B/1.7B
    /// tier in logs/errors; the caller picks which tier to load).
    pub model_id: String,
    pub backend: Backend,
    pub n_threads: i32,
    /// Source language hint as an ISO 639-1 code (e.g. `Some("es")`), or
    /// `None` to auto-detect. See the module docs: this is NOT the full
    /// English name `AsrRuntimeConfig` used; the caller maps it.
    pub language: Option<String>,
}

impl QwenConfig {
    pub fn new(model_path: impl Into<PathBuf>, model_id: impl Into<String>) -> Self {
        Self {
            model_path: model_path.into(),
            model_id: model_id.into(),
            backend: Backend::Auto,
            n_threads: 0,
            language: None,
        }
    }
}

/// Qwen3-ASR backend (broad-language fallback; no timestamps). Loads the
/// model and opens one session once.
pub struct QwenBackend {
    session: Session,
    model_id: String,
    language: Option<String>,
}

impl QwenBackend {
    pub fn new(config: QwenConfig) -> AppResult<Self> {
        require_model_file(&config.model_path, &config.model_id)?;

        let model = Model::load_with(
            &config.model_path,
            &ModelOptions {
                backend: config.backend,
                device: None,
            },
        )
        .map_err(|e| map_load_error(&config.model_id, e))?;

        tracing::info!(
            target: "asr-transcribe-cpp",
            model = %config.model_path.display(),
            backend = %model.backend(),
            "qwen model loaded"
        );

        let session = model
            .session_with(&transcribe_cpp::SessionOptions {
                n_threads: config.n_threads,
                ..Default::default()
            })
            .map_err(|e| map_load_error(&config.model_id, e))?;

        Ok(Self {
            session,
            model_id: config.model_id,
            language: config.language,
        })
    }
}

impl AsrBackend for QwenBackend {
    fn transcribe_chunk(&mut self, chunk: &AudioChunk) -> AppResult<Vec<Segment>> {
        if chunk.samples.is_empty() {
            return Ok(vec![]);
        }
        // Qwen has no timestamps at any granularity (verified: max_ts=None).
        // TimestampKind::None is explicit rather than relying on Auto to
        // resolve there, for the same "don't trust the default" reason
        // Parakeet requests Word explicitly.
        let options = RunOptions {
            timestamps: TimestampKind::None,
            language: self.language.clone(),
            ..Default::default()
        };
        run_chunk(&self.model_id, &mut self.session, chunk, &options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use transcribe_cpp::{Segment as TcSegment, Timings, Word as TcWord};

    fn ts_seg(t0_ms: i64, t1_ms: i64, text: &str, speaker_id: i32) -> TcSegment {
        TcSegment {
            t0_ms,
            t1_ms,
            first_word: 0,
            n_words: 0,
            first_token: 0,
            n_tokens: 0,
            text: text.to_string(),
            speaker_id,
        }
    }

    fn ts_word(t0_ms: i64, t1_ms: i64, seg_index: i32, text: &str) -> TcWord {
        TcWord {
            t0_ms,
            t1_ms,
            seg_index,
            first_token: 0,
            n_tokens: 0,
            text: text.to_string(),
        }
    }

    fn chunk(start_ms: u64, end_ms: u64) -> AudioChunk {
        AudioChunk {
            samples: vec![0.0; 100],
            sample_rate: 16_000,
            start_ms,
            end_ms,
        }
    }

    #[test]
    fn maps_one_segment_with_words_to_absolute_recording_clock_ms() {
        let transcript = Transcript {
            text: "hello world".into(),
            raw_text: "hello world".into(),
            language: Some("en".into()),
            timestamp_kind: TimestampKind::Word,
            segments: vec![ts_seg(0, 1_000, "hello world", 0)],
            speaker_segments: vec![],
            words: vec![ts_word(0, 400, 0, "hello"), ts_word(400, 1_000, 0, "world")],
            tokens: vec![],
            timings: Timings::default(),
        };
        let out = map_transcript("test", &chunk(10_000, 11_000), &transcript);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].start_ms, 10_000);
        assert_eq!(out[0].end_ms, 11_000);
        assert_eq!(out[0].text, "hello world");
        assert_eq!(out[0].words.len(), 2);
        assert_eq!(out[0].words[0].start_ms, 10_000);
        assert_eq!(out[0].words[0].end_ms, 10_400);
        assert_eq!(out[0].words[1].start_ms, 10_400);
        assert_eq!(out[0].words[1].end_ms, 11_000);
    }

    #[test]
    fn maps_timestampless_segment_with_no_words() {
        let transcript = Transcript {
            text: "no timestamps here".into(),
            raw_text: "no timestamps here".into(),
            language: None,
            timestamp_kind: TimestampKind::None,
            segments: vec![ts_seg(0, 5_000, "no timestamps here", 0)],
            speaker_segments: vec![],
            words: vec![],
            tokens: vec![],
            timings: Timings::default(),
        };
        let out = map_transcript("test", &chunk(0, 5_000), &transcript);
        assert_eq!(out.len(), 1);
        assert!(out[0].words.is_empty());
        assert_eq!(out[0].speaker_id, None); // diarization is a separate pass
    }

    #[test]
    fn words_are_attributed_to_the_correct_segment_by_seg_index() {
        let transcript = Transcript {
            text: "first. second.".into(),
            raw_text: "first. second.".into(),
            language: None,
            timestamp_kind: TimestampKind::Word,
            segments: vec![
                ts_seg(0, 500, "first.", 0),
                ts_seg(500, 1_000, "second.", 0),
            ],
            speaker_segments: vec![],
            words: vec![
                ts_word(0, 500, 0, "first."),
                ts_word(500, 1_000, 1, "second."),
            ],
            tokens: vec![],
            timings: Timings::default(),
        };
        let out = map_transcript("test", &chunk(0, 1_000), &transcript);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].words.len(), 1);
        assert_eq!(out[0].words[0].text, "first.");
        assert_eq!(out[1].words.len(), 1);
        assert_eq!(out[1].words[0].text, "second.");
    }

    #[test]
    fn empty_and_whitespace_only_segments_are_dropped() {
        let transcript = Transcript {
            text: "  ".into(),
            raw_text: "  ".into(),
            language: None,
            timestamp_kind: TimestampKind::None,
            segments: vec![ts_seg(0, 500, "  ", 0), ts_seg(500, 1_000, "", 0)],
            speaker_segments: vec![],
            words: vec![],
            tokens: vec![],
            timings: Timings::default(),
        };
        let out = map_transcript("test", &chunk(0, 1_000), &transcript);
        assert!(out.is_empty());
    }

    #[test]
    fn degenerate_repetition_segment_is_dropped() {
        let transcript = Transcript {
            text: "the the the the the the".into(),
            raw_text: "the the the the the the".into(),
            language: None,
            timestamp_kind: TimestampKind::None,
            segments: vec![ts_seg(0, 1_000, "the the the the the the", 0)],
            speaker_segments: vec![],
            words: vec![],
            tokens: vec![],
            timings: Timings::default(),
        };
        assert!(map_transcript("test", &chunk(0, 1_000), &transcript).is_empty());
    }

    #[test]
    fn degenerate_rejects_single_word_runaway() {
        assert!(is_degenerate_repetition(&"the ".repeat(10)));
        assert!(is_degenerate_repetition(
            "Yeah. yeah. YEAH. yeah. yeah. yeah."
        ));
    }

    #[test]
    fn degenerate_rejects_repeated_phrase_runaway() {
        assert!(is_degenerate_repetition(
            &"scope of work is significant. ".repeat(5)
        ));
    }

    #[test]
    fn degenerate_accepts_healthy_speech() {
        assert!(!is_degenerate_repetition(
            "we should confirm the staging budget before the load test runs next week"
        ));
        assert!(!is_degenerate_repetition(
            "the cat sat on the mat while we talked"
        ));
    }

    #[test]
    fn degenerate_ignores_short_utterances() {
        assert!(!is_degenerate_repetition("okay okay sure"));
    }

    #[test]
    fn map_run_error_maps_input_too_long_to_invalid_input() {
        let err = transcribe_cpp::Error::InputTooLong("audio exceeds 8000 ms".into());
        match map_run_error("test", err) {
            AppError::InvalidInput { context } => assert!(context.contains("8000")),
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }

    #[test]
    fn map_run_error_maps_out_of_memory_to_inference() {
        let err = transcribe_cpp::Error::OutOfMemory("device OOM".into());
        match map_run_error("test-backend", err) {
            AppError::Inference { backend, context } => {
                assert_eq!(backend, "test-backend");
                assert!(context.contains("OOM"));
            }
            other => panic!("expected Inference, got {other:?}"),
        }
    }

    #[test]
    fn require_model_file_rejects_missing_path() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("does-not-exist.gguf");
        match require_model_file(&path, "test-model") {
            Err(AppError::ModelLoad { model_id, .. }) => assert_eq!(model_id, "test-model"),
            other => panic!("expected ModelLoad, got: {other:?}"),
        }
    }

    #[test]
    fn require_model_file_rejects_empty_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("truncated.gguf");
        std::fs::write(&path, []).expect("write empty file");
        assert!(require_model_file(&path, "test-model").is_err());
    }

    #[test]
    fn require_model_file_accepts_nonempty_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("model.gguf");
        std::fs::write(&path, [0u8; 16]).expect("write file");
        assert!(require_model_file(&path, "test-model").is_ok());
    }

    // -------------------------------------------------------------------
    // Gated integration tests: skip when model env vars are absent.
    //
    // To run:
    //   MINUTIST_TC_PARAKEET_PATH=/path/to/parakeet-tdt-0.6b-v3-Q8_0.gguf \
    //   MINUTIST_TC_QWEN_PATH=/path/to/Qwen3-ASR-0.6B-Q8_0.gguf \
    //   cargo test -p asr-transcribe-cpp -- --include-ignored
    // -------------------------------------------------------------------

    /// Share of repeated 8-grams: a repetition loop inflates word count while
    /// carrying no new content, so length alone can't detect it. Identical
    /// definition to this investigation's `tc-spike`/`length_probe.rs`.
    fn dup8(text: &str) -> f64 {
        let w: Vec<&str> = text.split_whitespace().collect();
        if w.len() <= 8 {
            return 0.0;
        }
        let grams: Vec<&[&str]> = w.windows(8).collect();
        let uniq: std::collections::HashSet<&[&str]> = grams.iter().copied().collect();
        1.0 - (uniq.len() as f64 / grams.len() as f64)
    }

    fn load_librispeech_0() -> AudioChunk {
        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/librispeech_0.wav");
        let mut reader = hound::WavReader::open(&fixture)
            .unwrap_or_else(|e| panic!("cannot open {fixture:?}: {e}"));
        let spec = reader.spec();
        assert_eq!(spec.channels, 1, "fixture must be mono");
        assert_eq!(spec.sample_rate, 16_000, "fixture must be 16 kHz");
        let samples: Vec<f32> = reader
            .samples::<i16>()
            .map(|s| s.map(|v| v as f32 / i16::MAX as f32))
            .collect::<Result<_, _>>()
            .expect("reading samples");
        let duration_ms = (samples.len() as u64 * 1000) / spec.sample_rate as u64;
        AudioChunk {
            samples,
            sample_rate: spec.sample_rate,
            start_ms: 0,
            end_ms: duration_ms,
        }
    }

    /// Same normalisation/edit-distance WER as `asr-runtime`'s gated tests, so
    /// results are comparable across both old and new backends.
    fn word_error_rate(reference: &str, hypothesis: &str) -> f64 {
        let normalise = |s: &str| -> Vec<String> {
            s.chars()
                .map(|c| {
                    if c.is_alphanumeric() || c.is_whitespace() || c == '\'' {
                        c.to_ascii_lowercase()
                    } else {
                        ' '
                    }
                })
                .collect::<String>()
                .split_whitespace()
                .map(|w| match w {
                    "mr" => "mister".to_string(),
                    "mrs" => "missus".to_string(),
                    _ => w.to_string(),
                })
                .collect()
        };
        let hyp = normalise(hypothesis);
        let ref_words = normalise(reference);
        if ref_words.is_empty() {
            return if hyp.is_empty() { 0.0 } else { 1.0 };
        }
        if hyp.is_empty() {
            return 1.0;
        }
        let n = ref_words.len();
        let m = hyp.len();
        let mut prev = (0..=m).collect::<Vec<usize>>();
        let mut curr = vec![0usize; m + 1];
        for i in 1..=n {
            curr[0] = i;
            for j in 1..=m {
                let cost = if ref_words[i - 1] == hyp[j - 1] { 0 } else { 1 };
                curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
            }
            std::mem::swap(&mut prev, &mut curr);
        }
        prev[m] as f64 / n as f64
    }

    const LIBRISPEECH_0_REFERENCE: &str =
        "MISTER QUILTER IS THE APOSTLE OF THE MIDDLE CLASSES AND WE ARE GLAD TO WELCOME HIS GOSPEL";

    fn gated_parakeet() -> Option<ParakeetBackend> {
        let model_path = std::env::var("MINUTIST_TC_PARAKEET_PATH").ok()?;
        Some(
            ParakeetBackend::new(ParakeetConfig::new(model_path))
                .expect("parakeet model load must succeed with a valid path"),
        )
    }

    fn gated_qwen() -> Option<QwenBackend> {
        let model_path = std::env::var("MINUTIST_TC_QWEN_PATH").ok()?;
        Some(
            QwenBackend::new(QwenConfig::new(model_path, "qwen3-asr-0.6b-q8_0"))
                .expect("qwen model load must succeed with a valid path"),
        )
    }

    /// (gated) Parakeet transcribes librispeech_0.wav within 5% WER, with
    /// non-empty, monotonically-increasing-start-time word timestamps, and a
    /// low `dup8` (repetition-defect regression guard).
    #[test]
    #[ignore = "requires MINUTIST_TC_PARAKEET_PATH"]
    fn parakeet_transcribes_librispeech_0() {
        let mut backend = match gated_parakeet() {
            Some(b) => b,
            None => return,
        };
        let chunk = load_librispeech_0();
        let segments = backend
            .transcribe_chunk(&chunk)
            .expect("transcription must succeed");

        assert_eq!(segments.len(), 1, "must return exactly one segment");
        let seg = &segments[0];
        // Unlike the old sherpa-onnx path (which always claimed the whole
        // chunk as one untrimmed segment), transcribe.cpp's own segmentation
        // trims leading silence within the buffer (verified directly: this
        // fixture's segment starts ~240ms in, not at 0); bound rather than
        // pin exactly.
        assert!(
            seg.start_ms >= chunk.start_ms && seg.start_ms < chunk.start_ms + 1_000,
            "segment start_ms {} should be within 1s of the chunk start {}",
            seg.start_ms,
            chunk.start_ms
        );
        assert!(seg.speaker_id.is_none());

        let wer = word_error_rate(LIBRISPEECH_0_REFERENCE, &seg.text);
        assert!(
            wer <= 0.05,
            "WER {:.2}% exceeds 5% threshold; transcript: {:?}",
            wer * 100.0,
            seg.text
        );

        assert!(
            !seg.words.is_empty(),
            "Parakeet must produce word timestamps"
        );
        let mut prev_start = 0u64;
        for (i, w) in seg.words.iter().enumerate() {
            assert!(
                w.start_ms >= prev_start,
                "word[{i}] start_ms {} is not monotonic (prev {prev_start})",
                w.start_ms
            );
            assert!(w.end_ms >= w.start_ms, "word[{i}] end_ms before start_ms");
            prev_start = w.start_ms;
        }

        let dup8_score = dup8(&seg.text);
        assert!(
            dup8_score < 0.05,
            "dup8 {dup8_score:.3} on a clean single-sentence clip indicates a decode regression"
        );
    }

    /// (gated) Qwen transcribes librispeech_0.wav within a looser WER bound
    /// (broad-language model, no timestamps expected) and a low `dup8`.
    #[test]
    #[ignore = "requires MINUTIST_TC_QWEN_PATH"]
    fn qwen_transcribes_librispeech_0() {
        let mut backend = match gated_qwen() {
            Some(b) => b,
            None => return,
        };
        let chunk = load_librispeech_0();
        let segments = backend
            .transcribe_chunk(&chunk)
            .expect("transcription must succeed");

        assert_eq!(segments.len(), 1, "must return exactly one segment");
        let seg = &segments[0];
        assert!(
            seg.words.is_empty(),
            "Qwen has no timestamps at any granularity"
        );

        let wer = word_error_rate(LIBRISPEECH_0_REFERENCE, &seg.text);
        assert!(
            wer <= 0.15,
            "WER {:.2}% exceeds 15% threshold; transcript: {:?}",
            wer * 100.0,
            seg.text
        );

        let dup8_score = dup8(&seg.text);
        assert!(
            dup8_score < 0.05,
            "dup8 {dup8_score:.3} on a clean single-sentence clip indicates a decode regression"
        );
    }
}
