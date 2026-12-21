//! `asr-transcribe-cpp`: Parakeet TDT v3 (legacy), Parakeet Ultra and
//! Qwen3-ASR via [`transcribe_cpp`], implementing [`minutist_common::AsrBackend`].
//!
//! Parakeet Ultra is the routed language partner for Cohere Transcribe 2
//! (see [`SpeechBackend`]). Parakeet TDT v3 and the Qwen3-ASR sizes are
//! legacy routes — installed models only, explicit or offline; nothing here
//! triggers a new download.
//!
//! # Session lifetime
//!
//! The backend loads its [`transcribe_cpp::Model`] once in `new` and holds one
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
//! # Output guard
//!
//! The degenerate-repetition output guard ([`is_degenerate_repetition`]) is
//! pure post-processing on the decoded text. `dup8` was measured low
//! (0.000-0.015) but non-zero across this investigation's conditions; the guard
//! is retained as a safety net against discontinuous/starved-audio decode loops,
//! not because Parakeet emits gibberish here.
//!
//! License: the Parakeet models are CC-BY-4.0.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use minutist_common::{
    AppError, AppResult, AsrBackend, AsrProvenance, AudioChunk, Segment, WordTimestamp,
};
pub use speech::{RoutingConfig, SpeechBackend, SpeechConfig};
pub use transcribe_cpp::Backend;
use transcribe_cpp::{Model, ModelOptions, RunOptions, Session, TimestampKind, Transcript};

mod routing;
mod speech;

/// The only sample rate every backend here accepts (the workspace standard;
/// `vad-chunker` never produces anything else). `transcribe_cpp::Session::run`
/// takes a raw pointer and length, no rate parameter, so a mismatch is
/// undetectable on the native side: it would silently decode at the wrong
/// speed and return plausible-looking, wrong output. Checked once, in
/// [`run_chunk`], for both backends.
const SAMPLE_RATE: u32 = 16_000;

// GGML Vulkan publishes its device before finishing initialisation. Concurrent
// model loads can observe an unset buffer interface or an invalid vk::Device.
// Hold this through model/session construction, not through inference.
static MODEL_LOAD_LOCK: Mutex<()> = Mutex::new(());

// ---------------------------------------------------------------------------
// Shared: model-file preflight (both backends load a single GGUF)
// ---------------------------------------------------------------------------

/// Reject a model file that is missing, not a regular file, or empty, before
/// handing it to `transcribe_cpp::Model::load_with`.
///
/// `transcribe_cpp`'s own errors (`ModelFileNotFound`, `ModelLoad`) already
/// cover a missing/corrupt file without a direct FFI boundary in this crate;
/// this preflight attaches the manifest `model_id` to the generic error,
/// matching this workspace's `AppError::ModelLoad` shape.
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
/// crate's `AppError` shape.
///
/// - `InputTooLong`/`InvalidArgument`/`Nul`: caller-actionable, `InvalidInput`.
/// - `Aborted`: `Cancelled`. Its partial transcript (unlike `OutputTruncated`'s
///   in [`run_chunk`]) is discarded here; today that's a no-op, because
///   nothing in this crate installs a `CancelToken`, so `Aborted` cannot
///   occur. The moment cancellation is wired (a later phase), decide whether
///   to surface the partial the same way `OutputTruncated` does.
/// - `VersionMismatch`/`BadStructSize`: a build/header skew, not a per-call
///   failure; every subsequent call on this backend will fail identically.
///   `Internal`, not `Inference`, so callers don't treat it as transient.
/// - `Busy`: an invariant violation, not an operational error: this crate
///   never shares a `Session` across threads or holds a stream open across
///   calls, so the C library's "one compute in flight per model" rule should
///   never be contended. `Internal` if it somehow is.
/// - Everything else (`Unsupported`, `Backend`, `OutOfMemory`, `ModelLoad`,
///   `ModelFileNotFound`, `NotImplemented`, `Other`, and any future
///   `#[non_exhaustive]` addition): `Inference`, this backend's generic
///   per-call failure.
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
        E::VersionMismatch(context) => AppError::Internal { context },
        E::BadStructSize(context) => AppError::Internal { context },
        E::Busy(context) => AppError::Internal { context },
        other => AppError::Inference {
            backend: backend.into(),
            context: other.to_string(),
        },
    }
}

/// Group `transcribe_cpp::Segment` rows (plus their `Word` children, matched
/// by `seg_index`) into `common::Segment`s, converting chunk-relative
/// millisecond offsets to recording-clock absolute ones. Applies the
/// degenerate-repetition guard at both the whole-transcript level and to each
/// segment's text independently.
///
/// The whole-transcript check matters because `asr-parakeet` (this guard's
/// origin) always emitted one segment per chunk, so a chunk-wide check WAS a
/// per-segment check there. transcribe.cpp does its own segmentation:
/// starved/discontinuous audio can decode as several short segments, each
/// individually under `REPEAT_MIN_WORDS`/`PHRASE_MIN_WORDS`, that are
/// collectively a repetition runaway. Checking `transcript.text` first
/// catches that shape; the per-segment check below still catches a runaway
/// concentrated in one long segment of a multi-segment transcript.
///
/// `transcribe_cpp` always returns at least one segment spanning the whole
/// input when any text was decoded (verified directly for both families: a
/// timestamp-less Qwen run still returns one segment covering the full chunk;
/// a `Word`-timestamped Parakeet run returns one segment with its words
/// attached); no separate empty-segments fallback is needed.
fn map_transcript(
    engine: &str,
    chunk: &AudioChunk,
    transcript: &Transcript,
    provenance: &AsrProvenance,
    detect_language: bool,
) -> Vec<Segment> {
    let asr = AsrProvenance {
        detected_language: if detect_language {
            transcript.language.clone()
        } else {
            None
        },
        ..provenance.clone()
    };
    // `ms.max(0)` also maps an absent/untimed row (the crate documents `0` as
    // "no timing provided" for speaker segments) to `chunk.start_ms`, making
    // it indistinguishable from a real zero-offset timestamp. Parakeet always
    // times its words when `TimestampKind::Word` is requested (this crate's
    // only caller of this path), so that ambiguity does not arise in practice.
    let abs = |ms: i64| chunk.start_ms.saturating_add(ms.max(0) as u64);

    if is_degenerate_repetition(transcript.text.trim()) {
        tracing::warn!(
            target: "asr-transcribe-cpp",
            engine,
            start_ms = chunk.start_ms,
            end_ms = chunk.end_ms,
            text_chars = transcript.text.chars().count(),
            "dropping degenerate (repetition-runaway) ASR output (whole transcript); likely starved/discontinuous audio"
        );
        return Vec::new();
    }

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
                "dropping degenerate (repetition-runaway) ASR output (segment); likely starved/discontinuous audio"
            );
            continue;
        }

        let words: Vec<WordTimestamp> = transcript
            .words
            .iter()
            .filter(|w| w.seg_index as usize == idx)
            // Untimed rows (both offsets 0) keep their text in the segment but
            // get no word timestamp, rather than a false chunk-start offset.
            .filter(|w| w.t0_ms > 0 || w.t1_ms > 0)
            .map(|w| {
                let start_ms = abs(w.t0_ms);
                WordTimestamp {
                    start_ms,
                    end_ms: abs(w.t1_ms).max(start_ms),
                    text: w.text.clone(),
                }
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
            asr: Some(asr.clone()),
        });
    }
    out
}

/// Interpret the outcome of `Session::run` into the transcript to map, or
/// `None` when nothing usable was produced. Pure and unit-testable without a
/// model: takes the `Result` `run` would have returned rather than a live
/// `Session`, so the `OutputTruncated`-vs-partial-transcript logic (easy to
/// get wrong, previously untested) has a seam to test through.
///
/// `OutputTruncated` is not treated as a hard failure: the C API guarantees a
/// partial transcript on this path (`Error::partial`), and a chunk that hit
/// the generation budget still carries real transcribed content worth
/// keeping; dropping it entirely would lose more than emitting it does.
fn transcript_from_result(
    engine: &str,
    chunk: &AudioChunk,
    result: Result<Transcript, transcribe_cpp::Error>,
) -> AppResult<Option<Transcript>> {
    match result {
        Ok(t) => Ok(Some(t)),
        Err(transcribe_cpp::Error::OutputTruncated { partial, .. }) => {
            tracing::warn!(
                target: "asr-transcribe-cpp",
                engine,
                start_ms = chunk.start_ms,
                end_ms = chunk.end_ms,
                "decode hit the generation budget before end-of-stream; using the partial transcript"
            );
            Ok(partial.map(|t| *t))
        }
        Err(e) => Err(map_run_error(engine, e)),
    }
}

/// Reject a chunk whose sample rate isn't what every backend here expects.
/// `Session::run` takes only a pointer and a length, no rate parameter, so a
/// mismatch is undetectable on the native side: it would silently decode at
/// the wrong speed and return plausible-looking, wrong output instead of an
/// error. Pure and unit-testable without a session/model.
fn check_sample_rate(engine: &str, chunk: &AudioChunk) -> AppResult<()> {
    if chunk.sample_rate != SAMPLE_RATE {
        return Err(AppError::InvalidInput {
            context: format!(
                "{engine} requires {SAMPLE_RATE} Hz mono, got {} Hz",
                chunk.sample_rate
            ),
        });
    }
    Ok(())
}

/// The user's language choice for provenance: the raw string as entered, or
/// `None` when absent, empty, or automatic.
fn user_choice(raw: Option<&str>) -> Option<String> {
    raw.map(str::trim)
        .filter(|l| minutist_common::asr_language_code(l).is_some())
        .map(str::to_owned)
}

/// Load one GGUF and open a session on it. Shared by every backend here.
fn load_session(
    label: &str,
    model_path: &Path,
    model_id: &str,
    backend: Backend,
    n_threads: i32,
) -> AppResult<Session> {
    require_model_file(model_path, model_id)?;
    let _load_guard = MODEL_LOAD_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    let model = Model::load_with(
        model_path,
        &ModelOptions {
            backend,
            device: None,
            ..Default::default()
        },
    )
    .map_err(|e| map_load_error(model_id, e))?;

    tracing::info!(
        target: "asr-transcribe-cpp",
        model = %model_path.display(),
        backend = %model.backend(),
        "{}",
        label
    );

    model
        .session_with(&transcribe_cpp::SessionOptions {
            n_threads,
            ..Default::default()
        })
        .map_err(|e| map_load_error(model_id, e))
}

/// Run one decode and map the result, logging length (never text: the
/// crash-capture ring buffer lifts log lines into a user-facing diagnostic
/// report, see `architecture/cross-cutting.md` "Crash capture").
///
/// No check against `Capabilities::max_audio_ms`/`SessionLimits::
/// effective_max_audio_ms` here: an over-long chunk surfaces as
/// `Error::InputTooLong`, mapped to `AppError::InvalidInput` below, rather
/// than being split or truncated. This relies on `vad-chunker` bounding
/// chunk length upstream; if a caller ever feeds unbounded audio directly,
/// it will lose that chunk instead of getting a partial transcript.
fn run_chunk(
    engine: &str,
    session: &mut Session,
    chunk: &AudioChunk,
    options: &RunOptions,
    provenance: &AsrProvenance,
    detect_language: bool,
) -> AppResult<Vec<Segment>> {
    check_sample_rate(engine, chunk)?;

    let transcript =
        match transcript_from_result(engine, chunk, session.run(&chunk.samples, options))? {
            Some(t) => t,
            None => return Ok(vec![]),
        };

    let segments = map_transcript(engine, chunk, &transcript, provenance, detect_language);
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
// Model backends
// ---------------------------------------------------------------------------

fn parakeet_model_id() -> &'static str {
    &minutist_common::model_for_purpose(minutist_common::ModelPurpose::ParakeetTdtV3)
        .id
        .0
}

/// Manifest id of the Parakeet Ultra catalogue entry (`parakeet-ultra-q8_0`).
fn parakeet_ultra_model_id() -> &'static str {
    &minutist_common::model_for_purpose(minutist_common::ModelPurpose::ParakeetUltra)
        .id
        .0
}

/// Construction inputs for [`ParakeetBackend`].
#[derive(Debug, Clone)]
pub struct ParakeetConfig {
    /// Resolved weights path from the model catalogue.
    pub model_path: PathBuf,
    /// Which compute backend to request. Per Q3 (see
    /// `ROADMAP_asr-transcribe-cpp-migration.md`), the caller passes
    /// [`Backend::Auto`] whenever a GPU probe found one, unconditionally and
    /// independent of the Qwen GPU-tier budget: Parakeet's footprint is too
    /// small to need the tiered gating built for the larger Qwen models.
    pub backend: Backend,
    /// CPU threads for ops that run on CPU; 0 = library default.
    pub n_threads: i32,
    /// Source language the user chose, recorded in provenance only. Parakeet
    /// takes no language hint, so this never changes decoding.
    pub user_language: Option<String>,
}

impl ParakeetConfig {
    /// Derives `n_threads` from the host CPU core count, capped at 6, rather
    /// than defaulting to `0` (library default, effectively "all cores").
    /// Ported from the old `asr-parakeet` crate's `ParakeetConfig::new`: a
    /// fixed 4 left the 0.6B model riding the real-time edge on the target
    /// APU, and the cap leaves cores for VAD, diarization, the UI, and the
    /// OS. The rationale is model-and-host-specific, not tied to the old
    /// sherpa-onnx runtime, so it survives the swap to transcribe.cpp.
    pub fn new(model_path: impl Into<PathBuf>) -> Self {
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 6) as i32;
        Self {
            model_path: model_path.into(),
            backend: Backend::Auto,
            n_threads,
            user_language: None,
        }
    }
}

/// Parakeet TDT backend: v3 (legacy) or Ultra (`new_ultra`). Loads the model
/// and opens one session once.
pub struct ParakeetBackend {
    session: Session,
    provenance: AsrProvenance,
}

impl ParakeetBackend {
    pub fn new(config: ParakeetConfig) -> AppResult<Self> {
        Self::with_model_id(config, parakeet_model_id(), "parakeet model loaded")
    }

    /// Parakeet Ultra route: the same decode path as v3 — native word
    /// timestamps and no recogniser language hint (Ultra fails with status 10
    /// on any hint, even "auto") — against the `parakeet_ultra` catalogue
    /// model instead of v3.
    pub fn new_ultra(config: ParakeetConfig) -> AppResult<Self> {
        Self::with_model_id(
            config,
            parakeet_ultra_model_id(),
            "Parakeet Ultra model loaded",
        )
    }

    fn with_model_id(
        config: ParakeetConfig,
        model_id: &'static str,
        label: &'static str,
    ) -> AppResult<Self> {
        let session = load_session(
            label,
            &config.model_path,
            model_id,
            config.backend,
            config.n_threads,
        )?;
        let provenance = AsrProvenance {
            model_id: model_id.to_owned(),
            user_language: user_choice(config.user_language.as_deref()),
            routing_language: None,
            requested_language: None,
            detected_language: None,
        };
        Ok(Self {
            session,
            provenance,
        })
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
        // Parakeet takes no language hint, so its language is always detected.
        run_chunk(
            &self.provenance.model_id,
            &mut self.session,
            chunk,
            &options,
            &self.provenance,
            true,
        )
    }
}

/// Construction inputs for [`QwenBackend`].
#[derive(Debug, Clone)]
pub struct QwenConfig {
    /// Path to the transcribe.cpp-compatible Qwen3-ASR GGUF.
    pub model_path: PathBuf,
    /// Manifest id, used in model-load errors and runtime telemetry.
    pub model_id: String,
    /// Which compute backend to request.
    pub backend: Backend,
    /// CPU threads for operations that stay on CPU; 0 = library default.
    pub n_threads: i32,
    /// Source language name or code; empty / "auto" keeps language detection.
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

/// Qwen3-ASR backend for the broad-language ASR tiers. It loads one model and
/// holds one `transcribe_cpp` session for its lifetime.
pub struct QwenBackend {
    session: Session,
    run_options: RunOptions,
    provenance: AsrProvenance,
    detect_language: bool,
}

impl QwenBackend {
    pub fn new(config: QwenConfig) -> AppResult<Self> {
        let session = load_session(
            "Qwen ASR model loaded",
            &config.model_path,
            &config.model_id,
            config.backend,
            config.n_threads,
        )?;

        let run_options = RunOptions {
            language: config
                .language
                .as_deref()
                .and_then(minutist_common::asr_language_code)
                .map(str::to_owned),
            timestamps: TimestampKind::None,
            ..Default::default()
        };
        let provenance = AsrProvenance {
            model_id: config.model_id,
            user_language: user_choice(config.language.as_deref()),
            routing_language: None,
            requested_language: run_options.language.clone(),
            detected_language: None,
        };
        let detect_language = run_options.language.is_none();
        Ok(Self {
            session,
            run_options,
            provenance,
            detect_language,
        })
    }
}

impl AsrBackend for QwenBackend {
    fn transcribe_chunk(&mut self, chunk: &AudioChunk) -> AppResult<Vec<Segment>> {
        if chunk.samples.is_empty() {
            return Ok(vec![]);
        }

        run_chunk(
            &self.provenance.model_id,
            &mut self.session,
            chunk,
            &self.run_options,
            &self.provenance,
            self.detect_language,
        )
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

    fn prov() -> AsrProvenance {
        AsrProvenance {
            model_id: "test-model".into(),
            user_language: None,
            routing_language: None,
            requested_language: None,
            detected_language: None,
        }
    }

    #[test]
    fn stamps_provenance_on_every_segment_with_detected_language() {
        let transcript = Transcript {
            text: "one two".into(),
            raw_text: "one two".into(),
            language: Some("de".into()),
            timestamp_kind: TimestampKind::Word,
            segments: vec![ts_seg(0, 1_000, "one", 0), ts_seg(1_000, 2_000, "two", 1)],
            speaker_segments: vec![],
            words: vec![ts_word(0, 1_000, 0, "one"), ts_word(1_000, 2_000, 1, "two")],
            tokens: vec![],
            timings: Timings::default(),
        };
        let out = map_transcript("test", &chunk(0, 2_000), &transcript, &prov(), true);
        assert_eq!(out.len(), 2);
        for seg in &out {
            let asr = seg.asr.as_ref().expect("every segment carries provenance");
            assert_eq!(asr.model_id, "test-model");
            assert_eq!(asr.detected_language.as_deref(), Some("de"));
        }
    }

    #[test]
    fn detected_language_is_withheld_when_detection_was_not_requested() {
        let transcript = Transcript {
            text: "hello".into(),
            raw_text: "hello".into(),
            language: Some("en".into()),
            timestamp_kind: TimestampKind::Word,
            segments: vec![ts_seg(0, 1_000, "hello", 0)],
            speaker_segments: vec![],
            words: vec![ts_word(0, 1_000, 0, "hello")],
            tokens: vec![],
            timings: Timings::default(),
        };
        let out = map_transcript("test", &chunk(0, 1_000), &transcript, &prov(), false);
        assert_eq!(out[0].asr.as_ref().unwrap().detected_language, None);
    }

    #[test]
    fn untimed_words_keep_their_text_without_a_word_timestamp() {
        let transcript = Transcript {
            text: "hello world".into(),
            raw_text: "hello world".into(),
            language: None,
            timestamp_kind: TimestampKind::Word,
            segments: vec![ts_seg(0, 1_000, "hello world", 0)],
            speaker_segments: vec![],
            words: vec![ts_word(0, 0, 0, "hello"), ts_word(0, 1_000, 0, "world")],
            tokens: vec![],
            timings: Timings::default(),
        };
        let out = map_transcript("test", &chunk(5_000, 6_000), &transcript, &prov(), true);
        assert_eq!(out[0].text, "hello world");
        assert_eq!(out[0].words.len(), 1);
        assert_eq!(out[0].words[0].text, "world");
        assert_eq!(out[0].words[0].start_ms, 5_000);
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
        let out = map_transcript("test", &chunk(10_000, 11_000), &transcript, &prov(), true);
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
        let out = map_transcript("test", &chunk(0, 5_000), &transcript, &prov(), true);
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
        let out = map_transcript("test", &chunk(0, 1_000), &transcript, &prov(), true);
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
        let out = map_transcript("test", &chunk(0, 1_000), &transcript, &prov(), true);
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
        assert!(map_transcript("test", &chunk(0, 1_000), &transcript, &prov(), true).is_empty());
    }

    #[test]
    fn degenerate_repetition_split_across_short_segments_is_dropped() {
        // Each individual segment is under REPEAT_MIN_WORDS (5) so a
        // per-segment-only check would miss this; the whole-transcript check
        // added after the review catches it. Regression test for the finding
        // that a per-segment-only guard silently stops firing once
        // transcribe.cpp's own segmentation splits a runaway into short
        // pieces.
        let repeated = "the the the the the the the the the the";
        let transcript = Transcript {
            text: repeated.into(),
            raw_text: repeated.into(),
            language: None,
            timestamp_kind: TimestampKind::None,
            segments: vec![
                ts_seg(0, 250, "the the", 0),
                ts_seg(250, 500, "the the", 0),
                ts_seg(500, 750, "the the", 0),
                ts_seg(750, 1_000, "the the the the", 0),
            ],
            speaker_segments: vec![],
            words: vec![],
            tokens: vec![],
            timings: Timings::default(),
        };
        assert!(map_transcript("test", &chunk(0, 1_000), &transcript, &prov(), true).is_empty());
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
    fn map_run_error_maps_version_mismatch_and_bad_struct_size_to_internal() {
        // Permanent build/header faults, not per-call ones: Internal, not
        // Inference, so a caller doesn't treat them as transient/retryable.
        match map_run_error(
            "test",
            transcribe_cpp::Error::VersionMismatch("skew".into()),
        ) {
            AppError::Internal { .. } => {}
            other => panic!("expected Internal, got {other:?}"),
        }
        match map_run_error("test", transcribe_cpp::Error::BadStructSize("abi".into())) {
            AppError::Internal { .. } => {}
            other => panic!("expected Internal, got {other:?}"),
        }
    }

    #[test]
    fn map_run_error_maps_busy_to_internal() {
        // An invariant violation given this crate's single-session-per-thread
        // usage, not an operational error to retry.
        match map_run_error("test", transcribe_cpp::Error::Busy("contended".into())) {
            AppError::Internal { .. } => {}
            other => panic!("expected Internal, got {other:?}"),
        }
    }

    #[test]
    fn transcript_from_result_passes_through_ok() {
        let transcript = Transcript {
            text: "hi".into(),
            ..Default::default()
        };
        let out = transcript_from_result("test", &chunk(0, 1_000), Ok(transcript.clone()))
            .expect("must succeed");
        assert_eq!(out, Some(transcript));
    }

    #[test]
    fn transcript_from_result_uses_the_partial_transcript_on_output_truncated() {
        let partial = Transcript {
            text: "partial".into(),
            ..Default::default()
        };
        let err = transcribe_cpp::Error::OutputTruncated {
            message: "budget exceeded".into(),
            partial: Some(Box::new(partial.clone())),
        };
        let out =
            transcript_from_result("test", &chunk(0, 1_000), Err(err)).expect("must not error");
        assert_eq!(out, Some(partial));
    }

    #[test]
    fn transcript_from_result_returns_none_when_output_truncated_has_no_partial() {
        // Defensive: the C API always attaches a partial on this path
        // (verified against session.rs), but this crate must not panic if a
        // future version ever omits it.
        let err = transcribe_cpp::Error::OutputTruncated {
            message: "budget exceeded".into(),
            partial: None,
        };
        let out =
            transcript_from_result("test", &chunk(0, 1_000), Err(err)).expect("must not error");
        assert_eq!(out, None);
    }

    #[test]
    fn transcript_from_result_maps_other_errors() {
        let err = transcribe_cpp::Error::InputTooLong("too long".into());
        match transcript_from_result("test", &chunk(0, 1_000), Err(err)) {
            Err(AppError::InvalidInput { .. }) => {}
            other => panic!("expected Err(InvalidInput), got {other:?}"),
        }
    }

    #[test]
    fn check_sample_rate_rejects_wrong_rate() {
        let bad_chunk = chunk(0, 100);
        let bad_chunk = AudioChunk {
            sample_rate: 48_000,
            ..bad_chunk
        };
        match check_sample_rate("test-engine", &bad_chunk) {
            Err(AppError::InvalidInput { context }) => {
                assert!(context.contains("test-engine"));
                assert!(context.contains("48000"));
            }
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }

    #[test]
    fn check_sample_rate_accepts_16khz() {
        assert!(check_sample_rate("test-engine", &chunk(0, 100)).is_ok());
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
    //   MINUTIST_TC_ULTRA_PATH=/path/to/parakeet-ultra-Q8_0.gguf \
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

    /// Same normalisation/edit-distance WER used by both ASR backends' gated
    /// tests, so their model regressions are comparable.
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
        Some({
            let mut config = QwenConfig::new(model_path, "qwen-fixture");
            config.language = Some("English".into());
            QwenBackend::new(config).expect("Qwen model must load from MINUTIST_TC_QWEN_PATH")
        })
    }

    fn gated_parakeet_ultra() -> Option<ParakeetBackend> {
        let model_path = std::env::var("MINUTIST_TC_ULTRA_PATH").ok()?;
        Some(
            ParakeetBackend::new_ultra(ParakeetConfig::new(model_path))
                .expect("Ultra model load must succeed with a valid path"),
        )
    }

    #[test]
    #[ignore = "requires MINUTIST_TC_PARAKEET_PATH"]
    fn concurrent_parakeet_loads_transcribe_independently() {
        let Ok(model_path) = std::env::var("MINUTIST_TC_PARAKEET_PATH") else {
            return;
        };
        let barrier = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..2)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        let mut backend = ParakeetBackend::new(ParakeetConfig::new(&model_path))
                            .expect("concurrent Parakeet load");
                        let segments = backend
                            .transcribe_chunk(&load_librispeech_0())
                            .expect("independent Vulkan session inference");
                        let text = segments
                            .iter()
                            .map(|segment| segment.text.as_str())
                            .collect::<Vec<_>>()
                            .join(" ");
                        assert!(word_error_rate(LIBRISPEECH_0_REFERENCE, &text) <= 0.05);
                    })
                })
                .collect();
            for handle in handles {
                handle.join().expect("concurrent transcription worker");
            }
        });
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

        assert!(!segments.is_empty(), "must return at least one segment");
        // Not asserting segments.len() == 1: transcribe.cpp does its own
        // segmentation (see the module docs), so a future segmenter change
        // splitting this clip should not fail a test that isn't about
        // segmentation. Concatenate across segments for the content checks.
        //
        // Unlike the old sherpa-onnx path (which always claimed the whole
        // chunk as one untrimmed segment), transcribe.cpp's own segmentation
        // trims leading silence within the buffer (verified directly: this
        // fixture's first segment starts ~240ms in, not at 0); bound the
        // upper end only. A lower bound of `chunk.start_ms` is tautological
        // given how `map_transcript` computes absolute offsets.
        assert!(
            segments[0].start_ms < chunk.start_ms + 1_000,
            "first segment start_ms {} should be within 1s of the chunk start {}",
            segments[0].start_ms,
            chunk.start_ms
        );
        assert!(segments.iter().all(|s| s.speaker_id.is_none()));

        let text = segments
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let wer = word_error_rate(LIBRISPEECH_0_REFERENCE, &text);
        assert!(
            wer <= 0.05,
            "WER {:.2}% exceeds 5% threshold; transcript: {text:?}",
            wer * 100.0
        );

        let words: Vec<&WordTimestamp> = segments.iter().flat_map(|s| &s.words).collect();
        assert!(!words.is_empty(), "Parakeet must produce word timestamps");
        let mut prev_start = 0u64;
        for (i, w) in words.iter().enumerate() {
            assert!(
                w.start_ms >= prev_start,
                "word[{i}] start_ms {} is not monotonic (prev {prev_start})",
                w.start_ms
            );
            assert!(w.end_ms >= w.start_ms, "word[{i}] end_ms before start_ms");
            prev_start = w.start_ms;
        }

        let dup8_score = dup8(&text);
        assert!(
            dup8_score < 0.05,
            "dup8 {dup8_score:.3} on a clean single-sentence clip indicates a decode regression"
        );
    }

    /// (gated) Parakeet Ultra transcribes the standard fixture with native
    /// word timestamps, monotonic starts and no decode repetition runaway.
    /// Ultra never receives a recogniser language hint (status 10 on any
    /// hint, even "auto"), so this also proves the no-hint decode path.
    #[test]
    #[ignore = "requires MINUTIST_TC_ULTRA_PATH"]
    fn parakeet_ultra_transcribes_librispeech_0() {
        let mut backend = match gated_parakeet_ultra() {
            Some(b) => b,
            None => return,
        };
        let chunk = load_librispeech_0();
        let segments = backend
            .transcribe_chunk(&chunk)
            .expect("transcription must succeed");
        assert!(!segments.is_empty(), "must return at least one segment");
        assert!(segments.iter().all(|s| s.speaker_id.is_none()));

        let text = segments
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let wer = word_error_rate(LIBRISPEECH_0_REFERENCE, &text);
        assert!(
            wer <= 0.10,
            "WER {:.2}% exceeds 10% threshold; transcript: {text:?}",
            wer * 100.0
        );

        let words: Vec<&WordTimestamp> = segments.iter().flat_map(|s| &s.words).collect();
        assert!(
            !words.is_empty(),
            "Ultra must produce native word timestamps"
        );
        let mut prev_start = 0u64;
        for (i, w) in words.iter().enumerate() {
            assert!(
                w.start_ms >= prev_start,
                "word[{i}] start_ms {} is not monotonic (prev {prev_start})",
                w.start_ms
            );
            assert!(w.end_ms >= w.start_ms, "word[{i}] end_ms before start_ms");
            prev_start = w.start_ms;
        }

        let dup8_score = dup8(&text);
        assert!(
            dup8_score < 0.05,
            "dup8 {dup8_score:.3} on a clean single-sentence clip indicates a decode regression"
        );
    }

    /// (gated) the transcribe.cpp Qwen conversion transcribes the standard
    /// fixture without word timestamps or a decode repetition runaway.
    #[test]
    #[ignore = "requires MINUTIST_TC_QWEN_PATH"]
    fn qwen_transcribes_librispeech_0() {
        let mut backend = match gated_qwen() {
            Some(backend) => backend,
            None => return,
        };
        let segments = backend
            .transcribe_chunk(&load_librispeech_0())
            .expect("Qwen transcription must succeed");
        assert!(!segments.is_empty(), "Qwen must emit a transcript");
        assert!(
            segments.iter().all(|segment| segment.words.is_empty()),
            "Qwen does not emit word timestamps"
        );

        let text = segments
            .iter()
            .map(|segment| segment.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        assert!(
            word_error_rate(LIBRISPEECH_0_REFERENCE, &text) <= 0.15,
            "Qwen WER exceeds 15%: {text:?}"
        );
        assert!(
            dup8(&text) < 0.05,
            "Qwen repetition score is too high: {text:?}"
        );
    }
}
