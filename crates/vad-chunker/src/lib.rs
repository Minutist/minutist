//! VAD-based audio chunker for minutist.
//!
//! Wraps the Silero VAD v4 model (via `vad-rs`) with an onset/hangover
//! smoother and a partial-frame accumulator, turning the raw 16 kHz mono f32
//! sample stream from `audio-capture` into speech segments.
//! [`VadChunker::process_samples`] accepts samples as they arrive and returns
//! [`VadEvent::SegmentStart`]/[`VadEvent::SegmentEnd`] as speech boundaries
//! are detected; [`VadChunker::flush_end_of_stream`] closes any segment still
//! open at end-of-stream. A `SegmentEnd` carries `{start_ms, end_ms,
//! samples}` for the whole segment — pre-roll included, hangover silence
//! trimmed.
//!
//! # Framing
//!
//! Silero v4 requires exactly 480-sample (30 ms @ 16 kHz) frames and panics
//! on any other size. `process_samples` accumulates a partial-frame
//! remainder across calls and only ever feeds the VAD complete frames.
//!
//! # Smoothing and chunking strategy
//!
//! Defaults ([`VadConfig::default`]): threshold 0.5, onset 3 frames (90 ms),
//! hangover 24 frames (720 ms), prefill 5 frames (150 ms pre-roll). A segment
//! is force-split past `max_segment_ms` (default 10 s), continuing the
//! speech seamlessly in a fresh segment — this bounds the audio handed
//! downstream, since Qwen3-ASR's mtmd path hallucinates and loops on
//! over-long input, and keeps live transcription flowing during a long
//! monologue.
//!
//! # Timeline discontinuities and `reset`
//!
//! `process_samples` re-anchors its frame clock to the caller-supplied
//! `start_ms` on every call. A gap between where the internal clock expected
//! the next sample and where the caller says it actually starts discards the
//! stale partial-frame buffer and pre-roll ring, so a post-gap region starts
//! cleanly on the caller's timeline instead of the chunker anchoring the next
//! segment to pre-gap timestamps.
//!
//! [`VadChunker::reset`] goes further: it restores the chunker to its
//! just-opened state (Silero RNN hidden state, smoother, partial-frame
//! buffer, pre-roll ring, frame clock, any in-progress segment) without
//! reloading the model. It is used at a hard region boundary where the next
//! audio is independent rather than a continuation — the orchestrator's
//! offline re-transcribe calls it at each detected recording pause, so a
//! post-pause utterance onsets afresh instead of merging with the pre-pause
//! one across the skipped silence.
//!
//! # Model provenance
//!
//! The Silero ONNX file is vendored under `resources/silero/` rather than
//! managed by `model-registry` (see `architecture/cross-cutting.md` — "Model
//! lifecycle"). The bundled path is resolved at build time via
//! `option_env!("MINUTIST_SILERO_PATH")`, falling back to
//! `{CARGO_MANIFEST_DIR}/../../resources/silero/silero_vad_v4.onnx`.
//!
//! # Design constraints (from `architecture/cross-cutting.md`)
//!
//! - No `anyhow` in public signatures; per-crate `Error` with `From` into
//!   `AppError` at the boundary.
//! - No `println!` / `eprintln!`; `tracing` with target `"vad-chunker"`.

use std::collections::VecDeque;
use std::path::Path;

use minutist_common::{AppError, AppResult};
use vad_rs::Vad;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Sample rate expected by the Silero v4 model and mandated by the workspace.
const SAMPLE_RATE: usize = 16_000;

/// 30 ms frame size at 16 kHz. Silero v4 requires exactly this.
const FRAME_SAMPLES: usize = 480;

/// Frame duration in milliseconds.
const FRAME_MS: u64 = 30;

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Per-crate error enum for `vad-chunker`.
///
/// `From<Error>` into `AppError` converts at the crate boundary so callers
/// only ever see `AppError`. `vad-rs` uses `eyre` internally; we convert to
/// `String` at the boundary to avoid pulling `eyre` into our public surface.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("failed to load Silero VAD model from {path}: {context}")]
    ModelLoad { path: String, context: String },

    #[error("VAD inference failed: {context}")]
    Inference { context: String },
}

impl From<Error> for AppError {
    fn from(e: Error) -> Self {
        match e {
            Error::ModelLoad { path, context } => AppError::ModelLoad {
                model_id: path,
                context,
            },
            Error::Inference { context } => AppError::Inference {
                backend: "silero-vad".to_string(),
                context,
            },
        }
    }
}

/// Reject a model path that is missing, not a regular file, or empty, before
/// it is handed to `Vad::new`'s onnxruntime FFI call.
///
/// onnxruntime throws a C++ exception across the FFI boundary when handed a
/// nonexistent or truncated model file; `std::panic::catch_unwind` cannot
/// catch a foreign exception, so once that call is made there is no way to
/// recover — the only viable defence is refusing the call up front. Silero is
/// a bundled Tauri resource rather than a `model-registry` download (see
/// `architecture/cross-cutting.md` — "Model lifecycle" — "Exception: Silero
/// VAD"), so this guards against a corrupted or missing install rather than
/// an in-progress download.
fn require_model_file(path: &Path) -> Result<(), Error> {
    let meta = std::fs::metadata(path).map_err(|e| Error::ModelLoad {
        path: path.display().to_string(),
        context: format!("model file missing or unreadable: {e}"),
    })?;
    if !meta.is_file() {
        return Err(Error::ModelLoad {
            path: path.display().to_string(),
            context: "model path is not a regular file".to_string(),
        });
    }
    if meta.len() == 0 {
        return Err(Error::ModelLoad {
            path: path.display().to_string(),
            context: "model file is empty (incomplete or corrupt install?)".to_string(),
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Public configuration
// ---------------------------------------------------------------------------

/// Configuration for the VAD smoother.
#[derive(Debug, Clone)]
pub struct VadConfig {
    /// Per-frame raw probability threshold for classifying a frame as voiced.
    /// Default: 0.5.
    pub threshold: f32,
    /// Number of consecutive voiced frames required before declaring speech
    /// onset. Default: 3 (= 90 ms at 30 ms/frame).
    pub onset_frames: usize,
    /// Number of consecutive silent frames that must elapse after the last
    /// voiced frame before the segment is closed. Default: 24 (= 720 ms).
    pub hangover_frames: usize,
    /// Frames of audio captured before the official segment start (pre-roll).
    /// Default: 5 (= 150 ms).
    pub prefill_frames: usize,
    /// Maximum duration (ms) of a single speech segment before it is
    /// force-split, continuing the speech seamlessly in a fresh segment.
    /// Bounds the audio handed to the ASR: Qwen3-ASR mtmd hallucinates and
    /// loops on over-long input, and a cap also keeps live transcription
    /// flowing during a long monologue. Default: 10_000 (= 10 s).
    pub max_segment_ms: u64,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            onset_frames: 3,
            hangover_frames: 24,
            prefill_frames: 5,
            max_segment_ms: 10_000,
        }
    }
}

// ---------------------------------------------------------------------------
// Public events
// ---------------------------------------------------------------------------

/// Events emitted by [`VadChunker::process_samples`] and
/// [`VadChunker::flush_end_of_stream`].
#[derive(Debug)]
pub enum VadEvent {
    /// A new speech segment has begun.
    SegmentStart {
        /// Recording-clock offset (ms) of the first sample in this segment
        /// (including pre-roll).
        start_ms: u64,
    },
    /// A speech segment has ended.
    SegmentEnd {
        /// Recording-clock offset (ms) of the first sample in this segment.
        start_ms: u64,
        /// Recording-clock offset (ms) one past the last voiced frame.
        end_ms: u64,
        /// 16 kHz mono f32 samples for the entire segment (including pre-roll
        /// and up to the last voiced frame, hangover silence trimmed).
        samples: Vec<f32>,
        /// True when the segment ended at `max_segment_ms` rather than at a
        /// genuine end of speech, so the next segment starts at exactly
        /// `end_ms` with no gap and the speech runs across the boundary.
        ///
        /// A consumer that batches segments must not treat such a boundary as a
        /// safe place to cut: a word spanning it is handed to the ASR as two
        /// acoustic halves and is deleted at roughly twice the base rate
        /// (issue 0074).
        continues: bool,
    },
}

// ---------------------------------------------------------------------------
// Internal state
// ---------------------------------------------------------------------------

/// State of an in-progress speech segment.
struct InProgressSegment {
    start_ms: u64,
    samples: Vec<f32>,
    /// End of the last frame classified as voiced (used to trim hangover
    /// silence when closing the segment).
    last_voice_end_ms: u64,
}

/// The smoother state machine — tracks onset and hangover counters.
struct VadSmoother {
    threshold: f32,
    onset_frames: usize,
    hangover_frames: usize,
    /// Consecutive voiced frames seen while outside speech.
    onset_counter: usize,
    /// Remaining hangover frames before the segment closes.
    hangover_counter: usize,
    in_speech: bool,
}

impl VadSmoother {
    fn new(threshold: f32, onset_frames: usize, hangover_frames: usize) -> Self {
        Self {
            threshold,
            onset_frames,
            hangover_frames,
            onset_counter: 0,
            hangover_counter: 0,
            in_speech: false,
        }
    }

    /// Reset the onset/hangover/in-speech state to the just-constructed
    /// condition, keeping the configured thresholds. Used by
    /// [`VadChunker::reset`] at a hard region boundary.
    fn reset(&mut self) {
        self.onset_counter = 0;
        self.hangover_counter = 0;
        self.in_speech = false;
    }

    /// Feed one frame's raw VAD probability. Returns the smoother decision.
    fn update(&mut self, prob: f32) -> SmootherDecision {
        let is_voice = prob > self.threshold;

        match (self.in_speech, is_voice) {
            (false, true) => {
                self.onset_counter += 1;
                if self.onset_counter >= self.onset_frames {
                    self.in_speech = true;
                    self.hangover_counter = self.hangover_frames;
                    self.onset_counter = 0;
                    SmootherDecision::SpeechOnset
                } else {
                    SmootherDecision::BuildingOnset
                }
            }
            (false, false) => {
                self.onset_counter = 0;
                SmootherDecision::Silence
            }
            (true, true) => {
                self.hangover_counter = self.hangover_frames;
                SmootherDecision::Speech
            }
            (true, false) => {
                if self.hangover_counter > 0 {
                    self.hangover_counter -= 1;
                }
                if self.hangover_counter == 0 {
                    self.in_speech = false;
                    self.onset_counter = 0;
                    SmootherDecision::SpeechEnd
                } else {
                    SmootherDecision::Hangover
                }
            }
        }
    }
}

/// Internal decision from the smoother for one frame.
#[derive(Debug, PartialEq, Eq)]
enum SmootherDecision {
    /// Silence; not accumulating onset.
    Silence,
    /// Consecutive voiced frames accumulating toward onset.
    BuildingOnset,
    /// Voiced frames threshold crossed: segment just started.
    SpeechOnset,
    /// Inside speech; continuing.
    Speech,
    /// Inside speech but this frame is silent; hangover in progress.
    Hangover,
    /// Hangover exhausted; segment just ended.
    SpeechEnd,
}

// ---------------------------------------------------------------------------
// VadChunker
// ---------------------------------------------------------------------------

/// Stateful VAD chunker.
///
/// Feed 16 kHz mono f32 samples via [`process_samples`](VadChunker::process_samples).
/// The chunker accumulates samples into 480-sample frames, runs the Silero v4
/// VAD, applies onset/hangover smoothing, and emits [`VadEvent`]s.
///
/// Call [`flush_end_of_stream`](VadChunker::flush_end_of_stream) at end-of-stream
/// to close any in-progress segment.
pub struct VadChunker {
    vad: Vad,
    smoother: VadSmoother,
    /// Partial-frame remainder: samples not yet forming a complete 480-sample frame.
    sample_buffer: Vec<f32>,
    /// Reusable scratch buffer for the frame handed to the VAD each call.
    /// `process_samples` fills it via a cursor into `sample_buffer` rather
    /// than draining that buffer once per frame, so extracting a complete
    /// frame never allocates once this buffer is warmed up.
    frame_scratch: Vec<f32>,
    /// Recording-clock offset (ms) of the next complete frame's first sample.
    next_frame_start_ms: u64,
    /// Pre-roll ring buffer: holds (frame_start_ms, samples) for the last
    /// `prefill_frames` complete frames.
    prefill: VecDeque<(u64, Vec<f32>)>,
    /// Buffers evicted from `prefill` when it exceeds `prefill_frames + 1`,
    /// recycled into the next `prefill` entry instead of being reallocated.
    prefill_spare: Vec<Vec<f32>>,
    prefill_frames: usize,
    /// Maximum segment duration (ms) before a force-split.
    max_segment_ms: u64,
    /// The segment currently being recorded, if any.
    current_segment: Option<InProgressSegment>,
}

impl VadChunker {
    /// Open the Silero VAD model at `model_path` and initialise the chunker.
    ///
    /// # Errors
    ///
    /// Returns `AppError::ModelLoad` if the ONNX model cannot be opened, or if
    /// pre-flight validation ([`require_model_file`]) rejects the path as
    /// missing, not a regular file, or empty — checked before the onnxruntime
    /// FFI call, never after.
    pub fn open(model_path: &Path, config: VadConfig) -> AppResult<Self> {
        require_model_file(model_path)?;

        let vad = Vad::new(model_path, SAMPLE_RATE).map_err(|e| Error::ModelLoad {
            path: model_path.display().to_string(),
            context: e.to_string(),
        })?;

        tracing::info!(
            target: "vad-chunker",
            path = %model_path.display(),
            threshold = config.threshold,
            onset_frames = config.onset_frames,
            hangover_frames = config.hangover_frames,
            prefill_frames = config.prefill_frames,
            "Silero VAD model loaded"
        );

        Ok(Self {
            vad,
            smoother: VadSmoother::new(
                config.threshold,
                config.onset_frames,
                config.hangover_frames,
            ),
            sample_buffer: Vec::new(),
            frame_scratch: Vec::with_capacity(FRAME_SAMPLES),
            next_frame_start_ms: 0,
            prefill: VecDeque::with_capacity(config.prefill_frames + 1),
            prefill_spare: Vec::with_capacity(config.prefill_frames + 1),
            prefill_frames: config.prefill_frames,
            max_segment_ms: config.max_segment_ms,
            current_segment: None,
        })
    }

    /// Feed a slice of 16 kHz mono f32 samples into the chunker.
    ///
    /// `start_ms` is the recording-clock offset (ms) of the first sample in
    /// `samples`. Samples need not be frame-aligned; any remainder is held in
    /// an internal buffer until the next call completes a full 480-sample frame.
    ///
    /// Returns a (possibly empty) list of [`VadEvent`]s emitted during this
    /// call.
    ///
    /// # Errors
    ///
    /// Returns `AppError::Inference` if the VAD model itself fails on a frame.
    pub fn process_samples(
        &mut self,
        samples: &[f32],
        start_ms: u64,
    ) -> AppResult<Vec<VadEvent>> {
        // Re-anchor the frame clock to the caller-supplied `start_ms` on EVERY
        // call (TIMELINE-DRIFT #3).
        //
        // `start_ms` is the recording-clock offset of the first sample in
        // `samples`. The chunker may hold a partial-frame remainder
        // (`sample_buffer`) from the previous call; those `r` buffered samples
        // are the contiguous tail that immediately precedes `samples`, so the
        // first sample of the buffer sits `r` samples (in ms) before `start_ms`.
        // The position the buffer's first sample SHOULD sit at, if this feed is
        // contiguous with the last, is `next_frame_start_ms` (which the drain
        // loop advanced as it consumed frames). Comparing the two detects a gap.
        let buffered_ms = (self.sample_buffer.len() as u64 * 1000) / SAMPLE_RATE as u64;
        let buffer_first_sample_ms = start_ms.saturating_sub(buffered_ms);

        // A discontinuity (dropped capture frames) shows up as the new
        // `start_ms` not lining up with where the internal clock expected the
        // buffer's leading sample. When that happens, the partial-frame
        // remainder and the pre-roll ring buffer hold STALE pre-gap audio whose
        // timestamps no longer relate to the new region; carrying them forward
        // would anchor the next segment's start to the pre-gap timeline (the
        // exact desync this bug is about). Discard them so the new region
        // starts cleanly on the caller's timeline. A tolerance of one frame
        // absorbs ms-rounding of the partial remainder on a contiguous feed.
        let gap = buffer_first_sample_ms.abs_diff(self.next_frame_start_ms) > FRAME_MS;
        if gap {
            self.sample_buffer.clear();
            self.prefill.clear();
            // The new region begins exactly at `start_ms` with an empty buffer.
            self.next_frame_start_ms = start_ms;
        } else {
            // Contiguous feed: re-derive the anchor from the caller's timeline
            // so any sub-frame drift is corrected without perturbing framing.
            self.next_frame_start_ms = buffer_first_sample_ms;
        }

        // Append new samples to the partial-frame buffer.
        self.sample_buffer.extend_from_slice(samples);

        let mut events = Vec::new();

        // Extract each complete 480-sample frame via a cursor (`read`) into
        // `sample_buffer` instead of draining it once per frame: `drain`
        // shifts the remainder down on every call, which for a batch
        // containing several complete frames means re-shifting the same
        // trailing data repeatedly. `sample_buffer` is compacted exactly once
        // below, after every complete frame in this batch has been consumed.
        // `frame_scratch` is a persistent field reused as VAD input across
        // calls, so filling it from the cursor allocates only on warm-up.
        let mut frame_scratch = std::mem::take(&mut self.frame_scratch);
        let mut read = 0usize;
        let mut result = Ok(());
        while self.sample_buffer.len() - read >= FRAME_SAMPLES {
            frame_scratch.clear();
            frame_scratch.extend_from_slice(&self.sample_buffer[read..read + FRAME_SAMPLES]);
            read += FRAME_SAMPLES;

            let frame_start_ms = self.next_frame_start_ms;
            self.next_frame_start_ms += FRAME_MS;

            match self.process_frame(&frame_scratch, frame_start_ms) {
                Ok(frame_events) => events.extend(frame_events),
                Err(e) => {
                    result = Err(e);
                    break;
                }
            }
        }
        self.frame_scratch = frame_scratch;
        if read > 0 {
            self.sample_buffer.drain(..read);
        }

        result.map(|()| events)
    }

    /// Signal end-of-stream. If a speech segment is currently in progress, it
    /// is closed and a [`VadEvent::SegmentEnd`] is returned.
    ///
    /// Any partial frame remaining in the internal buffer is discarded (it is
    /// less than 30 ms of audio and insufficient to change the VAD decision).
    ///
    /// # Errors
    ///
    /// Returns `AppError::Inference` if VAD processing of queued frames fails.
    pub fn flush_end_of_stream(&mut self) -> AppResult<Vec<VadEvent>> {
        // Zero-pad and process any partial frame so the VAD sees the final
        // audio, then close the segment.
        let mut events = Vec::new();

        if !self.sample_buffer.is_empty() {
            let mut padded = std::mem::take(&mut self.sample_buffer);
            let frame_start_ms = self.next_frame_start_ms;
            padded.resize(FRAME_SAMPLES, 0.0);
            self.next_frame_start_ms += FRAME_MS;
            let frame_events = self.process_frame(&padded, frame_start_ms)?;
            events.extend(frame_events);
        }

        // Force-close any in-progress segment.
        if let Some(seg) = self.current_segment.take() {
            tracing::debug!(
                target: "vad-chunker",
                start_ms = seg.start_ms,
                end_ms = seg.last_voice_end_ms,
                samples = seg.samples.len(),
                "flush_end_of_stream: closing in-progress segment"
            );
            events.push(VadEvent::SegmentEnd {
                start_ms: seg.start_ms,
                end_ms: seg.last_voice_end_ms,
                samples: seg.samples,
                continues: false,
            });
        }

        Ok(events)
    }

    /// Reset all in-progress chunking state to the just-opened condition,
    /// **without reloading the model**: the Silero RNN hidden state
    /// (`Vad::reset`), the smoother's onset/hangover/in-speech state, the
    /// partial-frame buffer, the pre-roll ring, the frame clock, and any
    /// in-progress segment are all cleared.
    ///
    /// This does **not** close or emit the in-progress segment — call
    /// [`flush_end_of_stream`](VadChunker::flush_end_of_stream) first if its
    /// `SegmentEnd` is wanted. Use `reset` when the next audio fed is a NEW,
    /// independent region rather than a continuation: the offline re-transcribe
    /// crosses a detected recording **pause** (≥ `PAUSE_MIN_MS` of skipped
    /// silence) this way, so the post-pause region's onset detection starts
    /// clean instead of continuing the pre-pause segment across the gap. The
    /// post-pause clock is re-anchored from the next `process_samples`
    /// `start_ms` (the gap path in `process_samples`).
    pub fn reset(&mut self) {
        self.vad.reset();
        self.smoother.reset();
        self.sample_buffer.clear();
        self.prefill.clear();
        self.next_frame_start_ms = 0;
        self.current_segment = None;
    }

    // -----------------------------------------------------------------------
    // Internal helpers
    // -----------------------------------------------------------------------

    /// Process one complete 480-sample frame through the VAD and smoother.
    fn process_frame(
        &mut self,
        frame: &[f32],
        frame_start_ms: u64,
    ) -> AppResult<Vec<VadEvent>> {
        debug_assert_eq!(frame.len(), FRAME_SAMPLES);

        let frame_end_ms = frame_start_ms + FRAME_MS;

        // Maintain pre-roll ring buffer before the VAD call so it's available
        // immediately when onset fires. Reuses a buffer evicted from the ring
        // (`prefill_spare`) instead of allocating a fresh Vec every frame.
        let mut buf = self.prefill_spare.pop().unwrap_or_default();
        buf.clear();
        buf.extend_from_slice(frame);
        self.prefill.push_back((frame_start_ms, buf));
        while self.prefill.len() > self.prefill_frames + 1 {
            if let Some((_, evicted)) = self.prefill.pop_front() {
                self.prefill_spare.push(evicted);
            }
        }

        // Run Silero VAD.
        let prob = self
            .vad
            .compute(frame)
            .map_err(|e| AppError::from(Error::Inference { context: e.to_string() }))?
            .prob;

        tracing::trace!(
            target: "vad-chunker",
            frame_start_ms,
            frame_end_ms,
            prob,
            "VAD frame"
        );

        let decision = self.smoother.update(prob);
        let mut events = Vec::new();

        match decision {
            SmootherDecision::Silence | SmootherDecision::BuildingOnset => {
                // Not in speech; nothing to do with the segment buffer.
            }

            SmootherDecision::SpeechOnset => {
                // Seed the segment with pre-roll frames.
                let mut segment_samples: Vec<f32> = Vec::new();
                let mut earliest_ms = frame_start_ms;
                for (ms, samples) in &self.prefill {
                    segment_samples.extend_from_slice(samples);
                    earliest_ms = earliest_ms.min(*ms);
                }

                tracing::debug!(
                    target: "vad-chunker",
                    start_ms = earliest_ms,
                    prefill_frames = self.prefill.len(),
                    "speech onset"
                );

                self.current_segment = Some(InProgressSegment {
                    start_ms: earliest_ms,
                    samples: segment_samples,
                    last_voice_end_ms: frame_end_ms,
                });

                events.push(VadEvent::SegmentStart {
                    start_ms: earliest_ms,
                });
            }

            SmootherDecision::Speech => {
                // Continue the current segment.
                if let Some(ref mut seg) = self.current_segment {
                    seg.samples.extend_from_slice(frame);
                    seg.last_voice_end_ms = frame_end_ms;
                }

                // Force-split an over-long segment so the ASR never sees more
                // than `max_segment_ms` of audio (Qwen3-ASR mtmd hallucinates
                // and loops on long input). The speech continues seamlessly in
                // a fresh segment abutting the one just emitted — no gap, and no
                // pre-roll (it is contiguous with the prior chunk).
                let over_cap = self
                    .current_segment
                    .as_ref()
                    .is_some_and(|s| frame_end_ms.saturating_sub(s.start_ms) >= self.max_segment_ms);
                if over_cap {
                    if let Some(seg) = self.current_segment.take() {
                        tracing::debug!(
                            target: "vad-chunker",
                            start_ms = seg.start_ms,
                            end_ms = seg.last_voice_end_ms,
                            max_segment_ms = self.max_segment_ms,
                            "force-splitting over-long speech segment"
                        );
                        events.push(VadEvent::SegmentEnd {
                            start_ms: seg.start_ms,
                            end_ms: seg.last_voice_end_ms,
                            samples: seg.samples,
                            continues: true,
                        });
                        self.current_segment = Some(InProgressSegment {
                            start_ms: frame_end_ms,
                            samples: Vec::new(),
                            last_voice_end_ms: frame_end_ms,
                        });
                        events.push(VadEvent::SegmentStart {
                            start_ms: frame_end_ms,
                        });
                    }
                }
            }

            SmootherDecision::Hangover => {
                // Keep appending during hangover; don't advance last_voice_end_ms.
                if let Some(ref mut seg) = self.current_segment {
                    seg.samples.extend_from_slice(frame);
                }
            }

            SmootherDecision::SpeechEnd => {
                // Hangover exhausted. Close the segment.
                if let Some(mut seg) = self.current_segment.take() {
                    // Trim the trailing silence appended during hangover.
                    // last_voice_end_ms is the end of the last voiced frame.
                    let trim_ms = frame_end_ms.saturating_sub(seg.last_voice_end_ms);
                    let trim_samples = (trim_ms as usize * SAMPLE_RATE) / 1000;
                    let keep = seg.samples.len().saturating_sub(trim_samples);
                    seg.samples.truncate(keep);

                    tracing::debug!(
                        target: "vad-chunker",
                        start_ms = seg.start_ms,
                        end_ms = seg.last_voice_end_ms,
                        samples = seg.samples.len(),
                        "speech segment ended"
                    );

                    events.push(VadEvent::SegmentEnd {
                        start_ms: seg.start_ms,
                        end_ms: seg.last_voice_end_ms,
                        samples: seg.samples,
                        continues: false,
                    });
                }
            }
        }

        Ok(events)
    }
}

// ---------------------------------------------------------------------------
// Default model-path resolution
// ---------------------------------------------------------------------------

/// Resolve the bundled Silero VAD model path.
///
/// Priority:
/// 1. `MINUTIST_SILERO_PATH` **runtime** environment variable. `app-main`
///    resolves the bundled Tauri resource at startup and injects its absolute
///    path here (see `architecture/cross-cutting.md`, "Model lifecycle —
///    Exception: Silero VAD"), so an installed package finds the model.
/// 2. `MINUTIST_SILERO_PATH` **build-time** env var (`option_env!`), kept so
///    a build that bakes the path in still works.
/// 3. `{CARGO_MANIFEST_DIR}/../../resources/silero/silero_vad_v4.onnx` so that
///    `cargo run` / `cargo test -p vad-chunker` find the source-tree file with
///    no env var set.
pub fn default_model_path() -> std::path::PathBuf {
    if let Ok(p) = std::env::var("MINUTIST_SILERO_PATH") {
        return std::path::PathBuf::from(p);
    }
    if let Some(p) = option_env!("MINUTIST_SILERO_PATH") {
        return std::path::PathBuf::from(p);
    }
    std::path::PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../resources/silero/silero_vad_v4.onnx"
    ))
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // Path to the librispeech_0 fixture (16 kHz mono i16 WAV, ~5.8 s, speech only).
    // Resolved relative to workspace root so that both `cargo test` from any
    // working directory and CI find the same path.
    const FIXTURE_WAV: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/librispeech_0.wav"
    );

    /// Load the fixture WAV as f32 samples at 16 kHz mono.
    fn load_fixture_wav() -> Vec<f32> {
        let mut reader = hound::WavReader::open(FIXTURE_WAV)
            .expect("failed to open test fixture — run from workspace root");
        let spec = reader.spec();
        assert_eq!(spec.channels, 1, "fixture must be mono");
        assert_eq!(spec.sample_rate, 16_000, "fixture must be 16 kHz");
        reader
            .samples::<i16>()
            .map(|s| s.expect("WAV read error") as f32 / i16::MAX as f32)
            .collect()
    }

    /// Build a VadChunker with the bundled model for testing.
    fn test_chunker() -> VadChunker {
        let path = default_model_path();
        VadChunker::open(&path, VadConfig::default()).expect("failed to load Silero VAD model")
    }

    /// Generate silence samples.
    fn silence(duration_ms: u64) -> Vec<f32> {
        vec![0.0f32; (SAMPLE_RATE as u64 * duration_ms / 1000) as usize]
    }

    /// Collect all events from a slice of samples fed in one call.
    fn process_all(chunker: &mut VadChunker, samples: &[f32], start_ms: u64) -> Vec<VadEvent> {
        chunker
            .process_samples(samples, start_ms)
            .expect("process_samples failed")
    }

    #[test]
    fn require_model_file_rejects_missing_path() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("does-not-exist.onnx");
        let err = require_model_file(&path).expect_err("missing file must be rejected");
        assert!(matches!(err, Error::ModelLoad { .. }), "expected ModelLoad, got {err}");
    }

    #[test]
    fn require_model_file_rejects_empty_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("truncated.onnx");
        std::fs::write(&path, []).expect("write empty file");
        let err = require_model_file(&path).expect_err("empty file must be rejected");
        assert!(matches!(err, Error::ModelLoad { .. }), "expected ModelLoad, got {err}");
    }

    #[test]
    fn require_model_file_accepts_nonempty_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("model.onnx");
        std::fs::write(&path, [0u8; 16]).expect("write file");
        require_model_file(&path).expect("non-empty file must be accepted");
    }

    #[test]
    fn open_rejects_missing_model_without_panicking() {
        let dir = tempfile::tempdir().expect("tempdir");
        let missing = dir.path().join("silero.onnx");
        match VadChunker::open(&missing, VadConfig::default()) {
            Err(AppError::ModelLoad { .. }) => {}
            Err(other) => panic!("expected ModelLoad, got {other}"),
            Ok(_) => panic!("expected an error for a missing model"),
        }
    }

    // -----------------------------------------------------------------------
    // Test 1: Real speech + silence + speech produces distinct segments
    // -----------------------------------------------------------------------
    // Compose: librispeech_0 (5.8 s speech) → 700 ms silence → librispeech_0 again.
    // Expect: at least one SegmentEnd for the first speech block and at least
    // one SegmentStart for the second.
    #[test]
    fn test_speech_silence_speech() {
        let speech = load_fixture_wav();
        let silence_pad = silence(700);

        let mut audio = Vec::new();
        audio.extend_from_slice(&speech);
        audio.extend_from_slice(&silence_pad);
        audio.extend_from_slice(&speech);

        let mut chunker = test_chunker();
        let mut all_events = process_all(&mut chunker, &audio, 0);
        all_events.extend(chunker.flush_end_of_stream().expect("flush failed"));

        let ends: usize = all_events
            .iter()
            .filter(|e| matches!(e, VadEvent::SegmentEnd { .. }))
            .count();
        let starts: usize = all_events
            .iter()
            .filter(|e| matches!(e, VadEvent::SegmentStart { .. }))
            .count();

        assert!(
            ends >= 1,
            "expected at least one SegmentEnd; got {ends}"
        );
        assert!(
            starts >= 2,
            "expected at least two SegmentStarts (one per speech region); got {starts}"
        );
    }

    // -----------------------------------------------------------------------
    // Test 1b: a long continuous utterance is force-split at the duration cap
    // -----------------------------------------------------------------------
    // The fixture is ~5.8 s of continuous speech with no internal 720 ms
    // silence → by default it is ONE segment. With a 2 s cap it must split into
    // several bounded segments. This is the fix for Qwen3-ASR mtmd hallucinating
    // and looping when handed an over-long (e.g. 26 s) chunk.
    #[test]
    fn test_force_split_caps_segment_duration() {
        let speech = load_fixture_wav();
        let config = VadConfig {
            max_segment_ms: 2000,
            ..VadConfig::default()
        };
        let path = default_model_path();
        let mut chunker =
            VadChunker::open(&path, config).expect("failed to load Silero VAD model");

        let mut events = process_all(&mut chunker, &speech, 0);
        events.extend(chunker.flush_end_of_stream().expect("flush failed"));

        let durations: Vec<u64> = events
            .iter()
            .filter_map(|e| match e {
                VadEvent::SegmentEnd { start_ms, end_ms, .. } => Some(end_ms - start_ms),
                _ => None,
            })
            .collect();

        assert!(
            durations.len() >= 2,
            "expected the continuous utterance to force-split into >=2 segments \
             with a 2 s cap; got {} segment(s)",
            durations.len()
        );
        let longest = durations.iter().copied().max().unwrap_or(0);
        assert!(
            longest <= 3000,
            "a segment ran {longest} ms but the cap was 2000 ms — force-split did not bound it",
        );
    }

    // -----------------------------------------------------------------------
    // Test 2: Sub-onset speech bursts do NOT produce SegmentStart
    // -----------------------------------------------------------------------
    // Verifies that the onset counter blocks premature segment starts.
    //
    // Strategy: configure onset_frames=50 (requiring ~1.5 s of continuous
    // voiced signal) and feed only a short voiced burst (~3 s of speech).
    // Because Silero's LSTM state carries the voiced probability forward for
    // a few frames after speech ends, we use a large onset threshold that
    // clearly exceeds what a brief burst can achieve without sustained input.
    //
    // We don't test onset_frames=3 here because Silero's LSTM keep the
    // probability above 0.5 for 2-3 frames after speech ends, meaning
    // even a 2-frame burst accumulates ~4 consecutive above-threshold
    // frames — enough to fire the default onset of 3. The architectural
    // property being tested is that the onset_frames counter is respected,
    // not that Silero snaps to silence immediately.
    #[test]
    fn test_sub_onset_no_segment_start() {
        // Large onset threshold: requires 50 consecutive voiced frames (~1.5 s).
        let config = VadConfig {
            onset_frames: 50,
            ..VadConfig::default()
        };

        let speech = load_fixture_wav();
        // Use the first 30 voiced frames (900 ms) from the fixture —
        // clearly below the 50-frame onset threshold.
        const FIRST_VOICED_FRAME: usize = 19;
        let burst_start = FIRST_VOICED_FRAME * FRAME_SAMPLES;
        let burst_end = burst_start + FRAME_SAMPLES * 30; // 30 frames < onset_frames=50
        let burst = &speech[burst_start..burst_end];

        let path = default_model_path();
        let mut chunker =
            VadChunker::open(&path, config).expect("failed to load Silero VAD model");

        let mut audio = silence(300);
        audio.extend_from_slice(burst);
        audio.extend_from_slice(&silence(1000));

        let mut all_events = process_all(&mut chunker, &audio, 0);
        all_events.extend(chunker.flush_end_of_stream().expect("flush failed"));

        let starts: usize = all_events
            .iter()
            .filter(|e| matches!(e, VadEvent::SegmentStart { .. }))
            .count();
        assert!(
            starts == 0,
            "30-frame burst (< onset_frames=50) must not produce SegmentStart; got {starts}"
        );
    }

    // -----------------------------------------------------------------------
    // Test 3: Sub-hangover silence inside speech does NOT close the segment
    // -----------------------------------------------------------------------
    // voiced speech → 5 frames of silence (150 ms, < hangover_frames=24) →
    // voiced speech again → flush.
    // We expect at most 1 SegmentEnd total (from the flush). A 5-frame
    // silence gap must NOT close the segment mid-stream.
    //
    // We use frames starting from FIRST_VOICED_FRAME so the VAD sees
    // actual speech from the beginning and onset fires quickly.
    #[test]
    fn test_sub_hangover_silence_does_not_close_segment() {
        let hangover_frames = VadConfig::default().hangover_frames; // 24
        let short_silence_frames = 5usize;
        assert!(short_silence_frames < hangover_frames);

        let speech = load_fixture_wav();
        // Start from where speech is voiced (frame 19 in librispeech_0).
        const FIRST_VOICED_FRAME: usize = 19;
        let speech_offset = FIRST_VOICED_FRAME * FRAME_SAMPLES;
        // 15 frames of voiced audio (onset fires at frame 3; remaining 12 solidly in speech)
        let speech_slice = &speech[speech_offset..speech_offset + FRAME_SAMPLES * 15];

        let mut audio = speech_slice.to_vec();
        audio.extend_from_slice(&silence((short_silence_frames as u64) * FRAME_MS));
        audio.extend_from_slice(speech_slice);

        let mut chunker = test_chunker();
        let mut all_events = process_all(&mut chunker, &audio, 0);
        all_events.extend(chunker.flush_end_of_stream().expect("flush failed"));

        let ends: usize = all_events
            .iter()
            .filter(|e| matches!(e, VadEvent::SegmentEnd { .. }))
            .count();
        // Hangover=24; only a 5-frame gap — must stay inside one segment.
        // At most 1 SegmentEnd total (the flush close).
        assert!(
            ends <= 1,
            "5-frame silence gap (< hangover_frames={hangover_frames}) must not split the segment; got {ends} SegmentEnds"
        );
    }

    // -----------------------------------------------------------------------
    // Test 4: flush_end_of_stream emits SegmentEnd for in-progress segment
    // -----------------------------------------------------------------------
    // Feed enough audio to reach onset (which starts at frame 19 in the
    // fixture), then immediately flush. flush_end_of_stream must emit at
    // least one SegmentEnd because a segment is still open.
    #[test]
    fn test_flush_end_of_stream_closes_segment() {
        let speech = load_fixture_wav();

        // librispeech_0 has ~19 frames of leading silence before speech onset.
        // Feed through frame 24 (well into voiced territory) so we are
        // guaranteed to have crossed onset. onset_frames=3; voiced starts
        // at frame 19; onset fires at frame 21; frame 24 is solidly in speech.
        const FRAMES_TO_FEED: usize = 25; // cover frames 0-24 inclusive
        let audio = &speech[..FRAME_SAMPLES * FRAMES_TO_FEED];

        let mut chunker = test_chunker();
        let mid_events = process_all(&mut chunker, audio, 0);
        let flush_events = chunker.flush_end_of_stream().expect("flush failed");

        let all_events: Vec<_> = mid_events.into_iter().chain(flush_events).collect();
        let ends: usize = all_events
            .iter()
            .filter(|e| matches!(e, VadEvent::SegmentEnd { .. }))
            .count();

        assert_eq!(ends, 1, "the in-progress utterance must close exactly once");
        assert!(chunker.flush_end_of_stream().unwrap().is_empty());
    }

    // -----------------------------------------------------------------------
    // Test 4b: reset() splits two otherwise-merging contiguous regions
    // -----------------------------------------------------------------------
    // Two VOICED blocks (fixture silence trimmed off both ends) fed back-to-back
    // on a CONTIGUOUS clock have a speech-to-speech join with no silence between:
    // the VAD never closes the first block and the second never onsets afresh
    // (one SegmentStart). This is exactly the offline re-transcribe pause-boundary
    // case (`runner::re_transcribe_buffer`): `pause_excluding_segments` skips the
    // ≥PAUSE_MIN_MS silent run — which includes the pre-pause trailing silence —
    // so the kept regions abut speech-to-speech. Calling `reset()` between the
    // blocks (after a boundary flush) makes the second block onset a NEW segment,
    // matching the live path which split at the pause.
    #[test]
    fn test_reset_splits_contiguous_regions() {
        // Trim near-silence from both ends so the block begins and ends on voiced
        // audio, then take ~2 s (short enough to stay under the segment-duration
        // force-split cap, so any split is attributable to reset, not the cap).
        fn voiced_core(samples: &[f32]) -> &[f32] {
            const EPS: f32 = 0.02;
            let start = samples.iter().position(|s| s.abs() > EPS).unwrap_or(0);
            let end = samples
                .iter()
                .rposition(|s| s.abs() > EPS)
                .map(|i| i + 1)
                .unwrap_or(samples.len());
            &samples[start..end]
        }

        let speech = load_fixture_wav();
        let voiced = voiced_core(&speech);
        let two_secs = SAMPLE_RATE as usize * 2;
        let block = &voiced[..voiced.len().min(two_secs)];
        let block_ms = (block.len() as u64 * 1000) / SAMPLE_RATE as u64;

        // WITHOUT reset: feed both blocks contiguously — the speech-to-speech join
        // merges them into ONE segment (one onset).
        let mut merged = test_chunker();
        let mut ev = process_all(&mut merged, block, 0);
        ev.extend(process_all(&mut merged, block, block_ms));
        ev.extend(merged.flush_end_of_stream().expect("flush"));
        let starts_without_reset = ev
            .iter()
            .filter(|e| matches!(e, VadEvent::SegmentStart { .. }))
            .count();

        // WITH a boundary flush + reset between the blocks — the second onsets fresh.
        let mut split = test_chunker();
        let mut ev2 = process_all(&mut split, block, 0);
        ev2.extend(split.flush_end_of_stream().expect("flush A"));
        split.reset();
        ev2.extend(process_all(&mut split, block, block_ms));
        ev2.extend(split.flush_end_of_stream().expect("flush B"));
        let starts_with_reset = ev2
            .iter()
            .filter(|e| matches!(e, VadEvent::SegmentStart { .. }))
            .count();

        assert_eq!(
            starts_without_reset, 1,
            "two voiced blocks abutting speech-to-speech must MERGE without a reset; \
             got {starts_without_reset} starts"
        );
        assert!(
            starts_with_reset >= 2,
            "after reset the second region must onset a fresh segment; got {starts_with_reset} starts"
        );
    }

    // -----------------------------------------------------------------------
    // Test 5: Partial-frame buffering produces identical event stream
    // -----------------------------------------------------------------------
    // Feeding all samples in one call vs feeding 240 samples at a time must
    // produce the same number and type of events.
    #[test]
    fn test_partial_frame_buffering_identical_to_full() {
        let audio = load_fixture_wav();

        // Run A: one call
        let mut chunker_a = test_chunker();
        let mut events_a = chunker_a
            .process_samples(&audio, 0)
            .expect("process_samples A failed");
        events_a.extend(chunker_a.flush_end_of_stream().expect("flush A failed"));

        // Run B: split into 240-sample half-frames
        let mut chunker_b = test_chunker();
        let mut events_b: Vec<VadEvent> = Vec::new();
        for chunk in audio.chunks(240) {
            // The start_ms for each chunk doesn't matter for the structural test;
            // what matters is that the partial-frame accumulator reassembles the
            // same complete 480-sample frames.
            let mut evts = chunker_b
                .process_samples(chunk, 0)
                .expect("process_samples B failed");
            events_b.append(&mut evts);
        }
        events_b.extend(chunker_b.flush_end_of_stream().expect("flush B failed"));

        let count_starts = |evts: &[VadEvent]| -> usize {
            evts.iter()
                .filter(|e| matches!(e, VadEvent::SegmentStart { .. }))
                .count()
        };
        let count_ends = |evts: &[VadEvent]| -> usize {
            evts.iter()
                .filter(|e| matches!(e, VadEvent::SegmentEnd { .. }))
                .count()
        };

        assert_eq!(
            count_starts(&events_a),
            count_starts(&events_b),
            "SegmentStart count must match: one-call vs 240-sample chunks"
        );
        assert_eq!(
            count_ends(&events_a),
            count_ends(&events_b),
            "SegmentEnd count must match: one-call vs 240-sample chunks"
        );
    }

    // -----------------------------------------------------------------------
    // Test 5b: the cursor-based frame extraction in `process_samples`
    // reconstructs bit-identical 480-sample frames regardless of how the
    // caller chunks the input.
    // -----------------------------------------------------------------------
    // Feeding the same audio through wildly different, non-frame-aligned
    // chunk sizes must produce byte-identical `SegmentEnd.samples` — proving
    // the reusable `frame_scratch` cursor reassembles exactly the same frames
    // as a single whole-buffer call, not an off-by-one or partially-stale
    // reconstruction.
    #[test]
    fn test_frame_reconstruction_bitidentical_across_chunk_sizes() {
        let audio = load_fixture_wav();

        let run = |chunk_size: usize| -> Vec<Vec<f32>> {
            let mut chunker = test_chunker();
            let mut events: Vec<VadEvent> = Vec::new();
            for chunk in audio.chunks(chunk_size) {
                events.append(&mut process_all(&mut chunker, chunk, 0));
            }
            events.extend(chunker.flush_end_of_stream().expect("flush failed"));
            events
                .into_iter()
                .filter_map(|e| match e {
                    VadEvent::SegmentEnd { samples, .. } => Some(samples),
                    _ => None,
                })
                .collect()
        };

        // One call (chunk size = whole buffer), a mid-sized odd chunk, and a
        // tiny odd chunk that never lands on a 480-sample frame boundary.
        let segments_whole = run(audio.len());
        let segments_odd = run(7);
        let segments_tiny = run(37);

        assert!(!segments_whole.is_empty(), "fixture must yield at least one segment");
        assert_eq!(
            segments_whole.len(),
            segments_odd.len(),
            "segment count must match across chunk sizes"
        );
        assert_eq!(
            segments_whole.len(),
            segments_tiny.len(),
            "segment count must match across chunk sizes"
        );
        for (i, (whole, odd)) in segments_whole.iter().zip(&segments_odd).enumerate() {
            assert_eq!(whole, odd, "segment {i} samples differ for chunk size 7");
        }
        for (i, (whole, tiny)) in segments_whole.iter().zip(&segments_tiny).enumerate() {
            assert_eq!(whole, tiny, "segment {i} samples differ for chunk size 37");
        }
    }

    // -----------------------------------------------------------------------
    // Test 6: caller start_ms is honoured on EVERY call (TIMELINE-DRIFT #3)
    // -----------------------------------------------------------------------
    // A dropped-frame gap in the fed samples must re-align the VAD timeline to
    // the caller-supplied `start_ms`, not silently continue from the internal
    // monotonic clock. We feed leading silence, then speech, but on the speech
    // call we jump `start_ms` forward by a large gap (simulating capture frames
    // the upstream dropped, exactly what the live runner can do). The emitted
    // SegmentStart must reflect the post-gap timeline (near the jumped value),
    // NOT the pre-gap monotonic position.
    #[test]
    fn test_start_ms_honoured_after_gap() {
        let speech = load_fixture_wav();
        // Real voiced audio from the fixture, frame-aligned.
        const FIRST_VOICED_FRAME: usize = 19;
        let off = FIRST_VOICED_FRAME * FRAME_SAMPLES;
        // Feed exactly whole frames so there is no partial-frame remainder
        // confounding the start_ms math.
        let lead = &speech[..FRAME_SAMPLES * 10]; // 10 frames = 300 ms, mostly silence
        let voiced = &speech[off..off + FRAME_SAMPLES * 20]; // 20 voiced frames

        let mut chunker = test_chunker();

        // First call: lead silence starting at t=0.
        let _ = process_all(&mut chunker, lead, 0);

        // Simulate a large gap: the next batch's first sample is at 100_000 ms
        // (the capture clock jumped 100 s ahead because frames were dropped).
        const GAP_START_MS: u64 = 100_000;
        let mut events = process_all(&mut chunker, voiced, GAP_START_MS);
        events.extend(chunker.flush_end_of_stream().expect("flush"));

        let first_start = events.iter().find_map(|e| match e {
            VadEvent::SegmentStart { start_ms } => Some(*start_ms),
            _ => None,
        });
        let first_start = first_start.expect("a SegmentStart must be emitted for the voiced run");

        // The start must be on the post-gap timeline: within the voiced region
        // [GAP_START_MS, GAP_START_MS + 20 frames). It must NOT be near the
        // pre-gap position (~300 ms) — that would prove start_ms was ignored.
        let voiced_end_ms = GAP_START_MS + 20 * FRAME_MS;
        // Pre-roll can place the start a few frames before GAP_START_MS.
        let earliest_allowed = GAP_START_MS.saturating_sub(FRAME_MS * 10);
        assert!(
            first_start >= earliest_allowed && first_start <= voiced_end_ms,
            "SegmentStart {first_start} ms is not on the post-gap timeline \
             [{earliest_allowed}, {voiced_end_ms}] — caller start_ms was ignored after the gap"
        );
    }

    // -----------------------------------------------------------------------
    // Test 7: contiguous frame-aligned feed advances the clock correctly
    // -----------------------------------------------------------------------
    // When fed contiguous, frame-aligned batches with advancing start_ms, the
    // emitted timestamps must match a single-call feed of the same audio —
    // i.e. re-anchoring on every call does not perturb the no-gap case.
    #[test]
    fn test_contiguous_advancing_start_ms_matches_single_call() {
        let speech = load_fixture_wav();
        // Trim to a whole number of frames so batch boundaries are frame-aligned.
        let frames = speech.len() / FRAME_SAMPLES;
        let audio = &speech[..frames * FRAME_SAMPLES];

        // Run A: one call at start_ms = 0.
        let mut a = test_chunker();
        let mut events_a = process_all(&mut a, audio, 0);
        events_a.extend(a.flush_end_of_stream().expect("flush A"));

        // Run B: 5-frame (150 ms) batches with advancing, contiguous start_ms.
        let mut b = test_chunker();
        let mut events_b: Vec<VadEvent> = Vec::new();
        const BATCH_FRAMES: usize = 5;
        let batch_samples = BATCH_FRAMES * FRAME_SAMPLES;
        let mut start_ms = 0u64;
        for chunk in audio.chunks(batch_samples) {
            let mut evts = process_all(&mut b, chunk, start_ms);
            events_b.append(&mut evts);
            start_ms += (chunk.len() as u64 * 1000) / SAMPLE_RATE as u64;
        }
        events_b.extend(b.flush_end_of_stream().expect("flush B"));

        let starts_a: Vec<u64> = events_a.iter().filter_map(seg_start).collect();
        let starts_b: Vec<u64> = events_b.iter().filter_map(seg_start).collect();
        assert_eq!(
            starts_a, starts_b,
            "contiguous advancing-start_ms feed must yield identical SegmentStart timestamps \
             to a single-call feed"
        );
    }

    fn seg_start(e: &VadEvent) -> Option<u64> {
        match e {
            VadEvent::SegmentStart { start_ms } => Some(*start_ms),
            _ => None,
        }
    }

    // -----------------------------------------------------------------------
    // Test 8: runtime MINUTIST_SILERO_PATH takes precedence over fallbacks
    // -----------------------------------------------------------------------
    // app-main injects the resolved bundled-resource path via this runtime env
    // var (see architecture/cross-cutting.md "Model lifecycle"). When set,
    // default_model_path() must return it verbatim; when unset, it must fall
    // back to the source-tree path so dev/cargo-test runs work unchanged.
    //
    // MINUTIST_SILERO_PATH is process-global and cargo runs tests in this
    // binary on parallel threads, so other tests may call default_model_path()
    // (via test_chunker) while this test holds the var set. To avoid handing a
    // bogus path to a parallel chunker open, we set the var to the *real*
    // source-tree path — the precedence assertion (returned verbatim) still
    // holds, and a concurrent reader still loads a valid model. This is the
    // only test that mutates the var; edition-2021 makes set_var safe.
    #[test]
    fn test_runtime_env_overrides_default_model_path() {
        // Unset → source-tree fallback (the committed resources/ path).
        std::env::remove_var("MINUTIST_SILERO_PATH");
        let fallback = default_model_path();
        assert!(
            fallback.ends_with("resources/silero/silero_vad_v4.onnx"),
            "unset env must fall back to the source-tree path; got {}",
            fallback.display()
        );

        // Set → returned verbatim, taking precedence over the option_env! +
        // source-tree fallbacks. Use the canonicalised real model path so a
        // parallel test_chunker() that reads the var mid-window still loads a
        // valid model. The runtime value must differ from the bare fallback
        // (canonical vs relative `..` path) to prove the runtime branch is the
        // one returning it.
        let runtime_path = std::fs::canonicalize(&fallback)
            .expect("source-tree Silero model must exist for this test");
        std::env::set_var("MINUTIST_SILERO_PATH", &runtime_path);
        assert_eq!(
            default_model_path(),
            runtime_path,
            "runtime env var must take precedence and be returned verbatim"
        );

        // Restore: leave the process env clean for any other test ordering.
        std::env::remove_var("MINUTIST_SILERO_PATH");
    }
}
