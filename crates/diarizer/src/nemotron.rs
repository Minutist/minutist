//! Offline diarization with Nemotron 3 through transcribe.cpp.

use std::path::Path;
use std::sync::Mutex;

use minutist_common::{AppError, AppResult};
use transcribe_cpp::{
    Backend, CancelToken, DiarizeExtension, DiarizeOptions, DiarizeSession, DiarizeSessionOptions, Model, ModelOptions,
    Nemotron3DiarDiarizeOptions, Nemotron3DiarPreset,
};

use crate::{require_model_file, require_supported_sample_rate, Error, SpeakerTurn};

/// One minute of audio.
const FEED_SAMPLES: usize = 60 * 16_000;

/// The speaker diarizer for finished recordings. Tracks at most
/// [`minutist_common::MAX_TRACKED_SPEAKERS`] speakers; further voices are
/// merged into those without any signal from the model.
pub struct NemotronDiarizer {
    session: Mutex<DiarizeSession>,
    cancel: CancelToken,
}

impl NemotronDiarizer {
    /// Load the GGUF at `weights`. Blocking.
    pub fn open(weights: &Path, backend: Backend) -> AppResult<Self> {
        require_model_file(weights)?;
        let load_error = |e: transcribe_cpp::Error| Error::ModelLoad {
            path: weights.display().to_string(),
            context: e.to_string(),
        };

        // Leave cores for the UI and for a recording that starts meanwhile.
        let n_threads = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .min(6) as i32;

        let _load_guard = minutist_common::GGML_LOAD_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let model = Model::load_with(
            weights,
            &ModelOptions {
                backend,
                ..Default::default()
            },
        )
        .map_err(load_error)?;
        let mut session = model
            .diarize_session_with(&DiarizeSessionOptions {
                n_threads,
                ..Default::default()
            })
            .map_err(load_error)?;
        let cancel = CancelToken::new();
        session.set_cancel_token(&cancel);

        tracing::info!(
            target: "diarizer",
            model = %weights.display(),
            backend = %model.backend(),
            "diarization model loaded"
        );
        Ok(Self {
            session: Mutex::new(session),
            cancel,
        })
    }

    /// Token that aborts a running [`Self::compute_turns`], which then returns
    /// [`AppError::Cancelled`].
    pub fn cancel_token(&self) -> CancelToken {
        self.cancel.clone()
    }

    /// Speaker turns in 16 kHz mono `pcm`, ordered by start time. Times are
    /// relative to the start of `pcm`. Turns of different speakers may overlap.
    pub fn compute_turns(&self, pcm: &[f32], sample_rate: u32) -> AppResult<Vec<SpeakerTurn>> {
        require_supported_sample_rate(sample_rate)?;
        if pcm.is_empty() {
            return Ok(Vec::new());
        }
        let options = DiarizeOptions {
            family: Some(DiarizeExtension::Nemotron3Diar(
                Nemotron3DiarDiarizeOptions {
                    preset: Some(Nemotron3DiarPreset::VeryHighLatency),
                    ..Default::default()
                },
            )),
            ..Default::default()
        };
        let mut session = self
            .session
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // The same result as `DiarizeSession::run`, which keeps two copies of
        // the features of the whole recording in memory.
        let segments = session
            .stream(&options)
            .and_then(|mut stream| {
                for piece in pcm.chunks(FEED_SAMPLES) {
                    stream.feed(piece)?;
                }
                Ok(stream.flush()?.segments)
            })
            .map_err(|e| match e {
                transcribe_cpp::Error::Aborted { .. } => AppError::Cancelled,
                other => Error::Inference(other.to_string()).into(),
            })?;

        let mut turns: Vec<SpeakerTurn> = segments
            .into_iter()
            .map(|s| SpeakerTurn {
                start_ms: s.t0_ms.max(0) as u64,
                end_ms: s.t1_ms.max(0) as u64,
                cluster: s.speaker_id,
            })
            .filter(|t| t.end_ms > t.start_ms)
            .collect();
        turns.sort_unstable_by_key(|t| (t.start_ms, t.end_ms, t.cluster));
        Ok(turns)
    }
}
