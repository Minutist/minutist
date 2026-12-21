//! Cohere Transcribe 2 with optional language routing to Qwen3-ASR 1.7B.
//!
//! Without routing, one Cohere session decodes every chunk. With routing, an
//! explicit language selects the engine that supports it, and Auto language
//! lets [`Router`] choose per speech window from audio-only language-ID
//! evidence. Models load lazily and only when a route first needs them.

use std::path::{Path, PathBuf};

use minutist_common::{
    asr_language_code, cohere_supports, model_for_purpose, qwen_supports, AppError, AppResult,
    AsrBackend, AsrProvenance, AudioChunk, ModelPurpose, Segment,
};
use transcribe_cpp::{
    LangIdOptions, LangIdSession, Model, ModelOptions, RunOptions, Session, TimestampKind,
    TranscriptStyle,
};

use crate::routing::Router;
use crate::{
    check_sample_rate, load_session, map_load_error, map_run_error, require_model_file, run_chunk,
    user_choice, Backend, QwenBackend, QwenConfig, MODEL_LOAD_LOCK,
};

/// Construction inputs for [`SpeechBackend`].
#[derive(Debug, Clone)]
pub struct SpeechConfig {
    /// Resolved Cohere Transcribe 2 GGUF path.
    pub model_path: PathBuf,
    /// Manifest id of the Cohere model, recorded in provenance.
    pub model_id: String,
    /// Compute backend for every model this backend loads.
    pub backend: Backend,
    /// Source language name or code. Empty or "auto" selects automatic
    /// language; an explicit language bypasses language identification.
    pub language: Option<String>,
    /// Routing resources. `None` keeps Cohere alone.
    pub routing: Option<RoutingConfig>,
}

/// Resources for routing between Cohere and Qwen3-ASR 1.7B.
#[derive(Debug, Clone)]
pub struct RoutingConfig {
    /// Resolved VoxLingua107 language-ID GGUF path.
    pub lid_path: PathBuf,
    /// Resolved Qwen3-ASR 1.7B GGUF path.
    pub qwen_path: PathBuf,
    /// Manifest id of the Qwen model, recorded in provenance.
    pub qwen_id: String,
    /// Compute backend for the Qwen model.
    pub qwen_backend: Backend,
}

/// Cohere Transcribe 2 backend with optional routing to Qwen3-ASR 1.7B.
pub struct SpeechBackend {
    route: Route,
}

enum Route {
    /// Cohere decodes every chunk: forced, or an explicit Cohere language.
    Cohere(Engine),
    /// Qwen decodes every chunk: an explicit language only Qwen supports.
    Qwen(QwenBackend),
    /// Language routing per speech window.
    Auto(AutoRoute),
}

/// One decode session with the settings fixed for its route.
struct Engine {
    session: Session,
    timestamps: TimestampKind,
    style: TranscriptStyle,
    /// Provenance without the per-chunk routing evidence.
    base: AsrProvenance,
}

struct AutoRoute {
    config: SpeechConfig,
    routing: RoutingConfig,
    router: Router,
    lid: Option<LangIdSession>,
    cohere: Option<Engine>,
    qwen: Option<Engine>,
}

impl SpeechBackend {
    /// Loads only the model the fixed route needs. Auto routing loads its
    /// language-ID and decode models on first use.
    pub fn new(config: SpeechConfig) -> AppResult<Self> {
        let user_language = user_choice(config.language.as_deref());
        let explicit = config.language.as_deref().and_then(asr_language_code);

        let route = match (&config.routing, explicit) {
            (None, None) => Route::Cohere(cohere_engine(&config, None, None)?),
            (Some(routing), None) => Route::Auto(AutoRoute::new(config.clone(), routing.clone())),
            (_, Some(code)) if cohere_supports(code) => Route::Cohere(cohere_engine(
                &config,
                user_language,
                Some(code.to_owned()),
            )?),
            (None, Some(code)) => return Err(cohere_only_error(code)),
            (Some(routing), Some(code)) if qwen_supports(code) => {
                Route::Qwen(QwenBackend::new(QwenConfig {
                    model_path: routing.qwen_path.clone(),
                    model_id: routing.qwen_id.clone(),
                    backend: routing.qwen_backend,
                    n_threads: 0,
                    language: config.language.clone(),
                })?)
            }
            (Some(_), Some(code)) => return Err(unsupported_language(code)),
        };
        Ok(Self { route })
    }
}

impl AsrBackend for SpeechBackend {
    fn transcribe_chunk(&mut self, chunk: &AudioChunk) -> AppResult<Vec<Segment>> {
        if chunk.samples.is_empty() {
            return Ok(vec![]);
        }
        match &mut self.route {
            Route::Cohere(engine) => {
                let language = engine.base.requested_language.clone();
                decode(engine, chunk, language, None)
            }
            Route::Qwen(backend) => backend.transcribe_chunk(chunk),
            Route::Auto(auto) => auto.transcribe(chunk),
        }
    }
}

impl AutoRoute {
    fn new(config: SpeechConfig, routing: RoutingConfig) -> Self {
        Self {
            config,
            routing,
            router: Router::default(),
            lid: None,
            cohere: None,
            qwen: None,
        }
    }

    fn transcribe(&mut self, chunk: &AudioChunk) -> AppResult<Vec<Segment>> {
        check_sample_rate("speech", chunk)?;
        let Self {
            config,
            routing,
            router,
            lid,
            cohere,
            qwen,
        } = self;

        let decision = router.observe(&chunk.samples, |window| {
            identify(routing, config.backend, &mut *lid, window)
        })?;
        tracing::debug!(
            target: "asr-transcribe-cpp",
            use_qwen = decision.use_qwen,
            routing_language = ?decision.language,
            estimate = ?decision.estimate,
            "routed speech chunk"
        );

        let engine = if decision.use_qwen {
            ensure(qwen, || qwen_engine(routing))?
        } else {
            ensure(cohere, || cohere_engine(config, None, None))?
        };
        decode(engine, chunk, decision.language, decision.estimate)
    }
}

/// Cohere: word timestamps and verbatim text, for both fixed and routed use.
fn cohere_engine(
    config: &SpeechConfig,
    user_language: Option<String>,
    requested_language: Option<String>,
) -> AppResult<Engine> {
    let session = load_session(
        "cohere model loaded",
        &config.model_path,
        &config.model_id,
        config.backend,
        0,
    )?;
    Ok(Engine {
        session,
        timestamps: TimestampKind::Word,
        style: TranscriptStyle::Verbatim,
        base: AsrProvenance {
            model_id: config.model_id.clone(),
            user_language,
            routing_language: None,
            requested_language,
            detected_language: None,
        },
    })
}

/// Qwen decoding under Auto routing: no timestamps, automatic language.
fn qwen_engine(routing: &RoutingConfig) -> AppResult<Engine> {
    let session = load_session(
        "Qwen ASR model loaded",
        &routing.qwen_path,
        &routing.qwen_id,
        routing.qwen_backend,
        0,
    )?;
    Ok(Engine {
        session,
        timestamps: TimestampKind::None,
        style: TranscriptStyle::Default,
        base: AsrProvenance {
            model_id: routing.qwen_id.clone(),
            user_language: None,
            routing_language: None,
            requested_language: None,
            detected_language: None,
        },
    })
}

/// Decode one chunk. `language` is the decoder hint actually sent and is
/// recorded as `requested_language`; `estimate` is the unconfirmed routing
/// identification, recorded as `routing_language` for provenance only.
fn decode(
    engine: &mut Engine,
    chunk: &AudioChunk,
    language: Option<String>,
    estimate: Option<String>,
) -> AppResult<Vec<Segment>> {
    let provenance = AsrProvenance {
        routing_language: estimate,
        requested_language: language.clone(),
        ..engine.base.clone()
    };
    // A hint is not a detection: only a language the engine chose is recorded.
    let detect_language = language.is_none();
    let options = RunOptions {
        timestamps: engine.timestamps,
        transcript_style: engine.style,
        language,
        ..Default::default()
    };
    run_chunk(
        &engine.base.model_id,
        &mut engine.session,
        chunk,
        &options,
        &provenance,
        detect_language,
    )
}

/// Return the cached value in `slot`, loading it first when absent.
fn ensure<T>(slot: &mut Option<T>, load: impl FnOnce() -> AppResult<T>) -> AppResult<&mut T> {
    if slot.is_none() {
        *slot = Some(load()?);
    }
    slot.as_mut().ok_or_else(|| AppError::Internal {
        context: "lazily loaded engine missing after load".into(),
    })
}

/// Unrestricted language ranking for one six-second window.
fn identify(
    routing: &RoutingConfig,
    backend: Backend,
    lid: &mut Option<LangIdSession>,
    window: &[f32],
) -> AppResult<Vec<(String, f32)>> {
    let session = ensure(lid, || load_langid(&routing.lid_path, backend))?;
    let result = session
        .run(window, &LangIdOptions::default())
        .map_err(|e| map_run_error(langid_model_id(), e))?;
    Ok(result
        .candidates
        .into_iter()
        .map(|c| (c.code, c.p))
        .collect())
}

fn langid_model_id() -> &'static str {
    &model_for_purpose(ModelPurpose::Voxlingua107).id.0
}

fn load_langid(lid_path: &Path, backend: Backend) -> AppResult<LangIdSession> {
    let model_id = langid_model_id();
    require_model_file(lid_path, model_id)?;
    let _load_guard = MODEL_LOAD_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    let model = Model::load_with(
        lid_path,
        &ModelOptions {
            backend,
            device: None,
            ..Default::default()
        },
    )
    .map_err(|e| map_load_error(model_id, e))?;

    tracing::info!(
        target: "asr-transcribe-cpp",
        model = %lid_path.display(),
        backend = %model.backend(),
        "language-id model loaded"
    );
    model
        .langid_session()
        .map_err(|e| map_load_error(model_id, e))
}

fn cohere_only_error(code: &str) -> AppError {
    AppError::Unsupported {
        context: format!(
            "Cohere Transcribe 2 does not support language '{code}' and language routing is off; enable routing or choose a supported language"
        ),
    }
}

fn unsupported_language(code: &str) -> AppError {
    AppError::Unsupported {
        context: format!(
            "language '{code}' is supported by neither Cohere Transcribe nor Qwen3-ASR 1.7B; select a model manually in Settings"
        ),
    }
}
