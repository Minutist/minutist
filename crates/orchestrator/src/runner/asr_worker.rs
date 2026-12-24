//! The ASR worker task: drains flush payloads from the runner's queue, transcribes each with the resolved ASR backend, and reports segments back to the runner.

use super::drain_loop::*;
use super::*;

use asr_transcribe_cpp::{
    Backend, ParakeetBackend, ParakeetConfig, QwenBackend, QwenConfig, RoutingConfig,
    SpeechBackend, SpeechConfig,
};

/// How a resolved selection reaches its backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AsrRoute {
    /// Load the engine alone.
    Direct,
    /// Routed Auto without a manual language: Cohere primary, switching to
    /// Parakeet Ultra or VoxLingua107 identification at speech boundaries.
    Identify,
    /// Explicit language that the selected model family cannot transcribe.
    Rejected,
}

/// Fully resolved ASR configuration shared by every live and offline entry
/// point. `Auto` alone may fall back to another available model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedAsrConfig {
    pub(crate) engine: AsrEngine,
    pub(crate) route: AsrRoute,
    large_backend: Backend,
    parakeet_backend: Backend,
    pub(crate) allow_fallback: bool,
    pub(crate) language: Option<String>,
}

impl ResolvedAsrConfig {
    pub(crate) fn backend_for(&self, engine: AsrEngine) -> Backend {
        match engine {
            // Parakeet (legacy v3 and Ultra) runs on its own provider, placed by
            // the GPU probe rather than the llama.cpp ASR-tier budget.
            AsrEngine::ParakeetEuV3 | AsrEngine::ParakeetUltra => self.parakeet_backend.clone(),
            AsrEngine::Qwen06B
            | AsrEngine::Qwen17B
            | AsrEngine::CohereNano
            | AsrEngine::CohereFull => self.large_backend.clone(),
        }
    }
}

fn placement(gpu: GpuAcceleration, available: bool) -> Backend {
    match gpu {
        GpuAcceleration::Off => Backend::Cpu,
        GpuAcceleration::On => Backend::Auto,
        GpuAcceleration::Auto if available => Backend::Auto,
        GpuAcceleration::Auto => Backend::Cpu,
    }
}

/// Whether `engine`'s catalogue language list accepts `code`.
///
/// v3 and Ultra share one European language list; the Qwen tiers share the
/// broad list; Cohere Nano and full share theirs. Blank and `auto` are never
/// accepted by any of them.
pub(crate) fn supports(engine: AsrEngine, code: &str) -> bool {
    match engine {
        AsrEngine::ParakeetEuV3 | AsrEngine::ParakeetUltra => {
            minutist_common::parakeet_ultra_supports(code)
        }
        AsrEngine::Qwen06B | AsrEngine::Qwen17B => minutist_common::qwen_supports(code),
        AsrEngine::CohereNano | AsrEngine::CohereFull => minutist_common::cohere_supports(code),
    }
}

/// Resolve the ASR route for one selection / engine / language triple.
///
/// A manual language on a routed selection identifies per speech window. A
/// manual language the resolved engine cannot transcribe is `Rejected` for
/// EVERY selection — the resolved engine IS the manual choice, so nothing else
/// can stand in and no language is ever silently substituted. Everything else
/// is `Direct`.
fn resolve_route(
    model_selection: AsrModelSelection,
    engine: AsrEngine,
    language: Option<&str>,
) -> AsrRoute {
    let routed = matches!(
        model_selection,
        AsrModelSelection::RoutedNano | AsrModelSelection::RoutedFull
    );
    match language {
        None if routed => AsrRoute::Identify,
        Some(code) if !supports(engine, code) => AsrRoute::Rejected,
        _ => AsrRoute::Direct,
    }
}

/// Resolve model selection and execution placement. Engine choice comes from
/// the shared `asr_engine_for_selection`; GPU availability changes placement
/// only, never the engine.
pub(crate) fn resolve_asr_config(
    transcription_language: &str,
    model_selection: AsrModelSelection,
    gpu_acceleration: GpuAcceleration,
    gpu_detected: bool,
    gpu_plan: GpuPlan,
) -> ResolvedAsrConfig {
    let engine = minutist_common::asr_engine_for_selection(
        transcription_language,
        model_selection,
        gpu_plan.effective_prefer_large,
    );
    let language = minutist_common::asr_language_code(transcription_language).map(str::to_owned);
    let route = resolve_route(model_selection, engine, language.as_deref());

    ResolvedAsrConfig {
        engine,
        route,
        large_backend: placement(gpu_acceleration, gpu_plan.asr_gpu),
        parakeet_backend: placement(gpu_acceleration, gpu_detected),
        language,
        allow_fallback: model_selection == AsrModelSelection::Auto,
    }
}

/// Actionable text for the worker's one-time "model unavailable" error.
pub(crate) fn missing_model_context(config: &ResolvedAsrConfig) -> &'static str {
    match config.route {
        AsrRoute::Identify => {
            "routed Auto needs the selected Cohere model, Parakeet Ultra and VoxLingua107 downloaded; download them or pick a supported manual language"
        }
        AsrRoute::Rejected => {
            "selected ASR model does not support the chosen language; pick a supported language or another model"
        }
        _ if config.allow_fallback => "no permitted Auto ASR model is downloaded",
        // Legacy (installed-only) v3/Qwen models are never re-downloaded: point
        // at an alternative instead of suggesting a download. Ultra and Cohere
        // are downloadable new routes and keep the download suggestion.
        _ if matches!(
            config.engine,
            AsrEngine::ParakeetEuV3 | AsrEngine::Qwen06B | AsrEngine::Qwen17B
        ) => "selected legacy ASR model is not installed; choose another ASR model",
        _ => "selected ASR model is not installed; download it or choose another ASR model",
    }
}
/// The ASR worker runs as a dedicated `spawn_blocking` task. It drains
/// `FlushPayload`s from the flush queue, transcribes each with transcribe.cpp,
/// emits `AppEvent::TranscriptSegment` events, and sends transcript segments
/// back to the runner via `writer_cmd_tx` for persistence.
///
/// `prebuilt_backend`: when `Some`, the provided backend is used directly
/// (test injection path). When `None`, the production backend is lazily
/// initialised on the first flush from the `model_registry`.
///
/// `asr_config`: the start-resolved model, CPU/GPU placement, and Auto-only
/// availability-fallback policy. Passed by value into the one-shot initialiser.
///
/// One flush is in-flight at a time: the worker pops one payload, processes
/// it fully, then waits for the next notification.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_asr_worker(
    flush_queue: FlushQueue,
    prebuilt_backend: Option<Box<dyn AsrBackend + Send>>,
    model_registry: Arc<ModelRegistry>,
    asr_config: ResolvedAsrConfig,
    event_tx: broadcast::Sender<AppEvent>,
    writer_cmd_tx: mpsc::Sender<WriterCommand>,
) {
    // Guard that sets `worker_exited` when this function returns for any reason
    // (clean exit or unwind). This ensures `wait_all_processed` is never wedged
    // by a dead worker that can no longer decrement `in_flight`.
    struct WorkerExitGuard<'a>(&'a Arc<AtomicBool>);
    impl Drop for WorkerExitGuard<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    let _exit_guard = WorkerExitGuard(&flush_queue.worker_exited);

    // Use a single-threaded tokio runtime to allow async calls (model_registry.ensure,
    // Notify::notified) from within this spawn_blocking context.
    let rt = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(r) => r,
        Err(e) => {
            tracing::error!(target: "orchestrator", "ASR worker: failed to build runtime: {e}");
            return;
        }
    };

    // Production path: lazily-initialised ASR backend (Cohere, Parakeet Ultra
    // or a legacy installed model, chosen by `engine`) wrapped in an Option.
    // Test path: the prebuilt backend is used directly.
    let mut lazy_runtime: Option<Box<dyn AsrBackend + Send>> = None;
    // A selected model may be removed or finish downloading after recording
    // starts. Keep retrying lazy initialisation for the latter case, but emit the
    // missing-model error only once rather than once per flush.
    let mut unavailable_error_emitted = false;

    // Determine which backend to use: either the prebuilt one (test) or a lazy
    // production one. We use a closure-style dispatch below to avoid lifetimes
    // across the Option<Box<dyn AsrBackend>>.
    //
    // The prebuilt backend is moved into its own Option so we can mutably borrow
    // it separately from lazy_runtime.
    let mut prebuilt: Option<Box<dyn AsrBackend + Send>> = prebuilt_backend;

    // `pending_closed`: when true, skip the `notified()` wait and drain the
    // remaining queue immediately (runner has exited, no more notify_one calls).
    let mut pending_closed = false;

    loop {
        if !pending_closed {
            // Wait for a payload to be available, or the runner to signal closed.
            rt.block_on(flush_queue.notify.notified());
        }

        // Drain the queue fully before waiting on the next notification.
        // `Notify` coalesces any `notify_one()` calls that land while this
        // worker is busy processing into a single stored permit, so popping
        // only one item per wakeup would park the rest of a burst until some
        // UNRELATED later push notifies again (B3b) — instead loop popping
        // until the deque reports empty, then break out to wait again.
        loop {
            let (payload, is_closed) = flush_queue.claim_next();

            // Once the runner signals closed we keep draining without waiting.
            if is_closed {
                pending_closed = true;
            }

            let payload = match payload {
                Some(p) => p,
                None => {
                    if pending_closed {
                        // Queue is empty and runner has exited — we're done.
                        tracing::debug!(
                            target: "orchestrator",
                            "ASR worker: flush queue closed and drained; exiting"
                        );
                        return;
                    }
                    // Deque drained; go back to waiting for the next notification.
                    break;
                }
            };

            // Guard that decrements `in_flight` when dropped (on any loop
            // iteration exit path: return, continue, or falling through).
            struct InFlightGuard<'a>(&'a Arc<AtomicUsize>);
            impl Drop for InFlightGuard<'_> {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, Ordering::AcqRel);
                }
            }
            let _in_flight_guard = InFlightGuard(&flush_queue.in_flight);

            // Determine the backend to use.
            let backend: &mut dyn AsrBackend = if let Some(ref mut pb) = prebuilt {
                pb.as_mut()
            } else {
                // Lazy-initialise the ASR backend on the first flush (production
                // path). The engine (Cohere, Ultra or a legacy installed model)
                // was resolved from the transcription-language setting.
                if lazy_runtime.is_none() {
                    // `init_asr_backend` runs at most once (lazy init), but the
                    // borrow checker can't see that across the loop, so clone the
                    // owned hint into the one-shot call.
                    let result = rt.block_on(init_asr_backend(&model_registry, asr_config.clone()));
                    match result {
                        Ok(Some(runtime)) => {
                            lazy_runtime = Some(runtime);
                        }
                        Ok(None) => {
                            if !unavailable_error_emitted {
                                let error = AppError::ModelLoad {
                                    model_id: engine_model(asr_config.engine).id.0.as_str().into(),
                                    context: missing_model_context(&asr_config).into(),
                                };
                                tracing::warn!(
                                    target: "orchestrator",
                                    "{error}; skipping flush until a permitted model is available"
                                );
                                let _ = event_tx.send(AppEvent::ErrorOccurred { error });
                                unavailable_error_emitted = true;
                            }
                            continue;
                        }
                        Err(e) => {
                            tracing::warn!(target: "orchestrator", "ASR backend init failed: {e}");
                            let _ = event_tx.send(AppEvent::ErrorOccurred { error: e });
                            continue;
                        }
                    }
                }
                lazy_runtime.as_mut().expect("just initialised").as_mut()
            };

            // Wrap the per-flush call in `catch_unwind` so a panic inside
            // `transcribe_chunk` is caught, converted to `AppError::Internal`, and
            // emitted as `AppEvent::ErrorOccurred`. The worker then continues to the
            // next flush — one bad flush must not kill the worker or the recording.
            //
            // Per `architecture/cross-cutting.md`: "A panic inside a `spawn_blocking`
            // task must abort the parent orchestrator task and surface as a
            // recoverable `AppError`. The app does not exit on a single bad recording."
            //
            // `AssertUnwindSafe` is required because `&mut dyn AsrBackend`,
            // `broadcast::Sender`, and `mpsc::Sender` are not `UnwindSafe` by default.
            // We uphold the invariant: on unwind we do not use the backend again in
            // the same call (the closure is consumed), and the senders are only used
            // for a `send` before we return from the closure, so there is no risk of
            // leaving them in a broken intermediate state after an unwind.
            let call_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                process_flush_with_backend(
                    payload,
                    backend,
                    &event_tx,
                    &writer_cmd_tx,
                    &flush_queue.incomplete,
                )
            }));

            match call_result {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    // Backend returned an error; surface it and continue.
                    tracing::warn!(target: "orchestrator", "ASR flush error: {e}");
                    let _ = event_tx.send(AppEvent::ErrorOccurred { error: e });
                }
                Err(panic_payload) => {
                    // Backend panicked; extract the message if possible.
                    let msg = if let Some(s) = panic_payload.downcast_ref::<&str>() {
                        s.to_string()
                    } else if let Some(s) = panic_payload.downcast_ref::<String>() {
                        s.clone()
                    } else {
                        "unknown panic payload".to_string()
                    };
                    tracing::warn!(
                        target: "orchestrator",
                        "ASR worker caught panic in transcribe_chunk: {msg}; \
                         continuing to next flush"
                    );
                    let _ = event_tx.send(AppEvent::ErrorOccurred {
                        error: AppError::Internal {
                            context: format!("ASR worker panicked: {msg}"),
                        },
                    });
                }
            }
            // `_in_flight_guard` drops here, decrementing in_flight.
        }
    }
}

/// Resolve the catalogue entry for an ASR engine.
pub(crate) fn engine_model(engine: AsrEngine) -> &'static minutist_common::ModelManifestEntry {
    use minutist_common::{model_for_purpose, ModelPurpose};
    model_for_purpose(match engine {
        AsrEngine::ParakeetEuV3 => ModelPurpose::ParakeetTdtV3,
        AsrEngine::ParakeetUltra => ModelPurpose::ParakeetUltra,
        AsrEngine::Qwen06B => ModelPurpose::Qwen06b,
        AsrEngine::Qwen17B => ModelPurpose::Qwen17b,
        AsrEngine::CohereNano => ModelPurpose::CohereNano,
        AsrEngine::CohereFull => ModelPurpose::CohereFull,
    })
}

/// Resolve an available engine without changing the forced-selection contract.
/// Auto preserves the legacy fallback order — installed Parakeet v3 then the
/// installed Qwen tiers — so a missing Auto model never downloads a retired
/// model and never crosses to another language family. Forced choices never
/// cross to another model.
pub(crate) fn select_available_asr_engine(
    engine: AsrEngine,
    allow_fallback: bool,
    is_available: impl Fn(AsrEngine) -> bool,
) -> Option<AsrEngine> {
    if is_available(engine) {
        return Some(engine);
    }
    if !allow_fallback {
        return None;
    }

    [
        // Legacy order: Parakeet v3 first, then the Qwen tiers. Parakeet Ultra
        // is deliberately absent — Auto reaches Ultra through
        // `asr_engine_for_selection`, never as a fallback target.
        AsrEngine::ParakeetEuV3,
        AsrEngine::Qwen06B,
        AsrEngine::Qwen17B,
    ]
    .into_iter()
    .find(|candidate| *candidate != engine && is_available(*candidate))
}

/// Pure offline resolution of which installed engine a flush may use.
///
/// Encapsulates the availability gate that `init_asr_backend` applies before
/// constructing a backend: a `Rejected` route resolves to `None`; otherwise an
/// installed, language-compatible engine is chosen (an Auto fallback when
/// permitted) via `select_available_asr_engine`; an `Identify` route additionally
/// requires Parakeet Ultra and VoxLingua107 to be installed. It performs no
/// backend construction, so the resolution matrix can exercise the product's own
/// decision instead of a re-implementation of it.
pub(super) fn resolve_installed_engine(
    model_registry: &ModelRegistry,
    config: &ResolvedAsrConfig,
) -> Option<AsrEngine> {
    if config.route == AsrRoute::Rejected {
        return None;
    }

    let is_available = |id: &ModelId| -> bool { local_weights_dir(model_registry, id).is_some() };
    // A fallback candidate must also be able to transcribe the configured
    // language: Auto + Japanese must never fall to v3, whose catalogue list is
    // European-only. With no manual language every candidate stays eligible —
    // language is detected at run time.
    let language = config.language.as_deref();
    let engine = select_available_asr_engine(config.engine, config.allow_fallback, |candidate| {
        is_available(&engine_model(candidate).id)
            && language.map_or(true, |code| supports(candidate, code))
    })?;
    if config.route == AsrRoute::Identify
        && !(is_available(&engine_model(AsrEngine::ParakeetUltra).id)
            && is_available(&lid_model().id))
    {
        return None;
    }
    Some(engine)
}

/// Lazily initialise the ASR backend selected at recording start.
///
/// Model resolution is offline: a model counts only when the registry reports
/// it `Available`, and its weights are read from that local directory. Missing
/// models return `Ok(None)` so the caller emits the one-time actionable error.
pub(super) async fn init_asr_backend(
    model_registry: &ModelRegistry,
    asr_config: ResolvedAsrConfig,
) -> AppResult<Option<Box<dyn AsrBackend + Send>>> {
    if asr_config.route == AsrRoute::Rejected {
        return Ok(None);
    }
    let Some(engine) = resolve_installed_engine(model_registry, &asr_config) else {
        let message = if asr_config.allow_fallback {
            "no Auto ASR model available; skipping flush"
        } else {
            "selected ASR model not downloaded; skipping flush"
        };
        tracing::debug!(
            target: "orchestrator",
            model = engine_model(asr_config.engine).id.0.as_str(),
            "{message}"
        );
        return Ok(None);
    };
    if engine != asr_config.engine {
        tracing::warn!(
            target: "orchestrator",
            "Auto ASR model {} not downloaded; falling back to {}",
            engine_model(asr_config.engine).id.0,
            engine_model(engine).id.0
        );
    }
    let model_id = engine_model(engine).id.clone();
    let model_path = local_weights(model_registry, &model_id)?;

    let backend: Box<dyn AsrBackend + Send> = if asr_config.route == AsrRoute::Identify {
        let ultra_id = engine_model(AsrEngine::ParakeetUltra).id.clone();
        let lid_id = lid_model().id.clone();
        let ultra_path = local_weights(model_registry, &ultra_id)?;
        let lid_path = local_weights(model_registry, &lid_id)?;
        Box::new(SpeechBackend::new(SpeechConfig {
            model_path,
            model_id: model_id.0.clone(),
            backend: asr_config.backend_for(engine),
            language: None,
            routing: Some(RoutingConfig {
                lid_path,
                ultra_path,
                ultra_id: ultra_id.0.clone(),
                ultra_backend: asr_config.backend_for(AsrEngine::ParakeetUltra),
            }),
        })?)
    } else {
        match engine {
            AsrEngine::ParakeetEuV3 => {
                let mut config = ParakeetConfig::new(model_path);
                config.backend = asr_config.backend_for(engine);
                config.user_language = asr_config.language.clone();
                Box::new(ParakeetBackend::new(config)?)
            }
            AsrEngine::ParakeetUltra => {
                // Ultra decodes with no recogniser language hint (any hint, even
                // "auto", fails natively with status 10); the chosen language is
                // recorded as provenance only. `new_ultra` builds the session the
                // same way v3 does but stamps Ultra provenance.
                let mut config = ParakeetConfig::new(model_path);
                config.backend = asr_config.backend_for(engine);
                config.user_language = asr_config.language.clone();
                Box::new(ParakeetBackend::new_ultra(config)?)
            }
            AsrEngine::CohereNano | AsrEngine::CohereFull => {
                Box::new(SpeechBackend::new(SpeechConfig {
                    model_path,
                    model_id: model_id.0.clone(),
                    backend: asr_config.backend_for(engine),
                    language: asr_config.language.clone(),
                    routing: None,
                })?)
            }
            AsrEngine::Qwen06B | AsrEngine::Qwen17B => {
                let mut config = QwenConfig::new(model_path, model_id.0.clone());
                config.backend = asr_config.backend_for(engine);
                config.language = asr_config.language.clone();
                Box::new(QwenBackend::new(config)?)
            }
        }
    };
    tracing::info!(
        target: "orchestrator",
        model = model_id.0.as_str(),
        route = ?asr_config.route,
        "ASR backend initialised"
    );
    Ok(Some(backend))
}

/// Resolve the VoxLingua107 language-identification model used by routed Auto.
fn lid_model() -> &'static minutist_common::ModelManifestEntry {
    minutist_common::model_for_purpose(minutist_common::ModelPurpose::Voxlingua107)
}

/// Weights path for an installed model, read from the registry's local status.
/// Returns `None` unless the model is `Available`; never downloads.
pub(super) fn local_weights_dir(
    model_registry: &ModelRegistry,
    model_id: &ModelId,
) -> Option<std::path::PathBuf> {
    match model_registry.get_status(model_id).ok()?.status {
        ModelStatusState::Available { local_dir } => Some(std::path::PathBuf::from(local_dir)),
        _ => None,
    }
}

/// Resolve an installed model's weights file. Callers must confirm availability
/// first; a model that is not installed is never fetched here.
fn local_weights(
    model_registry: &ModelRegistry,
    model_id: &ModelId,
) -> AppResult<std::path::PathBuf> {
    let model_dir =
        local_weights_dir(model_registry, model_id).ok_or_else(|| AppError::ModelLoad {
            model_id: model_id.0.clone(),
            context: "model is not downloaded".into(),
        })?;
    let entry = model_registry.model_entry(model_id)?;
    if entry.runtime.as_ref().map(|runtime| runtime.format)
        != Some(minutist_common::ModelFormat::TranscribeGguf)
    {
        return Err(AppError::ModelLoad {
            model_id: model_id.0.clone(),
            context: "ASR requires declared transcribe_gguf runtime".into(),
        });
    }
    entry.weights_path(&model_dir)
}

/// Process one flush payload with the provided ASR backend.
pub(super) fn process_flush_with_backend(
    payload: FlushPayload,
    backend: &mut dyn AsrBackend,
    event_tx: &broadcast::Sender<AppEvent>,
    writer_cmd_tx: &mpsc::Sender<WriterCommand>,
    incomplete: &AtomicBool,
) -> AppResult<()> {
    if payload.vad_segments.is_empty() {
        return Ok(());
    }

    let chunk = AudioChunk {
        samples: payload.samples,
        sample_rate: SAMPLE_RATE_HZ as u32,
        start_ms: payload.vad_segments.first().map(|(s, _)| *s).unwrap_or(0),
        end_ms: payload.vad_segments.last().map(|(_, e)| *e).unwrap_or(0),
    };

    let chunk_segments = match backend.transcribe_chunk(&chunk) {
        Ok(segs) => segs,
        Err(e) => {
            tracing::warn!(target: "orchestrator", "transcribe_chunk failed: {e}");
            return Err(e);
        }
    };

    // Each emitted sub-Segment inherits the live speaker label of its
    // originating VAD segment; the allocation keeps one output per VAD segment.
    let sub_segments = super::word_allocation::allocate_asr_segments(
        chunk_segments,
        &payload.vad_segments,
        &payload.speaker_ids,
    );

    for seg in sub_segments {
        // Emit broadcast event.
        let _ = event_tx.send(AppEvent::TranscriptSegment {
            meeting_id: payload.meeting_id,
            segment: seg.clone(),
        });
        // Send to runner for persistence write. This segment was already
        // broadcast above (the live transcript view has it), so a dropped send
        // here means it silently vanishes from `transcript.json` unless flagged:
        // set `incomplete` so the post-stop re-transcribe restores it from
        // `audio.opus` (the same repair the drop-oldest queue path drives).
        if let Err(e) = writer_cmd_tx.try_send(WriterCommand::WriteSegment(seg)) {
            incomplete.store(true, Ordering::Release);
            tracing::warn!(
                target: "orchestrator",
                "writer command channel full or closed; transcript segment dropped from persistence: {e}"
            );
        }
    }

    Ok(())
}

/// Wait for the ASR worker to finish processing all queued flushes.
///
/// After dispatching the final flush before `stop`, the runner calls this to
/// ensure the ASR worker has processed all pending items and sent back all
/// `WriterCommand::WriteSegment` commands before `finalise()` is called.
///
/// Polls until both the queue is empty AND no payload is in-flight, draining
/// writer commands as they arrive. Times out after 30 s (covers the slowest
/// expected inference on the target hardware).
pub(super) fn wait_for_asr_worker_drain(
    flush_queue: &FlushQueue,
    writer_cmd_rx: &mut mpsc::Receiver<WriterCommand>,
    writer: &mut MeetingWriter,
) {
    wait_for_claims(flush_queue, Duration::from_secs(30));
    drain_writer_commands(writer_cmd_rx, writer, &flush_queue.incomplete);
}

pub(super) fn wait_for_claims(flush_queue: &FlushQueue, timeout: Duration) {
    let poll_interval = Duration::from_millis(20);
    let drained = flush_queue.wait_all_processed(timeout, poll_interval);
    if !drained {
        // Tail loss: the remaining queued/in-flight audio could not be
        // transcribed in time. Mark incomplete so ipc-bridge re-transcribes the
        // complete audio in the background (the audio itself is fully captured).
        flush_queue.incomplete.store(true, Ordering::Release);
        tracing::warn!(
            target: "orchestrator",
            "ASR worker did not drain within {timeout:?}; finalising now — a background \
             re-transcribe of the complete audio will repair the transcript"
        );
    }
}

/// Drain any pending `WriterCommand`s from the ASR worker and apply them.
///
/// A failed live transcript write is a LOST segment: `transcript.json` will
/// not carry it after stop, so the shared `incomplete` flag is set (the same
/// repair the drop-oldest and stop-drain-timeout paths drive) and the
/// post-stop re-transcribe of the complete `audio.opus` restores the missing
/// text.
pub(super) fn drain_writer_commands(
    rx: &mut mpsc::Receiver<WriterCommand>,
    writer: &mut MeetingWriter,
    incomplete: &AtomicBool,
) {
    while let Ok(cmd) = rx.try_recv() {
        match cmd {
            WriterCommand::WriteSegment(seg) => {
                if let Err(e) = writer.write_transcript_segment(seg) {
                    incomplete.store(true, Ordering::Release);
                    tracing::warn!(
                        target: "orchestrator",
                        "write_transcript_segment failed: {e}; transcript marked incomplete for \
                         the post-stop re-transcribe"
                    );
                }
            }
        }
    }
}

/// Run the end-of-stream finalisation shared by the Recording-stop and
/// Paused-stop branches (TIMELINE-DRIFT #6).
///
/// Both stop paths must flush the VAD end-of-stream (so the last in-progress
/// utterance is closed and dispatched) and drain the accumulator before
/// finalising the writer. Previously only the Recording-stop branch did this;
/// stopping while Paused finalised directly and silently lost the last
/// utterance. This helper centralises the flush → accumulator-drain → ASR-worker
/// wait → transcript-write-drain → `writer.finalise` sequence so the two
/// branches cannot diverge again.
///
/// The caller is responsible for any sample/meter draining that is specific to
/// its branch (the Recording branch drains the live sample stream first; the
/// Paused branch has no pending samples to drain).
#[allow(clippy::too_many_arguments)]
pub(super) fn finalise_on_stop(
    meta: Box<MeetingMeta>,
    reply: oneshot::Sender<AppResult<MeetingMeta>>,
    vad_opt: &mut Option<VadChunker>,
    acc: &mut Accumulator,
    flush_queue: &FlushQueue,
    writer_cmd_rx: &mut mpsc::Receiver<WriterCommand>,
    mut writer: MeetingWriter,
    meeting_id: MeetingId,
    online_diarizer: Option<&Arc<OnlineDiarizer>>,
) {
    // End-of-stream VAD flush closes any in-progress segment.
    if let Some(vad) = vad_opt {
        match vad.flush_end_of_stream() {
            Ok(events) => {
                for ev in events {
                    if let VadEvent::SegmentEnd {
                        start_ms,
                        end_ms,
                        samples,
                        continues,
                    } = ev
                    {
                        // Live label from the un-padded slice (Phase B); this
                        // end-of-stream flush is a SegmentEnd site too.
                        let label = live_segment_label(online_diarizer, &samples);
                        acc.append(start_ms, end_ms, &samples, label, continues);
                    }
                }
            }
            Err(e) => {
                tracing::warn!(
                    target: "orchestrator",
                    "VAD flush_end_of_stream error: {e}"
                );
            }
        }
    }

    // Flush any remaining accumulator content before finalising.
    if !acc.is_empty() {
        let (samples, vad_segments, speaker_ids) = acc.drain();
        let payload = FlushPayload {
            samples,
            vad_segments,
            speaker_ids,
            meeting_id,
        };
        // Final stop-time drain: use the inner enqueue directly. If it drops
        // under a full queue the `incomplete` flag is still set (→ post-stop
        // re-transcribe), but no `AsrBackpressure` event is emitted — the
        // recording is ending, so the co-pilot cooldown it drives is moot.
        let _ = dispatch_flush_inner(flush_queue, payload);
    }

    // Wait for the ASR worker to process any remaining flushes so that
    // transcript.json is fully written before finalise.
    wait_for_asr_worker_drain(flush_queue, writer_cmd_rx, &mut writer);

    // Drain any remaining transcript write commands.
    drain_writer_commands(writer_cmd_rx, &mut writer, &flush_queue.incomplete);

    let mut unboxed = *meta;
    unboxed.asr_model = crate::transcript_asr_model(writer.transcript_segments());
    let result = writer.finalise(unboxed.clone()).map(|_| unboxed);
    let _ = reply.send(result);
    tracing::info!(target: "orchestrator", "runner: exiting cleanly");
}
