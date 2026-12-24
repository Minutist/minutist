use super::asr_worker::*;
use super::drain_loop::*;
use super::*;

// Convenience: ms-to-sample count at 16 kHz.
fn ms_to_samples(ms: u64) -> usize {
    (ms as usize * SAMPLE_RATE_HZ as usize) / 1000
}

// -----------------------------------------------------------------------
// Resolved ASR configuration: model selection and CPU/GPU placement
// -----------------------------------------------------------------------

fn cpu_plan() -> GpuPlan {
    GpuPlan {
        summariser_gpu: false,
        asr_gpu: false,
        effective_prefer_large: false,
    }
}

#[test]
fn asr_config_auto_routes_english_to_cohere_nano() {
    let config = resolve_asr_config(
        "English",
        AsrModelSelection::Auto,
        GpuAcceleration::Auto,
        true,
        GpuPlan {
            asr_gpu: true,
            effective_prefer_large: true,
            ..cpu_plan()
        },
    );
    assert_eq!(config.engine, AsrEngine::CohereNano);
    assert!(matches!(
        config.backend_for(config.engine),
        asr_transcribe_cpp::Backend::Auto
    ));
}

#[test]
fn asr_config_auto_routes_russian_to_ultra_and_respects_gpu_off() {
    let routed_ultra = resolve_asr_config(
        "Russian",
        AsrModelSelection::Auto,
        GpuAcceleration::Auto,
        true,
        GpuPlan {
            asr_gpu: true,
            effective_prefer_large: true,
            ..cpu_plan()
        },
    );
    assert_eq!(routed_ultra.engine, AsrEngine::ParakeetUltra);
    assert!(matches!(
        routed_ultra.backend_for(routed_ultra.engine),
        asr_transcribe_cpp::Backend::Auto
    ));

    let forced_parakeet_cpu = resolve_asr_config(
        "English",
        AsrModelSelection::ParakeetTdtV3,
        GpuAcceleration::Off,
        true,
        cpu_plan(),
    );
    assert_eq!(forced_parakeet_cpu.engine, AsrEngine::ParakeetEuV3);
    assert!(matches!(
        forced_parakeet_cpu.backend_for(forced_parakeet_cpu.engine),
        asr_transcribe_cpp::Backend::Cpu
    ));
}

#[test]
fn asr_config_explicit_selection_disables_cross_model_fallback() {
    let config = resolve_asr_config(
        "Arabic",
        AsrModelSelection::Qwen17B,
        GpuAcceleration::Off,
        false,
        cpu_plan(),
    );
    assert_eq!(config.engine, AsrEngine::Qwen17B);
    assert!(!config.allow_fallback);
    assert!(matches!(
        config.backend_for(config.engine),
        asr_transcribe_cpp::Backend::Cpu
    ));
}

#[test]
fn asr_model_availability_falls_back_only_in_auto_mode() {
    assert_eq!(
        select_available_asr_engine(AsrEngine::ParakeetUltra, true, |engine| {
            matches!(engine, AsrEngine::ParakeetEuV3)
        }),
        Some(AsrEngine::ParakeetEuV3)
    );
    assert_eq!(
        select_available_asr_engine(AsrEngine::ParakeetUltra, false, |engine| {
            matches!(engine, AsrEngine::ParakeetEuV3)
        }),
        None
    );
}

#[test]
fn asr_config_rejects_explicit_selections_that_cannot_transcribe_the_language() {
    // Ultra forced on a Cohere-only language: the resolved engine IS the
    // choice, so it is Rejected — never silently substituted.
    let ultra_japanese = resolve_asr_config(
        "Japanese",
        AsrModelSelection::ParakeetUltra,
        GpuAcceleration::Off,
        false,
        cpu_plan(),
    );
    assert_eq!(ultra_japanese.engine, AsrEngine::ParakeetUltra);
    assert_eq!(ultra_japanese.route, AsrRoute::Rejected);

    // Legacy v3 is European-only: Japanese is Rejected too.
    let v3_japanese = resolve_asr_config(
        "Japanese",
        AsrModelSelection::ParakeetTdtV3,
        GpuAcceleration::Off,
        false,
        cpu_plan(),
    );
    assert_eq!(v3_japanese.engine, AsrEngine::ParakeetEuV3);
    assert_eq!(v3_japanese.route, AsrRoute::Rejected);

    // An installed Qwen tier covers Russian: Direct, no rejection.
    let qwen_russian = resolve_asr_config(
        "Russian",
        AsrModelSelection::Qwen17B,
        GpuAcceleration::Off,
        false,
        cpu_plan(),
    );
    assert_eq!(qwen_russian.engine, AsrEngine::Qwen17B);
    assert_eq!(qwen_russian.route, AsrRoute::Direct);
}

#[test]
fn asr_fallback_never_crosses_to_a_model_that_cannot_transcribe_the_language() {
    // Auto + Japanese resolves to Cohere. With only v3 installed, the
    // language-filtered candidate check must not fall to v3: its catalogue
    // list is European-only, so it cannot transcribe Japanese.
    let config = resolve_asr_config(
        "Japanese",
        AsrModelSelection::Auto,
        GpuAcceleration::Off,
        false,
        cpu_plan(),
    );
    assert_eq!(config.engine, AsrEngine::CohereNano);
    let language = config.language.as_deref();
    let candidate = |engine: AsrEngine| {
        engine == AsrEngine::ParakeetEuV3 && language.map_or(true, |code| supports(engine, code))
    };
    assert_eq!(
        select_available_asr_engine(config.engine, config.allow_fallback, candidate),
        None,
        "a fallback candidate that cannot transcribe the language must not be selected"
    );

    // The same candidate IS eligible with no manual language (detection).
    let auto_no_language = resolve_asr_config(
        "Auto",
        AsrModelSelection::Auto,
        GpuAcceleration::Off,
        false,
        cpu_plan(),
    );
    let candidate = |engine: AsrEngine| engine == AsrEngine::ParakeetEuV3;
    assert_eq!(
        select_available_asr_engine(
            auto_no_language.engine,
            auto_no_language.allow_fallback,
            candidate
        ),
        Some(AsrEngine::ParakeetEuV3)
    );
}

#[test]
fn missing_model_context_limits_legacy_wording_to_v3_and_qwen() {
    let v3 = resolve_asr_config(
        "English",
        AsrModelSelection::ParakeetTdtV3,
        GpuAcceleration::Off,
        false,
        cpu_plan(),
    );
    assert!(missing_model_context(&v3).contains("legacy"));

    let qwen = resolve_asr_config(
        "English",
        AsrModelSelection::Qwen06B,
        GpuAcceleration::Off,
        false,
        cpu_plan(),
    );
    assert!(missing_model_context(&qwen).contains("legacy"));

    // Ultra and Cohere are downloadable new routes: never labelled legacy.
    let ultra = resolve_asr_config(
        "English",
        AsrModelSelection::ParakeetUltra,
        GpuAcceleration::Off,
        false,
        cpu_plan(),
    );
    let context = missing_model_context(&ultra);
    assert!(!context.contains("legacy"));
    assert!(context.contains("download"));
}

#[test]
fn asr_config_forced_cohere_never_falls_back() {
    let config = resolve_asr_config(
        "English",
        AsrModelSelection::CohereNano,
        GpuAcceleration::Off,
        false,
        cpu_plan(),
    );
    assert_eq!(config.engine, AsrEngine::CohereNano);
    assert_eq!(config.route, AsrRoute::Direct);
    assert!(!config.allow_fallback);
    assert_eq!(
        select_available_asr_engine(config.engine, config.allow_fallback, |_| false),
        None
    );
}

#[test]
fn asr_config_forced_cohere_rejects_unsupported_language() {
    let config = resolve_asr_config(
        "xx",
        AsrModelSelection::CohereFull,
        GpuAcceleration::Off,
        false,
        cpu_plan(),
    );
    assert_eq!(config.engine, AsrEngine::CohereFull);
    assert_eq!(config.route, AsrRoute::Rejected);
}

#[test]
fn asr_config_routed_auto_identifies_between_models() {
    let config = resolve_asr_config(
        "Auto",
        AsrModelSelection::RoutedFull,
        GpuAcceleration::Off,
        false,
        cpu_plan(),
    );
    assert_eq!(config.engine, AsrEngine::CohereFull);
    assert_eq!(config.route, AsrRoute::Identify);
    assert!(!config.allow_fallback);
}

#[test]
fn asr_config_routed_manual_language_bypasses_identification() {
    let config = resolve_asr_config(
        "English",
        AsrModelSelection::RoutedNano,
        GpuAcceleration::Off,
        false,
        cpu_plan(),
    );
    assert_eq!(config.engine, AsrEngine::CohereNano);
    assert_eq!(config.route, AsrRoute::Direct);
}

#[test]
fn asr_config_routed_unsupported_language_is_rejected() {
    let config = resolve_asr_config(
        "xx",
        AsrModelSelection::RoutedNano,
        GpuAcceleration::Off,
        false,
        cpu_plan(),
    );
    assert_eq!(config.route, AsrRoute::Rejected);
}

#[test]
fn asr_config_cohere_placement_follows_gpu_setting() {
    let off = resolve_asr_config(
        "English",
        AsrModelSelection::CohereNano,
        GpuAcceleration::Off,
        true,
        GpuPlan {
            asr_gpu: true,
            ..cpu_plan()
        },
    );
    assert!(matches!(
        off.backend_for(off.engine),
        asr_transcribe_cpp::Backend::Cpu
    ));

    let on = resolve_asr_config(
        "English",
        AsrModelSelection::CohereNano,
        GpuAcceleration::On,
        false,
        cpu_plan(),
    );
    assert!(matches!(
        on.backend_for(on.engine),
        asr_transcribe_cpp::Backend::Auto
    ));

    let auto_without_gpu = resolve_asr_config(
        "English",
        AsrModelSelection::CohereNano,
        GpuAcceleration::Auto,
        true,
        cpu_plan(),
    );
    assert!(matches!(
        auto_without_gpu.backend_for(auto_without_gpu.engine),
        asr_transcribe_cpp::Backend::Cpu
    ));
}

/// Routed Auto with no models installed must resolve offline: the registry is
/// empty, so init returns `Ok(None)` (the one-time actionable error path)
/// instead of attempting a download or failing with a raw model error.
#[test]
fn routed_missing_models_resolve_offline_without_downloading() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let (event_tx, _event_rx) = broadcast::channel::<AppEvent>(16);
    let registry =
        ModelRegistry::new(tmp.path().to_path_buf(), Vec::new(), event_tx).expect("registry");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");

    for language in ["English", "Auto"] {
        let config = resolve_asr_config(
            language,
            AsrModelSelection::RoutedFull,
            GpuAcceleration::Off,
            false,
            cpu_plan(),
        );
        let backend = runtime
            .block_on(init_asr_backend(&registry, config.clone()))
            .expect("missing routed models are not an init error");
        assert!(
            backend.is_none(),
            "no backend without installed models ({language})"
        );
        assert!(
            missing_model_context(&config).contains("download"),
            "missing-model context must tell the user what to do"
        );
    }
}

/// Build a manifest entry for `purpose` whose declared files are tiny
/// stand-ins, and stage them under the registry cache so the registry's
/// size-based availability check reports `Available`. The bundled ids and
/// purposes are reused; only the file sizes/sha values are replaced, which
/// is all the offline availability path consults.
fn stage_bundled_asr_model(
    cache_root: &std::path::Path,
    purpose: minutist_common::ModelPurpose,
) -> minutist_common::ModelManifestEntry {
    use minutist_common::{model_for_purpose, ModelFileEntry, ModelKind, ModelManifestEntry};
    let bundled = model_for_purpose(purpose);
    let runtime = bundled
        .runtime
        .clone()
        .expect("bundled ASR entry declares a runtime");
    let weights = runtime.weights.clone();
    let entry = ModelManifestEntry {
        id: bundled.id.clone(),
        kind: ModelKind::Asr,
        purpose: bundled.purpose,
        runtime: Some(runtime),
        languages: bundled.languages.clone(),
        gpu_memory_bytes: None,
        display_name: bundled.display_name.clone(),
        files: vec![ModelFileEntry {
            filename: weights,
            url: "http://unused/stand-in".into(),
            size: 1024,
            sha256: "00".repeat(32),
        }],
        total_size_bytes: 1024,
        license: bundled.license.clone(),
    };
    let model_dir = cache_root.join("asr").join(&entry.id.0);
    std::fs::create_dir_all(&model_dir).expect("create model cache dir");
    std::fs::write(model_dir.join(&entry.files[0].filename), vec![0u8; 1024])
        .expect("stage stand-in model file");
    entry
}

/// Offline ASR resolution matrix: installed-model set x saved selection x
/// language, driven through the product's own `resolve_installed_engine` (the
/// decision `init_asr_backend` gates on), so a product regression fails here.
/// Asserts concrete expected outcomes per installed set, plus the invariants
/// that only an installed, language-compatible model is chosen, a clear
/// missing/unsupported error is returned otherwise, no language is substituted,
/// and nothing requests a download. The older two-file Qwen layout (weights at
/// a size the stand-in manifest does not declare, plus an mmproj file) must not
/// be treated as installed.
#[test]
fn offline_asr_resolution_matrix() {
    use minutist_common::{ModelPurpose, ModelStatusState};

    let tmp = tempfile::tempdir().expect("tempdir");

    // Installed-model sets, each a list of purposes to stage.
    let installed_sets: [(&str, &[ModelPurpose]); 4] = [
        ("nothing", &[]),
        ("v3 only", &[ModelPurpose::ParakeetTdtV3]),
        ("single-file Qwen only", &[ModelPurpose::Qwen06b]),
        ("older two-file Qwen only", &[ModelPurpose::Qwen06b]),
    ];

    let selections = [
        AsrModelSelection::Auto,
        AsrModelSelection::RoutedNano,
        AsrModelSelection::CohereNano,
        AsrModelSelection::Qwen06B,
        AsrModelSelection::ParakeetTdtV3,
    ];

    let languages = ["", "Auto", "English", "Japanese", "Russian", "Hindi"];

    for (set_name, purposes) in installed_sets {
        // Fresh cache per set so staged files do not leak between sets.
        let set_cache = tmp.path().join(format!("cache-{set_name}"));
        std::fs::create_dir_all(&set_cache).expect("create set cache");
        let mut manifest = Vec::new();
        for purpose in purposes {
            manifest.push(stage_bundled_asr_model(&set_cache, *purpose));
        }

        // The older two-file Qwen layout used the SAME weights filename plus
        // an mmproj file and differed in size from the current single-file
        // catalogue. Availability is size-based, so stage the weights at a size
        // the stand-in manifest (1024) does not declare and add the mmproj file:
        // the registry must report the model Missing, not Available.
        if set_name == "older two-file Qwen only" {
            let qwen_entry = minutist_common::model_for_purpose(ModelPurpose::Qwen06b);
            let model_dir = set_cache.join("asr").join(&qwen_entry.id.0);
            std::fs::create_dir_all(&model_dir).expect("create two-file dir");
            // Remove the single-file weights staged above; replace with a
            // weights+mmproj pair that does not match the declared file list.
            for file in &qwen_entry.files {
                let _ = std::fs::remove_file(model_dir.join(&file.filename));
            }
            std::fs::write(model_dir.join("Qwen3-ASR-0.6B-Q8_0.gguf"), vec![0u8; 2048])
                .expect("stage weights");
            std::fs::write(
                model_dir.join("mmproj-Qwen3-ASR-0.6B-Q8_0.gguf"),
                vec![0u8; 1024],
            )
            .expect("stage mmproj");
        }

        let (event_tx, _event_rx) = broadcast::channel::<AppEvent>(16);
        let registry = ModelRegistry::new(set_cache.clone(), manifest, event_tx).expect("registry");

        // The older two-file layout must not be reported installed: the
        // declared weights file is 1024 bytes but the staged file is 2048, so
        // the size-based availability check reports Missing.
        if set_name == "older two-file Qwen only" {
            let qwen_id = minutist_common::model_for_purpose(ModelPurpose::Qwen06b)
                .id
                .clone();
            assert!(
                !matches!(
                    registry.get_status(&qwen_id).expect("status").status,
                    ModelStatusState::Available { .. }
                ),
                "{set_name}: a same-filename two-file layout at an undeclared size must not be reported installed"
            );
        }

        for selection in selections {
            for language in languages {
                let config = resolve_asr_config(
                    language,
                    selection,
                    GpuAcceleration::Off,
                    false,
                    cpu_plan(),
                );
                // Drive the product's own resolution decision; constructing a
                // backend here would eagerly load the staged dummy files
                // through transcribe.cpp, so the matrix asserts the resolution
                // decision instead.
                let chosen = resolve_installed_engine(&registry, &config);
                let label = format!("{set_name}/{selection:?}/{language}");

                if let Some(engine) = chosen {
                    // Only an installed, language-compatible model is chosen.
                    assert!(
                        local_weights_dir(&registry, &engine_model(engine).id).is_some(),
                        "{label}: chosen engine {} is not installed",
                        engine_model(engine).id.0
                    );
                    if let Some(code) = config.language.as_deref() {
                        assert!(
                            supports(engine, code),
                            "{label}: chosen engine {} cannot transcribe {code}",
                            engine_model(engine).id.0
                        );
                    }
                } else {
                    // A clear missing/unsupported error, never a silent
                    // substitution or a download request.
                    let context = missing_model_context(&config);
                    assert!(
                        !context.is_empty(),
                        "{label}: missing model must yield a clear error"
                    );
                    // Legacy v3/Qwen are installed-only: never suggest a
                    // download for them.
                    if matches!(
                        config.engine,
                        AsrEngine::ParakeetEuV3 | AsrEngine::Qwen06B | AsrEngine::Qwen17B
                    ) {
                        assert!(
                            !context.contains("download"),
                            "{label}: legacy engine must not suggest a download"
                        );
                    }
                }

                // No language is ever substituted: the resolved language is
                // either None (auto/blank) or exactly the configured language.
                match config.language.as_deref() {
                    None => assert!(
                        language.is_empty() || language.eq_ignore_ascii_case("auto"),
                        "{label}: blank/auto must resolve to no language"
                    ),
                    Some(code) => {
                        let expected = minutist_common::asr_language_code(language);
                        assert_eq!(Some(code), expected, "{label}: language was substituted");
                    }
                }

                // Concrete expected outcomes per installed set. Auto is the
                // only selection that may fall back (allow_fallback), and a
                // fallback candidate must be installed and able to transcribe
                // the configured language.
                match set_name {
                    // Nothing installed: every cell resolves to None.
                    "nothing" => assert!(
                        chosen.is_none(),
                        "{label}: no model is installed, nothing may resolve"
                    ),
                    // Only Parakeet v3 installed. v3 covers European
                    // languages (blank/auto stay eligible); Auto reaches it
                    // via fallback, forced v3 uses it directly. Japanese and
                    // Hindi never resolve to v3, and no Cohere/Routed/Qwen
                    // cell resolves because none of those engines is
                    // installed and fallback never crosses to them.
                    "v3 only" => {
                        let v3_language = matches!(language, "" | "Auto" | "English" | "Russian");
                        let expects_v3 = matches!(
                            selection,
                            AsrModelSelection::Auto | AsrModelSelection::ParakeetTdtV3
                        ) && v3_language;
                        if expects_v3 {
                            assert_eq!(
                                chosen,
                                Some(AsrEngine::ParakeetEuV3),
                                "{label}: installed v3 must resolve for Auto/forced v3 on a v3 language"
                            );
                        } else {
                            assert_eq!(
                                chosen, None,
                                "{label}: nothing permitted resolves with v3 alone"
                            );
                        }
                    }
                    // Only a single-file Qwen 0.6B installed. Qwen covers
                    // English/Japanese/Russian/Hindi (blank/auto stay
                    // eligible), so Auto reaches it via fallback and forced
                    // Qwen uses it directly. Cohere/Routed/v3 cells are None:
                    // those engines are not installed and fallback never
                    // crosses to them.
                    "single-file Qwen only" => {
                        // Auto rejects a language no new route covers
                        // (Hindi); only the forced selection reaches Qwen.
                        let expects_qwen = selection == AsrModelSelection::Qwen06B
                            || (selection == AsrModelSelection::Auto && language != "Hindi");
                        if expects_qwen {
                            assert_eq!(
                                chosen,
                                Some(AsrEngine::Qwen06B),
                                "{label}: installed Qwen must resolve for Auto/forced Qwen"
                            );
                        } else {
                            assert_eq!(
                                chosen, None,
                                "{label}: nothing permitted resolves with Qwen alone"
                            );
                        }
                    }
                    // The older two-file Qwen layout: not installed, so every
                    // cell resolves to None.
                    "older two-file Qwen only" => assert!(
                        chosen.is_none(),
                        "{label}: the two-file layout is not installed, nothing may resolve"
                    ),
                    other => unreachable!("unexpected installed set {other}"),
                }
            }
        }
    }
}

// -----------------------------------------------------------------------
// re_transcribe_fraction — the determinate progress mapping (pure, T4(a))
// -----------------------------------------------------------------------

/// The re-transcribe progress fraction is `samples_fed / total_kept_samples`,
/// clamped to `0.0..=1.0`; a zero total reports `1.0` (nothing to do is done);
/// an over-count clamps to `1.0`.
#[test]
fn re_transcribe_fraction_maps_fed_over_total() {
    assert_eq!(re_transcribe_fraction(0, 1000), 0.0, "start is 0.0");
    assert_eq!(re_transcribe_fraction(500, 1000), 0.5, "halfway is 0.5");
    assert_eq!(re_transcribe_fraction(1000, 1000), 1.0, "complete is 1.0");

    // Zero total (empty / all-pause audio) → 1.0 (done).
    assert_eq!(re_transcribe_fraction(0, 0), 1.0);
    assert_eq!(re_transcribe_fraction(10, 0), 1.0);

    // Over-count (a final-flush tick past the total) clamps to 1.0.
    assert_eq!(re_transcribe_fraction(1500, 1000), 1.0);

    // Quarter, three-quarters — within tolerance.
    assert!((re_transcribe_fraction(250, 1000) - 0.25).abs() < 1e-6);
    assert!((re_transcribe_fraction(750, 1000) - 0.75).abs() < 1e-6);
}

// -----------------------------------------------------------------------
// Test 1: zero-pad between two segments
// -----------------------------------------------------------------------

/// Accumulator must zero-pad the gap between two VAD segments so the
/// buffer length matches `(seg2.start_ms - seg1.start_ms) * 16`.
#[test]
fn accumulator_zero_pads_gap_between_two_segments() {
    let mut acc = Accumulator::new();

    // Segment 1: 0 – 1000 ms (1 s).
    let seg1_samples = vec![0.5f32; ms_to_samples(1000)];
    acc.append(0, 1000, &seg1_samples, None, false);

    // Segment 2: 2000 – 3000 ms (1 s). Gap = 1000 ms.
    let seg2_samples = vec![0.5f32; ms_to_samples(1000)];
    acc.append(2000, 3000, &seg2_samples, None, false);

    // Expected buffer: 3 s = 48_000 samples.
    let expected_len = ms_to_samples(3000);
    assert_eq!(
        acc.samples.len(),
        expected_len,
        "buffer length should be {} (3 s), got {}",
        expected_len,
        acc.samples.len()
    );

    // The gap (1 s, samples 16_000..32_000) must be silence.
    let gap_start = ms_to_samples(1000);
    let gap_end = ms_to_samples(2000);
    for s in &acc.samples[gap_start..gap_end] {
        assert!(
            s.abs() < 1e-6,
            "silence pad violated at offset [{gap_start}..{gap_end}]: {s}"
        );
    }
}

// -----------------------------------------------------------------------
// Test 2: gap capped at MAX_GAP_MS
// -----------------------------------------------------------------------

/// A 5 s gap between segments must be capped at MAX_GAP_MS (3 s).
#[test]
fn accumulator_caps_large_gap_at_max_gap_ms() {
    let mut acc = Accumulator::new();

    let seg1 = vec![0.5f32; ms_to_samples(1000)];
    acc.append(0, 1000, &seg1, None, false);

    // Segment 2 starts at 6000 ms — gap is 5000 ms, exceeds MAX_GAP_MS=3000 ms.
    let seg2 = vec![0.5f32; ms_to_samples(1000)];
    acc.append(6000, 7000, &seg2, None, false);

    // Buffer should be: 1 s speech + 3 s capped silence + 1 s speech = 5 s.
    let expected_len = ms_to_samples(1000) + ms_to_samples(MAX_GAP_MS) + ms_to_samples(1000);
    assert_eq!(
        acc.samples.len(),
        expected_len,
        "buffer should be capped to {expected_len} samples, got {}",
        acc.samples.len()
    );
}

// -----------------------------------------------------------------------
// Test 3: flush triggers on size
// -----------------------------------------------------------------------

/// A buffer at/over `FLUSH_MIN_SECS` must be flagged for a size-triggered
/// flush; one under it must not. Expressed relative to the constant so the
/// test stays honest if the threshold is retuned.
#[test]
fn accumulator_flush_triggers_on_size() {
    let flush_ms = (FLUSH_MIN_SECS * 1000.0) as u64;

    let mut under = Accumulator::new();
    let s = vec![0.0f32; ms_to_samples(flush_ms.saturating_sub(500))];
    under.append(0, flush_ms.saturating_sub(500), &s, None, false);
    assert!(
        under.duration_secs() < FLUSH_MIN_SECS,
        "sub-threshold buffer ({} s) should NOT trigger a size flush",
        under.duration_secs()
    );

    let mut over = Accumulator::new();
    let s = vec![0.0f32; ms_to_samples(flush_ms + 1000)];
    over.append(0, flush_ms + 1000, &s, None, false);
    assert!(
        over.duration_secs() >= FLUSH_MIN_SECS,
        "over-threshold buffer ({} s) must trigger a size flush at {} s",
        over.duration_secs(),
        FLUSH_MIN_SECS
    );
}

// -----------------------------------------------------------------------
// Test 4: flush triggers on latency
// -----------------------------------------------------------------------

/// After `LATENCY_WINDOW_SECS` of quiet (last_vad_end_at sufficiently old),
/// a non-empty sub-threshold buffer should be flushed so the live transcript
/// is not held back.
///
/// We don't sleep in the test; we set `last_vad_end_at` to a time well past
/// the window and check the elapsed condition directly.
#[test]
fn accumulator_flush_triggers_on_latency() {
    let mut acc = Accumulator::new();
    let seg = vec![0.0f32; ms_to_samples(1000)]; // 1 s — below flush_min
    acc.append(0, 1000, &seg, None, false);

    // Simulate elapsed time comfortably beyond the latency window.
    acc.last_vad_end_at = Some(Instant::now() - Duration::from_secs_f32(LATENCY_WINDOW_SECS + 2.0));

    let latency_window = Duration::from_secs_f32(LATENCY_WINDOW_SECS);
    let should_flush = !acc.is_empty()
        && acc
            .last_vad_end_at
            .map(|t| t.elapsed() >= latency_window)
            .unwrap_or(false);

    assert!(
        should_flush,
        "latency-window flush should trigger after >10 s of quiet"
    );
}

// -----------------------------------------------------------------------
// Test 5: proportional word allocation
// -----------------------------------------------------------------------

/// Untimed ASR output: one `Segment` with no word timestamps spanning the VAD
/// bounds, so `allocate_asr_segments` takes its proportional-by-duration path.
fn untimed_asr_chunk(text: &str, vad: &[(u64, u64)]) -> Vec<Segment> {
    vec![Segment {
        start_ms: vad.first().map_or(0, |v| v.0),
        end_ms: vad.last().map_or(0, |v| v.1),
        text: text.to_owned(),
        speaker_id: None,
        confidence: None,
        words: Vec::new(),
        shared_speakers: Vec::new(),
        asr: None,
    }]
}

/// Untimed allocation must produce N segments matching the VAD segment count,
/// and the total word count across all segments must equal the input text's.
#[test]
fn proportional_allocation_matches_vad_count_and_total_words() {
    let vad_segments = vec![(0u64, 1000u64), (1000, 3000), (3000, 4000)];
    let text = "alpha beta gamma delta epsilon zeta";
    let word_count = text.split_whitespace().count(); // 6

    let chunk = untimed_asr_chunk(text, &vad_segments);
    let segments = allocate_asr_segments(chunk, &vad_segments, &[None, None, None]);

    assert_eq!(
        segments.len(),
        vad_segments.len(),
        "segment count must match VAD segment count"
    );

    let total_words: usize = segments
        .iter()
        .map(|s| s.text.split_whitespace().count())
        .sum();
    assert_eq!(
        total_words, word_count,
        "total word count must be preserved across all sub-segments"
    );
}

// -----------------------------------------------------------------------
// Test 6: empty text still produces one Segment per VAD segment
// -----------------------------------------------------------------------

/// When the ASR produces empty text, allocation must still return one `Segment`
/// per VAD segment (timestamps preserved).
#[test]
fn proportional_allocation_empty_text_preserves_segment_count() {
    let vad_segments = vec![(0u64, 1000u64), (1000, 2000)];
    let chunk = untimed_asr_chunk("", &vad_segments);
    let segments = allocate_asr_segments(chunk, &vad_segments, &[None, None]);
    assert_eq!(segments.len(), 2);
    assert!(segments.iter().all(|s| s.text.is_empty()));
}

/// No VAD segments means no output segments, whatever the ASR text.
#[test]
fn allocation_empty_vad_yields_no_segments() {
    let chunk = untimed_asr_chunk("alpha beta", &[]);
    assert!(allocate_asr_segments(chunk, &[], &[]).is_empty());
}

// -----------------------------------------------------------------------
// Phase B: live speaker-label threading through the proportional re-split
// -----------------------------------------------------------------------

/// Each output `Segment.speaker_id` must equal the input live label at its
/// index, preserved positionally across the proportional TEXT re-split (the
/// re-split redistributes words but keeps one Segment per input vad_segment
/// in order).
#[test]
fn proportional_allocation_carries_live_labels_positionally() {
    let vad_segments = vec![(0u64, 1000u64), (1000, 3000), (3000, 4000)];
    let labels = vec![
        Some("A".to_string()),
        Some("B".to_string()),
        Some("A".to_string()),
    ];
    let chunk = untimed_asr_chunk("alpha beta gamma delta", &vad_segments);
    let segments = allocate_asr_segments(chunk, &vad_segments, &labels);
    assert_eq!(segments.len(), 3);
    assert_eq!(segments[0].speaker_id.as_deref(), Some("A"));
    assert_eq!(segments[1].speaker_id.as_deref(), Some("B"));
    assert_eq!(segments[2].speaker_id.as_deref(), Some("A"));
}

/// Regression guard: all-None labels → all-None speaker_id (today's
/// behaviour, i.e. live diarization off / unwired).
#[test]
fn proportional_allocation_all_none_labels_yields_all_none() {
    let vad_segments = vec![(0u64, 1000u64), (1000, 2000)];
    let chunk = untimed_asr_chunk("alpha beta", &vad_segments);
    let segments = allocate_asr_segments(chunk, &vad_segments, &[None, None]);
    assert_eq!(segments.len(), 2);
    assert!(segments.iter().all(|s| s.speaker_id.is_none()));
}

/// A `speaker_ids` slice SHORTER than `vad_segments` must yield `None` for
/// the missing tail rather than panicking — exercises the `.get(i)` guard.
#[test]
fn proportional_allocation_short_labels_yields_none_tail_no_panic() {
    let vad_segments = vec![(0u64, 1000u64), (1000, 2000), (2000, 3000)];
    // Only one label supplied for three segments.
    let labels = vec![Some("A".to_string())];
    let chunk = untimed_asr_chunk("a b c", &vad_segments);
    let segments = allocate_asr_segments(chunk, &vad_segments, &labels);
    assert_eq!(segments.len(), 3);
    assert_eq!(segments[0].speaker_id.as_deref(), Some("A"));
    assert_eq!(segments[1].speaker_id, None);
    assert_eq!(segments[2].speaker_id, None);
}

/// Mixed Some/None labels are preserved positionally.
#[test]
fn proportional_allocation_mixed_labels_preserved() {
    let vad_segments = vec![(0u64, 1000u64), (1000, 2000), (2000, 3000)];
    let labels = vec![Some("A".to_string()), None, Some("B".to_string())];
    let chunk = untimed_asr_chunk("x y z", &vad_segments);
    let segments = allocate_asr_segments(chunk, &vad_segments, &labels);
    assert_eq!(segments[0].speaker_id.as_deref(), Some("A"));
    assert_eq!(segments[1].speaker_id, None);
    assert_eq!(segments[2].speaker_id.as_deref(), Some("B"));
}

// -----------------------------------------------------------------------
// Phase B: Accumulator carries the speaker-label column in lockstep
// -----------------------------------------------------------------------

/// `append` pushes a label per segment; `drain` returns the label column in
/// lockstep with `vad_segments` (len equality invariant) and resets it.
#[test]
fn accumulator_carries_speaker_ids_in_lockstep_and_drains() {
    let mut acc = Accumulator::new();
    let s = vec![0.5f32; ms_to_samples(500)];
    acc.append(0, 500, &s, Some("A".to_string()), false);
    acc.append(500, 1000, &s, None, false);
    acc.append(1000, 1500, &s, Some("B".to_string()), false);

    assert_eq!(
        acc.speaker_ids.len(),
        acc.vad_segments.len(),
        "speaker_ids must stay in lockstep with vad_segments"
    );

    let (_samples, vad_segments, speaker_ids) = acc.drain();
    assert_eq!(vad_segments.len(), 3);
    assert_eq!(speaker_ids.len(), vad_segments.len());
    assert_eq!(speaker_ids[0].as_deref(), Some("A"));
    assert_eq!(speaker_ids[1], None);
    assert_eq!(speaker_ids[2].as_deref(), Some("B"));

    // drain reset the label column.
    assert!(acc.speaker_ids.is_empty(), "drain must reset speaker_ids");
    assert!(acc.vad_segments.is_empty(), "drain must reset vad_segments");
}

/// The gap-capping path (large inter-segment gap) must not perturb the
/// label/segment 1:1 correspondence — the label is tied to the segment, not
/// to the zero-padded samples.
#[test]
fn accumulator_gap_cap_preserves_label_correspondence() {
    let mut acc = Accumulator::new();
    let seg = vec![0.5f32; ms_to_samples(1000)];
    acc.append(0, 1000, &seg, Some("A".to_string()), false);
    // 5 s gap → capped at MAX_GAP_MS; label still rides segment 2.
    acc.append(6000, 7000, &seg, Some("B".to_string()), false);

    let (_samples, vad_segments, speaker_ids) = acc.drain();
    assert_eq!(speaker_ids.len(), vad_segments.len());
    assert_eq!(speaker_ids[0].as_deref(), Some("A"));
    assert_eq!(speaker_ids[1].as_deref(), Some("B"));
}

// -----------------------------------------------------------------------
// Test 7: dispatch_flush drop-oldest behaviour
// -----------------------------------------------------------------------

/// When `dispatch_flush` is called with a full queue (FLUSH_CHANNEL_CAP=4),
/// it must drop the OLDEST entry (front) and retain the newest (back).
#[test]
fn dispatch_flush_drops_oldest_when_queue_full() {
    use minutist_common::MeetingId;
    let flush_queue = FlushQueue::new();
    let meeting_id = MeetingId::new();

    // Fill the queue to capacity with payloads tagged by their index in
    // vad_segments[0].0 (start_ms) so we can identify which was dropped.
    for i in 0..FLUSH_CHANNEL_CAP {
        let payload = FlushPayload {
            samples: vec![0.0f32; 100],
            vad_segments: vec![(i as u64 * 1000, i as u64 * 1000 + 500)],
            speaker_ids: vec![None],
            meeting_id,
        };
        assert!(
            !dispatch_flush_pub(&flush_queue, payload),
            "no drop while filling below capacity"
        );
    }

    // No drop yet → the live transcript is still complete.
    assert!(
        !flush_queue
            .incomplete
            .load(std::sync::atomic::Ordering::Acquire),
        "incomplete must be false before any drop"
    );

    // Queue is now full (4 entries). Dispatching one more should drop index 0.
    let newest_start_ms = FLUSH_CHANNEL_CAP as u64 * 1000;
    let newest_payload = FlushPayload {
        samples: vec![0.0f32; 100],
        vad_segments: vec![(newest_start_ms, newest_start_ms + 500)],
        speaker_ids: vec![None],
        meeting_id,
    };
    assert!(
        dispatch_flush_pub(&flush_queue, newest_payload),
        "dispatching into a full queue must report a drop (backpressure)"
    );

    // Drain the queue and collect start_ms values.
    let deque = flush_queue.deque.lock().unwrap();
    let starts: Vec<u64> = deque.iter().map(|p| p.vad_segments[0].0).collect();

    // The oldest (start_ms = 0) must have been dropped.
    assert!(
        !starts.contains(&0),
        "oldest flush (start_ms=0) must have been dropped; got: {starts:?}"
    );
    // The newest must be present.
    assert!(
        starts.contains(&newest_start_ms),
        "newest flush (start_ms={newest_start_ms}) must be retained; got: {starts:?}"
    );
    // Queue must not exceed FLUSH_CHANNEL_CAP.
    assert_eq!(
        deque.len(),
        FLUSH_CHANNEL_CAP,
        "queue must remain at FLUSH_CHANNEL_CAP after drop-oldest; len={}",
        deque.len()
    );

    // The drop must flag the transcript incomplete so ipc-bridge runs a
    // background re-transcribe of the complete audio after stop.
    assert!(
        flush_queue
            .incomplete
            .load(std::sync::atomic::Ordering::Acquire),
        "dropping a pending flush must set incomplete"
    );
}

// -----------------------------------------------------------------------
// B3a: a dropped writer-channel send must flag `incomplete`
// -----------------------------------------------------------------------

/// A segment that fails to reach the writer (the `try_send` in
/// `process_flush_with_backend` returning `Err`, e.g. because the writer
/// task has already exited) was already broadcast to the live transcript,
/// so silently dropping it would let it vanish from `transcript.json`
/// forever. `incomplete` must be set so the post-stop re-transcribe
/// restores it from `audio.opus`.
#[test]
fn writer_send_failure_sets_incomplete() {
    let (event_tx, _event_rx) = broadcast::channel::<AppEvent>(16);
    // Capacity 1, and the receiver is dropped immediately, so `try_send`
    // fails with `Closed` regardless of capacity.
    let (writer_cmd_tx, writer_cmd_rx) = mpsc::channel::<WriterCommand>(1);
    drop(writer_cmd_rx);

    let incomplete = AtomicBool::new(false);
    let payload = FlushPayload {
        samples: vec![0.0f32; ms_to_samples(100)],
        vad_segments: vec![(0, 100)],
        speaker_ids: vec![None],
        meeting_id: MeetingId::new(),
    };
    let mut backend = crate::test_support::StubAsrBackend::new("hello");

    process_flush_with_backend(
        payload,
        &mut backend,
        &event_tx,
        &writer_cmd_tx,
        &incomplete,
    )
    .expect("a dropped writer send must not fail the flush itself");

    assert!(
        incomplete.load(Ordering::Acquire),
        "a dropped writer-channel send must flag the transcript incomplete"
    );
}

#[test]
fn stop_after_last_claim_marks_timeout_before_worker_writes() {
    let queue = FlushQueue::new();
    let worker = queue.consumer_clone();
    queue.deque.lock().unwrap().push_back(FlushPayload {
        samples: vec![0.0; ms_to_samples(100)],
        vad_segments: vec![(0, 100)],
        speaker_ids: vec![None],
        meeting_id: MeetingId::new(),
    });
    queue.close();

    // Stop runs immediately after dequeue, before the worker starts inference.
    let (payload, closed) = worker.claim_next();
    assert!(closed && payload.is_some());
    assert!(queue.deque.lock().unwrap().is_empty());
    assert!(!queue.incomplete.load(Ordering::Acquire));
    wait_for_claims(&queue, Duration::ZERO);
    assert!(queue.incomplete.load(Ordering::Acquire));
}

// -----------------------------------------------------------------------
// B3b: the ASR worker must drain a Notify-coalesced burst in one wakeup
// -----------------------------------------------------------------------

/// `tokio::sync::Notify` stores at most one permit: several `notify_one()`
/// calls issued before the worker is waiting collapse into a SINGLE
/// `notified().await` wakeup. A worker that pops only one queue item per
/// wakeup (the pre-fix shape) therefore leaves the rest of a burst parked
/// until some unrelated later push notifies again. This test enqueues five
/// payloads directly (bypassing `dispatch_flush`, which would call
/// `notify_one()` once per push — already coalesced to one permit by the
/// time the worker thread starts) and asserts the worker drains ALL of them
/// from that one wakeup, with no further push or notify.
#[test]
fn asr_worker_drains_full_burst_from_a_single_notify_wakeup() {
    const N: usize = 5;

    let flush_queue = FlushQueue::new();
    let meeting_id = MeetingId::new();

    // Enqueue the whole burst BEFORE the worker thread exists, so there is
    // no waiter yet: every `notify_one()` below coalesces into one stored
    // permit, reproducing the real runner's rapid-push burst pattern.
    for i in 0..N {
        let payload = FlushPayload {
            samples: vec![0.0f32; ms_to_samples(20)],
            vad_segments: vec![(i as u64 * 100, i as u64 * 100 + 20)],
            speaker_ids: vec![None],
            meeting_id,
        };
        flush_queue.deque.lock().unwrap().push_back(payload);
        flush_queue.notify.notify_one();
    }

    let (event_tx, _event_rx) = broadcast::channel::<AppEvent>(64);
    let (writer_cmd_tx, _writer_cmd_rx) = mpsc::channel::<WriterCommand>(64);

    let tmp = tempfile::tempdir().expect("tempdir");
    let (registry_event_tx, _) = broadcast::channel::<AppEvent>(16);
    let model_registry = Arc::new(
        ModelRegistry::new(tmp.path().to_path_buf(), Vec::new(), registry_event_tx)
            .expect("test ModelRegistry construction should not fail"),
    );

    let asr_config = resolve_asr_config(
        "English",
        AsrModelSelection::Auto,
        GpuAcceleration::Off,
        false,
        cpu_plan(),
    );
    let worker_queue = flush_queue.consumer_clone();
    let worker = std::thread::spawn(move || {
        run_asr_worker(
            worker_queue,
            Some(Box::new(crate::test_support::StubAsrBackend::new("hi"))),
            model_registry,
            asr_config,
            event_tx,
            writer_cmd_tx,
        );
    });

    // The fixed worker drains the whole burst from the ONE coalesced
    // notification without any further push/notify; `wait_all_processed`
    // (queue empty AND nothing in-flight) must go true well inside this
    // bound. Before the fix this timed out with 4 of 5 payloads still
    // queued, parked behind a `notified()` nobody was ever going to call
    // again.
    assert!(
        flush_queue.wait_all_processed(Duration::from_secs(2), Duration::from_millis(5)),
        "the worker must drain the full burst from a single notify wakeup"
    );

    // Let the worker exit cleanly and reclaim the thread.
    flush_queue.close();
    worker.join().expect("ASR worker thread must not panic");
}

// -----------------------------------------------------------------------
// pause_excluding_segments (TIMELINE-DRIFT #4)
// -----------------------------------------------------------------------

/// A buffer with no long silent run is one kept region spanning the whole
/// buffer, starting at excl_start_ms = 0.
#[test]
fn pause_excluding_no_pause_is_single_region() {
    // 2 s of "speech" (non-silent) with a SHORT (1 s) quiet gap in the
    // middle — below PAUSE_MIN_MS, so it must NOT split.
    let mut pcm = vec![0.5f32; ms_to_samples(1000)];
    pcm.extend(std::iter::repeat_n(0.0f32, ms_to_samples(1000))); // 1 s quiet < 4 s
    pcm.extend(std::iter::repeat_n(0.5f32, ms_to_samples(1000)));

    let regions = pause_excluding_segments(&pcm);
    assert_eq!(
        regions.len(),
        1,
        "short quiet gap must not split the buffer"
    );
    assert_eq!(regions[0].src_start, 0);
    assert_eq!(regions[0].src_end, pcm.len());
    assert_eq!(regions[0].excl_start_ms, 0);
}

/// A long near-silent run (a pause) splits the buffer into two kept regions,
/// and the second region's pause-EXCLUDING start equals the duration of the
/// FIRST region only — the pause contributes no pause-excluding time.
#[test]
fn pause_excluding_splits_on_long_silence_and_excludes_it() {
    // 1 s speech, 6 s pause (> PAUSE_MIN_MS = 4 s), 2 s speech.
    let speech_a = ms_to_samples(1000);
    let pause = ms_to_samples(6000);
    let speech_b = ms_to_samples(2000);

    let mut pcm = vec![0.5f32; speech_a];
    pcm.extend(std::iter::repeat_n(0.0f32, pause));
    pcm.extend(std::iter::repeat_n(0.5f32, speech_b));

    let regions = pause_excluding_segments(&pcm);
    assert_eq!(regions.len(), 2, "long pause must split into two regions");

    // Region 0: the first second of speech, starting at excl 0.
    assert_eq!(regions[0].src_start, 0);
    assert_eq!(regions[0].src_end, speech_a);
    assert_eq!(regions[0].excl_start_ms, 0);

    // Region 1: the post-pause speech. Its source start is AFTER the pause,
    // but its pause-EXCLUDING start is only 1000 ms (the kept duration of
    // region 0) — the 6 s pause is excluded from the timeline.
    assert_eq!(regions[1].src_start, speech_a + pause);
    assert_eq!(regions[1].src_end, pcm.len());
    assert_eq!(
        regions[1].excl_start_ms, 1000,
        "post-pause region must start at the pause-EXCLUDING offset (1 s), \
         not the pause-INCLUDING offset (7 s)"
    );
}

// -----------------------------------------------------------------------
// Phase B: build_online_diarizer — no-download/no-block guarantee
// -----------------------------------------------------------------------

/// `build_online_diarizer` must return `None` (not Err, no panic, no
/// network) when the embedding model is NOT `Available` in the registry —
/// proving the local-only/no-download start guarantee. The cache dir is an
/// empty tempdir, so the model is `Missing`.
#[test]
fn build_online_diarizer_returns_none_when_model_absent() {
    use minutist_common::{ModelFileEntry, ModelKind, ModelManifestEntry};

    let dir = tempfile::tempdir().expect("tempdir");
    let (event_tx, _rx) = broadcast::channel::<AppEvent>(16);

    // Manifest entry for the embedding model the live path resolves, but no
    // files are placed → status is Missing.
    let entry = ModelManifestEntry {
        id: minutist_common::model_for_purpose(minutist_common::ModelPurpose::DiarizeEmbedding)
            .id
            .clone(),
        kind: ModelKind::Diarize,
        purpose: None,
        runtime: Some(minutist_common::ModelRuntime {
            format: minutist_common::ModelFormat::SherpaOnnx,
            weights: "model.onnx".into(),
            projector: None,
        }),
        languages: Vec::new(),
        gpu_memory_bytes: None,
        display_name: "Embedding".into(),
        files: vec![ModelFileEntry {
            filename: "model.onnx".into(),
            url: "http://example.com/model.onnx".into(),
            size: 10,
            sha256: "00".repeat(32),
        }],
        total_size_bytes: 10,
        license: "apache-2.0".into(),
    };

    let registry =
        ModelRegistry::new(dir.path().to_path_buf(), vec![entry], event_tx).expect("registry");

    // Must be None, and must not have downloaded anything or panicked.
    let result = build_online_diarizer(&registry);
    assert!(
        result.is_none(),
        "build_online_diarizer must return None when the embedding model is absent"
    );
}

// -----------------------------------------------------------------------
// pcm_window_for_excluding_range (W1, Phase 9 — gating)
// -----------------------------------------------------------------------

/// A window wholly inside a single kept region maps to the matching PCM
/// sample range on the pause-INCLUDING clock (no pause present).
#[test]
fn pcm_window_maps_within_single_region() {
    let pcm = vec![0.5f32; ms_to_samples(5000)]; // 5 s, no pause
                                                 // Excluding window [1000, 2000) ms.
    let range = pcm_window_for_excluding_range(&pcm, 1000, 2000).expect("range");
    assert_eq!(range.start, ms_to_samples(1000));
    assert_eq!(range.end, ms_to_samples(2000));
}

/// W1 GATING: a window whose START lands in the POST-pause region must map
/// onto the pause-INCLUDING samples AFTER the skipped pause, not the
/// pause-excluding offset — proving the clock conversion, not a passthrough.
#[test]
fn pcm_window_maps_post_pause_window_onto_including_clock() {
    // 1 s speech, 6 s pause (> 4 s threshold), 3 s speech.
    let speech_a = ms_to_samples(1000);
    let pause = ms_to_samples(6000);
    let speech_b = ms_to_samples(3000);
    let mut pcm = vec![0.5f32; speech_a];
    pcm.extend(std::iter::repeat_n(0.0f32, pause));
    pcm.extend(std::iter::repeat_n(0.5f32, speech_b));

    // The post-pause region starts at pause-EXCLUDING 1000 ms. A window
    // [1500, 2500) ms (excluding clock) is 500..1500 ms INTO the post-pause
    // region, i.e. pause-INCLUDING samples [speech_a + pause + 500ms,
    // speech_a + pause + 1500ms).
    let range = pcm_window_for_excluding_range(&pcm, 1500, 2500).expect("range");
    assert_eq!(range.start, speech_a + pause + ms_to_samples(500));
    assert_eq!(range.end, speech_a + pause + ms_to_samples(1500));
    // Confirm the slice is over the post-pause SPEECH (non-silent), proving
    // the pause was skipped rather than sliced.
    assert!(pcm[range.start..range.end].iter().all(|s| s.abs() > 0.1));
}

/// W1 GATING: a window that STRADDLES a pause is clamped to the kept region
/// containing its start (the documented v1 clamp decision — no concatenation
/// across the pause seam).
#[test]
fn pcm_window_straddling_a_pause_clamps_to_first_region() {
    let speech_a = ms_to_samples(2000); // pause-excl [0, 2000)
    let pause = ms_to_samples(6000);
    let speech_b = ms_to_samples(2000); // pause-excl [2000, 4000)
    let mut pcm = vec![0.5f32; speech_a];
    pcm.extend(std::iter::repeat_n(0.0f32, pause));
    pcm.extend(std::iter::repeat_n(0.5f32, speech_b));

    // Window [1000, 3000) ms straddles the pause (region 0 ends at excl
    // 2000). It must clamp to region 0: [1000ms .. 2000ms] of region 0,
    // i.e. PCM samples [1000ms, 2000ms) — never crossing into region 1.
    let range = pcm_window_for_excluding_range(&pcm, 1000, 3000).expect("range");
    assert_eq!(range.start, ms_to_samples(1000));
    assert_eq!(range.end, speech_a, "must clamp at the first region's end");
}

/// A window past the end of all kept audio yields `None` (out of range).
#[test]
fn pcm_window_out_of_range_is_none() {
    let pcm = vec![0.5f32; ms_to_samples(1000)];
    assert!(pcm_window_for_excluding_range(&pcm, 5000, 6000).is_none());
}

/// B2: the cached-region path ([`excluding_range_to_pcm_slice`] against a
/// [`pause_excluding_segments`] table computed ONCE) must yield exactly the
/// same window as the per-call path ([`pcm_window_for_excluding_range`],
/// which recomputes the region scan every call) for every one of several
/// requests over the SAME meeting — including a request that straddles a
/// pause and one that is out of range. Guards the B2 refactor: callers that
/// switched from the recomputing form to the cached form (the per-segment /
/// per-cut loops in `lib.rs`) must observe bit-identical windows.
#[test]
fn cached_region_path_matches_per_call_path_across_many_requests() {
    // 2 s speech, 6 s pause (> PAUSE_MIN_MS), 3 s speech, 5 s pause, 1 s speech.
    let mut pcm = vec![0.5f32; ms_to_samples(2000)];
    pcm.extend(std::iter::repeat_n(0.0f32, ms_to_samples(6000)));
    pcm.extend(std::iter::repeat_n(0.5f32, ms_to_samples(3000)));
    pcm.extend(std::iter::repeat_n(0.0f32, ms_to_samples(5000)));
    pcm.extend(std::iter::repeat_n(0.5f32, ms_to_samples(1000)));

    let regions = pause_excluding_segments(&pcm);

    let requests: &[(u64, u64)] = &[
        (0, 1000),          // wholly inside region 0
        (1500, 2500),       // straddles the region 0 → region 1 pause
        (2000, 4000),       // wholly inside region 1 (post first pause)
        (2000, 10_000),     // straddles the region 1 → region 2 pause
        (3000, 3100),       // inside region 2 (post second pause)
        (100_000, 101_000), // out of range
    ];

    for &(start_ms, end_ms) in requests {
        let cached = excluding_range_to_pcm_slice(&regions, start_ms, end_ms);
        let per_call = pcm_window_for_excluding_range(&pcm, start_ms, end_ms);
        assert_eq!(
            cached, per_call,
            "cached vs per-call mismatch for window [{start_ms}, {end_ms})"
        );
    }
}

// -----------------------------------------------------------------------
// pcm16_wav (the transcript "play segment" clip encoder)
// -----------------------------------------------------------------------

/// The encoded buffer is a well-formed 16 kHz mono PCM16 WAV: a 44-byte
/// header carrying the canonical RIFF/WAVE fields, one little-endian i16 per
/// input sample, and a `data` length matching the sample count. Samples are
/// clamped to [-1, 1] before scaling, so an out-of-range f32 saturates rather
/// than wrapping.
#[test]
fn pcm16_wav_header_and_samples_are_canonical() {
    // 0.0 → 0, 1.0 → 32767, -1.0 → -32767, and 2.0 clamps to 32767.
    let samples = [0.0f32, 1.0, -1.0, 2.0];
    let wav = pcm16_wav(&samples);

    assert_eq!(
        wav.len(),
        44 + samples.len() * 2,
        "44-byte header + 2 B/sample"
    );
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    assert_eq!(&wav[12..16], b"fmt ");
    assert_eq!(u32::from_le_bytes([wav[16], wav[17], wav[18], wav[19]]), 16); // PCM fmt size
    assert_eq!(u16::from_le_bytes([wav[20], wav[21]]), 1); // PCM
    assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 1); // mono
    assert_eq!(
        u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]),
        SAMPLE_RATE_HZ as u32,
    );
    assert_eq!(u16::from_le_bytes([wav[34], wav[35]]), 16); // bits/sample
    assert_eq!(&wav[36..40], b"data");
    let data_len = u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]);
    assert_eq!(data_len as usize, samples.len() * 2);
    assert_eq!(
        u32::from_le_bytes([wav[4], wav[5], wav[6], wav[7]]),
        36 + data_len,
    );

    let decoded: Vec<i16> = wav[44..]
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]))
        .collect();
    assert_eq!(decoded, vec![0, 32767, -32767, 32767]);
}

/// Trailing/leading pause padding is excluded; a pause at the very start
/// shifts the first kept region's source start without consuming
/// pause-excluding time.
#[test]
fn pause_excluding_handles_leading_pause() {
    let pause = ms_to_samples(5000);
    let speech = ms_to_samples(1000);
    let mut pcm = vec![0.0f32; pause];
    pcm.extend(std::iter::repeat_n(0.5f32, speech));

    let regions = pause_excluding_segments(&pcm);
    assert_eq!(regions.len(), 1);
    assert_eq!(regions[0].src_start, pause, "leading pause must be skipped");
    assert_eq!(regions[0].excl_start_ms, 0);
}

// -----------------------------------------------------------------------
// snap_to_energy_min (#0015 phase 4)
// -----------------------------------------------------------------------

/// A speech–silence–speech buffer snaps the cut into the silent valley: the
/// returned argmin window sits inside the near-silent run, not in either
/// speech burst.
#[test]
fn snap_finds_the_silence_valley() {
    // 200 ms speech, 60 ms silence, 200 ms speech.
    let a = ms_to_samples(200);
    let gap = ms_to_samples(60);
    let b = ms_to_samples(200);
    let mut pcm = vec![0.5f32; a];
    pcm.extend(std::iter::repeat_n(0.0f32, gap));
    pcm.extend(std::iter::repeat_n(0.5f32, b));

    // Cut nominally at the speech/silence boundary; search ±150 ms.
    let cut = a;
    let snapped = snap_to_energy_min(&pcm, cut, 150).expect("a clear minimum exists");
    // The argmin window must fall within the silent run [a, a + gap).
    assert!(
        snapped >= a && snapped < a + gap,
        "snap {snapped} must land in the silent valley [{a}, {})",
        a + gap
    );
}

/// Constant-energy audio has no clear minimum → `None` (keep-whole). The
/// relative-RMS floor rejects a flat span as continuous/overlapping speech.
#[test]
fn snap_returns_none_on_constant_energy() {
    let pcm = vec![0.5f32; ms_to_samples(500)];
    let cut = ms_to_samples(250);
    assert!(
        snap_to_energy_min(&pcm, cut, 150).is_none(),
        "a flat-energy span has no boundary to snap to"
    );
}

/// A degenerate search span (window shorter than one RMS window) → `None`.
#[test]
fn snap_returns_none_on_tiny_span() {
    let pcm = vec![0.5f32; ms_to_samples(100)];
    // window_ms = 1 → ±1 ms span (16 samples each side), below the 5 ms RMS
    // window, so there is no usable analysis window.
    assert!(snap_to_energy_min(&pcm, ms_to_samples(50), 1).is_none());
}

// -----------------------------------------------------------------------
// excluding_ms_for_pcm_sample_in_regions — the PCM→excluding-ms inverse
// (#0015 phase 4)
// -----------------------------------------------------------------------

/// Inside a single kept region (no pause) the inverse is the straight
/// sample→ms conversion: PCM sample N maps to N/16 ms on the excluding clock.
#[test]
fn inverse_maps_within_single_region() {
    let pcm = vec![0.5f32; ms_to_samples(5000)];
    let regions = pause_excluding_segments(&pcm);
    assert_eq!(
        excluding_ms_for_pcm_sample_in_regions(&regions, ms_to_samples(1500)),
        1500
    );
    assert_eq!(excluding_ms_for_pcm_sample_in_regions(&regions, 0), 0);
}

/// CLOCK REGRESSION GUARD: with a ≥4 s pause, the forward map and the inverse
/// round-trip. A post-pause excluding-ms maps to a pause-INCLUDING PCM sample
/// (forward), and that sample maps back to the SAME excluding-ms (inverse) —
/// proving a split sub-clip's `start_ms` lands on the transcript clock, not
/// inflated by the skipped pause padding.
#[test]
fn inverse_round_trips_across_a_long_pause() {
    // 2 s speech, 6 s pause (> PAUSE_MIN_MS = 4 s), 3 s speech.
    let speech_a = ms_to_samples(2000);
    let pause = ms_to_samples(6000);
    let speech_b = ms_to_samples(3000);
    let mut pcm = vec![0.5f32; speech_a];
    pcm.extend(std::iter::repeat_n(0.0f32, pause));
    pcm.extend(std::iter::repeat_n(0.5f32, speech_b));
    let regions = pause_excluding_segments(&pcm);

    // Post-pause excluding clock: region 2 starts at excluding 2000 ms. Pick a
    // point 1000 ms into it → excluding 3000 ms.
    let excl_ms = 3000u64;
    let range =
        pcm_window_for_excluding_range(&pcm, excl_ms, excl_ms + 100).expect("forward range");
    // The forward map lands on pause-INCLUDING samples AFTER the pause.
    assert_eq!(range.start, speech_a + pause + ms_to_samples(1000));
    // The inverse takes that PCM sample back to the SAME excluding ms.
    assert_eq!(
        excluding_ms_for_pcm_sample_in_regions(&regions, range.start),
        excl_ms
    );

    // A sample INSIDE the skipped pause clamps to the pre-pause region end
    // (excluding 2000 ms — the instant the clock froze).
    let mid_pause = speech_a + ms_to_samples(3000);
    assert_eq!(
        excluding_ms_for_pcm_sample_in_regions(&regions, mid_pause),
        2000
    );
}

// ---------------------------------------------------------------------------
// Force-split continuations are not flushed apart
// ---------------------------------------------------------------------------

/// A segment the VAD force-split must not trigger a size flush: its
/// continuation abuts it, and cutting the ASR batch there hands the model two
/// acoustic halves of the word spanning the join (issue 0074).
#[test]
fn accumulator_defers_size_flush_across_a_force_split() {
    let mut acc = Accumulator::new();

    // 10 s force-split segment: over FLUSH_MIN_SECS, but the speech continues.
    let seg = vec![0.5f32; ms_to_samples(10_000)];
    acc.append(0, 10_000, &seg, None, true);
    assert!(
        !acc.should_size_flush(),
        "a force-split segment must not trigger a size flush at {} s",
        acc.duration_secs()
    );

    // The continuation ends at a genuine end of speech, so now it may flush.
    let cont = vec![0.5f32; ms_to_samples(4_000)];
    acc.append(10_000, 14_000, &cont, None, false);
    assert!(
        acc.should_size_flush(),
        "a genuine segment end past FLUSH_MIN_SECS must flush"
    );
}

/// The deferral yields at MAX_FLUSH_SECS so an unbroken monologue, which
/// force-splits every `max_segment_ms`, cannot grow the batch without limit.
#[test]
fn accumulator_force_split_deferral_yields_at_the_ceiling() {
    let mut acc = Accumulator::new();
    let seg = vec![0.5f32; ms_to_samples(10_000)];

    acc.append(0, 10_000, &seg, None, true);
    acc.append(10_000, 20_000, &seg, None, true);
    assert!(!acc.should_size_flush(), "20 s is still under the ceiling");

    acc.append(20_000, 30_000, &seg, None, true);
    assert!(
        acc.should_size_flush(),
        "the buffer reached {} s and must flush despite the continuation",
        acc.duration_secs()
    );

    // Draining clears the deferral so the next batch starts clean.
    let _ = acc.drain();
    let short = vec![0.5f32; ms_to_samples(4_000)];
    acc.append(30_000, 34_000, &short, None, false);
    assert!(acc.should_size_flush());
}

/// An ordinary segment past FLUSH_MIN_SECS still flushes immediately, so the
/// live transcript is not delayed on normal conversational speech.
#[test]
fn accumulator_size_flush_unchanged_for_ordinary_segments() {
    let mut acc = Accumulator::new();
    let short = vec![0.5f32; ms_to_samples(2_000)];
    acc.append(0, 2_000, &short, None, false);
    assert!(!acc.should_size_flush(), "2 s is under FLUSH_MIN_SECS");
    acc.append(2_000, 4_000, &short, None, false);
    assert!(acc.should_size_flush(), "4 s is over FLUSH_MIN_SECS");
}

// -----------------------------------------------------------------------
// B3c: a failed live transcript write must flag `incomplete`
// -----------------------------------------------------------------------

/// The late-writer failure shape: the ASR worker sends a segment back to the
/// runner, but the runner's `MeetingWriter` refuses the write because its
/// `transcript.json` has become unwritable. The segment was already broadcast
/// to the live transcript, so without the flag it would vanish from
/// `transcript.json` forever. `drain_writer_commands` must set the shared
/// `incomplete` flag so `stop()` → `take_transcript_incomplete()` triggers the
/// post-stop re-transcribe that restores the missing text from `audio.opus`.
///
/// The failure is injected by deleting the meeting folder's parent after the
/// writer opened: the transcript's atomic rewrite then fails at its temp-write
/// step. The same injection works on every platform.
#[test]
fn writer_append_failure_flags_incomplete() {
    let dir = tempfile::tempdir().expect("tempdir");
    let meeting_id = MeetingId::new();
    let mut writer = persistence::MeetingWriter::open(
        dir.path(),
        meeting_id,
        minutist_common::AudioFormat {
            codec: "opus".to_string(),
            sample_rate: 16_000,
            channels: 1,
            bitrate_kbps: Some(32),
        },
    )
    .expect("open writer");

    let (writer_cmd_tx, mut writer_cmd_rx) = mpsc::channel::<WriterCommand>(4);
    writer_cmd_tx
        .try_send(WriterCommand::WriteSegment(Segment {
            start_ms: 0,
            end_ms: 1_000,
            text: "late segment".to_string(),
            speaker_id: None,
            confidence: None,
            words: Vec::new(),
            shared_speakers: Vec::new(),
            asr: None,
        }))
        .expect("queue the write");
    drop(writer_cmd_tx);

    // Break the transcript's parent directory so the atomic rewrite fails.
    let meeting_dir = dir.path().join(meeting_id.0.to_string());
    std::fs::remove_dir_all(&meeting_dir).expect("remove meeting folder");

    let incomplete = AtomicBool::new(false);
    drain_writer_commands(&mut writer_cmd_rx, &mut writer, &incomplete);

    assert!(
        incomplete.load(Ordering::Acquire),
        "a failed live transcript write must flag the transcript incomplete"
    );
}
