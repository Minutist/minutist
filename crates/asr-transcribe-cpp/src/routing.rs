//! Language routing for Auto mode in `asr-transcribe-cpp`.
//!
//! [`Router`] listens to audio only, never to transcript text. It gathers
//! voiced samples into disjoint six-second windows, asks a language identifier
//! for the unrestricted ranking of each window, and decides which engine decodes
//! the speech: Cohere Transcribe for its languages, Parakeet Ultra for the
//! rest. The caller runs [`Router::observe`] once per voiced VAD chunk and
//! decodes exactly once with the returned [`Decision`].
//!
//! Policy:
//! - A window is confident when its top candidate has probability >= 0.9 and
//!   leads the unrestricted runner-up by >= 0.8. Anything else is weak. When
//!   Russian ranks first, the Belarusian probability counts toward it.
//! - A route changes only after two consecutive confident windows agree. A
//!   single window never switches the engine or the language hint.
//! - Weak evidence clears a language hint, which is stale by then, but keeps
//!   the engine: the engine still decodes this speech.
//! - Confident evidence for another language clears a committed hint at once,
//!   keeping the engine until that language is confirmed.
//! - Windows naming different languages within one chunk decode that chunk
//!   without a hint, on one engine that covers all of them.
//! - While no hint is set, confident languages that alternate use Auto on one
//!   engine: Cohere when every language involved is Cohere-supported, Ultra
//!   otherwise.
//! - A language that neither engine supports, confirmed by two consecutive
//!   windows, is an actionable `AppError::Unsupported` asking for a manual model
//!   choice. A single such window is not an error.
//! - `estimate` carries the latest unconfirmed identification for provenance.
//!   It is never reported as a detected language.
//!
//! Parakeet Ultra never receives a recogniser language hint (it fails natively
//! with status 10 on any hint, including `"auto"`); its `Decision::language`
//! is routing provenance only.

use minutist_common::{cohere_supports, parakeet_ultra_supports, AppError, AppResult};

/// Evidence window: six seconds of 16 kHz mono audio.
const WINDOW_SAMPLES: usize = 6 * 16_000;
/// Minimum probability of the top candidate for a confident window.
const MIN_PROBABILITY: f32 = 0.9;
/// Minimum lead of the top candidate over the unrestricted runner-up.
const MIN_MARGIN: f32 = 0.8;
/// Consecutive confident windows that must agree before a route changes.
const REQUIRED_WINDOWS: u32 = 2;
/// Chunks quieter than RMS 0.005 (about -46 dBFS) carry no language evidence.
const SILENCE_MEAN_SQUARE: f64 = 0.005 * 0.005;

/// Routing decision after an observation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Decision {
    /// Decode with Parakeet Ultra instead of Cohere Transcribe.
    pub use_ultra: bool,
    /// Language hint for the decoder. `None` lets the chosen engine auto-detect.
    /// Never sent to Ultra, which rejects any hint natively; for Ultra it is
    /// routing provenance only.
    pub language: Option<String>,
    /// Latest unconfirmed identification, for provenance only.
    pub estimate: Option<String>,
}

/// Auto-mode language router. Holds at most one partial window of evidence.
#[derive(Debug)]
pub(crate) struct Router {
    decision: Decision,
    /// Partial evidence window. Never longer than `WINDOW_SAMPLES`.
    window: Vec<f32>,
    /// Language of the open run of confident windows, and the run length.
    pending: Option<(String, u32)>,
}

impl Default for Router {
    fn default() -> Self {
        Self {
            decision: Decision::default(),
            window: Vec::with_capacity(WINDOW_SAMPLES),
            pending: None,
        }
    }
}

impl Router {
    /// Feed one voiced chunk and return the routing decision to use for decoding.
    ///
    /// `identify` receives exactly one complete six-second window and returns
    /// the unrestricted ranking of `(language, probability)` candidates. Errors
    /// from `identify` and the unsupported-language error are returned as is.
    pub(crate) fn observe(
        &mut self,
        samples: &[f32],
        mut identify: impl FnMut(&[f32]) -> AppResult<Vec<(String, f32)>>,
    ) -> AppResult<Decision> {
        let energy: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
        if energy < SILENCE_MEAN_SQUARE * samples.len() as f64 {
            return Ok(self.decision.clone());
        }

        let mut rest = samples;
        // Distinct confident languages among this chunk's windows.
        let mut heard: Vec<String> = Vec::new();
        while !rest.is_empty() {
            let take = (WINDOW_SAMPLES - self.window.len()).min(rest.len());
            let (head, tail) = rest.split_at(take);
            self.window.extend_from_slice(head);
            rest = tail;

            if self.window.len() == WINDOW_SAMPLES {
                let ranked = identify(self.window.as_slice());
                self.window.clear();
                let verdict = score(&ranked?);
                if let Verdict::Confident(lang) = &verdict {
                    if !heard.contains(lang) {
                        heard.push(lang.clone());
                    }
                }
                self.apply(verdict)?;
            }
        }

        let mut decision = self.decision.clone();
        // Windows naming different languages in one chunk must not force one
        // hint onto all of it: decode with Auto on one engine covering them all.
        if heard.len() > 1 {
            decision.language = None;
            decision.use_ultra = !heard.iter().all(|l| cohere_supports(l));
        }
        Ok(decision)
    }

    fn apply(&mut self, verdict: Verdict) -> AppResult<()> {
        let lang = match verdict {
            Verdict::Weak => {
                self.pending = None;
                self.decision.estimate = None;
                self.decision.language = None;
                return Ok(());
            }
            Verdict::Confident(lang) => lang,
        };

        let previous = self.decision.estimate.replace(lang.clone());
        let run = match self.pending.take() {
            Some((pending, run)) if pending == lang => run + 1,
            _ => 1,
        };
        self.pending = Some((lang.clone(), run));

        if run >= REQUIRED_WINDOWS {
            return match engine_for(&lang) {
                Some(use_ultra) => {
                    self.decision.use_ultra = use_ultra;
                    self.decision.language = Some(lang);
                    Ok(())
                }
                None => Err(AppError::Unsupported {
                    context: format!(
                        "detected language '{lang}' is supported by neither Cohere Transcribe nor Parakeet Ultra; select a model manually in Settings"
                    ),
                }),
            };
        }

        // Confident evidence against a committed hint drops the hint now; the
        // engine stays until the new language is confirmed.
        let had_hint = self.decision.language.take().is_some();

        // Alternating languages with no committed hint: one engine, Auto language.
        if let Some(previous) = previous.filter(|p| *p != lang) {
            if !had_hint {
                self.decision.use_ultra = !(cohere_supports(&previous) && cohere_supports(&lang));
            }
        }
        Ok(())
    }
}

#[derive(Debug, PartialEq)]
enum Verdict {
    Weak,
    Confident(String),
}

/// Score one window's unrestricted ranking. The runner-up is taken before any
/// language filtering, so a supported language cannot mask an unsupported one.
fn score(ranked: &[(String, f32)]) -> Verdict {
    let finite = || ranked.iter().filter(|(_, p)| p.is_finite());
    let Some((lang, top)) = finite().reduce(|best, c| if c.1 > best.1 { c } else { best }) else {
        return Verdict::Weak;
    };
    // VoxLingua107 often splits Russian speech between `ru` and `be`.
    let counts_as_top = |other: &str| lang == "ru" && other == "be";
    let mut probability = *top;
    let mut runner_up = 0.0_f32;
    for (other, p) in finite().filter(|(other, _)| other != lang) {
        if counts_as_top(other) {
            probability += p;
        } else {
            runner_up = runner_up.max(*p);
        }
    }
    if probability >= MIN_PROBABILITY && probability - runner_up >= MIN_MARGIN {
        Verdict::Confident(lang.clone())
    } else {
        Verdict::Weak
    }
}

/// `Some(use_ultra)` for the engine that decodes `language`, or `None` when
/// neither engine supports it. Cohere is preferred where both support it.
fn engine_for(language: &str) -> Option<bool> {
    if cohere_supports(language) {
        Some(false)
    } else if parakeet_ultra_supports(language) {
        Some(true)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    const VOICED: f32 = 0.1;

    fn voiced(n: usize) -> Vec<f32> {
        vec![VOICED; n]
    }

    /// `lang` at `p`, with an unrelated low-probability runner-up.
    fn ranked(lang: &str, p: f32) -> Vec<(String, f32)> {
        vec![(lang.to_owned(), p), ("zz".to_owned(), 0.02)]
    }

    fn confident(lang: &str) -> Vec<(String, f32)> {
        ranked(lang, 0.95)
    }

    /// Observe one full window of voiced audio identified as `result`.
    fn window(router: &mut Router, result: Vec<(String, f32)>) -> Decision {
        router
            .observe(&voiced(WINDOW_SAMPLES), |_| Ok(result.clone()))
            .expect("observe")
    }

    fn route(use_ultra: bool, language: Option<&str>, estimate: Option<&str>) -> Decision {
        Decision {
            use_ultra,
            language: language.map(str::to_owned),
            estimate: estimate.map(str::to_owned),
        }
    }

    #[test]
    fn short_chunks_accumulate_without_identifying() {
        let mut router = Router::default();
        let calls = Cell::new(0u32);
        for _ in 0..3 {
            let d = router
                .observe(&voiced(16_000), |_| {
                    calls.set(calls.get() + 1);
                    Ok(confident("ru"))
                })
                .expect("observe");
            assert_eq!(d, Decision::default());
        }
        assert_eq!(calls.get(), 0);
    }

    #[test]
    fn silence_is_ignored() {
        let mut router = Router::default();
        let calls = Cell::new(0u32);
        let d = router
            .observe(&vec![0.0; WINDOW_SAMPLES * 2], |_| {
                calls.set(calls.get() + 1);
                Ok(confident("ru"))
            })
            .expect("observe");
        assert_eq!(calls.get(), 0);
        assert_eq!(d, Decision::default());
    }

    #[test]
    fn windows_are_six_seconds_and_span_chunk_boundaries() {
        let mut router = Router::default();
        let calls = Cell::new(0u32);
        let identify = |w: &[f32]| -> AppResult<Vec<(String, f32)>> {
            assert_eq!(w.len(), WINDOW_SAMPLES);
            calls.set(calls.get() + 1);
            Ok(confident("en"))
        };
        // 2.5 windows: two complete windows, the remainder stays buffered.
        router
            .observe(&voiced(WINDOW_SAMPLES * 2 + 48_000), identify)
            .expect("observe");
        assert_eq!(calls.get(), 2);
        // Completing the buffered remainder yields the third window.
        router.observe(&voiced(48_000), identify).expect("observe");
        assert_eq!(calls.get(), 3);
        assert!(router.window.is_empty());
    }

    #[test]
    fn single_confident_window_does_not_switch() {
        let mut router = Router::default();
        let d = window(&mut router, confident("ru"));
        assert_eq!(d, route(false, None, Some("ru")));
    }

    #[test]
    fn russian_switches_to_ultra_after_two_windows() {
        let mut router = Router::default();
        window(&mut router, confident("ru"));
        let d = window(&mut router, confident("ru"));
        assert_eq!(d, route(true, Some("ru"), Some("ru")));
    }

    #[test]
    fn belarusian_counts_toward_russian_only_when_russian_ranks_first() {
        let pair =
            |first: &str, second: &str| vec![(first.to_owned(), 0.55), (second.to_owned(), 0.42)];
        assert_eq!(score(&pair("ru", "be")), Verdict::Confident("ru".into()));
        assert_eq!(score(&pair("be", "ru")), Verdict::Weak);
        assert_eq!(score(&pair("ru", "uk")), Verdict::Weak);
        assert_eq!(score(&confident("be")), Verdict::Confident("be".into()));
    }

    #[test]
    fn hindi_is_not_supported_by_any_route_engine() {
        // Nemotron 3.5 ASR qualifies Hindi/Turkish/Norwegian Bokmål but is not
        // wired into routing yet: a confirmed Hindi window is an actionable
        // unsupported-language error, not a silent switch.
        let mut router = Router::default();
        window(&mut router, confident("hi"));
        let err = router
            .observe(&voiced(WINDOW_SAMPLES), |_| Ok(confident("hi")))
            .expect_err("sustained Hindi must fail until Nemotron is wired");
        match err {
            AppError::Unsupported { context } => {
                assert!(context.contains("hi"), "{context}");
                assert!(context.contains("Settings"), "{context}");
            }
            other => panic!("expected Unsupported, got {other:?}"),
        }
    }

    #[test]
    fn cohere_language_switches_with_hint_after_two_windows() {
        let mut router = Router::default();
        window(&mut router, confident("en"));
        let d = window(&mut router, confident("en"));
        assert_eq!(d, route(false, Some("en"), Some("en")));
    }

    #[test]
    fn low_probability_is_weak() {
        let mut router = Router::default();
        window(&mut router, ranked("ru", 0.85));
        let d = window(&mut router, ranked("ru", 0.85));
        assert_eq!(d, Decision::default());
    }

    #[test]
    fn runner_up_is_scored_before_filtering() {
        // Top is unsupported, but the unrestricted runner-up is close: weak,
        // so neither a switch nor an unsupported-language error.
        let mut router = Router::default();
        let close = vec![("sw".to_owned(), 0.95), ("ru".to_owned(), 0.9)];
        window(&mut router, close.clone());
        let d = window(&mut router, close);
        assert_eq!(d, Decision::default());
    }

    #[test]
    fn noisy_evidence_resets_stale_hint_but_keeps_engine() {
        let mut router = Router::default();
        window(&mut router, confident("ru"));
        window(&mut router, confident("ru"));
        let d = window(&mut router, ranked("ru", 0.6));
        assert_eq!(d, route(true, None, None));
    }

    #[test]
    fn conflicting_window_drops_hint_but_keeps_engine() {
        let mut router = Router::default();
        window(&mut router, confident("ru"));
        window(&mut router, confident("ru"));
        let d = window(&mut router, confident("en"));
        assert_eq!(d, route(true, None, Some("en")));
        // Confirmation switches the engine and restores the hint.
        assert_eq!(
            window(&mut router, confident("en")),
            route(false, Some("en"), Some("en"))
        );
    }

    /// Decode one chunk made of one window per entry of `langs`.
    fn chunk_of(router: &mut Router, langs: &[&str]) -> Decision {
        let calls = Cell::new(0usize);
        router
            .observe(&voiced(WINDOW_SAMPLES * langs.len()), |_| {
                let lang = langs[calls.get()];
                calls.set(calls.get() + 1);
                Ok(confident(lang))
            })
            .expect("observe")
    }

    #[test]
    fn mixed_windows_in_one_chunk_do_not_force_a_hint() {
        let mut router = Router::default();
        let d = chunk_of(&mut router, &["fr", "en", "en"]);
        assert_eq!(d, route(false, None, Some("en")));
        // The next single-language chunk confirms the hint.
        assert_eq!(
            window(&mut router, confident("en")),
            route(false, Some("en"), Some("en"))
        );
    }

    #[test]
    fn chunk_with_ultra_and_cohere_languages_uses_ultra_auto() {
        let mut router = Router::default();
        window(&mut router, confident("en"));
        window(&mut router, confident("en"));
        let d = chunk_of(&mut router, &["ru", "en"]);
        assert_eq!(d, route(true, None, Some("en")));
    }

    #[test]
    fn returns_when_speech_returns_to_a_language() {
        let mut router = Router::default();
        window(&mut router, confident("ru"));
        assert_eq!(
            window(&mut router, confident("ru")),
            route(true, Some("ru"), Some("ru"))
        );
        window(&mut router, confident("en"));
        assert_eq!(
            window(&mut router, confident("en")),
            route(false, Some("en"), Some("en"))
        );
        window(&mut router, confident("ru"));
        assert_eq!(
            window(&mut router, confident("ru")),
            route(true, Some("ru"), Some("ru"))
        );
    }

    #[test]
    fn mixed_cohere_languages_use_cohere_auto() {
        let mut router = Router::default();
        window(&mut router, confident("en"));
        window(&mut router, confident("fr"));
        window(&mut router, confident("en"));
        let d = window(&mut router, confident("fr"));
        assert_eq!(d, route(false, None, Some("fr")));
    }

    #[test]
    fn mixed_with_ultra_language_uses_ultra_auto() {
        let mut router = Router::default();
        window(&mut router, confident("en"));
        window(&mut router, confident("ru"));
        let d = window(&mut router, confident("en"));
        assert_eq!(d, route(true, None, Some("en")));
    }

    #[test]
    fn single_unsupported_window_is_neither_error_nor_switch() {
        let mut router = Router::default();
        let d = window(&mut router, confident("sw"));
        assert_eq!(d, route(false, None, Some("sw")));
    }

    #[test]
    fn sustained_unsupported_language_is_actionable_error() {
        let mut router = Router::default();
        window(&mut router, confident("sw"));
        let err = router
            .observe(&voiced(WINDOW_SAMPLES), |_| Ok(confident("sw")))
            .expect_err("sustained unsupported language must fail");
        match err {
            AppError::Unsupported { context } => {
                assert!(context.contains("sw"), "{context}");
                assert!(context.contains("Settings"), "{context}");
            }
            other => panic!("expected Unsupported, got {other:?}"),
        }
    }

    #[test]
    fn identify_errors_propagate() {
        let mut router = Router::default();
        let err = router
            .observe(&voiced(WINDOW_SAMPLES), |_| {
                Err(AppError::Inference {
                    backend: "lid".into(),
                    context: "boom".into(),
                })
            })
            .expect_err("identify error must propagate");
        assert!(matches!(err, AppError::Inference { .. }));
    }
}
