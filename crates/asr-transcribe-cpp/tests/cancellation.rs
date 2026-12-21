//! Native session cancellation against a real Parakeet model.
//!
//! Parakeet advertises `Feature::Cancellation` and polls the abort callback at
//! the top of every run, so a token cancelled before `run` aborts the call
//! with no work done. After `CancelToken::reset`, the same installed token must
//! let the next run complete and produce words.
//!
//! Gated on `MINUTIST_TC_PARAKEET_PATH` (pinned Parakeet TDT v3 Q8 GGUF).

use std::path::Path;

use transcribe_cpp::{CancelToken, Error, Feature, Model, RunOptions, TimestampKind};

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

#[test]
#[ignore = "requires MINUTIST_TC_PARAKEET_PATH"]
fn parakeet_pre_cancelled_run_aborts_then_token_reuse_transcribes() {
    let Ok(model_path) = std::env::var("MINUTIST_TC_PARAKEET_PATH") else {
        return;
    };
    let pcm = load_librispeech_0();

    let model = Model::load(&model_path).expect("parakeet model must load");
    assert!(
        model.supports(Feature::Cancellation),
        "parakeet must advertise cancellation"
    );
    let mut session = model.session().expect("session must open");

    let token = CancelToken::new();
    session.set_cancel_token(&token);
    token.cancel();

    let options = RunOptions {
        timestamps: TimestampKind::Word,
        ..Default::default()
    };
    match session.run(&pcm, &options) {
        Err(Error::Aborted { .. }) => {}
        other => panic!("pre-cancelled run must abort, got {other:?}"),
    }
    assert!(session.was_aborted(), "aborted run must set was_aborted");

    token.reset();
    assert!(
        !token.is_cancelled(),
        "reset must clear the cancelled state"
    );

    let transcript = session
        .run(&pcm, &options)
        .expect("run after token reset must complete");
    assert!(
        !session.was_aborted(),
        "run after token reset must not be aborted"
    );
    assert!(
        !transcript.words.is_empty(),
        "run after token reset must produce words"
    );
    assert!(
        transcript.text.to_lowercase().contains("quilter"),
        "transcript should contain the librispeech_0 content, got {:?}",
        transcript.text
    );
}
