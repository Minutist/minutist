//! Offline comparison harness: transcribes or language-identifies one 16 kHz
//! mono signed 16-bit WAV and reports timings.
//!
//! Usage:
//!   cargo run -p asr-transcribe-cpp --example compare_meeting -- \
//!       <model.gguf> <audio.wav> [cpu|auto|cohere-auto|cohere-en|langid] > out.txt
//!
//! The mode defaults to `cpu`.
//!
//! - `cpu`, `auto`: `ParakeetBackend` with the given placement. stdout gets one
//!   line per segment (`start end text`); stderr gets the backend request, audio
//!   length, load and inference durations, segment count and word count.
//! - `cohere-auto`, `cohere-en`: the transcribe.cpp 0.6.0 session API with word
//!   timestamps requested and verbatim transcript style. `cohere-auto`
//!   autodetects the language; `cohere-en` forces `en`. Segments are printed
//!   once. All metadata (backend, load, inference, detected language, word
//!   timestamp coverage) goes to stdout, so `> out.txt` captures everything.
//! - `langid`: the 0.6.0 language-identification session. stdout gets a routing
//!   estimate (top code, probability and allowed mass) and the top candidates.
//!   The estimate is not a verified language label.
//!
//! The speech modes exit with an error after reporting when no recognisable
//! words are produced, so the metadata and any empty output stay inspectable
//! for silence checks.
//!
//! The cohere and langid modes load with `Backend::Auto`; the backend that was
//! actually used is reported in the output.

use std::path::Path;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use asr_transcribe_cpp::{Backend, ParakeetBackend, ParakeetConfig};
use minutist_common::{AsrBackend, AudioChunk};
use transcribe_cpp::{
    LangIdCandidate, LangIdOptions, Model, ModelOptions, RunOptions, TimestampKind, Transcript,
    TranscriptStyle,
};

const SAMPLE_RATE: u32 = 16_000;
const TOP_CANDIDATES: usize = 5;

const USAGE: &str =
    "usage: compare_meeting <model.gguf> <audio.wav> [cpu|auto|cohere-auto|cohere-en|langid]";

enum Mode {
    Parakeet(Backend),
    Transcribe { language: Option<&'static str> },
    LangId,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("compare_meeting: error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn parse_mode(s: &str) -> Result<Mode, String> {
    match s {
        "cpu" => Ok(Mode::Parakeet(Backend::Cpu)),
        "auto" => Ok(Mode::Parakeet(Backend::Auto)),
        "cohere-auto" => Ok(Mode::Transcribe { language: None }),
        "cohere-en" => Ok(Mode::Transcribe {
            language: Some("en"),
        }),
        "langid" => Ok(Mode::LangId),
        other => Err(format!(
            "unknown mode {other:?}, expected cpu, auto, cohere-auto, cohere-en or langid"
        )),
    }
}

fn read_wav(path: &Path) -> Result<AudioChunk, String> {
    let mut reader =
        hound::WavReader::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let spec = reader.spec();
    if spec.channels != 1 {
        return Err(format!(
            "expected mono audio, got {} channels",
            spec.channels
        ));
    }
    if spec.sample_rate != SAMPLE_RATE {
        return Err(format!(
            "expected {SAMPLE_RATE} Hz audio, got {} Hz",
            spec.sample_rate
        ));
    }
    if spec.sample_format != hound::SampleFormat::Int || spec.bits_per_sample != 16 {
        return Err(format!(
            "expected signed 16-bit PCM, got {:?} {}-bit",
            spec.sample_format, spec.bits_per_sample
        ));
    }
    let samples = reader
        .samples::<i16>()
        .map(|s| s.map(|v| v as f32 / i16::MAX as f32))
        .collect::<Result<Vec<f32>, _>>()
        .map_err(|e| format!("reading samples: {e}"))?;
    if samples.is_empty() {
        return Err("WAV contains no samples".into());
    }
    let end_ms = samples.len() as u64 * 1000 / SAMPLE_RATE as u64;
    Ok(AudioChunk {
        samples,
        sample_rate: SAMPLE_RATE,
        start_ms: 0,
        end_ms,
    })
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (model, wav, mode_arg) = match args.as_slice() {
        [model, wav] => (model, wav, "cpu"),
        [model, wav, mode] => (model, wav, mode.as_str()),
        _ => return Err(USAGE.into()),
    };
    let mode = parse_mode(mode_arg)?;
    let chunk = read_wav(Path::new(wav))?;

    match mode {
        Mode::Parakeet(backend) => run_parakeet(model, &chunk, mode_arg, backend),
        Mode::Transcribe { language } => run_transcribe(model, &chunk, language),
        Mode::LangId => run_langid(model, &chunk),
    }
}

fn run_parakeet(
    model: &str,
    chunk: &AudioChunk,
    placement: &str,
    backend: Backend,
) -> Result<(), Box<dyn std::error::Error>> {
    let audio_s = chunk.samples.len() as f64 / SAMPLE_RATE as f64;

    let mut config = ParakeetConfig::new(model);
    config.backend = backend;
    eprintln!(
        "backend request: {placement} (model {model}, {} threads)",
        config.n_threads
    );

    let started = Instant::now();
    let mut asr = ParakeetBackend::new(config)?;
    let load = started.elapsed();

    let started = Instant::now();
    let segments = asr.transcribe_chunk(chunk)?;
    let inference = started.elapsed();

    let mut segment_count = 0usize;
    let mut words = 0usize;
    for seg in &segments {
        let text = seg.text.trim();
        if text.is_empty() {
            continue;
        }
        println!(
            "{:>9.3} {:>9.3} {}",
            seg.start_ms as f64 / 1000.0,
            seg.end_ms as f64 / 1000.0,
            text
        );
        segment_count += 1;
        words += text.split_whitespace().count();
    }

    eprintln!("audio: {audio_s:.2} s, segments: {segment_count}");
    eprintln!("load: {:.3} s", load.as_secs_f64());
    eprintln!(
        "inference: {:.3} s (real-time factor {:.3})",
        inference.as_secs_f64(),
        inference.as_secs_f64() / audio_s
    );
    eprintln!("words: {words}");
    if words == 0 {
        return Err("transcription produced no words".into());
    }
    Ok(())
}

fn run_transcribe(
    model_path: &str,
    chunk: &AudioChunk,
    language: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let audio_s = chunk.samples.len() as f64 / SAMPLE_RATE as f64;

    let started = Instant::now();
    let model = Model::load_with(model_path, &ModelOptions::default())?;
    let mut session = model.session()?;
    let load = started.elapsed();

    let options = RunOptions {
        timestamps: TimestampKind::Word,
        transcript_style: TranscriptStyle::Verbatim,
        language: language.map(str::to_owned),
        ..Default::default()
    };
    let started = Instant::now();
    let transcript = session.run(&chunk.samples, &options)?;
    let inference = started.elapsed();

    let words = transcript.text.split_whitespace().count();

    println!("backend: {}", describe_runtime(&model));
    println!("load: {:.3} s", load.as_secs_f64());
    print_inference(inference, audio_s);
    println!(
        "language: {}",
        transcript.language.as_deref().unwrap_or("not returned")
    );
    print_word_coverage(&transcript, words);

    let mut segment_count = 0usize;
    for seg in &transcript.segments {
        let text = seg.text.trim();
        if text.is_empty() {
            continue;
        }
        println!(
            "{:>9.3} {:>9.3} {}",
            seg.t0_ms as f64 / 1000.0,
            seg.t1_ms as f64 / 1000.0,
            text
        );
        segment_count += 1;
    }
    println!("segments: {segment_count}");
    if words == 0 {
        return Err("transcription produced no words".into());
    }
    Ok(())
}

fn run_langid(model_path: &str, chunk: &AudioChunk) -> Result<(), Box<dyn std::error::Error>> {
    let audio_s = chunk.samples.len() as f64 / SAMPLE_RATE as f64;

    let started = Instant::now();
    let model = Model::load_with(model_path, &ModelOptions::default())?;
    let mut lid = model.langid_session()?;
    let load = started.elapsed();

    let started = Instant::now();
    let result = lid.run(&chunk.samples, &LangIdOptions::default())?;
    let inference = started.elapsed();

    println!("backend: {}", describe_runtime(&model));
    println!("load: {:.3} s", load.as_secs_f64());
    print_inference(inference, audio_s);
    match result.candidates.first() {
        Some(top) => println!(
            "routing estimate: {} (p {:.4}, allowed mass {:.4})",
            top.code, top.p, result.allowed_mass
        ),
        None => println!("routing estimate: none returned"),
    }

    let mut ranked: Vec<&LangIdCandidate> = result.candidates.iter().collect();
    ranked.sort_by(|a, b| b.p.total_cmp(&a.p));
    for c in ranked.iter().take(TOP_CANDIDATES) {
        println!(
            "candidate: index {} code {} name {} p {:.4} logit {:.4}",
            c.index, c.code, c.name, c.p, c.logit
        );
    }
    Ok(())
}

fn print_inference(inference: Duration, audio_s: f64) {
    println!(
        "inference: {:.3} s (real-time factor {:.3})",
        inference.as_secs_f64(),
        inference.as_secs_f64() / audio_s
    );
}

fn print_word_coverage(transcript: &Transcript, words: usize) {
    let timed = transcript
        .words
        .iter()
        .filter(|w| w.t1_ms > w.t0_ms)
        .count();
    println!(
        "word timestamps: {timed} timed of {} word rows (timestamp kind {:?})",
        transcript.words.len(),
        transcript.timestamp_kind
    );
    println!("transcript words: {words}");
}

fn describe_runtime(model: &Model) -> String {
    let backend = model.backend();
    match model.device() {
        Ok(device) => format!("{backend} ({} / {})", device.name, device.description),
        Err(e) => format!("{backend} (device unavailable: {e})"),
    }
}
