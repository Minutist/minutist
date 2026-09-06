//! Reproduce (or refute) the ~26 s repetition loop on the app's own mtmd path.
//!
//! `runner/mod.rs` caps the ASR batch at ~13 s because Qwen3-ASR mtmd was
//! observed to hallucinate and loop at ~26 s. The same weights show no such
//! degradation between 10 s and 60 s under a different ggml runtime, so this
//! walks the app's own path across input lengths and reports a repetition
//! metric, to establish whether the limit belongs to the model or to how we
//! drive it.
//!
//! usage: length_probe <wav> <model.gguf> <mmproj.gguf> <secs>...

use std::collections::HashSet;
use std::path::Path;

use minutist_common::{AsrBackend, AudioChunk};

use asr_runtime::{AsrRuntime, AsrRuntimeConfig};

/// Share of 8-grams that are repeats: a loop inflates the word count while
/// carrying no new content, so raw length cannot detect it.
fn dup8(text: &str) -> f64 {
    let w: Vec<&str> = text.split_whitespace().collect();
    if w.len() <= 8 {
        return 0.0;
    }
    let grams: Vec<&[&str]> = w.windows(8).collect();
    let uniq: HashSet<&[&str]> = grams.iter().copied().collect();
    1.0 - (uniq.len() as f64 / grams.len() as f64)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let wav = args
        .next()
        .expect("usage: length_probe <wav> <model> <mmproj> <secs>...");
    let model = args.next().expect("model path");
    let mmproj = args.next().expect("mmproj path");
    let lengths: Vec<f32> = args.map(|s| s.parse().expect("secs")).collect();
    // The limit this probe tests was observed on an integrated GPU, so the
    // backend has to be selectable: CPU by default, offloaded when asked.
    let gpu_layers: u32 = std::env::var("PROBE_GPU_LAYERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let full_text = std::env::var("PROBE_FULL_TEXT").is_ok();

    let mut reader = hound::WavReader::open(&wav).expect("open wav");
    let spec = reader.spec();
    assert_eq!(spec.sample_rate, 16_000);
    let all: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().map(|s| s.unwrap()).collect(),
        hound::SampleFormat::Int => reader
            .samples::<i16>()
            .map(|s| f32::from(s.unwrap()) / 32768.0)
            .collect(),
    };

    let mut rt = AsrRuntime::new(
        Path::new(&model),
        Path::new(&mmproj),
        AsrRuntimeConfig {
            n_gpu_layers: gpu_layers,
            ..Default::default()
        },
    )
    .expect("open runtime");

    println!("gpu_layers={gpu_layers}");
    println!(
        "{:>7}{:>10}{:>8}{:>8}  text",
        "secs", "run_s", "words", "dup8"
    );
    for secs in lengths {
        let n = (secs * 16_000.0) as usize;
        let chunk = AudioChunk {
            samples: all[..n.min(all.len())].to_vec(),
            sample_rate: 16_000,
            start_ms: 0,
            end_ms: (secs * 1000.0) as u64,
        };
        let t0 = std::time::Instant::now();
        let segs = rt.transcribe_chunk(&chunk).expect("transcribe");
        let dt = t0.elapsed().as_secs_f64();
        let text = segs
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        println!(
            "{secs:>7.0}{dt:>10.1}{:>8}{:>8.3}  {}",
            text.split_whitespace().count(),
            dup8(&text),
            text.chars().take(90).collect::<String>()
        );
        // dup8 catches a repetition loop but not hallucination into the
        // encoder's silence padding, which needs the whole text to judge.
        if full_text {
            println!("--- {secs:.0}s full text ---\n{text}\n");
        }
    }
}
