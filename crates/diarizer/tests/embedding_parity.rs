//! `diarizer::embedding::EmbeddingModel` against sherpa-onnx's extractor, which
//! made the voiceprints users have stored. Gated on the real model:
//!
//!   MINUTIST_DIARIZE_EMB_PATH=/path/to/embedding.onnx \
//!   cargo test -p diarizer --test embedding_parity -- --nocapture

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use diarizer::embedding::EmbeddingModel;
use sherpa_rs::speaker_id::{EmbeddingExtractor, ExtractorConfig};

const SAMPLE_RATE: u32 = 16_000;
const MIN_COSINE: f64 = 0.9999;
const MAX_RELATIVE_DIFF: f64 = 0.01;

/// Every committed diarizer fixture plus the workspace LibriSpeech clip.
fn fixtures() -> Vec<PathBuf> {
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut paths: Vec<PathBuf> = std::fs::read_dir(crate_dir.join("tests/fixtures"))
        .expect("fixture dir")
        .map(|entry| entry.expect("fixture entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "wav"))
        .collect();
    paths.sort();
    paths.push(crate_dir.join("../../tests/fixtures/librispeech_0.wav"));
    paths
}

fn read_pcm(path: &Path) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path).unwrap_or_else(|e| panic!("open {path:?}: {e}"));
    let spec = reader.spec();
    assert_eq!(
        (spec.channels, spec.sample_rate),
        (1, SAMPLE_RATE),
        "{path:?}"
    );
    reader
        .samples::<i16>()
        .map(|s| s.map(|v| v as f32 / i16::MAX as f32))
        .collect::<Result<_, _>>()
        .expect("reading samples")
}

/// Cosine similarity and largest element difference relative to the largest
/// absolute element of `reference`.
fn compare(reference: &[f32], other: &[f32]) -> (f64, f64) {
    assert_eq!(reference.len(), other.len());
    let (mut dot, mut rr, mut oo, mut diff, mut peak) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&r, &o) in reference.iter().zip(other) {
        let (r, o) = (f64::from(r), f64::from(o));
        dot += r * o;
        rr += r * r;
        oo += o * o;
        diff = diff.max((r - o).abs());
        peak = peak.max(r.abs());
    }
    (dot / (rr.sqrt() * oo.sqrt()), diff / peak)
}

#[test]
fn matches_sherpa_on_whole_files_and_windows() {
    let Some(model) = std::env::var_os("MINUTIST_DIARIZE_EMB_PATH").filter(|s| !s.is_empty())
    else {
        eprintln!("skipping embedding parity: set MINUTIST_DIARIZE_EMB_PATH to run");
        return;
    };
    let model = PathBuf::from(model);

    let mut ours = EmbeddingModel::open(&model).expect("open with ort");
    let mut sherpa = EmbeddingExtractor::new(ExtractorConfig {
        model: model.display().to_string(),
        ..Default::default()
    })
    .expect("open with sherpa");
    assert_eq!(ours.dim(), sherpa.embedding_size);

    let mut failures = Vec::new();
    let (mut sherpa_time, mut our_time, mut count) = (Duration::ZERO, Duration::ZERO, 0u32);
    for path in fixtures() {
        let pcm = read_pcm(&path);
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let (mut worst_cosine, mut worst_diff) = (1.0f64, 0.0f64);

        let windows = [1.0f32, 1.5, 3.0, 10.0]
            .into_iter()
            .flat_map(|secs| pcm.chunks_exact((secs * SAMPLE_RATE as f32) as usize));
        for window in std::iter::once(pcm.as_slice()).chain(windows) {
            let start = Instant::now();
            let reference = sherpa
                .compute_speaker_embedding(window.to_vec(), SAMPLE_RATE)
                .expect("sherpa embedding");
            sherpa_time += start.elapsed();
            let start = Instant::now();
            let embedding = ours.embed(window).expect("ort embedding");
            our_time += start.elapsed();
            count += 1;

            let (cosine, diff) = compare(&reference, &embedding);
            worst_cosine = worst_cosine.min(cosine);
            worst_diff = worst_diff.max(diff);
        }

        eprintln!("{name}: worst cosine {worst_cosine:.9}, worst relative diff {worst_diff:.3e}");
        if worst_cosine < MIN_COSINE || worst_diff > MAX_RELATIVE_DIFF {
            failures.push(name);
        }
    }
    eprintln!(
        "{count} embeddings, mean time: sherpa {:?}, ort {:?}",
        sherpa_time / count,
        our_time / count
    );
    assert!(failures.is_empty(), "diverged from sherpa: {failures:?}");
}
