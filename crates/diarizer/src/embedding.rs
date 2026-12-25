//! CAM++ speaker embeddings on ONNX Runtime.
//!
//! Stored voiceprints were made by sherpa-onnx, so the vectors produced here
//! must match its `SpeakerEmbeddingExtractor`. The front end therefore
//! reproduces sherpa-onnx v1.12.9 `csrc/features.cc` over kaldi-native-fbank
//! v1.21.3: 80-bin log power mel filterbank, 25 ms Povey window every 10 ms,
//! `snip_edges = false`, no dither, DC removal, 0.97 preemphasis, 20 Hz to
//! 7600 Hz, followed by the `global-mean` feature normalisation of
//! `csrc/speaker-embedding-extractor-general-impl.h`.
//! `tests/embedding_parity.rs` checks this against vectors sherpa-onnx made.

use std::path::Path;
use std::sync::Arc;

use minutist_common::AppResult;
use ort::session::Session;
use ort::value::TensorRef;
use realfft::num_complex::Complex32;
use realfft::{RealFftPlanner, RealToComplex};

use crate::Error;

const SAMPLE_RATE: u32 = 16_000;
/// 25 ms.
const FRAME_LEN: usize = 400;
/// 10 ms.
const FRAME_SHIFT: usize = 160;
/// `FRAME_LEN` rounded up to a power of two.
const FFT_LEN: usize = 512;
const NUM_MEL: usize = 80;
const LOW_FREQ: f32 = 20.0;
/// Nyquist minus 400 Hz.
const HIGH_FREQ: f32 = 7600.0;
const PREEMPH: f32 = 0.97;

/// A loaded CAM++ speaker-embedding model.
pub struct EmbeddingModel {
    session: Session,
    input_name: String,
    dim: usize,
    fbank: Fbank,
}

impl EmbeddingModel {
    /// Load the ONNX model at `path`, rejecting metadata this front end does
    /// not implement.
    pub fn open(path: &Path) -> AppResult<Self> {
        let load_error = |context: String| Error::ModelLoad {
            path: path.display().to_string(),
            context,
        };
        crate::require_model_file(path)?;

        // One thread each, as sherpa-onnx defaults to.
        let session = Session::builder()
            .map_err(|e| load_error(e.to_string()))?
            .with_intra_threads(1)
            .map_err(|e| load_error(e.to_string()))?
            .with_inter_threads(1)
            .map_err(|e| load_error(e.to_string()))?
            .commit_from_file(path)
            .map_err(|e| load_error(e.to_string()))?;

        let dim = {
            let metadata = session.metadata().map_err(|e| load_error(e.to_string()))?;
            let required = |key: &str| {
                metadata
                    .custom(key)
                    .ok_or_else(|| load_error(format!("model metadata has no `{key}`")))
            };
            let expect = |key: &str, wanted: &str| {
                let value = required(key)?;
                if value == wanted {
                    Ok(())
                } else {
                    Err(load_error(format!(
                        "unsupported {key} `{value}`, expected `{wanted}`"
                    )))
                }
            };
            expect("sample_rate", &SAMPLE_RATE.to_string())?;
            // 1: the model takes features of samples in [-1, 1].
            expect("normalize_samples", "1")?;
            expect("feature_normalize_type", "global-mean")?;

            let output_dim = required("output_dim")?;
            output_dim
                .parse::<usize>()
                .ok()
                .filter(|&d| d > 0)
                .ok_or_else(|| load_error(format!("unsupported output_dim `{output_dim}`")))?
        };

        let input_name = session
            .inputs()
            .first()
            .ok_or_else(|| load_error("model has no input".to_string()))?
            .name()
            .to_string();

        Ok(Self {
            session,
            input_name,
            dim,
            fbank: Fbank::new(),
        })
    }

    /// Length of the vectors returned by [`Self::embed`].
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Embed 16 kHz mono samples in [-1, 1]. Input shorter than one 25 ms frame
    /// is `InvalidInput`.
    pub fn embed(&mut self, samples: &[f32]) -> Result<Vec<f32>, Error> {
        let inference = |e: ort::Error| Error::Inference(format!("speaker embedding: {e}"));

        let features = self.fbank.compute(samples)?;
        let shape = [1, features.len() / NUM_MEL, NUM_MEL];
        let tensor = TensorRef::from_array_view((shape, features)).map_err(inference)?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => tensor])
            .map_err(inference)?;
        let (_, embedding) = outputs[0].try_extract_tensor::<f32>().map_err(inference)?;
        if embedding.len() != self.dim {
            return Err(Error::Inference(format!(
                "speaker embedding has {} elements, model metadata says {}",
                embedding.len(),
                self.dim
            )));
        }
        Ok(embedding.to_vec())
    }
}

/// One triangular mel filter: weights over consecutive FFT bins.
struct MelFilter {
    first_bin: usize,
    weights: Vec<f32>,
}

/// Filterbank front end with its precomputed tables and reused buffers.
struct Fbank {
    fft: Arc<dyn RealToComplex<f32>>,
    window: [f32; FRAME_LEN],
    mel: Vec<MelFilter>,
    frame: Vec<f32>,
    spectrum: Vec<Complex32>,
    scratch: Vec<Complex32>,
    power: [f32; FFT_LEN / 2],
    /// Row-major `[frames][NUM_MEL]`.
    features: Vec<f32>,
}

impl Fbank {
    fn new() -> Self {
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(FFT_LEN);

        // Povey window.
        let step = std::f64::consts::TAU / (FRAME_LEN - 1) as f64;
        let window =
            std::array::from_fn(|i| (0.5 - 0.5 * (step * i as f64).cos()).powf(0.85) as f32);

        // Kaldi mel scale and filter layout.
        let mel_scale = |freq: f32| 1127.0 * (1.0 + freq / 700.0).ln();
        let mel_low = mel_scale(LOW_FREQ);
        let mel_delta = (mel_scale(HIGH_FREQ) - mel_low) / (NUM_MEL + 1) as f32;
        let bin_width = SAMPLE_RATE as f32 / FFT_LEN as f32;
        let mel = (0..NUM_MEL)
            .map(|bin| {
                let left = mel_low + bin as f32 * mel_delta;
                let center = mel_low + (bin + 1) as f32 * mel_delta;
                let right = mel_low + (bin + 2) as f32 * mel_delta;
                let mut first_bin = 0;
                let mut weights = Vec::new();
                for i in 0..FFT_LEN / 2 {
                    let m = mel_scale(bin_width * i as f32);
                    if m > left && m < right {
                        if weights.is_empty() {
                            first_bin = i;
                        }
                        weights.push(if m <= center {
                            (m - left) / (center - left)
                        } else {
                            (right - m) / (right - center)
                        });
                    }
                }
                MelFilter { first_bin, weights }
            })
            .collect();

        Self {
            window,
            mel,
            frame: fft.make_input_vec(),
            spectrum: fft.make_output_vec(),
            scratch: fft.make_scratch_vec(),
            power: [0.0; FFT_LEN / 2],
            features: Vec::new(),
            fft,
        }
    }

    /// Mean-normalised log mel features of `samples`, row-major
    /// `[frames][NUM_MEL]`.
    fn compute(&mut self, samples: &[f32]) -> Result<&[f32], Error> {
        let len = samples.len();
        if len < FRAME_LEN {
            return Err(Error::InvalidInput(format!(
                "speaker embedding needs at least {FRAME_LEN} samples, got {len}"
            )));
        }

        // snip_edges = false: frames are centred every FRAME_SHIFT samples and
        // the signal is mirrored where one overhangs either end.
        let num_frames = (len + FRAME_SHIFT / 2) / FRAME_SHIFT;
        self.features.clear();
        self.features.reserve(num_frames * NUM_MEL);

        for f in 0..num_frames {
            let start = (f * FRAME_SHIFT + FRAME_SHIFT / 2) as isize - (FRAME_LEN / 2) as isize;
            let frame = &mut self.frame[..FRAME_LEN];
            for (s, out) in frame.iter_mut().enumerate() {
                let mut i = start + s as isize;
                // One reflection is enough: len >= FRAME_LEN exceeds any overhang.
                if i < 0 {
                    i = -i - 1;
                } else if i >= len as isize {
                    i = 2 * len as isize - 1 - i;
                }
                *out = samples[i as usize];
            }

            let mean = frame.iter().sum::<f32>() / FRAME_LEN as f32;
            frame.iter_mut().for_each(|x| *x -= mean);
            for i in (1..FRAME_LEN).rev() {
                frame[i] -= PREEMPH * frame[i - 1];
            }
            frame[0] -= PREEMPH * frame[0];
            for (x, w) in frame.iter_mut().zip(&self.window) {
                *x *= w;
            }
            self.frame[FRAME_LEN..].fill(0.0);

            self.fft
                .process_with_scratch(&mut self.frame, &mut self.spectrum, &mut self.scratch)
                .map_err(|e| Error::Inference(format!("speaker embedding FFT: {e}")))?;
            for (p, c) in self.power.iter_mut().zip(&self.spectrum) {
                *p = c.norm_sqr();
            }

            self.features.extend(self.mel.iter().map(|filter| {
                let energy: f32 = filter
                    .weights
                    .iter()
                    .zip(&self.power[filter.first_bin..])
                    .map(|(w, p)| w * p)
                    .sum();
                energy.max(f32::EPSILON).ln()
            }));
        }

        // global-mean: subtract each mel bin's mean over the whole input.
        let mut means = [0.0f32; NUM_MEL];
        for row in self.features.chunks_exact(NUM_MEL) {
            for (m, x) in means.iter_mut().zip(row) {
                *m += x;
            }
        }
        means.iter_mut().for_each(|m| *m /= num_frames as f32);
        for row in self.features.chunks_exact_mut(NUM_MEL) {
            for (x, m) in row.iter_mut().zip(&means) {
                *x -= m;
            }
        }

        Ok(&self.features)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_shorter_than_one_frame_is_rejected() {
        let mut fbank = Fbank::new();
        for len in [0, FRAME_LEN - 1] {
            assert!(matches!(
                fbank.compute(&vec![0.1; len]),
                Err(Error::InvalidInput(_))
            ));
        }
    }
}
