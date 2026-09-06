//! Report how the chunker actually segments a real recording.
//!
//! The question this answers: how often does the `max_segment_ms` force-split
//! fire on real meeting audio, and where does it cut? A force-split has no
//! overlap and no pre-roll, so any word crossing that instant is handed to the
//! ASR as two acoustic halves.
//!
//! usage: cargo run --example segment_stats -- <wav> [max_segment_ms]

use std::path::PathBuf;

use vad_chunker::{default_model_path, VadChunker, VadConfig, VadEvent};

fn main() {
    let mut args = std::env::args().skip(1);
    let wav = args
        .next()
        .expect("usage: segment_stats <wav> [max_segment_ms]");
    let max_segment_ms: u64 = args
        .next()
        .map_or(VadConfig::default().max_segment_ms, |s| s.parse().unwrap());

    let mut reader = hound::WavReader::open(&wav).expect("open wav");
    let spec = reader.spec();
    assert_eq!(spec.sample_rate, 16_000, "expected 16 kHz");
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().map(|s| s.unwrap()).collect(),
        hound::SampleFormat::Int => reader
            .samples::<i16>()
            .map(|s| f32::from(s.unwrap()) / 32768.0)
            .collect(),
    };
    let samples: Vec<f32> = if spec.channels > 1 {
        samples
            .chunks(spec.channels as usize)
            .map(|c| c.iter().sum::<f32>() / c.len() as f32)
            .collect()
    } else {
        samples
    };

    let config = VadConfig {
        max_segment_ms,
        ..VadConfig::default()
    };
    let model: PathBuf = default_model_path();
    let mut chunker = VadChunker::open(&model, config).expect("open chunker");

    // Feed in 1 s blocks, as the recorder does, so buffering behaviour matches.
    let mut segments: Vec<(u64, u64)> = Vec::new();
    let mut starts: Vec<u64> = Vec::new();
    let block = 16_000;
    for (i, chunk) in samples.chunks(block).enumerate() {
        let start_ms = (i as u64) * 1000;
        for ev in chunker.process_samples(chunk, start_ms).expect("process") {
            match ev {
                VadEvent::SegmentStart { start_ms } => starts.push(start_ms),
                VadEvent::SegmentEnd {
                    start_ms, end_ms, ..
                } => segments.push((start_ms, end_ms)),
            }
        }
    }
    for ev in chunker.flush_end_of_stream().expect("flush") {
        if let VadEvent::SegmentEnd {
            start_ms, end_ms, ..
        } = ev
        {
            segments.push((start_ms, end_ms));
        }
    }

    // A force-split is recognisable by its shape: the next segment starts at
    // exactly the instant this one ended, because the continuation abuts with
    // no gap and no pre-roll. A natural end is followed by silence, and the
    // next segment starts later and carries a pre-roll.
    let mut forced = Vec::new();
    for w in segments.windows(2) {
        if w[1].0 <= w[0].1 {
            forced.push(w[0].1);
        }
    }

    let durs: Vec<u64> = segments.iter().map(|(a, b)| b - a).collect();
    let mut sorted = durs.clone();
    sorted.sort_unstable();
    let median = sorted.get(sorted.len() / 2).copied().unwrap_or(0);
    let total_speech: u64 = durs.iter().sum();

    println!("wav: {wav}");
    println!("max_segment_ms: {max_segment_ms}");
    println!("segments: {}", segments.len());
    println!(
        "speech: {:.1} min of {:.1} min audio",
        total_speech as f64 / 60_000.0,
        samples.len() as f64 / 16_000.0 / 60.0
    );
    println!(
        "segment duration: median {median} ms, max {} ms",
        sorted.last().copied().unwrap_or(0)
    );
    println!(
        "at the cap (>= {max_segment_ms} ms): {}",
        durs.iter().filter(|d| **d >= max_segment_ms).count()
    );
    println!("force-splits (contiguous continuations): {}", forced.len());
    println!("force-split cut points (ms):");
    for t in &forced {
        println!("  {t}");
    }

    // Every segment, for offline analysis of what a different cap would change.
    println!("segments (start_ms end_ms):");
    for (a, b) in &segments {
        println!("  SEG {a} {b}");
    }
}
