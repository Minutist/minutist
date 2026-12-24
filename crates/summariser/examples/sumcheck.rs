//! Throwaway bake-off harness: summarise a real `transcript.json` with a chosen
//! model + preset, reporting prefill / generation timings.
//!
//! usage: sumcheck <model.gguf> <transcript.json> <preset> [threads] [nothink] [sampling]
//!        sumcheck <model.gguf> vision <mmproj.gguf> <page.png> [threads]
//!
//! `sampling` is one of `greedy` (default), `qwen` (the Qwen3.5 non-thinking
//! card: temp 0.7 / top_p 0.8 / top_k 20 / presence 1.5), `lowtemp`
//! (temp 0.2 / top_p 0.9 / min_p 0.02 / presence 0) or `mirostat`.
//! A 7th argument names a file whose contents are appended to the preset
//! prompt, for testing prompt wording without touching the preset; an 8th
//! overrides `max_tokens` (a reasoning model needs far more than a summary's
//! worth of budget).
//!
//! `nothink` prefills Qwen's closed `<think></think>` block so a hybrid
//! reasoning model answers directly instead of reasoning to the token cap.
use llama_cpp_2::context::params::LlamaContextParams;
use minutist_common::Segment;
use settings::{preset_prompt, SummaryPreset};
use std::time::Instant;
use summariser::{LlamaSummariser, Sampling, SummariseProgress, SummariserConfig};

fn main() {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_max_level(tracing::Level::WARN)
        .init();
    let args: Vec<String> = std::env::args().collect();

    // `vision` mode: bring up the projector against the held model and OCR one
    // page, exercising the production `ensure_vision` / `image_to_markdown`
    // pair rather than a bespoke mtmd loop. Used to clear a candidate
    // summariser's mmproj on the shipped backend before swapping the manifest.
    if args[2] == "vision" {
        let mmproj = std::path::PathBuf::from(&args[3]);
        let png = std::fs::read(&args[4]).unwrap();
        let threads: i32 = args.get(5).map(|s| s.parse().unwrap()).unwrap_or(8);
        let config = SummariserConfig {
            threads,
            ..SummariserConfig::default()
        };
        let t_load = Instant::now();
        let s = LlamaSummariser::open(args[1].clone().into(), config).unwrap();
        eprintln!("STAT load_secs={:.1}", t_load.elapsed().as_secs_f64());
        let t_proj = Instant::now();
        s.ensure_vision(&mmproj).unwrap();
        eprintln!("STAT mmproj_secs={:.1}", t_proj.elapsed().as_secs_f64());
        let t_ocr = Instant::now();
        let md = s.image_to_markdown(&png).unwrap();
        eprintln!(
            "STAT ocr_secs={:.1} out_chars={}",
            t_ocr.elapsed().as_secs_f64(),
            md.len()
        );
        println!("{md}");
        return;
    }

    let preset = match args[3].as_str() {
        "default" => SummaryPreset::Default,
        "filter_chit_chat" => SummaryPreset::FilterChitChat,
        "action_items" => SummaryPreset::ActionItems,
        "detailed" => SummaryPreset::Detailed,
        other => panic!("unknown preset {other}"),
    };
    let threads: i32 = args.get(4).map(|s| s.parse().unwrap()).unwrap_or(8);

    // `dumpprompt` mode: print the exact system prompt + rendered transcript
    // this harness would send, without loading a model. Used to drive a remote
    // endpoint with byte-identical content.
    if args[1] == "dumpprompt" {
        let segments: Vec<Segment> =
            serde_json::from_str(&std::fs::read_to_string(&args[2]).unwrap()).unwrap();
        let mut system_prompt = preset_prompt(preset).to_string();
        if let Some(path) = args.get(7).filter(|p| p.as_str() != "none") {
            system_prompt.push_str(&std::fs::read_to_string(path).unwrap());
        }
        print!(
            "{system_prompt}\n\n{}",
            summariser::render_user_content(&segments, &[], "")
        );
        return;
    }

    // `dumptemplate` mode: load the model, print its baked-in chat template, exit.
    // Used to work out how a model gates its reasoning mode.
    if args[2] == "dumptemplate" {
        let s = LlamaSummariser::open(args[1].clone().into(), SummariserConfig::default()).unwrap();
        match s.model().chat_template(None::<&str>) {
            Ok(t) => println!("{}", t.to_string().unwrap_or_default()),
            Err(e) => println!("no chat template: {e}"),
        }
        return;
    }

    let segments: Vec<Segment> =
        serde_json::from_str(&std::fs::read_to_string(&args[2]).unwrap()).unwrap();

    let defaults = LlamaContextParams::default();
    eprintln!(
        "STAT kv_type_k={:?} kv_type_v={:?}",
        defaults.type_k(),
        defaults.type_v()
    );

    let assistant_prefill = if args.get(5).map(String::as_str) == Some("nothink") {
        "<think>\n\n</think>\n\n".to_string()
    } else {
        String::new()
    };
    let sampling = match args.get(6).map(String::as_str).unwrap_or("greedy") {
        "greedy" => Sampling::Greedy,
        // The Qwen card's non-thinking row, presence penalty included.
        "qwen" => Sampling::TopPK {
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            min_p: 0.0,
            penalty_last_n: 256,
            penalty_repeat: 1.0,
            penalty_present: 1.5,
            seed: 1234,
        },
        // Low temperature WITHOUT the presence penalty, to separate the two
        // effects (titan-router's grid).
        "lowtemp" => Sampling::TopPK {
            temperature: 0.2,
            top_p: 0.9,
            top_k: 20,
            min_p: 0.02,
            penalty_last_n: 256,
            penalty_repeat: 1.0,
            penalty_present: 0.0,
            seed: 1234,
        },
        "mirostat" => Sampling::MirostatV2 {
            tau: 5.0,
            eta: 0.1,
            seed: 1234,
        },
        other => panic!("unknown sampling {other}"),
    };
    let config = SummariserConfig {
        threads,
        sampling,
        assistant_prefill,
        max_tokens: args
            .get(8)
            .map(|s| s.parse().unwrap())
            .unwrap_or_else(|| SummariserConfig::default().max_tokens),
        ..SummariserConfig::default()
    };
    eprintln!(
        "STAT model={} n_ctx={} max_tokens={} threads={} prefill={:?} sampling={:?}",
        args[1],
        config.n_ctx,
        config.max_tokens,
        config.threads,
        config.assistant_prefill,
        config.sampling
    );

    let t_load = Instant::now();
    let s = LlamaSummariser::open(args[1].clone().into(), config).unwrap();
    eprintln!("STAT load_secs={:.1}", t_load.elapsed().as_secs_f64());

    let t0 = Instant::now();
    let mut prompt_tokens = 0usize;
    let mut prefill_done_at = None;
    let mut generated = 0usize;
    let mut hit_cap = false;
    let mut system_prompt = preset_prompt(preset).to_string();
    if let Some(path) = args.get(7).filter(|p| p.as_str() != "none") {
        system_prompt.push_str(&std::fs::read_to_string(path).unwrap());
    }
    let out = s
        .summarise_with_progress(&segments, &[], "", &system_prompt, |p| match p {
            SummariseProgress::Prefill { done, total } => {
                prompt_tokens = total;
                if done == total {
                    prefill_done_at = Some(t0.elapsed());
                    eprintln!(
                        "HEARTBEAT prefill {total} tokens at {:.0}s",
                        t0.elapsed().as_secs_f64()
                    );
                }
            }
            // One callback per generated token; the EOG token reports `max`
            // rather than its own index, so count callbacks instead of trusting
            // `done` — otherwise a model that stops early is indistinguishable
            // from one that ran to the cap.
            SummariseProgress::Generate { done, max, .. } => {
                generated += 1;
                hit_cap = done == max && generated >= max;
                if generated % 200 == 0 {
                    eprintln!(
                        "HEARTBEAT gen={generated} at {:.0}s",
                        t0.elapsed().as_secs_f64()
                    );
                }
            }
        })
        .unwrap();

    let total = t0.elapsed();
    let prefill = prefill_done_at.unwrap_or(total);
    let gen = total.saturating_sub(prefill);
    eprintln!(
        "STAT prompt_tokens={prompt_tokens} prefill_secs={:.1} prefill_tok_s={:.1} \
         gen_tokens={generated} hit_cap={hit_cap} gen_secs={:.1} gen_tok_s={:.2} total_secs={:.1} \
         out_chars={} out_words={}",
        prefill.as_secs_f64(),
        prompt_tokens as f64 / prefill.as_secs_f64().max(0.001),
        gen.as_secs_f64(),
        generated as f64 / gen.as_secs_f64().max(0.001),
        total.as_secs_f64(),
        out.len(),
        out.split_whitespace().count(),
    );
    println!("{out}");
}
