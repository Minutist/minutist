//! Throwaway bake-off harness: summarise a real `transcript.json` with a chosen
//! model + preset, reporting prefill / generation timings.
//!
//! usage: sumcheck <model.gguf> <transcript.json> <preset> [threads] [nothink]
//!
//! `nothink` prefills Qwen's closed `<think></think>` block so a hybrid
//! reasoning model answers directly instead of reasoning to the token cap.
use llama_cpp_2::context::params::LlamaContextParams;
use minutist_common::Segment;
use settings::{preset_prompt, SummaryPreset};
use std::time::Instant;
use summariser::{LlamaSummariser, SummariseProgress, SummariserConfig};

fn main() {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_max_level(tracing::Level::WARN)
        .init();
    let args: Vec<String> = std::env::args().collect();
    let preset = match args[3].as_str() {
        "default" => SummaryPreset::Default,
        "filter_chit_chat" => SummaryPreset::FilterChitChat,
        "action_items" => SummaryPreset::ActionItems,
        "detailed" => SummaryPreset::Detailed,
        other => panic!("unknown preset {other}"),
    };
    let threads: i32 = args.get(4).map(|s| s.parse().unwrap()).unwrap_or(8);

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
    let config = SummariserConfig {
        threads,
        assistant_prefill,
        ..SummariserConfig::default()
    };
    eprintln!(
        "STAT model={} n_ctx={} max_tokens={} threads={} prefill={:?}",
        args[1], config.n_ctx, config.max_tokens, config.threads, config.assistant_prefill
    );

    let t_load = Instant::now();
    let s = LlamaSummariser::open(args[1].clone().into(), config).unwrap();
    eprintln!("STAT load_secs={:.1}", t_load.elapsed().as_secs_f64());

    let t0 = Instant::now();
    let mut prompt_tokens = 0usize;
    let mut prefill_done_at = None;
    let mut generated = 0usize;
    let mut hit_cap = false;
    let out = s
        .summarise_with_progress(&segments, &[], "", preset_prompt(preset), &mut |p| match p {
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
            SummariseProgress::Generate { done, max } => {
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
