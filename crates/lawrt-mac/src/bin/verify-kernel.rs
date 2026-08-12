//! Deterministic end-to-end correctness check for Metal kernel experiments.

use std::fs;
use std::path::PathBuf;

use anyhow::Context as _;
use clap::Parser;
use lawrt_mac::{GenerateOptions, MacWorker};
use serde::Serialize;

#[derive(Debug, Parser)]
#[command(about = "Emit a deterministic token fingerprint for a llama.cpp kernel build")]
struct Args {
    /// GGUF model to load.
    #[arg(long)]
    model: PathBuf,

    /// Nondegenerate prompt used for greedy verification.
    #[arg(
        long,
        default_value = "The governing law of this agreement is determined by"
    )]
    prompt: String,

    /// Maximum greedy continuation tokens.
    #[arg(long, default_value_t = 8)]
    max_tokens: usize,

    /// JSON output path.
    #[arg(long)]
    output: PathBuf,
}

#[derive(Debug, Serialize)]
struct Verification {
    prompt: String,
    prompt_ids: Vec<u32>,
    max_tokens: usize,
    generated_ids: Vec<u32>,
    generated_text: String,
    finish_reason: String,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    anyhow::ensure!(!args.prompt.trim().is_empty(), "--prompt must not be empty");
    anyhow::ensure!(args.max_tokens > 0, "--max-tokens must be positive");

    let worker = MacWorker::load(&args.model)?;
    let prompt_ids = worker.tokenize_native(&args.prompt)?;
    anyhow::ensure!(
        prompt_ids.len() > 1,
        "verification prompt must span multiple tokens"
    );
    let required = prompt_ids
        .len()
        .checked_add(args.max_tokens)
        .and_then(|value| value.checked_add(1))
        .context("context length overflow")?;
    let context_size = u32::try_from(required.next_multiple_of(256))?;
    let generated = worker.generate(
        &prompt_ids,
        &GenerateOptions {
            max_tokens: args.max_tokens,
            context_size,
            seed: None,
            ..GenerateOptions::default()
        },
    )?;
    let generated_text = worker.detokenize_native(&generated.ids)?;
    let verification = Verification {
        prompt: args.prompt,
        prompt_ids,
        max_tokens: args.max_tokens,
        generated_ids: generated.ids,
        generated_text,
        finish_reason: format!("{:?}", generated.finish),
    };

    if let Some(parent) = args.output.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("creating output directory {}", parent.display()))?;
    }
    fs::write(&args.output, serde_json::to_vec_pretty(&verification)?)
        .with_context(|| format!("writing {}", args.output.display()))?;
    println!("wrote {}", args.output.display());
    Ok(())
}
