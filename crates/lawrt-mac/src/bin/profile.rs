//! Reproducible llama.cpp workload profiler for selecting a native Metal kernel.

use std::cmp::Ordering;
use std::fs::{self, File};
use std::io::{BufReader, Read as _};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::Context as _;
use clap::Parser;
use lawrt_mac::{MacWorker, ProfileOptions, ProfileRun};
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest as _, Sha256};

const SCHEMA_VERSION: u32 = 1;
const LLAMA_CPP_RS_VERSION: &str = "0.1.153";

#[derive(Debug, Parser)]
#[command(about = "Profile Qwen3 prefill and batch-1 decode through llama.cpp/Metal")]
struct Args {
    /// GGUF model to load. Use the target Qwen3-8B deployment quant for claims.
    #[arg(long)]
    model: PathBuf,

    /// Comma-separated active prompt lengths.
    ///
    /// The default is a round-number sweep for orientation only. It steps from
    /// 2048 straight to 6144, over the range the retrieval pipeline actually
    /// produces. Any measurement used to gate a kernel change must instead pass
    /// the operating points that `lawos-cli eval` prints, which are the measured
    /// p50/p95/max prefill of a real run.
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "2048,6144,8192,12288,16384"
    )]
    prompt_lengths: Vec<usize>,

    /// Forced batch-1 decode steps measured after each prompt.
    #[arg(long, default_value_t = 32)]
    decode_tokens: usize,

    /// Warmup passes per prompt length, excluded from summary statistics.
    #[arg(long, default_value_t = 2)]
    warmups: usize,

    /// Measured passes per prompt length.
    #[arg(long, default_value_t = 5)]
    rounds: usize,

    /// Logical prompt batch size used to chunk long evidence packages.
    #[arg(long, default_value_t = 2048)]
    batch_size: u32,

    /// Physical micro-batch size used by llama.cpp.
    #[arg(long, default_value_t = 512)]
    micro_batch_size: u32,

    /// Valid token ID repeated to construct the synthetic prompt and decode.
    #[arg(long, default_value_t = 220)]
    token_id: u32,

    /// Skip hashing a multi-gigabyte model when doing an informal local smoke run.
    #[arg(long)]
    skip_model_hash: bool,

    /// Short 64/256-token smoke configuration.
    #[arg(long)]
    quick: bool,

    /// Run exactly one profile invocation for a one-shot Metal GPU capture.
    #[arg(long, conflicts_with = "quick")]
    capture_only: bool,

    /// JSON output path.
    #[arg(
        long,
        default_value = "artifacts/benchmarks/qwen3-runtime/profile.json"
    )]
    output: PathBuf,
}

#[derive(Debug, Serialize)]
struct Report {
    schema_version: u32,
    generated_unix_seconds: u64,
    model: ModelMetadata,
    runtime: RuntimeMetadata,
    host: HostMetadata,
    settings: Settings,
    shapes: Vec<ShapeReport>,
}

#[derive(Debug, Serialize)]
struct ModelMetadata {
    path: String,
    bytes: u64,
    sha256: Option<String>,
    vocabulary_size: i32,
    load_wall_ms: f64,
}

#[derive(Debug, Serialize)]
struct RuntimeMetadata {
    lawrt_mac_version: &'static str,
    llama_cpp_rs_version: &'static str,
    profile_mode: &'static str,
}

#[derive(Debug, Serialize)]
struct HostMetadata {
    macos_version: Option<String>,
    hardware_model: Option<String>,
    memory_bytes: Option<u64>,
    displays_and_gpus: Option<Value>,
}

#[derive(Debug, Serialize)]
struct Settings {
    prompt_lengths: Vec<usize>,
    decode_tokens: usize,
    warmups: usize,
    rounds: usize,
    batch_size: u32,
    micro_batch_size: u32,
    repeated_token_id: u32,
    prompt_kind: &'static str,
    decode_kind: &'static str,
}

#[derive(Debug, Serialize)]
struct ShapeReport {
    prompt_tokens: usize,
    context_size: u32,
    first_run: Measurement,
    summary: Summary,
    measurements: Vec<Measurement>,
}

#[derive(Debug, Clone, Copy, Serialize)]
struct Measurement {
    prefill_wall_ms: f64,
    prefill_llama_ms: f64,
    prefill_tokens_per_second: f64,
    decode_wall_ms: f64,
    decode_llama_ms: f64,
    decode_ms_per_token: f64,
    decode_tokens_per_second: f64,
}

#[derive(Debug, Serialize)]
struct Summary {
    prefill_wall_ms: Distribution,
    prefill_llama_ms: Distribution,
    prefill_tokens_per_second: Distribution,
    decode_wall_ms: Distribution,
    decode_llama_ms: Distribution,
    decode_ms_per_token: Distribution,
    decode_tokens_per_second: Distribution,
}

#[derive(Debug, Serialize)]
struct Distribution {
    median: f64,
    p95: f64,
}

impl Measurement {
    fn from_run(run: ProfileRun) -> Self {
        let prompt_tokens = f64::from(run.prompt_tokens);
        let decode_tokens = f64::from(run.decode_tokens);
        Self {
            prefill_wall_ms: run.timings.prefill_wall_ms,
            prefill_llama_ms: run.timings.llama_prefill_ms,
            prefill_tokens_per_second: prompt_tokens * 1_000.0 / run.timings.prefill_wall_ms,
            decode_wall_ms: run.timings.decode_wall_ms,
            decode_llama_ms: run.timings.llama_decode_ms,
            decode_ms_per_token: run.timings.decode_wall_ms / decode_tokens,
            decode_tokens_per_second: decode_tokens * 1_000.0 / run.timings.decode_wall_ms,
        }
    }
}

fn main() -> anyhow::Result<()> {
    let mut args = Args::parse();
    validate_and_normalize_args(&mut args)?;

    let model_bytes = fs::metadata(&args.model)
        .with_context(|| format!("reading model metadata from {}", args.model.display()))?
        .len();
    let model_sha256 = if args.skip_model_hash {
        None
    } else {
        Some(hash_file(&args.model)?)
    };

    let load_started = Instant::now();
    let worker = MacWorker::load(&args.model)?;
    let load_wall_ms = load_started.elapsed().as_secs_f64() * 1_000.0;
    anyhow::ensure!(
        args.token_id < u32::try_from(worker.n_vocab())?,
        "--token-id {} is outside model vocabulary of size {}",
        args.token_id,
        worker.n_vocab()
    );

    let mut shapes = Vec::with_capacity(args.prompt_lengths.len());
    for &prompt_tokens in &args.prompt_lengths {
        let context_size = required_context_size(prompt_tokens, args.decode_tokens)?;
        let options = ProfileOptions {
            decode_tokens: args.decode_tokens,
            context_size,
            batch_size: args.batch_size,
            micro_batch_size: args.micro_batch_size,
            continuation_token: args.token_id,
        };
        let prompt = vec![args.token_id; prompt_tokens];

        let first_run = Measurement::from_run(worker.profile(&prompt, &options)?);
        let measurements = collect_measurements(&worker, &prompt, &options, &args, first_run)?;
        let summary = summarize(&measurements);
        shapes.push(ShapeReport {
            prompt_tokens,
            context_size,
            first_run,
            summary,
            measurements,
        });
    }

    let report = build_report(
        &args,
        model_bytes,
        model_sha256,
        load_wall_ms,
        &worker,
        shapes,
    )?;

    if let Some(parent) = args.output.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("creating output directory {}", parent.display()))?;
    }
    let json = serde_json::to_vec_pretty(&report)?;
    fs::write(&args.output, json)
        .with_context(|| format!("writing profile report {}", args.output.display()))?;
    println!("wrote {}", args.output.display());
    Ok(())
}

fn validate_and_normalize_args(args: &mut Args) -> anyhow::Result<()> {
    anyhow::ensure!(args.decode_tokens > 0, "--decode-tokens must be positive");
    anyhow::ensure!(args.rounds > 0, "--rounds must be positive");
    anyhow::ensure!(
        !args.prompt_lengths.is_empty() && args.prompt_lengths.iter().all(|length| *length > 0),
        "--prompt-lengths must contain positive values"
    );

    if args.quick {
        args.prompt_lengths = vec![64, 256];
        args.decode_tokens = 4;
        args.warmups = 1;
        args.rounds = 2;
    }

    if args.capture_only {
        anyhow::ensure!(
            args.prompt_lengths.len() == 1,
            "--capture-only requires exactly one --prompt-lengths value"
        );
        anyhow::ensure!(
            std::env::var("MTL_CAPTURE_ENABLED").as_deref() == Ok("1"),
            "--capture-only requires MTL_CAPTURE_ENABLED=1"
        );
        anyhow::ensure!(
            matches!(
                std::env::var("GGML_METAL_CAPTURE_COMPUTE").as_deref(),
                Ok("1" | "2")
            ),
            "--capture-only requires GGML_METAL_CAPTURE_COMPUTE=1 (prefill) or 2 (decode)"
        );
        args.warmups = 0;
        args.rounds = 1;
    }

    Ok(())
}

fn collect_measurements(
    worker: &MacWorker,
    prompt: &[u32],
    options: &ProfileOptions,
    args: &Args,
    first_run: Measurement,
) -> anyhow::Result<Vec<Measurement>> {
    if args.capture_only {
        // The Metal backend names a capture with the process ID. A second
        // context in this process would try to write the same path again.
        return Ok(vec![first_run]);
    }

    for _ in 0..args.warmups {
        let _ = worker.profile(prompt, options)?;
    }

    let mut measurements = Vec::with_capacity(args.rounds);
    for _ in 0..args.rounds {
        measurements.push(Measurement::from_run(worker.profile(prompt, options)?));
    }
    Ok(measurements)
}

fn build_report(
    args: &Args,
    model_bytes: u64,
    model_sha256: Option<String>,
    load_wall_ms: f64,
    worker: &MacWorker,
    shapes: Vec<ShapeReport>,
) -> anyhow::Result<Report> {
    Ok(Report {
        schema_version: SCHEMA_VERSION,
        generated_unix_seconds: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .context("system clock predates Unix epoch")?
            .as_secs(),
        model: ModelMetadata {
            path: args.model.display().to_string(),
            bytes: model_bytes,
            sha256: model_sha256,
            vocabulary_size: worker.n_vocab(),
            load_wall_ms,
        },
        runtime: RuntimeMetadata {
            lawrt_mac_version: env!("CARGO_PKG_VERSION"),
            llama_cpp_rs_version: LLAMA_CPP_RS_VERSION,
            profile_mode: "forced-token decode with logits enabled",
        },
        host: collect_host_metadata(),
        settings: Settings {
            prompt_lengths: args.prompt_lengths.clone(),
            decode_tokens: args.decode_tokens,
            warmups: args.warmups,
            rounds: args.rounds,
            batch_size: args.batch_size,
            micro_batch_size: args.micro_batch_size,
            repeated_token_id: args.token_id,
            prompt_kind: "synthetic repeated-token kernel workload",
            decode_kind: "batch-1 fixed token; sampling excluded; logits requested",
        },
        shapes,
    })
}

fn required_context_size(prompt_tokens: usize, decode_tokens: usize) -> anyhow::Result<u32> {
    let required = prompt_tokens
        .checked_add(decode_tokens)
        .and_then(|value| value.checked_add(1))
        .context("context length overflow")?;
    let rounded = required
        .checked_add(255)
        .context("context rounding overflow")?
        / 256
        * 256;
    u32::try_from(rounded).context("context does not fit in u32")
}

fn summarize(measurements: &[Measurement]) -> Summary {
    Summary {
        prefill_wall_ms: distribution(measurements, |item| item.prefill_wall_ms),
        prefill_llama_ms: distribution(measurements, |item| item.prefill_llama_ms),
        prefill_tokens_per_second: distribution(measurements, |item| {
            item.prefill_tokens_per_second
        }),
        decode_wall_ms: distribution(measurements, |item| item.decode_wall_ms),
        decode_llama_ms: distribution(measurements, |item| item.decode_llama_ms),
        decode_ms_per_token: distribution(measurements, |item| item.decode_ms_per_token),
        decode_tokens_per_second: distribution(measurements, |item| item.decode_tokens_per_second),
    }
}

fn distribution(measurements: &[Measurement], field: impl Fn(&Measurement) -> f64) -> Distribution {
    let mut values: Vec<f64> = measurements.iter().map(field).collect();
    values.sort_by(|left, right| left.partial_cmp(right).unwrap_or(Ordering::Equal));
    Distribution {
        median: median(&values),
        p95: p95(&values),
    }
}

fn median(values: &[f64]) -> f64 {
    let middle = values.len() / 2;
    if values.len().is_multiple_of(2) {
        f64::midpoint(values[middle - 1], values[middle])
    } else {
        values[middle]
    }
}

fn p95(values: &[f64]) -> f64 {
    // Integer nearest-rank percentile: ceil(0.95 * N), without lossy casts.
    let rank = (95 * values.len()).div_ceil(100);
    values[rank.saturating_sub(1).min(values.len() - 1)]
}

fn hash_file(path: &Path) -> anyhow::Result<String> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut hasher = Sha256::new();
    let mut buffer = vec![0_u8; 1024 * 1024];
    loop {
        let read = reader.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn collect_host_metadata() -> HostMetadata {
    HostMetadata {
        macos_version: command_text("sw_vers", &["-productVersion"]),
        hardware_model: command_text("sysctl", &["-n", "hw.model"]),
        memory_bytes: command_text("sysctl", &["-n", "hw.memsize"])
            .and_then(|value| value.parse().ok()),
        displays_and_gpus: command_text(
            "system_profiler",
            &["SPDisplaysDataType", "-json", "-detailLevel", "mini"],
        )
        .and_then(|value| serde_json::from_str(&value).ok()),
    }
}

fn command_text(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let value = String::from_utf8(output.stdout).ok()?;
    Some(value.trim().to_owned())
}

#[cfg(test)]
mod tests {
    use super::{median, p95, required_context_size};

    /// Exact equality, asserted on bits.
    ///
    /// `median` and `p95` *select* values or take a midpoint of two exactly
    /// representable ones — they do not accumulate. So bit equality is the
    /// property that actually holds, and asserting it says more than a tolerance
    /// would: a tolerance-based check would still pass if these functions started
    /// computing an average.
    fn same(left: f64, right: f64) -> bool {
        left.to_bits() == right.to_bits()
    }

    #[test]
    fn context_size_is_rounded_and_has_decode_room() {
        let size = required_context_size(2048, 32).expect("2081 rounds to 2304 and fits in u32");
        assert_eq!(size, 2304);
    }

    /// The +1 and the rounding are both load-bearing, so pin the boundaries.
    ///
    /// A prompt landing exactly on a 256 boundary still needs the extra slot: a
    /// context sized to the prompt alone leaves no room for the first decoded
    /// token, and llama.cpp fails at generation time rather than at admission.
    #[test]
    fn context_size_rounds_up_at_every_boundary() {
        // 255 + 0 + 1 = 256, already aligned.
        assert_eq!(required_context_size(255, 0).expect("fits"), 256);
        // 256 + 0 + 1 = 257, must round up to the next block.
        assert_eq!(required_context_size(256, 0).expect("fits"), 512);
        assert_eq!(required_context_size(0, 0).expect("fits"), 256);
    }

    /// Overflow is reported, not wrapped.
    #[test]
    fn context_size_refuses_to_overflow() {
        assert!(required_context_size(usize::MAX, 1).is_err());
        // Fits in usize, cannot fit in u32.
        assert!(required_context_size(usize::MAX / 2, 0).is_err());
    }

    #[test]
    fn summary_statistics_are_deterministic() {
        let odd = [1.0, 2.0, 3.0, 4.0, 100.0];
        assert!(same(median(&odd), 3.0));
        assert!(same(p95(&odd), 100.0));

        let even = [1.0, 2.0, 3.0, 4.0];
        assert!(same(median(&even), 2.5));
    }

    /// A single sample is its own median and its own p95.
    #[test]
    fn single_sample_statistics() {
        let one = [7.5];
        assert!(same(median(&one), 7.5));
        assert!(same(p95(&one), 7.5));
    }

    /// p95 must not fall off the end for sample sizes where the rank rounds up.
    ///
    /// `ceil(0.95 * 20)` is 19, and `ceil(0.95 * 21)` is 20 — both index the last
    /// or second-to-last element, which is where an off-by-one hides.
    #[test]
    fn p95_stays_in_bounds_across_sample_sizes() {
        for count in 1..=64u32 {
            let values: Vec<f64> = (0..count).map(f64::from).collect();
            let result = p95(&values);
            assert!(
                result >= 0.0 && result <= f64::from(count - 1),
                "p95 of {count} samples returned {result}",
            );
        }
    }

    /// Empty input must report rather than panic.
    ///
    /// Both functions index unconditionally: `median` computes `values[middle-1]`
    /// which underflows at `middle == 0`, and `p95` computes `values.len() - 1`.
    /// A benchmark run where every iteration was discarded — thermal throttling
    /// tripped a filter, or the model failed to load — reaches these with an
    /// empty slice and panics in the reporting path, destroying the run's
    /// diagnostics at exactly the moment they are wanted.
    ///
    /// Enable once the signatures return `Option<f64>`.
    #[test]
    #[ignore = "future: median/p95 must return Option<f64> rather than indexing blind"]
    fn empty_samples_do_not_panic() {
        let empty: [f64; 0] = [];
        // Deliberately written against the intended signature.
        let median_result = std::panic::catch_unwind(|| median(&empty));
        let p95_result = std::panic::catch_unwind(|| p95(&empty));
        assert!(
            median_result.is_ok() && p95_result.is_ok(),
            "summary statistics panic on an empty sample set",
        );
    }
}
