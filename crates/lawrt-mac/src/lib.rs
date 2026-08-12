//! llama.cpp inference worker for `LawOS` on Apple Metal.
//!
//! # The contract this enforces
//!
//! The worker is handed **token IDs**, never text. It does not tokenize, does
//! not apply a chat template, and does not add a BOS marker of its own. Every
//! one of those is a way for a backend to quietly change the prompt, and a
//! prompt that differs between backends makes cross-backend benchmarks
//! meaningless without anything reporting a problem.
//!
//! # Why this crate opts out of the workspace lints
//!
//! `unsafe_code = "forbid"` cannot be relaxed from inside a crate that inherits
//! it, and an FFI boundary needs `unsafe`. The unsafe itself lives in the
//! `llama-cpp-2` bindings rather than in this file, but the lint applies to the
//! whole crate either way.
//!
//! # Tokenizer parity
//!
//! llama.cpp reimplements the tokenizer in C++, has never seen the `tokenizers`
//! crate, and GGUF conversion re-embeds the vocabulary into the model file. That
//! makes it the first genuinely independent implementation available to compare
//! against, and therefore the first test capable of catching a real divergence
//! rather than version drift. See `tests/differential.rs`.

use std::num::NonZeroU32;
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::Context as _;
use llama_cpp_2::TokenToStringError;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::{LlamaModelParams, LlamaSplitMode};
use llama_cpp_2::model::{AddBos, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;

/// A loaded GGUF model.
///
/// Owns the llama.cpp backend, so exactly one should exist per process.
pub struct MacWorker {
    backend: LlamaBackend,
    model: LlamaModel,
    offload_to_gpu: bool,
}

/// A persistent single-sequence context that can reuse an exact prompt prefix
/// across sequential requests.
pub struct MacSession<'model> {
    context: LlamaContext<'model>,
    cache_slots: Vec<Option<PromptCacheEntry>>,
    cache_clock: u64,
    batch_capacity: usize,
    sequence_context_capacity: u32,
    total_context_capacity: usize,
}

#[derive(Debug, Clone)]
struct PromptCacheEntry {
    key: String,
    prompt: Vec<u32>,
    last_used: u64,
}

/// Cross-request prompt KV reuse policy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptCachePolicy {
    /// Clear the KV state before every request. Use this for fair cold benchmarks.
    #[default]
    Disabled,
    /// Retain one prompt and reuse its longest exact prefix on the next request.
    SinglePrefix,
    /// Retain bounded, independently addressed prompt prefixes for documents.
    DocumentSessions,
}

/// What a generation run produced, and why it stopped.
#[derive(Debug, Clone)]
pub struct Generation {
    /// Generated token IDs, excluding the prompt.
    ///
    /// IDs rather than text, so the caller decodes with the canonical tokenizer
    /// instead of trusting the backend's rendering.
    pub ids: Vec<u32>,
    /// Why generation ended.
    pub finish: FinishReason,
    /// Prompt length as the worker received it.
    pub prompt_tokens: usize,
    /// Prompt tokens whose KV state was retained from the previous request.
    pub reused_prompt_tokens: usize,
    /// Prompt tokens evaluated for this request after prefix reuse.
    pub evaluated_prompt_tokens: usize,
    /// Whether the requested document already had a resident cache slot.
    pub prompt_cache_session_hit: bool,
    /// Number of resident document sessions evicted for this request.
    pub prompt_cache_evictions: usize,
    /// Number of document sessions resident after this request.
    pub prompt_cache_resident_sessions: usize,
    /// Wall-clock timings for this generation.
    pub timings: GenerationTimings,
}

/// Runtime timings captured on the real streaming generation path.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GenerationTimings {
    /// Prompt evaluation duration.
    pub prefill: Duration,
    /// Worker invocation to the first emitted token.
    pub time_to_first_token: Option<Duration>,
    /// Sampling and token-by-token decode after prompt evaluation.
    pub decode: Duration,
}

/// Why generation stopped.
///
/// The distinction matters for evaluation: a run that hit the token cap was
/// truncated by us, and one that emitted EOS finished on its own. Collapsing
/// the two makes a truncated answer look complete.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// The model emitted an end-of-generation token.
    EndOfGeneration,
    /// The caller's token budget was reached.
    MaxTokens,
    /// The caller cooperatively cancelled generation.
    Cancelled,
}

/// Generation settings.
#[derive(Debug, Clone)]
pub struct GenerateOptions {
    /// Maximum tokens to generate.
    pub max_tokens: usize,
    /// Context window size available to each document session.
    pub context_size: u32,
    /// Sampling seed. `None` selects greedy decoding.
    ///
    /// Greedy by default because a benchmark that cannot be reproduced is not a
    /// measurement.
    pub seed: Option<u32>,
    /// Maximum logical prompt batch submitted to llama.cpp at once.
    pub batch_size: u32,
    /// Physical micro-batch used while evaluating each logical batch.
    pub micro_batch_size: u32,
    /// Whether exact prompt prefixes may be reused across requests.
    pub prompt_cache_policy: PromptCachePolicy,
    /// Maximum document prefixes retained in one context.
    pub prompt_cache_sessions: usize,
}

/// Settings for a deterministic runtime profiling pass.
///
/// Unlike [`GenerateOptions`], this deliberately feeds a fixed continuation
/// token instead of sampling. The model still computes logits on every decode
/// step, so the measured graph includes the LM head, but the number of measured
/// steps cannot be shortened by an early end-of-generation token.
#[derive(Debug, Clone)]
pub struct ProfileOptions {
    /// Number of forced single-token decode steps after prompt evaluation.
    pub decode_tokens: usize,
    /// Context capacity, including both prompt and forced decode tokens.
    pub context_size: u32,
    /// Maximum logical prompt batch submitted to llama.cpp at once.
    pub batch_size: u32,
    /// Physical micro-batch used by llama.cpp while evaluating the graph.
    pub micro_batch_size: u32,
    /// Valid vocabulary ID fed on every forced decode step.
    pub continuation_token: u32,
}

impl Default for ProfileOptions {
    fn default() -> Self {
        Self {
            decode_tokens: 32,
            context_size: 8192,
            batch_size: 2048,
            micro_batch_size: 512,
            continuation_token: 220,
        }
    }
}

/// Timings from one deterministic prefill-and-decode profiling pass.
///
/// Wall timings include Rust/FFI and dispatch overhead. The `llama_*` fields
/// come from llama.cpp's performance counters. Keeping both prevents a fast
/// GPU kernel from hiding a regression in command submission or integration.
#[derive(Debug, Clone, Copy)]
pub struct ProfileTimings {
    /// Wall-clock time covering all prompt chunks.
    pub prefill_wall_ms: f64,
    /// Wall-clock time covering all forced single-token decode calls.
    pub decode_wall_ms: f64,
    /// llama.cpp prompt-evaluation time.
    pub llama_prefill_ms: f64,
    /// llama.cpp token-evaluation time.
    pub llama_decode_ms: f64,
}

/// Result from [`MacWorker::profile`].
#[derive(Debug, Clone, Copy)]
pub struct ProfileRun {
    /// Number of prompt tokens evaluated.
    pub prompt_tokens: u32,
    /// Number of forced decode steps evaluated.
    pub decode_tokens: u32,
    /// Timing measurements for this pass.
    pub timings: ProfileTimings,
}

fn validate_profile_request(
    vocabulary_size: i32,
    prompt_ids: &[u32],
    options: &ProfileOptions,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        prompt_ids.len() > 1,
        "profiling prompt must contain at least two tokens"
    );
    anyhow::ensure!(options.decode_tokens > 0, "decode_tokens must be positive");
    anyhow::ensure!(
        options.batch_size > 1,
        "batch_size must be at least two for prompt timing"
    );
    anyhow::ensure!(
        options.micro_batch_size > 0,
        "micro_batch_size must be positive"
    );
    anyhow::ensure!(
        options.micro_batch_size <= options.batch_size,
        "micro_batch_size must not exceed batch_size"
    );
    anyhow::ensure!(
        options.continuation_token < u32::try_from(vocabulary_size)?,
        "continuation token {} is outside vocabulary of size {vocabulary_size}",
        options.continuation_token
    );

    let required_context = prompt_ids
        .len()
        .checked_add(options.decode_tokens)
        .context("prompt and decode length overflow")?;
    anyhow::ensure!(
        required_context <= options.context_size as usize,
        "prompt plus decode requires {required_context} positions but context_size is {}",
        options.context_size
    );
    Ok(())
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            max_tokens: 256,
            context_size: 4096,
            seed: None,
            batch_size: 2048,
            micro_batch_size: 512,
            prompt_cache_policy: PromptCachePolicy::Disabled,
            prompt_cache_sessions: 1,
        }
    }
}

fn validate_generation_request(
    prompt_ids: &[u32],
    options: &GenerateOptions,
) -> anyhow::Result<()> {
    anyhow::ensure!(!prompt_ids.is_empty(), "prompt must not be empty");
    anyhow::ensure!(options.batch_size > 1, "batch_size must be at least two");
    anyhow::ensure!(
        options.micro_batch_size > 0 && options.micro_batch_size <= options.batch_size,
        "micro_batch_size must be positive and no larger than batch_size"
    );
    anyhow::ensure!(
        prompt_ids.len() < options.context_size as usize,
        "prompt of {} tokens does not fit a context of {}",
        prompt_ids.len(),
        options.context_size
    );
    let required_context = prompt_ids
        .len()
        .checked_add(options.max_tokens)
        .context("prompt and generation length overflow")?;
    anyhow::ensure!(
        required_context <= options.context_size as usize,
        "prompt plus generation requires {required_context} positions but context_size is {}",
        options.context_size
    );
    Ok(())
}

fn cancelled_generation(prompt_tokens: usize, prefill: Duration) -> Generation {
    Generation {
        ids: Vec::new(),
        finish: FinishReason::Cancelled,
        prompt_tokens,
        reused_prompt_tokens: 0,
        evaluated_prompt_tokens: 0,
        prompt_cache_session_hit: false,
        prompt_cache_evictions: 0,
        prompt_cache_resident_sessions: 0,
        timings: GenerationTimings {
            prefill,
            ..GenerationTimings::default()
        },
    }
}

impl MacWorker {
    /// Load a GGUF model.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend cannot start or the model cannot load.
    pub fn load(model_path: &Path) -> anyhow::Result<Self> {
        Self::load_with_model_params(model_path, &LlamaModelParams::default(), true)
    }

    /// Load a GGUF model without GPU offload.
    ///
    /// This is the portable correctness path for tokenizer and generation
    /// differential tests. It deliberately avoids creating a Metal command
    /// queue, so those tests can run in CPU-only CI and restricted sandboxes;
    /// production and Metal-specific tests should use [`Self::load`].
    ///
    /// # Errors
    ///
    /// Returns an error if the backend cannot start or the model cannot load.
    pub fn load_cpu(model_path: &Path) -> anyhow::Result<Self> {
        Self::load_with_model_params(
            model_path,
            &LlamaModelParams::default()
                .with_n_gpu_layers(0)
                .with_split_mode(LlamaSplitMode::None)
                .with_main_gpu(-1),
            false,
        )
    }

    fn load_with_model_params(
        model_path: &Path,
        model_params: &LlamaModelParams,
        offload_to_gpu: bool,
    ) -> anyhow::Result<Self> {
        let backend = LlamaBackend::init().context("initializing llama.cpp backend")?;
        let model = LlamaModel::load_from_file(&backend, model_path, model_params)
            .with_context(|| format!("loading model {}", model_path.display()))?;
        Ok(Self {
            backend,
            model,
            offload_to_gpu,
        })
    }

    /// Create a persistent inference context with bounded prompt-cache slots.
    ///
    /// # Errors
    ///
    /// Returns an error when llama.cpp cannot allocate the requested context.
    pub fn session(&self, options: &GenerateOptions) -> anyhow::Result<MacSession<'_>> {
        anyhow::ensure!(options.batch_size > 1, "batch_size must be at least two");
        anyhow::ensure!(
            options.micro_batch_size > 0 && options.micro_batch_size <= options.batch_size,
            "micro_batch_size must be positive and no larger than batch_size"
        );
        anyhow::ensure!(
            options.prompt_cache_sessions > 0,
            "prompt_cache_sessions must be positive"
        );
        let sequence_capacity = match options.prompt_cache_policy {
            PromptCachePolicy::DocumentSessions => options.prompt_cache_sessions,
            PromptCachePolicy::Disabled | PromptCachePolicy::SinglePrefix => 1,
        };
        let total_context_size = options
            .context_size
            .checked_mul(u32::try_from(sequence_capacity)?)
            .context("document-session context capacity overflow")?;
        let context_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(total_context_size))
            .with_n_batch(options.batch_size)
            .with_n_ubatch(options.micro_batch_size)
            .with_n_seq_max(u32::try_from(sequence_capacity)?)
            .with_offload_kqv(self.offload_to_gpu)
            .with_op_offload(self.offload_to_gpu);
        let context = self
            .model
            .new_context(&self.backend, context_params)
            .context("creating persistent llama.cpp context")?;
        Ok(MacSession {
            context,
            cache_slots: vec![None; sequence_capacity],
            cache_clock: 0,
            batch_capacity: usize::try_from(options.batch_size)?,
            sequence_context_capacity: options.context_size,
            total_context_capacity: usize::try_from(total_context_size)?,
        })
    }

    /// Vocabulary size as llama.cpp sees it, from the GGUF metadata.
    ///
    /// Worth checking against the canonical tokenizer at startup: a model whose
    /// weights load fine but whose vocabulary disagrees produces plausible
    /// nonsense rather than an error.
    #[must_use]
    pub fn n_vocab(&self) -> i32 {
        self.model.n_vocab()
    }

    /// Tokenize using llama.cpp's own implementation.
    ///
    /// **Not** the production path — production tokenizes in `lawtoken` and
    /// sends IDs. This exists so the two implementations can be diffed.
    ///
    /// `AddBos::Never` is not a preference. Qwen3's prompt contract has no BOS,
    /// and `AddBos::Always` would silently prepend one to every prompt.
    ///
    /// # Errors
    ///
    /// Returns an error if llama.cpp rejects the input.
    pub fn tokenize_native(&self, text: &str) -> anyhow::Result<Vec<u32>> {
        let tokens = self
            .model
            .str_to_token(text, AddBos::Never)
            .map_err(|e| anyhow::anyhow!("llama.cpp tokenize failed: {e}"))?;
        Ok(tokens
            .into_iter()
            .map(|t| u32::try_from(t.0).unwrap_or_default())
            .collect())
    }

    /// Detokenize using llama.cpp's own implementation, keeping special tokens.
    ///
    /// # Errors
    ///
    /// Returns an error if llama.cpp rejects the IDs.
    pub fn detokenize_native(&self, ids: &[u32]) -> anyhow::Result<String> {
        // Accumulate raw bytes and decode once at the end, rather than decoding
        // each token to a String and concatenating.
        //
        // Byte-level BPE routinely splits a multi-byte character across token
        // boundaries — a ZWJ emoji sequence can span four tokens. Decoding
        // per token asks UTF-8 to interpret a fragment, and the incomplete
        // bytes are dropped rather than held, so the character silently
        // disappears from the output. Concatenating bytes first makes the
        // boundaries irrelevant.
        let mut bytes = Vec::new();
        for &id in ids {
            let token = LlamaToken(i32::try_from(id).context("token id out of range")?);
            let piece = self
                .token_bytes(token)
                .map_err(|e| anyhow::anyhow!("llama.cpp detokenize failed for {id}: {e}"))?;
            bytes.extend_from_slice(&piece);
        }
        String::from_utf8(bytes).context("llama.cpp produced invalid UTF-8")
    }

    /// Profile prompt evaluation and deterministic batch-1 decode separately.
    ///
    /// Prompt input is chunked at `batch_size`, which allows `LawOS`'s ordinary
    /// 2K--12K evidence packages to be measured without requiring a single
    /// enormous logical batch. Only the last prompt token requests logits.
    /// Every forced decode step requests logits so the vocabulary projection is
    /// part of the measured graph.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid dimensions or token IDs, when the prompt and
    /// decode steps do not fit the context, or when llama.cpp rejects a batch.
    pub fn profile(
        &self,
        prompt_ids: &[u32],
        options: &ProfileOptions,
    ) -> anyhow::Result<ProfileRun> {
        validate_profile_request(self.n_vocab(), prompt_ids, options)?;

        let context_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(options.context_size))
            .with_n_batch(options.batch_size)
            .with_n_ubatch(options.micro_batch_size)
            .with_offload_kqv(self.offload_to_gpu)
            .with_op_offload(self.offload_to_gpu)
            .with_no_perf(false);
        let mut context = self
            .model
            .new_context(&self.backend, context_params)
            .context("creating profiling context")?;
        context.reset_timings();

        let batch_capacity = usize::try_from(options.batch_size)?;
        let mut batch = LlamaBatch::new(batch_capacity, 1);
        let final_prompt_index = prompt_ids.len() - 1;

        let prefill_started = Instant::now();
        let mut chunk_start = 0_usize;
        while chunk_start < prompt_ids.len() {
            let remaining = prompt_ids.len() - chunk_start;
            let mut chunk_length = remaining.min(batch_capacity);
            // llama.cpp classifies a one-token call as decode in its performance
            // counters. Avoid leaving a one-token final prompt chunk so its
            // internal prefill/decode split agrees with the wall-clock split.
            if remaining == batch_capacity + 1 {
                chunk_length -= 1;
            }
            let chunk_end = chunk_start + chunk_length;
            let chunk = &prompt_ids[chunk_start..chunk_end];
            batch.clear();
            for (index_in_chunk, &id) in chunk.iter().enumerate() {
                let position = chunk_start
                    .checked_add(index_in_chunk)
                    .context("prompt position overflow")?;
                let token = LlamaToken(i32::try_from(id).context("token id out of range")?);
                batch
                    .add(
                        token,
                        i32::try_from(position)?,
                        &[0],
                        position == final_prompt_index,
                    )
                    .map_err(|error| anyhow::anyhow!("building profiling prompt batch: {error}"))?;
            }
            context
                .decode(&mut batch)
                .map_err(|error| anyhow::anyhow!("profiling prefill failed: {error}"))?;
            chunk_start = chunk_end;
        }
        // llama_decode is asynchronous. Accessing the requested final logits
        // synchronizes the backend and finalizes llama.cpp's prompt counters.
        // Merely measuring the return from decode would time command submission.
        let _ = context.get_logits().first();
        let prefill_wall_ms = prefill_started.elapsed().as_secs_f64() * 1_000.0;

        let continuation = LlamaToken(i32::try_from(options.continuation_token)?);
        let decode_started = Instant::now();
        for step in 0..options.decode_tokens {
            let position = prompt_ids
                .len()
                .checked_add(step)
                .context("decode position overflow")?;
            batch.clear();
            batch
                .add(continuation, i32::try_from(position)?, &[0], true)
                .map_err(|error| anyhow::anyhow!("building profiling decode batch: {error}"))?;
            context
                .decode(&mut batch)
                .map_err(|error| anyhow::anyhow!("profiling decode failed: {error}"))?;
            // Real CPU sampling consumes logits before the next token. Preserve
            // that synchronization boundary and keep each one-token call in
            // llama.cpp's decode counters rather than its queued-prefill bucket.
            let _ = context.get_logits().first();
        }
        let decode_wall_ms = decode_started.elapsed().as_secs_f64() * 1_000.0;
        let llama_timings = context.timings();

        anyhow::ensure!(
            llama_timings.n_p_eval() == i32::try_from(prompt_ids.len())?,
            "llama.cpp counted {} prefill tokens, expected {}",
            llama_timings.n_p_eval(),
            prompt_ids.len()
        );
        anyhow::ensure!(
            llama_timings.n_eval() == i32::try_from(options.decode_tokens)?,
            "llama.cpp counted {} decode evaluations, expected {}",
            llama_timings.n_eval(),
            options.decode_tokens
        );

        Ok(ProfileRun {
            prompt_tokens: u32::try_from(prompt_ids.len())?,
            decode_tokens: u32::try_from(options.decode_tokens)?,
            timings: ProfileTimings {
                prefill_wall_ms,
                decode_wall_ms,
                llama_prefill_ms: llama_timings.t_p_eval_ms(),
                llama_decode_ms: llama_timings.t_eval_ms(),
            },
        })
    }

    /// Raw bytes for one token, growing the buffer when the first attempt is
    /// too small.
    ///
    /// llama.cpp writes into a caller-supplied buffer and reports the required
    /// size as a *negative* length when it does not fit. The initial guess of 8
    /// bytes covers ordinary text but not control tokens — `<|im_start|>` is 12
    /// bytes — so without the retry every prompt marker fails to decode.
    ///
    /// `special = true` keeps control tokens visible rather than dropping them:
    /// an unexpected `<|im_start|>` in generated output is a finding, and hiding
    /// it would make broken output look clean.
    fn token_bytes(&self, token: LlamaToken) -> Result<Vec<u8>, TokenToStringError> {
        token_bytes(&self.model, token)
    }

    /// Generate from canonical token IDs.
    ///
    /// The prompt is exactly `prompt_ids`. Nothing is prepended, appended, or
    /// re-tokenized.
    ///
    /// # Errors
    ///
    /// Returns an error if the prompt is empty, exceeds the context window, or
    /// llama.cpp fails to decode.
    pub fn generate(
        &self,
        prompt_ids: &[u32],
        options: &GenerateOptions,
    ) -> anyhow::Result<Generation> {
        self.generate_streaming(prompt_ids, options, || false, |_id, _bytes| Ok(()))
    }

    /// Generate from canonical token IDs while exposing each sampled token.
    ///
    /// `emit` receives the canonical token ID and the exact byte piece produced
    /// by llama.cpp. The byte piece may end part-way through a UTF-8 scalar, so
    /// callers must decode the stream incrementally rather than converting each
    /// token independently. Cancellation is checked before prefill, after
    /// prefill, and around every decode step.
    ///
    /// # Errors
    ///
    /// Returns an error if the request is invalid, llama.cpp fails, a token
    /// cannot be rendered, or the emission callback rejects a token.
    #[allow(clippy::too_many_lines)]
    pub fn generate_streaming<C, E>(
        &self,
        prompt_ids: &[u32],
        options: &GenerateOptions,
        mut is_cancelled: C,
        mut emit: E,
    ) -> anyhow::Result<Generation>
    where
        C: FnMut() -> bool,
        E: FnMut(u32, &[u8]) -> anyhow::Result<()>,
    {
        let generation_started = Instant::now();
        validate_generation_request(prompt_ids, options)?;
        if is_cancelled() {
            return Ok(cancelled_generation(prompt_ids.len(), Duration::ZERO));
        }
        let context_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(options.context_size))
            .with_n_batch(options.batch_size)
            .with_n_ubatch(options.micro_batch_size)
            .with_offload_kqv(self.offload_to_gpu)
            .with_op_offload(self.offload_to_gpu);
        let mut context = self
            .model
            .new_context(&self.backend, context_params)
            .context("creating llama.cpp context")?;
        let tokens: Vec<LlamaToken> = prompt_ids
            .iter()
            .map(|&id| i32::try_from(id).map(LlamaToken))
            .collect::<Result<_, _>>()
            .context("prompt contains a token id out of range")?;
        let batch_capacity = usize::try_from(options.batch_size)?;
        let mut batch = LlamaBatch::new(batch_capacity, 1);
        let last_index = tokens.len() - 1;
        let prefill_started = Instant::now();
        let mut chunk_start = 0_usize;
        while chunk_start < tokens.len() {
            if is_cancelled() {
                return Ok(cancelled_generation(
                    prompt_ids.len(),
                    prefill_started.elapsed(),
                ));
            }
            let remaining = tokens.len() - chunk_start;
            let mut chunk_length = remaining.min(batch_capacity);
            if remaining == batch_capacity + 1 {
                chunk_length -= 1;
            }
            let chunk_end = chunk_start + chunk_length;
            batch.clear();
            for (index_in_chunk, token) in tokens[chunk_start..chunk_end].iter().enumerate() {
                let position = chunk_start
                    .checked_add(index_in_chunk)
                    .context("prompt position overflow")?;
                // Logits are only wanted for the final prompt token. Requesting
                // them at every position wastes memory proportional to evidence.
                batch
                    .add(
                        *token,
                        i32::try_from(position)?,
                        &[0],
                        position == last_index,
                    )
                    .map_err(|e| anyhow::anyhow!("building prompt batch: {e}"))?;
            }
            context
                .decode(&mut batch)
                .map_err(|e| anyhow::anyhow!("prefill failed: {e}"))?;
            chunk_start = chunk_end;
        }
        // Metal execution is asynchronous. Reading the requested final logits
        // synchronizes the prompt graph so prefill records completed work, not
        // only command submission.
        let _ = context.get_logits().first();
        let prefill = prefill_started.elapsed();

        if is_cancelled() {
            return Ok(cancelled_generation(prompt_ids.len(), prefill));
        }

        let mut sampler = match options.seed {
            Some(seed) => LlamaSampler::chain_simple([LlamaSampler::dist(seed)]),
            None => LlamaSampler::chain_simple([LlamaSampler::greedy()]),
        };

        let mut ids = Vec::new();
        let mut finish = FinishReason::MaxTokens;
        let mut position = i32::try_from(tokens.len())?;
        let decode_started = Instant::now();
        let mut time_to_first_token = None;

        while ids.len() < options.max_tokens {
            if is_cancelled() {
                finish = FinishReason::Cancelled;
                break;
            }
            let token = sampler.sample(&context, batch.n_tokens() - 1);
            sampler.accept(token);

            // Checked before pushing: an EOS token is a terminator, not output.
            // Emitting it would put a control token in the answer text.
            if self.model.is_eog_token(token) {
                finish = FinishReason::EndOfGeneration;
                break;
            }
            let id = u32::try_from(token.0).context("generated token id out of range")?;
            let bytes = self
                .token_bytes(token)
                .map_err(|error| anyhow::anyhow!("rendering generated token {id}: {error}"))?;
            ids.push(id);
            emit(id, &bytes)?;
            time_to_first_token.get_or_insert_with(|| generation_started.elapsed());

            if is_cancelled() {
                finish = FinishReason::Cancelled;
                break;
            }

            batch.clear();
            batch
                .add(token, position, &[0], true)
                .map_err(|e| anyhow::anyhow!("building decode batch: {e}"))?;
            position += 1;

            context
                .decode(&mut batch)
                .map_err(|e| anyhow::anyhow!("decode failed: {e}"))?;
        }

        // The next sampling step normally synchronizes the previous decode,
        // but the final iteration has no successor when the token cap wins.
        // Synchronize here so decode duration always includes the last graph.
        let _ = context.get_logits().first();

        Ok(Generation {
            ids,
            finish,
            prompt_tokens: prompt_ids.len(),
            reused_prompt_tokens: 0,
            evaluated_prompt_tokens: prompt_ids.len(),
            prompt_cache_session_hit: false,
            prompt_cache_evictions: 0,
            prompt_cache_resident_sessions: 0,
            timings: GenerationTimings {
                prefill,
                time_to_first_token,
                decode: decode_started.elapsed(),
            },
        })
    }
}

fn token_bytes(model: &LlamaModel, token: LlamaToken) -> Result<Vec<u8>, TokenToStringError> {
    match model.token_to_piece_bytes(token, 8, true, None) {
        Err(TokenToStringError::InsufficientBufferSpace(needed)) => {
            let size = usize::try_from(-needed).unwrap_or(64);
            model.token_to_piece_bytes(token, size, true, None)
        }
        other => other,
    }
}

impl MacSession<'_> {
    /// Generate while reusing the longest exact prefix held by this session.
    ///
    /// The final prompt token is always evaluated again because KV state does
    /// not preserve the logits required to sample the first output token.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid request or a llama.cpp failure. Any
    /// failure invalidates the whole session cache before it is returned.
    #[allow(clippy::too_many_lines)]
    pub fn generate_streaming_cached<C, E>(
        &mut self,
        prompt_ids: &[u32],
        options: &GenerateOptions,
        is_cancelled: C,
        emit: E,
    ) -> anyhow::Result<Generation>
    where
        C: FnMut() -> bool,
        E: FnMut(u32, &[u8]) -> anyhow::Result<()>,
    {
        self.generate_streaming_document_cached(prompt_ids, None, options, is_cancelled, emit)
    }

    /// Generate with a document identity used to select an independent KV slot.
    /// Exact prompt-token comparison still determines which KV cells are safe
    /// to reuse, so a key collision or changed prompt cannot reuse stale state.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid cache configuration, an invalid request, or
    /// a llama.cpp failure. The affected document slot is invalidated on error.
    #[allow(clippy::too_many_lines)]
    pub fn generate_streaming_document_cached<C, E>(
        &mut self,
        prompt_ids: &[u32],
        document_session_key: Option<&str>,
        options: &GenerateOptions,
        mut is_cancelled: C,
        mut emit: E,
    ) -> anyhow::Result<Generation>
    where
        C: FnMut() -> bool,
        E: FnMut(u32, &[u8]) -> anyhow::Result<()>,
    {
        validate_generation_request(prompt_ids, options)?;
        anyhow::ensure!(
            self.sequence_context_capacity == options.context_size
                && self.context.n_batch() == options.batch_size
                && self.context.n_ubatch() == options.micro_batch_size,
            "generation options do not match the persistent context"
        );
        if options.prompt_cache_policy == PromptCachePolicy::DocumentSessions {
            anyhow::ensure!(
                document_session_key.is_some(),
                "document-session caching requires a session key"
            );
        }
        let mut active_slot = None;
        let result = (|| {
            let generation_started = Instant::now();
            if is_cancelled() {
                return Ok(cancelled_generation(prompt_ids.len(), Duration::ZERO));
            }

            if options.prompt_cache_policy == PromptCachePolicy::Disabled {
                self.context.clear_kv_cache();
                self.cache_slots.iter_mut().for_each(|slot| *slot = None);
            }
            let cache_key = match options.prompt_cache_policy {
                PromptCachePolicy::Disabled => None,
                PromptCachePolicy::SinglePrefix => Some("single-prefix"),
                PromptCachePolicy::DocumentSessions => document_session_key,
            };
            let owned_cache_key = cache_key.map(str::to_owned);
            let (slot_index, session_hit, mut evictions) =
                self.select_cache_slot(cache_key, options.prompt_cache_policy)?;
            active_slot = Some(slot_index);
            let sequence_id = i32::try_from(slot_index)?;
            let cached_prompt = self.cache_slots[slot_index]
                .as_ref()
                .map_or(&[][..], |entry| entry.prompt.as_slice());
            let mut reused =
                reusable_prefix_tokens(options.prompt_cache_policy, cached_prompt, prompt_ids);
            if self
                .context
                .kv_cache_seq_rm(sequence_id, Some(u32::try_from(reused)?), None)
                .is_err()
            {
                self.clear_slot(slot_index)?;
                if let Some(key) = owned_cache_key.clone() {
                    self.cache_slots[slot_index] = Some(PromptCacheEntry {
                        key,
                        prompt: Vec::new(),
                        last_used: self.cache_clock,
                    });
                }
                reused = 0;
            }
            evictions += self.ensure_token_capacity(
                slot_index,
                prompt_ids.len().saturating_add(options.max_tokens),
                reused,
                self.total_context_capacity,
            )?;
            let tokens: Vec<LlamaToken> = prompt_ids
                .iter()
                .map(|&id| i32::try_from(id).map(LlamaToken))
                .collect::<Result<_, _>>()
                .context("prompt contains a token id out of range")?;
            let mut batch = LlamaBatch::new(self.batch_capacity, 1);
            let last_index = tokens.len() - 1;
            let prefill_started = Instant::now();
            let mut chunk_start = reused;
            while chunk_start < tokens.len() {
                if is_cancelled() {
                    self.clear_slot(slot_index)?;
                    return Ok(cancelled_generation(
                        prompt_ids.len(),
                        prefill_started.elapsed(),
                    ));
                }
                let remaining = tokens.len() - chunk_start;
                let mut chunk_length = remaining.min(self.batch_capacity);
                if remaining == self.batch_capacity + 1 {
                    chunk_length -= 1;
                }
                let chunk_end = chunk_start + chunk_length;
                batch.clear();
                for (offset, token) in tokens[chunk_start..chunk_end].iter().enumerate() {
                    let position = chunk_start
                        .checked_add(offset)
                        .context("prompt position overflow")?;
                    batch
                        .add(
                            *token,
                            i32::try_from(position)?,
                            &[sequence_id],
                            position == last_index,
                        )
                        .map_err(|error| {
                            anyhow::anyhow!("building cached prompt batch: {error}")
                        })?;
                }
                self.context
                    .decode(&mut batch)
                    .map_err(|error| anyhow::anyhow!("cached prefill failed: {error}"))?;
                chunk_start = chunk_end;
            }
            let _ = self.context.get_logits().first();
            let prefill = prefill_started.elapsed();
            if is_cancelled() {
                self.clear_slot(slot_index)?;
                return Ok(cancelled_generation(prompt_ids.len(), prefill));
            }

            let mut sampler = match options.seed {
                Some(seed) => LlamaSampler::chain_simple([LlamaSampler::dist(seed)]),
                None => LlamaSampler::chain_simple([LlamaSampler::greedy()]),
            };
            let mut ids = Vec::new();
            let mut finish = FinishReason::MaxTokens;
            let mut position = i32::try_from(tokens.len())?;
            let decode_started = Instant::now();
            let mut time_to_first_token = None;
            while ids.len() < options.max_tokens {
                if is_cancelled() {
                    finish = FinishReason::Cancelled;
                    break;
                }
                let token = sampler.sample(&self.context, batch.n_tokens() - 1);
                sampler.accept(token);
                if self.context.model.is_eog_token(token) {
                    finish = FinishReason::EndOfGeneration;
                    break;
                }
                let id = u32::try_from(token.0).context("generated token id out of range")?;
                let bytes = token_bytes(self.context.model, token)
                    .map_err(|error| anyhow::anyhow!("rendering generated token {id}: {error}"))?;
                ids.push(id);
                emit(id, &bytes)?;
                time_to_first_token.get_or_insert_with(|| generation_started.elapsed());
                batch.clear();
                batch
                    .add(token, position, &[sequence_id], true)
                    .map_err(|error| anyhow::anyhow!("building cached decode batch: {error}"))?;
                position += 1;
                self.context
                    .decode(&mut batch)
                    .map_err(|error| anyhow::anyhow!("cached decode failed: {error}"))?;
            }
            let _ = self.context.get_logits().first();
            if options.prompt_cache_policy == PromptCachePolicy::Disabled {
                self.context.clear_kv_cache();
                self.cache_slots.iter_mut().for_each(|slot| *slot = None);
            } else {
                self.context
                    .kv_cache_seq_rm(sequence_id, Some(u32::try_from(prompt_ids.len())?), None)
                    .map_err(|error| anyhow::anyhow!("trimming generated KV state: {error}"))?;
                self.cache_clock = self.cache_clock.wrapping_add(1);
                let entry = self.cache_slots[slot_index]
                    .as_mut()
                    .context("active prompt-cache slot disappeared")?;
                entry.prompt.clear();
                entry.prompt.extend_from_slice(prompt_ids);
                entry.last_used = self.cache_clock;
            }
            Ok(Generation {
                ids,
                finish,
                prompt_tokens: prompt_ids.len(),
                reused_prompt_tokens: reused,
                evaluated_prompt_tokens: prompt_ids.len() - reused,
                prompt_cache_session_hit: session_hit,
                prompt_cache_evictions: evictions,
                prompt_cache_resident_sessions: self.resident_sessions(),
                timings: GenerationTimings {
                    prefill,
                    time_to_first_token,
                    decode: decode_started.elapsed(),
                },
            })
        })();
        if result.is_err() {
            if let Some(slot_index) = active_slot {
                let _ = self.clear_slot(slot_index);
            } else {
                self.context.clear_kv_cache();
                self.cache_slots.iter_mut().for_each(|slot| *slot = None);
            }
        }
        result
    }

    fn select_cache_slot(
        &mut self,
        key: Option<&str>,
        policy: PromptCachePolicy,
    ) -> anyhow::Result<(usize, bool, usize)> {
        if policy == PromptCachePolicy::Disabled {
            return Ok((0, false, 0));
        }
        let key = key.context("enabled prompt caching requires a cache key")?;
        self.cache_clock = self.cache_clock.wrapping_add(1);
        if let Some(index) = self
            .cache_slots
            .iter()
            .position(|slot| slot.as_ref().is_some_and(|entry| entry.key == key))
        {
            if let Some(entry) = self.cache_slots[index].as_mut() {
                entry.last_used = self.cache_clock;
            }
            return Ok((index, true, 0));
        }
        let (index, evictions) =
            if let Some(index) = self.cache_slots.iter().position(Option::is_none) {
                (index, 0)
            } else {
                let index = self
                    .least_recently_used(None)
                    .context("prompt-cache has no slots")?;
                self.clear_slot(index)?;
                (index, 1)
            };
        self.cache_slots[index] = Some(PromptCacheEntry {
            key: key.to_owned(),
            prompt: Vec::new(),
            last_used: self.cache_clock,
        });
        Ok((index, false, evictions))
    }

    fn ensure_token_capacity(
        &mut self,
        active_slot: usize,
        active_required: usize,
        active_retained: usize,
        context_capacity: usize,
    ) -> anyhow::Result<usize> {
        let victims = token_capacity_eviction_plan(
            &self.cache_slots,
            active_slot,
            active_required,
            active_retained,
            context_capacity,
        )?;
        for victim in &victims {
            self.clear_slot(*victim)?;
        }
        Ok(victims.len())
    }

    fn least_recently_used(&self, excluded: Option<usize>) -> Option<usize> {
        self.cache_slots
            .iter()
            .enumerate()
            .filter(|(index, slot)| Some(*index) != excluded && slot.is_some())
            .min_by_key(|(_, slot)| slot.as_ref().map_or(u64::MAX, |entry| entry.last_used))
            .map(|(index, _)| index)
    }

    fn clear_slot(&mut self, index: usize) -> anyhow::Result<()> {
        self.context
            .kv_cache_seq_rm(i32::try_from(index)?, None, None)
            .map_err(|error| anyhow::anyhow!("clearing prompt-cache session {index}: {error}"))?;
        self.cache_slots[index] = None;
        Ok(())
    }

    fn resident_sessions(&self) -> usize {
        self.cache_slots
            .iter()
            .filter(|slot| slot.is_some())
            .count()
    }
}

fn token_capacity_eviction_plan(
    slots: &[Option<PromptCacheEntry>],
    active_slot: usize,
    active_required: usize,
    active_retained: usize,
    context_capacity: usize,
) -> anyhow::Result<Vec<usize>> {
    let mut resident = active_retained
        + slots
            .iter()
            .enumerate()
            .filter(|(index, _)| *index != active_slot)
            .filter_map(|(_, slot)| slot.as_ref())
            .map(|entry| entry.prompt.len())
            .sum::<usize>();
    let additional = active_required.saturating_sub(active_retained);
    let mut candidates: Vec<_> = slots
        .iter()
        .enumerate()
        .filter(|(index, slot)| *index != active_slot && slot.is_some())
        .map(|(index, slot)| {
            let entry = slot.as_ref().unwrap_or_else(|| unreachable!());
            (index, entry.last_used, entry.prompt.len())
        })
        .collect();
    candidates.sort_by_key(|(index, last_used, _)| (*last_used, *index));
    let mut victims = Vec::new();
    for (index, _, tokens) in candidates {
        if resident.saturating_add(additional) <= context_capacity {
            break;
        }
        resident = resident.saturating_sub(tokens);
        victims.push(index);
    }
    anyhow::ensure!(
        resident.saturating_add(additional) <= context_capacity,
        "document prompt cannot fit beside any resident cache session"
    );
    Ok(victims)
}

fn longest_common_prefix(left: &[u32], right: &[u32]) -> usize {
    left.iter()
        .zip(right)
        .take_while(|(left, right)| left == right)
        .count()
}

fn reusable_prefix_tokens(
    policy: PromptCachePolicy,
    cached_prompt: &[u32],
    prompt_ids: &[u32],
) -> usize {
    if policy == PromptCachePolicy::Disabled {
        return 0;
    }
    longest_common_prefix(cached_prompt, prompt_ids).min(prompt_ids.len().saturating_sub(1))
}

#[cfg(test)]
mod prompt_cache_tests {
    use super::{
        PromptCacheEntry, PromptCachePolicy, longest_common_prefix, reusable_prefix_tokens,
        token_capacity_eviction_plan,
    };

    #[test]
    fn exact_prefix_reuse_stops_at_the_first_changed_token() {
        assert_eq!(longest_common_prefix(&[1, 2, 3, 4], &[1, 2, 9, 4]), 2);
        assert_eq!(longest_common_prefix(&[1, 2], &[1, 2, 3]), 2);
        assert_eq!(longest_common_prefix(&[1, 2, 3], &[1]), 1);
        assert_eq!(longest_common_prefix(&[1], &[9]), 0);
        assert_eq!(longest_common_prefix(&[], &[1]), 0);
    }

    #[test]
    fn disabled_policy_never_reuses_a_prefix() {
        assert_eq!(
            reusable_prefix_tokens(PromptCachePolicy::Disabled, &[1, 2, 3], &[1, 2, 3]),
            0
        );
    }

    #[test]
    fn single_prefix_policy_keeps_the_final_prompt_token_for_evaluation() {
        assert_eq!(
            reusable_prefix_tokens(PromptCachePolicy::SinglePrefix, &[1, 2, 3], &[1, 2, 3]),
            2
        );
        assert_eq!(
            reusable_prefix_tokens(PromptCachePolicy::SinglePrefix, &[1, 2, 3], &[1, 2, 9]),
            2
        );
    }

    #[test]
    fn document_capacity_evicts_least_recently_used_sessions_only_as_needed() {
        let entry = |key: &str, tokens: usize, last_used| {
            Some(PromptCacheEntry {
                key: key.to_owned(),
                prompt: vec![1; tokens],
                last_used,
            })
        };
        let slots = vec![
            entry("active", 40, 4),
            entry("old", 30, 1),
            entry("new", 20, 3),
        ];
        assert_eq!(
            token_capacity_eviction_plan(&slots, 0, 70, 40, 100).expect("one eviction"),
            vec![1]
        );
        assert_eq!(
            token_capacity_eviction_plan(&slots, 0, 95, 40, 100).expect("two evictions"),
            vec![1, 2]
        );
    }
}
