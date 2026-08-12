//! Adapter from the daemon worker contract to `lawrt-mac`.

use std::path::Path;
use std::process::Command;
use std::str;
use std::time::{Duration, Instant};

use lawos_protocol::{InferenceMetrics, SelectedModel, WorkerCapabilities};
use lawrt_mac::{
    FinishReason, GenerateOptions, Generation, MacSession, MacWorker, PromptCachePolicy,
};
use lawtoken::{LawTokenizer, TokenizerAbi};
use sha2::{Digest, Sha256};

use crate::scheduler::{
    CancellationToken, ExecutionRequest, WorkerError, WorkerFinishReason, WorkerOutput,
};

/// A single loaded llama.cpp/Metal model exposed through the daemon contract.
pub struct LawrtMacInferenceWorker<'model> {
    runtime: MacSession<'model>,
    tokenizer: LawTokenizer,
    model: SelectedModel,
    tokenizer_abi: String,
    options: GenerateOptions,
    model_load_micros: u64,
}

impl LawrtMacInferenceWorker<'_> {
    pub(crate) fn capabilities(&self) -> WorkerCapabilities {
        WorkerCapabilities {
            model: self.model.clone(),
            context_capacity: u64::from(self.options.context_size),
            tokenizer_abi: self.tokenizer_abi.clone(),
            cancellation: true,
            adapters: false,
            telemetry: [
                "model_load_micros",
                "prompt_tokens",
                "prompt_tokens_reused",
                "prompt_tokens_evaluated",
                "prompt_cache_hit",
                "prompt_cache_session_hit",
                "prompt_cache_enabled",
                "prompt_cache_evictions",
                "prompt_cache_resident_sessions",
                "generated_tokens",
                "prefill_micros",
                "ttft_micros",
                "decode_micros",
                "resident_memory_bytes",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect(),
            load_failure: None,
        }
    }

    pub(crate) fn execute(
        &mut self,
        request: &ExecutionRequest,
        cancellation: &CancellationToken,
        emit: &mut dyn FnMut(String),
    ) -> Result<WorkerOutput, WorkerError> {
        if request.selection.model.handle != self.model.handle {
            return Err(WorkerError::new(format!(
                "selected model {} is not mounted by this worker",
                request.selection.model.handle.0
            )));
        }
        if request.selection.adapter.is_some() {
            return Err(WorkerError::new(
                "lawrt-mac adapter execution is not implemented yet",
            ));
        }

        let mut text = Utf8TokenStream::default();
        let base_metrics = InferenceMetrics {
            model_load_micros: Some(self.model_load_micros),
            prompt_tokens: Some(u64::try_from(request.prompt_ids.len()).unwrap_or(u64::MAX)),
            ..InferenceMetrics::default()
        };
        let generation = self
            .runtime
            .generate_streaming_document_cached(
                &request.prompt_ids,
                Some(&document_session_key(request, &self.tokenizer_abi)),
                &self.options,
                || cancellation.is_cancelled(),
                |_, bytes| text.push(bytes, emit),
            )
            .map_err(|error| {
                WorkerError::new(format!("lawrt-mac generation failed: {error}"))
                    .with_metrics(base_metrics)
            })?;
        let metrics = generation_metrics(
            &generation,
            self.model_load_micros,
            self.options.prompt_cache_policy,
        );

        if generation.finish == FinishReason::Cancelled {
            return Ok(WorkerOutput {
                finish_reason: WorkerFinishReason::Cancelled,
                metrics,
            });
        }

        text.finish(emit).map_err(|error| {
            WorkerError::new(format!("lawrt-mac output failed: {error}")).with_metrics(metrics)
        })?;
        let canonical = self.tokenizer.decode(&generation.ids).map_err(|error| {
            WorkerError::new(format!("canonical decode failed: {error}")).with_metrics(metrics)
        })?;
        if canonical != text.rendered {
            return Err(WorkerError::new(
                "lawrt-mac output disagrees with the canonical tokenizer",
            )
            .with_metrics(metrics));
        }
        Ok(WorkerOutput {
            finish_reason: match generation.finish {
                FinishReason::EndOfGeneration => WorkerFinishReason::EndOfGeneration,
                FinishReason::MaxTokens => WorkerFinishReason::MaxTokens,
                FinishReason::Cancelled => WorkerFinishReason::Cancelled,
            },
            metrics,
        })
    }
}

fn document_session_key(request: &ExecutionRequest, tokenizer_abi: &str) -> String {
    let workflow = match request.selection.workflow {
        lawos_protocol::Workflow::ContractQa => "contract-qa",
        lawos_protocol::Workflow::ClauseExtraction => "clause-extraction",
        lawos_protocol::Workflow::ContractSynthesis => "contract-synthesis",
    };
    document_session_key_parts(
        request.selection.model.handle.as_str(),
        tokenizer_abi,
        &request.document_id.0,
        workflow,
        request
            .selection
            .adapter
            .as_ref()
            .map(|adapter| adapter.handle.as_str()),
    )
}

fn document_session_key_parts(
    model: &str,
    tokenizer_abi: &str,
    document_id: &str,
    workflow: &str,
    adapter: Option<&str>,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"lawos.prompt-cache.document-session.v1\0");
    hasher.update(model.as_bytes());
    hasher.update(b"\0");
    hasher.update(tokenizer_abi.as_bytes());
    hasher.update(b"\0");
    hasher.update(document_id.as_bytes());
    hasher.update(b"\0");
    hasher.update(workflow.as_bytes());
    if let Some(adapter) = adapter {
        hasher.update(b"\0adapter\0");
        hasher.update(adapter.as_bytes());
    }
    hasher
        .finalize()
        .iter()
        .fold(String::with_capacity(64), |mut digest, byte| {
            use std::fmt::Write as _;
            write!(digest, "{byte:02x}").unwrap_or_else(|_| unreachable!());
            digest
        })
}

/// Load a model and keep its borrowed persistent context alive while `run`
/// serves the single-threaded worker-process loop.
pub(crate) fn with_loaded_worker<T>(
    model_path: &Path,
    tokenizer_path: &Path,
    model: SelectedModel,
    options: GenerateOptions,
    run: impl FnOnce(&mut LawrtMacInferenceWorker<'_>) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    let load_started = Instant::now();
    let runtime = MacWorker::load(model_path)?;
    let model_load_micros = duration_micros(load_started.elapsed());
    let tokenizer_abi = TokenizerAbi::from_file(tokenizer_path)?.hash;
    let session = runtime.session(&options)?;
    let mut worker = LawrtMacInferenceWorker {
        runtime: session,
        tokenizer: LawTokenizer::load(tokenizer_path)?,
        model,
        tokenizer_abi,
        options,
        model_load_micros,
    };
    run(&mut worker)
}

fn generation_metrics(
    generation: &Generation,
    model_load_micros: u64,
    prompt_cache_policy: PromptCachePolicy,
) -> InferenceMetrics {
    InferenceMetrics {
        model_load_micros: Some(model_load_micros),
        prompt_tokens: Some(u64::try_from(generation.prompt_tokens).unwrap_or(u64::MAX)),
        prompt_tokens_reused: Some(
            u64::try_from(generation.reused_prompt_tokens).unwrap_or(u64::MAX),
        ),
        prompt_tokens_evaluated: Some(
            u64::try_from(generation.evaluated_prompt_tokens).unwrap_or(u64::MAX),
        ),
        prompt_cache_hit: Some(generation.reused_prompt_tokens > 0),
        prompt_cache_session_hit: Some(generation.prompt_cache_session_hit),
        prompt_cache_enabled: Some(prompt_cache_policy != PromptCachePolicy::Disabled),
        prompt_cache_evictions: Some(
            u64::try_from(generation.prompt_cache_evictions).unwrap_or(u64::MAX),
        ),
        prompt_cache_resident_sessions: Some(
            u64::try_from(generation.prompt_cache_resident_sessions).unwrap_or(u64::MAX),
        ),
        generated_tokens: Some(u64::try_from(generation.ids.len()).unwrap_or(u64::MAX)),
        prefill_micros: Some(duration_micros(generation.timings.prefill)),
        ttft_micros: generation.timings.time_to_first_token.map(duration_micros),
        decode_micros: Some(duration_micros(generation.timings.decode)),
        resident_memory_bytes: resident_memory_bytes(),
    }
}

fn resident_memory_bytes() -> Option<u64> {
    let pid = std::process::id().to_string();
    let output = Command::new("ps")
        .args(["-o", "rss=", "-p", pid.as_str()])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let kibibytes = str::from_utf8(&output.stdout)
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()?;
    kibibytes.checked_mul(1024)
}

fn duration_micros(duration: Duration) -> u64 {
    u64::try_from(duration.as_micros()).unwrap_or(u64::MAX)
}

#[derive(Default)]
struct Utf8TokenStream {
    pending: Vec<u8>,
    rendered: String,
}

impl Utf8TokenStream {
    fn push(&mut self, bytes: &[u8], emit: &mut dyn FnMut(String)) -> anyhow::Result<()> {
        self.pending.extend_from_slice(bytes);
        match str::from_utf8(&self.pending) {
            Ok(text) => {
                let text = text.to_owned();
                self.pending.clear();
                self.emit(text, emit);
                Ok(())
            }
            Err(error) if error.error_len().is_none() => {
                let valid = error.valid_up_to();
                if valid > 0 {
                    let text = str::from_utf8(&self.pending[..valid])?.to_owned();
                    self.pending.drain(..valid);
                    self.emit(text, emit);
                }
                Ok(())
            }
            Err(error) => Err(anyhow::anyhow!(
                "generated bytes contain invalid UTF-8 at offset {}",
                error.valid_up_to()
            )),
        }
    }

    fn finish(&mut self, emit: &mut dyn FnMut(String)) -> anyhow::Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let text = str::from_utf8(&self.pending)?.to_owned();
        self.pending.clear();
        self.emit(text, emit);
        Ok(())
    }

    fn emit(&mut self, text: String, emit: &mut dyn FnMut(String)) {
        if text.is_empty() {
            return;
        }
        self.rendered.push_str(&text);
        emit(text);
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use lawrt_mac::{FinishReason, Generation, GenerationTimings, PromptCachePolicy};

    use super::{Utf8TokenStream, document_session_key_parts, generation_metrics};

    #[test]
    fn utf8_stream_holds_incomplete_scalars_across_tokens() {
        let mut stream = Utf8TokenStream::default();
        let mut output = Vec::new();
        let emoji = "§⚖️".as_bytes();

        stream
            .push(&emoji[..2], &mut |text| output.push(text))
            .expect("first partial token");
        stream
            .push(&emoji[2..5], &mut |text| output.push(text))
            .expect("second partial token");
        stream
            .push(&emoji[5..], &mut |text| output.push(text))
            .expect("final token bytes");
        stream
            .finish(&mut |text| output.push(text))
            .expect("finish UTF-8 stream");

        assert_eq!(output.concat(), "§⚖️");
        assert!(!output.concat().contains('\u{fffd}'));
    }

    #[test]
    fn utf8_stream_rejects_invalid_bytes() {
        let mut stream = Utf8TokenStream::default();
        let error = stream
            .push(&[0xff], &mut |_| {})
            .expect_err("invalid UTF-8 must fail");
        assert!(error.to_string().contains("invalid UTF-8"));
    }

    #[test]
    fn generation_metrics_record_cache_policy_and_reuse() {
        let generation = Generation {
            ids: vec![7],
            finish: FinishReason::MaxTokens,
            prompt_tokens: 10,
            reused_prompt_tokens: 8,
            evaluated_prompt_tokens: 2,
            prompt_cache_session_hit: true,
            prompt_cache_evictions: 1,
            prompt_cache_resident_sessions: 2,
            timings: GenerationTimings {
                prefill: Duration::from_micros(12),
                time_to_first_token: Some(Duration::from_micros(18)),
                decode: Duration::from_micros(9),
            },
        };
        let enabled = generation_metrics(&generation, 5, PromptCachePolicy::SinglePrefix);
        assert_eq!(enabled.prompt_cache_enabled, Some(true));
        assert_eq!(enabled.prompt_cache_hit, Some(true));
        assert_eq!(enabled.prompt_cache_session_hit, Some(true));
        assert_eq!(enabled.prompt_cache_evictions, Some(1));
        assert_eq!(enabled.prompt_cache_resident_sessions, Some(2));
        assert_eq!(enabled.prompt_tokens_reused, Some(8));
        assert_eq!(enabled.prompt_tokens_evaluated, Some(2));

        let disabled = generation_metrics(&generation, 5, PromptCachePolicy::Disabled);
        assert_eq!(disabled.prompt_cache_enabled, Some(false));
    }

    #[test]
    fn document_session_keys_isolate_execution_abis_and_documents() {
        let key = document_session_key_parts("model-a", "tokenizer-a", "doc-a", "qa", None);
        for changed in [
            document_session_key_parts("model-b", "tokenizer-a", "doc-a", "qa", None),
            document_session_key_parts("model-a", "tokenizer-b", "doc-a", "qa", None),
            document_session_key_parts("model-a", "tokenizer-a", "doc-b", "qa", None),
            document_session_key_parts("model-a", "tokenizer-a", "doc-a", "synthesis", None),
            document_session_key_parts("model-a", "tokenizer-a", "doc-a", "qa", Some("adapter-a")),
        ] {
            assert_ne!(key, changed);
        }
    }
}
