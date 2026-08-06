//! Adapter from the daemon worker contract to `lawrt-mac`.

use std::path::Path;
use std::process::Command;
use std::str;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use lawos_protocol::{InferenceMetrics, ModelHandle};
use lawrt_mac::{FinishReason, GenerateOptions, Generation, MacWorker};
use lawtoken::LawTokenizer;

use crate::scheduler::{
    CancellationToken, ExecutionRequest, InferenceWorker, WorkerError, WorkerFinishReason,
    WorkerOutput,
};

/// A single loaded llama.cpp/Metal model exposed through the daemon contract.
pub struct LawrtMacInferenceWorker {
    runtime: Mutex<MacWorker>,
    tokenizer: LawTokenizer,
    model_handle: ModelHandle,
    options: GenerateOptions,
    model_load_micros: u64,
}

impl LawrtMacInferenceWorker {
    /// Loads one pinned GGUF model and its canonical tokenizer.
    ///
    /// # Errors
    ///
    /// Returns an error when either artifact cannot be loaded.
    pub fn load(
        model_path: &Path,
        tokenizer_path: &Path,
        model_handle: ModelHandle,
        options: GenerateOptions,
    ) -> anyhow::Result<Self> {
        let load_started = Instant::now();
        let runtime = MacWorker::load(model_path)?;
        let model_load_micros = duration_micros(load_started.elapsed());
        Ok(Self {
            runtime: Mutex::new(runtime),
            tokenizer: LawTokenizer::load(tokenizer_path)?,
            model_handle,
            options,
            model_load_micros,
        })
    }
}

impl InferenceWorker for LawrtMacInferenceWorker {
    fn execute(
        &self,
        request: &ExecutionRequest,
        cancellation: &CancellationToken,
        emit: &mut dyn FnMut(String),
    ) -> Result<WorkerOutput, WorkerError> {
        if request.selection.model.handle != self.model_handle {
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

        let runtime = self
            .runtime
            .lock()
            .map_err(|_| WorkerError::new("lawrt-mac worker lock poisoned"))?;
        let mut text = Utf8TokenStream::default();
        let base_metrics = InferenceMetrics {
            model_load_micros: Some(self.model_load_micros),
            prompt_tokens: Some(u64::try_from(request.prompt_ids.len()).unwrap_or(u64::MAX)),
            ..InferenceMetrics::default()
        };
        let generation = runtime
            .generate_streaming(
                &request.prompt_ids,
                &self.options,
                || cancellation.is_cancelled(),
                |_, bytes| text.push(bytes, emit),
            )
            .map_err(|error| {
                WorkerError::new(format!("lawrt-mac generation failed: {error}"))
                    .with_metrics(base_metrics)
            })?;
        let metrics = generation_metrics(&generation, self.model_load_micros);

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

fn generation_metrics(generation: &Generation, model_load_micros: u64) -> InferenceMetrics {
    InferenceMetrics {
        model_load_micros: Some(model_load_micros),
        prompt_tokens: Some(u64::try_from(generation.prompt_tokens).unwrap_or(u64::MAX)),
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
    use super::Utf8TokenStream;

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
}
