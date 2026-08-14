//! The command-line client: ask one question, or measure the whole pipeline.
//!
//! `ask` uploads a document handle and submits only the question and execution
//! intent to `lawosd`. `eval` remains deliberately model-free
//! because it measures retrieval rather than generation quality.

mod export;
mod semantic;

use std::io::Write;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use lawdoc::{CleanOptions, LawDocument, LegalGraph};
use laweval::baseline::{ChunkOptions, chunk};
use laweval::corpus::Corpus;
use laweval::metrics::Report;
use laweval::{CacheState, Span, StageTimings};
use lawevidence::{AnswerOptions, CompileOptions};
use lawos_protocol::{
    AdapterHandle, AdapterRequest, CapabilityHandle, ClientMessage, ClientRequest, DocumentHandle,
    ExecutionIntent, IdempotencyKey, JobMetrics, ModelHandle, PROTOCOL_VERSION, ServerEvent,
    ServerMessage, SubmissionControl, Workflow, read_frame, write_frame,
};
use lawprompt::PromptCompiler;
use lawsearch::analyze::{AnalyzeOptions, analyze};
use lawsearch::{
    DenseEncoder, DenseIndex, FusionParams, Index, LateInteractionEncoder, LateInteractionIndex,
    RetrievalCandidate, SearchError,
};
use lawtoken::LawTokenizer;

#[derive(Parser)]
#[command(name = "lawos", about = "Query and measure LawOS retrieval")]
struct Cli {
    /// Unix-domain socket exposed by lawosd.
    #[arg(long, global = true, default_value = "/tmp/lawos.sock")]
    socket: PathBuf,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Answer one question against one document.
    Ask {
        /// Path to a contract, as extracted text.
        #[arg(long)]
        doc: PathBuf,
        /// The question.
        #[arg(long)]
        question: String,
        /// Print the full prompt that would be sent.
        #[arg(long)]
        show_prompt: bool,
        /// Scoped daemon capability used to authorize model and adapter access.
        #[arg(long, default_value = "local-contract-reader")]
        capability: String,
        /// Require this exact opaque model handle instead of automatic routing.
        #[arg(long)]
        model_handle: Option<String>,
        /// Require this exact opaque adapter handle instead of automatic routing.
        #[arg(long, conflicts_with = "no_adapter")]
        adapter_handle: Option<String>,
        /// Force base-model execution without a runtime `LoRA`.
        #[arg(long)]
        no_adapter: bool,
        /// Reuse this logical request after a disconnect.
        #[arg(long)]
        idempotency_key: Option<String>,
        /// Maximum seconds allowed to wait in the daemon queue.
        #[arg(long, default_value_t = 30)]
        queue_timeout_secs: u64,
        /// Maximum seconds from submission through worker completion.
        #[arg(long, default_value_t = 120)]
        execution_timeout_secs: u64,
        /// Output tokens reserved during admission.
        #[arg(long, default_value_t = 256)]
        max_output_tokens: u32,
    },
    /// Cancel a queued or running answer job.
    Cancel {
        /// Daemon-assigned job identifier.
        #[arg(long)]
        job: u64,
    },
    /// Write supervised training data built from the canonical prompt path.
    ExportSft {
        /// Contracts to draw from.
        #[arg(long, default_value_t = 500)]
        limit: usize,
        /// Output JSONL path.
        #[arg(long, default_value = "artifacts/train/cuad-sft.jsonl")]
        out: PathBuf,
        /// Highest-ranked candidates admitted as expansion seeds.
        #[arg(long, default_value_t = 4)]
        max_seeds: usize,
        /// Longest quote written into a target, in characters.
        #[arg(long, default_value_t = 400)]
        max_quote_chars: usize,
        /// Also write canonical token IDs. Large; the token count is usually enough.
        #[arg(long)]
        with_token_ids: bool,
    },
    /// Measure retrieval against CUAD's labelled spans.
    Eval {
        /// Contracts to evaluate.
        #[arg(long, default_value_t = 20)]
        limit: usize,
        /// Only these categories, comma separated.
        #[arg(long)]
        categories: Option<String>,
        /// Highest-ranked candidates admitted as expansion seeds.
        #[arg(long, default_value_t = 4)]
        max_seeds: usize,
        /// Maximum canonical prompt tokens after evidence compilation.
        #[arg(long, default_value_t = 6000)]
        token_budget: usize,
        /// Also run one-vector dense and BM25+dense hybrid retrieval.
        #[arg(long)]
        semantic: bool,
        /// One-vector encoder used by --semantic and as the --colbert control.
        #[arg(long, value_enum, default_value_t = semantic::DenseModel::BgeSmall)]
        semantic_model: semantic::DenseModel,
        /// Run the frozen lexical-weight × consensus-bonus RRF grid. Implies --semantic.
        #[arg(long)]
        fusion_sweep: bool,
        /// Also run native BGE-M3 `MaxSim` and BM25+`MaxSim` retrieval. Implies --semantic.
        #[arg(long)]
        colbert: bool,
        /// Cache directory for the local ONNX embedding model.
        #[arg(long, default_value = "artifacts/models/embeddings/fastembed")]
        semantic_cache: PathBuf,
        /// CPU threads used by the ONNX embedding encoder.
        #[arg(long, default_value_t = 4)]
        semantic_threads: usize,
    },
}

fn tokenizer_path() -> PathBuf {
    repo_root().join("artifacts/tokenizer/qwen3-8b/tokenizer.json")
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn compiler() -> Result<PromptCompiler> {
    let tokenizer =
        LawTokenizer::load(&tokenizer_path()).context("run scripts/fetch-tokenizer.sh first")?;
    PromptCompiler::new(tokenizer).map_err(|error| anyhow::anyhow!("{error}"))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Ask {
            doc,
            question,
            show_prompt,
            capability,
            model_handle,
            adapter_handle,
            no_adapter,
            idempotency_key,
            queue_timeout_secs,
            execution_timeout_secs,
            max_output_tokens,
        } => ask(
            &doc,
            &question,
            show_prompt,
            &cli.socket,
            ExecutionIntent {
                capability: CapabilityHandle::new(capability),
                workflow: Workflow::ContractQa,
                model: model_handle.map(ModelHandle::new),
                adapter: if no_adapter {
                    AdapterRequest::Disabled
                } else if let Some(adapter) = adapter_handle {
                    AdapterRequest::Exact {
                        adapter: AdapterHandle::new(adapter),
                    }
                } else {
                    AdapterRequest::Auto
                },
            },
            idempotency_key,
            queue_timeout_secs,
            execution_timeout_secs,
            max_output_tokens,
        ),
        Command::Cancel { job } => cancel(job, &cli.socket),
        Command::Eval {
            limit,
            categories,
            max_seeds,
            token_budget,
            semantic,
            semantic_model,
            fusion_sweep,
            colbert,
            semantic_cache,
            semantic_threads,
        } => {
            let filter: Option<Vec<String>> = categories.map(|raw| {
                raw.split(',')
                    .map(|name| name.trim().to_lowercase())
                    .collect()
            });
            eval(
                limit,
                filter.as_deref(),
                max_seeds,
                token_budget,
                semantic || colbert || fusion_sweep,
                semantic_model,
                fusion_sweep,
                colbert,
                &semantic_cache,
                semantic_threads,
            )
        }
        Command::ExportSft {
            limit,
            out,
            max_seeds,
            max_quote_chars,
            with_token_ids,
        } => export_sft(&export::ExportOptions {
            limit,
            out,
            max_seeds,
            max_quote_chars,
            with_token_ids,
        }),
    }
}

fn export_sft(options: &export::ExportOptions) -> Result<()> {
    let labels = repo_root().join("artifacts/corpus/cuad-labels.json");
    let text_dir = repo_root().join("artifacts/corpus/CUAD_v1/full_contract_txt");
    let stats = export::export(&labels, &text_dir, &compiler()?, options)?;

    println!("wrote {}", options.out.display());
    println!("  questions considered:        {}", stats.considered);
    println!("  examples written:            {}", stats.written);
    println!("    answered:                  {}", stats.answered);
    println!("    insufficient evidence:     {}", stats.insufficient);
    println!(
        "  ground-truth absences:       {}",
        stats.ground_truth_absences
    );
    println!(
        "  duplicates dropped:          {}",
        stats.duplicates_dropped
    );
    // The verifier's rejections are a measurement of the retrieval and cleaning
    // path, not bookkeeping. A citation drawn from a labelled span that the model
    // was shown should verify; one that does not means the raw offsets and the
    // cleaned provision text disagree, and that is worth knowing about.
    println!(
        "  citations rejected by verify: {}",
        stats.citations_rejected
    );
    println!(
        "    unknown section:           {}",
        stats.rejected_unknown_section
    );
    println!(
        "    outside evidence:          {}",
        stats.rejected_outside_evidence
    );
    println!(
        "    quote not found:           {}",
        stats.rejected_quote_not_found
    );
    println!(
        "  answers downgraded to refusal: {}",
        stats.downgraded_to_insufficient
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn ask(
    path: &Path,
    question: &str,
    show_prompt: bool,
    socket: &PathBuf,
    intent: ExecutionIntent,
    idempotency_key: Option<String>,
    queue_timeout_secs: u64,
    execution_timeout_secs: u64,
    max_output_tokens: u32,
) -> Result<()> {
    let raw =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    if show_prompt {
        println!("prompt:   compiled inside lawosd (client rendering is disabled)");
    }
    let handle = compile_document(socket, path, raw)?;
    let key = idempotency_key.unwrap_or_else(|| logical_request_key(&handle, question, &intent));
    let now = unix_ms();
    submit_and_stream(
        socket,
        handle,
        question,
        intent,
        SubmissionControl {
            idempotency_key: IdempotencyKey::new(key),
            queue_deadline_unix_ms: Some(
                now.saturating_add(queue_timeout_secs.saturating_mul(1_000)),
            ),
            execution_deadline_unix_ms: Some(
                now.saturating_add(execution_timeout_secs.saturating_mul(1_000)),
            ),
            max_output_tokens,
        },
    )
}

fn compile_document(socket: &PathBuf, path: &Path, source_text: String) -> Result<DocumentHandle> {
    let mut stream = UnixStream::connect(socket)
        .with_context(|| format!("connecting to lawosd at {}", socket.display()))?;
    write_frame(
        &mut stream,
        &ClientMessage::current(ClientRequest::DocumentCompile {
            source_name: Some(path.to_string_lossy().into_owned()),
            source_text,
        }),
    )?;
    let message = read_frame::<ServerMessage>(&mut stream)?
        .context("lawosd closed document compilation without a response")?;
    anyhow::ensure!(
        message.protocol_version == PROTOCOL_VERSION,
        "lawosd responded with unsupported protocol version {}",
        message.protocol_version
    );
    match message.event {
        ServerEvent::DocumentReady {
            document_handle,
            document_id,
            node_count,
        } => {
            println!("document: {} ({node_count} nodes)", document_id.0);
            Ok(document_handle)
        }
        ServerEvent::Error { message, .. } => anyhow::bail!("lawosd: {message}"),
        _ => anyhow::bail!("unexpected response to document.compile"),
    }
}

#[allow(clippy::too_many_lines)]
fn submit_and_stream(
    socket: &PathBuf,
    document_handle: DocumentHandle,
    question: &str,
    intent: ExecutionIntent,
    control: SubmissionControl,
) -> Result<()> {
    let mut stream = UnixStream::connect(socket)
        .with_context(|| format!("connecting to lawosd at {}", socket.display()))?;
    write_frame(
        &mut stream,
        &ClientMessage::current(ClientRequest::InferSubmit {
            document_handle,
            question: question.to_owned(),
            execution_intent: intent,
            control,
        }),
    )?;

    let mut answer_started = false;
    loop {
        let message = read_frame::<ServerMessage>(&mut stream)?
            .context("lawosd closed the stream before a terminal event")?;
        anyhow::ensure!(
            message.protocol_version == PROTOCOL_VERSION,
            "lawosd responded with unsupported protocol version {}",
            message.protocol_version
        );
        match message.event {
            ServerEvent::Accepted {
                job_id,
                selection,
                reused,
                admission,
                ..
            } => {
                println!("job:      {job_id}");
                if reused {
                    println!("request:  resumed existing idempotent job");
                }
                println!(
                    "admission: {} prompt + {} output tokens, {} MiB estimated",
                    admission.prompt_tokens,
                    admission.output_tokens,
                    admission.memory_bytes / 1_048_576
                );
                println!(
                    "model:    {}@{} ({})",
                    selection.model.model_id,
                    selection.model.revision,
                    selection.model.handle.as_str()
                );
                if let Some(adapter) = selection.adapter {
                    println!(
                        "adapter:  {}@{} ({})",
                        adapter.adapter_id,
                        adapter.revision,
                        adapter.handle.as_str()
                    );
                } else {
                    println!("adapter:  none");
                }
            }
            ServerEvent::StateChanged { to, .. } => {
                if !to.is_terminal() {
                    println!("state:    {to:?}");
                }
            }
            ServerEvent::Evidence { items, context, .. } => {
                println!("\nevidence:");
                println!(
                    "  coverage={:?} requires_review={}",
                    context.coverage, context.requires_review
                );
                for item in items {
                    let heading = item.heading.as_deref().unwrap_or("");
                    println!(
                        "  {:<12} {:<28} raw bytes {}..{}",
                        item.address, heading, item.raw_start, item.raw_end
                    );
                    let preview: String = item.text.chars().take(140).collect();
                    println!("      {preview}");
                }
            }
            ServerEvent::Token { text, .. } => {
                if !answer_started {
                    print!("\nanswer:\n");
                    answer_started = true;
                }
                print!("{text}");
                std::io::stdout().flush()?;
            }
            ServerEvent::Completion {
                state,
                error,
                answer,
                metrics,
                ..
            } => {
                if answer_started {
                    println!();
                }
                println!("state:    {state:?}");
                if let Some(error) = error {
                    anyhow::bail!("job failed: {error}");
                }
                if let Some(answer) = answer {
                    print_answer_result(answer);
                }
                print_job_metrics(&metrics);
                return Ok(());
            }
            ServerEvent::Error { message, .. } => anyhow::bail!("lawosd: {message}"),
            ServerEvent::Rejected {
                code,
                retryable,
                message,
            } => anyhow::bail!(
                "lawosd rejected request ({code:?}, retryable={retryable}): {message}"
            ),
            ServerEvent::CancellationResult { .. } => {
                anyhow::bail!("unexpected cancellation response on submission stream")
            }
            ServerEvent::DocumentReady { .. } => {
                anyhow::bail!("unexpected document response on submission stream")
            }
            ServerEvent::Capabilities { .. } => {
                anyhow::bail!("unexpected capability response on submission stream")
            }
        }
    }
}

fn logical_request_key(
    document: &DocumentHandle,
    question: &str,
    intent: &ExecutionIntent,
) -> String {
    use sha2::{Digest, Sha256};
    let value = serde_json::json!({
        "document": document,
        "question": question,
        "intent": intent,
    });
    let bytes = serde_json::to_vec(&value).unwrap_or_default();
    format!("cli-sha256:{:x}", Sha256::digest(bytes))
}

fn unix_ms() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| {
            u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
        })
}

fn print_answer_result(answer: lawos_protocol::AnswerResult) {
    println!("result:   {:?}", answer.answer.status);
    if let Some(text) = answer.answer.answer {
        println!("text:     {text}");
    }
    println!("finish:   {:?}", answer.finish_reason);
    for citation in answer.verification {
        println!(
            "citation: {} {:?}",
            citation.citation.section, citation.verdict
        );
        if let Some(source) = citation.source {
            println!(
                "  source: {} {} bytes {}..{}",
                source.node_id, source.span_id, source.raw_start, source.raw_end
            );
        }
    }
}

fn print_job_metrics(metrics: &JobMetrics) {
    println!("\nmetrics:");
    print_micros("document load", metrics.preparation.document_load_micros);
    print_micros("document prep", metrics.preparation.document_prepare_micros);
    print_micros("routing", metrics.preparation.route_micros);
    print_micros("retrieval", metrics.preparation.retrieval_micros);
    print_micros("graph expansion", metrics.preparation.expansion_micros);
    print_micros(
        "prompt compilation",
        metrics.preparation.prompt_compilation_micros,
    );
    print_micros("queue wait", metrics.queue_wait_micros);
    print_micros("model load", metrics.inference.model_load_micros);
    print_micros("prefill", metrics.inference.prefill_micros);
    print_micros("TTFT", metrics.daemon_ttft_micros);
    print_micros("decode", metrics.inference.decode_micros);
    print_micros("verification", metrics.verification_micros);
    print_micros("daemon total", metrics.daemon_total_micros);
    print_micros("pipeline total", metrics.pipeline_total_micros);
    if let Some(rate) = metrics.inference.decode_tokens_per_second() {
        println!("  {:<20} {:>10.1} tok/s", "decode speed", rate);
    }
    if let Some(bytes) = metrics.inference.resident_memory_bytes {
        println!("  {:<20} {:>10} MiB", "resident memory", bytes / 1_048_576);
    }
}

fn print_micros(label: &str, micros: Option<u64>) {
    if let Some(micros) = micros {
        let whole_millis = micros / 1_000;
        let tenths = (micros % 1_000) / 100;
        println!("  {label:<20} {whole_millis:>8}.{tenths} ms");
    }
}

fn cancel(job_id: u64, socket: &PathBuf) -> Result<()> {
    let mut stream = UnixStream::connect(socket)
        .with_context(|| format!("connecting to lawosd at {}", socket.display()))?;
    write_frame(
        &mut stream,
        &ClientMessage::current(ClientRequest::Cancel { job_id }),
    )?;
    let message = read_frame::<ServerMessage>(&mut stream)?
        .context("lawosd closed the cancellation connection without a response")?;
    anyhow::ensure!(
        message.protocol_version == PROTOCOL_VERSION,
        "lawosd responded with unsupported protocol version {}",
        message.protocol_version
    );
    match message.event {
        ServerEvent::CancellationResult { job_id, state } => {
            println!("job {job_id}: {state:?}");
            Ok(())
        }
        ServerEvent::Error { message, .. } | ServerEvent::Rejected { message, .. } => {
            anyhow::bail!("lawosd: {message}")
        }
        _ => anyhow::bail!("unexpected response to cancellation request"),
    }
}

/// The question to ask for a category.
///
/// CUAD's own `Details:` clause when the labels carry one — "Is consent or notice
/// required of a party if the contract is assigned to a third party?" — falling
/// back to the category name only for labels generated before that field existed.
///
/// The fallback is *not* equivalent. A category name is a bag of the exact terms
/// the clause uses, so it flatters lexical overlap and gives graph expansion
/// nothing to traverse. Measuring on it understates the whole architecture.
fn question_for(category: &str, label: &laweval::corpus::Labelled) -> String {
    if label.question.trim().is_empty() {
        return format!("What does this agreement say about {category}?");
    }
    label.question.clone()
}

struct FusionSweepArm {
    label: String,
    params: FusionParams,
    report: Report,
    timings: Vec<StageTimings>,
}

/// Fixed before the 20-contract run: three lexical weights crossed with three
/// consensus bonuses. The semantic weight, RRF constant, and direct-match bonus
/// stay fixed so the sweep changes only the two suspect fusion terms.
fn fusion_sweep_arms() -> Vec<FusionSweepArm> {
    [0.25, 0.5, 1.0]
        .into_iter()
        .flat_map(|lexical_weight| {
            [0.0, 0.005, 0.01].into_iter().map(move |consensus_bonus| {
                FusionSweepArm {
                    label: format!(
                        "RRF lexical={lexical_weight:.3} semantic=1.000 consensus={consensus_bonus:.3}"
                    ),
                    params: FusionParams {
                        lexical_weight,
                        semantic_weight: 1.0,
                        consensus_bonus,
                        ..FusionParams::default()
                    },
                    report: Report::default(),
                    timings: Vec::new(),
                }
            })
        })
        .collect()
}

#[allow(clippy::too_many_lines)]
#[allow(clippy::too_many_arguments)]
fn eval(
    limit: usize,
    categories: Option<&[String]>,
    max_seeds: usize,
    token_budget: usize,
    with_semantic: bool,
    dense_model: semantic::DenseModel,
    with_fusion_sweep: bool,
    with_colbert: bool,
    semantic_cache: &Path,
    semantic_threads: usize,
) -> Result<()> {
    let labels = repo_root().join("artifacts/corpus/cuad-labels.json");
    let corpus = Corpus::load(&labels).map_err(|error| anyhow::anyhow!("{error}"))?;
    let text_dir = repo_root().join("artifacts/corpus/CUAD_v1/full_contract_txt");
    let compiler = compiler()?;
    let analyze_options = AnalyzeOptions::default();
    let cache = if semantic_cache.is_absolute() {
        semantic_cache.to_path_buf()
    } else {
        repo_root().join(semantic_cache)
    };
    let mut semantic_encoder = with_semantic
        .then(|| semantic::LocalDenseEncoder::load(dense_model, cache.clone(), semantic_threads))
        .transpose()?;
    if let Some(encoder) = semantic_encoder.as_ref() {
        println!("semantic encoder: {}", encoder.model_id());
    }
    let mut late_encoder = with_colbert
        .then(|| semantic::BgeM3LateEncoder::load(cache.clone(), semantic_threads))
        .transpose()?;
    if let Some(encoder) = late_encoder.as_ref() {
        println!("late-interaction encoder: {}", encoder.model_id());
    }

    let mut pipeline = Report::default();
    let mut dense_pipeline = Report::default();
    let mut hybrid_pipeline = Report::default();
    let mut fusion_arms = with_fusion_sweep
        .then(fusion_sweep_arms)
        .unwrap_or_default();
    let mut late_pipeline = Report::default();
    let mut hybrid_late_pipeline = Report::default();
    let mut baseline = Report::default();
    let mut timings = Vec::new();
    let mut dense_timings = Vec::new();
    let mut hybrid_timings = Vec::new();
    let mut late_timings = Vec::new();
    let mut hybrid_late_timings = Vec::new();
    let mut dense_index_build = std::time::Duration::ZERO;
    let mut dense_index_bytes = 0usize;
    let mut dense_documents = 0usize;
    let mut late_index_build = std::time::Duration::ZERO;
    let mut late_index_bytes = 0usize;
    let mut late_index_tokens = 0usize;
    let mut late_documents = 0usize;
    let mut evaluated = 0usize;

    for document_labels in corpus.documents.iter().take(limit) {
        let Ok(raw) = corpus.text(&text_dir, &document_labels.title) else {
            continue;
        };

        // Both strategies get the same cleaned bytes, the same analyzer, and the
        // same tokenizer. A baseline denied any of those is not a baseline.
        let cleaned = lawdoc::clean(&raw, &CleanOptions::default());
        let document = lawdoc::parse_cleaned(&cleaned);
        let graph = LegalGraph::build(&document);
        let index = Index::build(&document, &analyze_options);
        let chunks = chunk(&cleaned.text, &ChunkOptions::default(), &analyze_options);
        let dense_index = if let Some(encoder) = semantic_encoder.as_mut() {
            let started = Instant::now();
            let dense = DenseIndex::build(&document, encoder)
                .map_err(|error| anyhow::anyhow!("building dense index: {error}"))?;
            dense_index_build += started.elapsed();
            dense_index_bytes = dense_index_bytes.saturating_add(dense.vector_bytes());
            dense_documents += 1;
            Some(dense)
        } else {
            None
        };
        let late_index = if let Some(encoder) = late_encoder.as_mut() {
            let started = Instant::now();
            let late = LateInteractionIndex::build(&document, encoder)
                .map_err(|error| anyhow::anyhow!("building late-interaction index: {error}"))?;
            late_index_build += started.elapsed();
            late_index_bytes = late_index_bytes.saturating_add(late.vector_bytes());
            late_index_tokens = late_index_tokens.saturating_add(late.token_count());
            late_documents += 1;
            Some(late)
        } else {
            None
        };

        for (category, label) in &document_labels.categories {
            if let Some(filter) = categories
                && !filter.contains(&category.to_lowercase())
            {
                continue;
            }
            let spans = label.ranges();
            if spans.is_empty() {
                continue;
            }
            let question = question_for(category, label);

            let (retrieved, prefill, stages) = run_pipeline(
                &PipelineInputs {
                    document: &document,
                    graph: &graph,
                    index: &index,
                    cleaned: &cleaned,
                    compiler: &compiler,
                    analyze_options: &analyze_options,
                    max_seeds,
                    token_budget,
                },
                &question,
            )?;
            // CUAD offsets index the raw contract; node spans index cleaned text.
            pipeline.record(category, &spans, &retrieved, prefill);
            timings.push(stages);

            if let (Some(dense_index), Some(encoder)) =
                (dense_index.as_ref(), semantic_encoder.as_mut())
            {
                let (dense_spans, dense_prefill, dense_stages) = run_pipeline_with_retriever(
                    &PipelineInputs {
                        document: &document,
                        graph: &graph,
                        index: &index,
                        cleaned: &cleaned,
                        compiler: &compiler,
                        analyze_options: &analyze_options,
                        max_seeds,
                        token_budget,
                    },
                    &question,
                    |query| {
                        lawsearch::search_semantic(
                            dense_index,
                            &document,
                            query,
                            &analyze_options,
                            encoder,
                        )
                    },
                )?;
                dense_pipeline.record(category, &spans, &dense_spans, dense_prefill);
                dense_timings.push(dense_stages);

                let (hybrid_spans, hybrid_prefill, hybrid_stages) = run_pipeline_with_retriever(
                    &PipelineInputs {
                        document: &document,
                        graph: &graph,
                        index: &index,
                        cleaned: &cleaned,
                        compiler: &compiler,
                        analyze_options: &analyze_options,
                        max_seeds,
                        token_budget,
                    },
                    &question,
                    |query| {
                        lawsearch::search_hybrid(
                            &index,
                            dense_index,
                            &document,
                            query,
                            &analyze_options,
                            encoder,
                        )
                    },
                )?;
                hybrid_pipeline.record(category, &spans, &hybrid_spans, hybrid_prefill);
                hybrid_timings.push(hybrid_stages);

                for arm in &mut fusion_arms {
                    let (sweep_spans, sweep_prefill, sweep_stages) = run_pipeline_with_retriever(
                        &PipelineInputs {
                            document: &document,
                            graph: &graph,
                            index: &index,
                            cleaned: &cleaned,
                            compiler: &compiler,
                            analyze_options: &analyze_options,
                            max_seeds,
                            token_budget,
                        },
                        &question,
                        |query| {
                            lawsearch::search_hybrid_with_params(
                                &index,
                                dense_index,
                                &document,
                                query,
                                &analyze_options,
                                encoder,
                                &arm.params,
                            )
                        },
                    )?;
                    arm.report
                        .record(category, &spans, &sweep_spans, sweep_prefill);
                    arm.timings.push(sweep_stages);
                }
            }

            if let (Some(late_index), Some(encoder)) = (late_index.as_ref(), late_encoder.as_mut())
            {
                let (late_spans, late_prefill, late_stages) = run_pipeline_with_retriever(
                    &PipelineInputs {
                        document: &document,
                        graph: &graph,
                        index: &index,
                        cleaned: &cleaned,
                        compiler: &compiler,
                        analyze_options: &analyze_options,
                        max_seeds,
                        token_budget,
                    },
                    &question,
                    |query| {
                        lawsearch::search_late_interaction(
                            late_index,
                            &document,
                            query,
                            &analyze_options,
                            encoder,
                        )
                    },
                )?;
                late_pipeline.record(category, &spans, &late_spans, late_prefill);
                late_timings.push(late_stages);

                let (hybrid_spans, hybrid_prefill, hybrid_stages) = run_pipeline_with_retriever(
                    &PipelineInputs {
                        document: &document,
                        graph: &graph,
                        index: &index,
                        cleaned: &cleaned,
                        compiler: &compiler,
                        analyze_options: &analyze_options,
                        max_seeds,
                        token_budget,
                    },
                    &question,
                    |query| {
                        lawsearch::search_hybrid_late_interaction(
                            &index,
                            late_index,
                            &document,
                            query,
                            &analyze_options,
                            encoder,
                        )
                    },
                )?;
                hybrid_late_pipeline.record(category, &spans, &hybrid_spans, hybrid_prefill);
                hybrid_late_timings.push(hybrid_stages);
            }

            // Budget-matched to what the pipeline just spent. Comparing recall at
            // different prefill costs measures nothing: any retriever wins by
            // sending more text.
            let (baseline_spans, baseline_prefill) = run_baseline(
                &chunks,
                &cleaned,
                &question,
                prefill,
                &compiler,
                &analyze_options,
            )?;
            baseline.record(category, &spans, &baseline_spans, baseline_prefill);
            evaluated += 1;
        }
    }

    print_report("section-first + graph", &pipeline);
    if with_semantic {
        print_report(
            &format!("one-vector {} + graph", dense_model.label()),
            &dense_pipeline,
        );
        print_report(
            &format!("BM25 + {} RRF + graph", dense_model.label()),
            &hybrid_pipeline,
        );
        if !fusion_arms.is_empty() {
            print_fusion_sweep(&fusion_arms, dense_model.label());
        }
    }
    if with_colbert {
        print_report("BGE-M3 MaxSim + graph", &late_pipeline);
        print_report("BM25 + BGE-M3 MaxSim RRF + graph", &hybrid_late_pipeline);
    }
    print_report("fixed 512-token chunks", &baseline);

    println!("\nquestions evaluated: {evaluated}");
    println!(
        "cache state: {:?} (indexes rebuilt per document)",
        CacheState::Cold
    );
    if let Some(mean) = mean_time_to_evidence(&timings) {
        println!("mean lexical time to first evidence: {mean:.1} ms");
    }
    if let Some(mean) = mean_time_to_evidence(&dense_timings) {
        println!("mean dense time to first evidence: {mean:.1} ms");
    }
    if let Some(mean) = mean_time_to_evidence(&hybrid_timings) {
        println!("mean hybrid time to first evidence: {mean:.1} ms");
    }
    if let Some(mean) = mean_time_to_evidence(&late_timings) {
        println!("mean MaxSim time to first evidence: {mean:.1} ms");
    }
    if let Some(mean) = mean_time_to_evidence(&hybrid_late_timings) {
        println!("mean hybrid MaxSim time to first evidence: {mean:.1} ms");
    }
    if dense_documents > 0 {
        let count = u32::try_from(dense_documents).unwrap_or(u32::MAX);
        let vector_bytes = u32::try_from(dense_index_bytes).unwrap_or(u32::MAX);
        println!(
            "dense index build: {:.1} ms/document, {:.1} KiB/document uncompressed vectors",
            dense_index_build.as_secs_f64() * 1000.0 / f64::from(count),
            f64::from(vector_bytes) / f64::from(count) / 1024.0,
        );
    }
    if late_documents > 0 {
        let count = u32::try_from(late_documents).unwrap_or(u32::MAX);
        let vector_bytes = u32::try_from(late_index_bytes).unwrap_or(u32::MAX);
        let token_count = u32::try_from(late_index_tokens).unwrap_or(u32::MAX);
        println!(
            "MaxSim index build: {:.1} ms/document, {:.1} MiB/document, {:.0} token vectors/document",
            late_index_build.as_secs_f64() * 1000.0 / f64::from(count),
            f64::from(vector_bytes) / f64::from(count) / 1_048_576.0,
            f64::from(token_count) / f64::from(count),
        );
    }
    println!(
        "labels rejected by the prep script: {} of {}",
        corpus.labels_mismatched, corpus.labels_checked,
    );
    println!(
        "\nAnswer quality is not asserted here. The only local model is Qwen3-0.6B;\n\
         this measures which provisions reached the prompt, which is the claim\n\
         the architecture actually makes."
    );

    Ok(())
}

type PipelineRun = (Vec<Span>, usize, StageTimings);

/// Everything one pipeline run needs, bundled so the signature stays readable.
struct PipelineInputs<'a> {
    document: &'a LawDocument,
    graph: &'a LegalGraph,
    index: &'a Index,
    cleaned: &'a lawdoc::CleanedText,
    compiler: &'a PromptCompiler,
    analyze_options: &'a AnalyzeOptions,
    max_seeds: usize,
    token_budget: usize,
}

fn run_pipeline(inputs: &PipelineInputs<'_>, question: &str) -> Result<PipelineRun> {
    run_pipeline_with_retriever(inputs, question, |query| {
        lawsearch::search(inputs.index, inputs.document, query, inputs.analyze_options)
    })
}

fn run_pipeline_with_retriever(
    inputs: &PipelineInputs<'_>,
    question: &str,
    retrieve: impl FnMut(&str) -> Result<Vec<RetrievalCandidate>, SearchError>,
) -> Result<PipelineRun> {
    let PipelineInputs {
        document,
        graph,
        index: _,
        cleaned,
        compiler,
        analyze_options,
        max_seeds,
        token_budget,
    } = *inputs;
    let options = AnswerOptions {
        compile: CompileOptions {
            token_budget,
            ..CompileOptions::default()
        },
        analyze: analyze_options.clone(),
        max_seeds,
        ..AnswerOptions::default()
    };
    let answered =
        lawevidence::answer_with_retriever(document, graph, question, compiler, &options, retrieve)
            .map_err(|error| anyhow::anyhow!("{error}"))?;

    let spans = answered
        .package
        .included()
        .filter_map(|id| document.node(id))
        .map(|node| cleaned.raw_span(node.span))
        .collect();

    Ok((
        spans,
        answered.package.token_count,
        StageTimings {
            route: answered.timings.route,
            retrieval: answered.timings.retrieval,
            expansion: answered.timings.expansion,
            compilation: answered.timings.compilation,
        },
    ))
}

/// The naive comparison: score fixed windows by query-term overlap and fill the
/// *same* token budget the pipeline spent.
///
/// Tokens are counted by compiling a real prompt, exactly as the pipeline's are.
/// Estimating them instead would make the two numbers incomparable, which is the
/// only thing this function has to get right.
fn run_baseline(
    chunks: &[laweval::Chunk],
    cleaned: &lawdoc::CleanedText,
    question: &str,
    budget: usize,
    compiler: &PromptCompiler,
    analyze_options: &AnalyzeOptions,
) -> Result<(Vec<Span>, usize)> {
    let query = analyze(question, analyze_options);
    let wanted: Vec<&str> = query
        .scoring_terms(analyze_options)
        .map(|term| term.folded.as_str())
        .collect();

    // Score each window by how many distinct query terms it contains. Crude on
    // purpose: this is the strategy the pipeline is supposed to beat, not a
    // second implementation of it.
    let mut scored: Vec<(usize, usize)> = chunks
        .iter()
        .enumerate()
        .map(|(position, window)| {
            let terms: Vec<String> = analyze(&window.text, analyze_options)
                .terms
                .into_iter()
                .map(|term| term.folded)
                .collect();
            let hits = wanted
                .iter()
                .filter(|folded| terms.iter().any(|term| term == *folded))
                .count();
            (position, hits)
        })
        .collect();
    scored.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));

    let mut spans = Vec::new();
    let mut frames: Vec<lawprompt::EvidenceFrame> = Vec::new();
    let mut tokens = compile_tokens(&frames, question, compiler)?;

    for (position, hits) in scored {
        if hits == 0 {
            break;
        }
        let Some(window) = chunks.get(position) else {
            continue;
        };
        frames.push(lawprompt::EvidenceFrame {
            node_id: format!("chunk-{position:04}"),
            document: "document".to_string(),
            section: "chunk".to_string(),
            page: None,
            text: lawprompt::Untrusted::new(window.text.clone()),
        });
        let measured = compile_tokens(&frames, question, compiler)?;
        if measured > budget {
            frames.pop();
            break;
        }
        tokens = measured;
        spans.push(cleaned.raw_span(window.span));
    }

    Ok((spans, tokens))
}

/// Token count of a prompt carrying these frames.
fn compile_tokens(
    frames: &[lawprompt::EvidenceFrame],
    question: &str,
    compiler: &PromptCompiler,
) -> Result<usize> {
    let request = lawprompt::PromptRequest {
        system: lawprompt::Trusted::new(CompileOptions::default().system),
        evidence: frames.to_vec(),
        final_instruction: None,
        question: lawprompt::Untrusted::new(question.to_string()),
    };
    Ok(compiler
        .compile(&request)
        .map_err(|error| anyhow::anyhow!("{error}"))?
        .token_count())
}

fn mean_time_to_evidence(timings: &[StageTimings]) -> Option<f64> {
    if timings.is_empty() {
        return None;
    }
    let total: f64 = timings
        .iter()
        .map(|stage| stage.time_to_first_evidence().as_secs_f64())
        .sum();
    let count = u32::try_from(timings.len()).unwrap_or(u32::MAX);
    Some(total / f64::from(count) * 1000.0)
}

fn print_report(name: &str, report: &Report) {
    println!("\n=== {name}");
    println!(
        "  overall complete-evidence recall: {:.3}   mean prefill: {:.0} tokens",
        report.overall_recall(),
        report.mean_prefill(),
    );
    if let Some(prefill) = report.prefill_distribution() {
        println!(
            "  prefill distribution over {} questions: min {}  p50 {}  p95 {}  max {}",
            prefill.questions, prefill.min, prefill.p50, prefill.p95, prefill.max,
        );
        // The runtime profiler defaults to round numbers that step over this
        // range entirely. A kernel gated on shapes the product never produces is
        // gated on nothing, so emit the measured points ready to paste.
        println!(
            "    profiler operating points:  --prompt-lengths {},{},{}",
            prefill.p50, prefill.p95, prefill.max,
        );
    }
    println!("  per category:");
    for (category, score) in &report.categories {
        println!(
            "    {:<44} recall {:.3}  ({}/{})  prefill {:.0}",
            truncate(category, 44),
            score.recall(),
            score.recalled,
            score.labelled,
            score.mean_prefill(),
        );
    }
    let weak = report.weakest(0.25);
    if !weak.is_empty() {
        println!("  weakest categories (an aggregate would hide these):");
        for (category, recall) in weak.iter().take(8) {
            println!("    {:<44} {recall:.3}", truncate(category, 44));
        }
    }
}

fn print_fusion_sweep(arms: &[FusionSweepArm], model: &str) {
    println!("\n=== frozen fusion sweep + {model}");
    println!(
        "  {:>8}  {:>8}  {:>9}  {:>8}  {:>8}",
        "lexical", "semantic", "consensus", "recall", "time ms"
    );
    for arm in arms {
        println!(
            "  {:>8.3}  {:>8.3}  {:>9.3}  {:>8.3}  {:>8.1}",
            arm.params.lexical_weight,
            arm.params.semantic_weight,
            arm.params.consensus_bonus,
            arm.report.overall_recall(),
            mean_time_to_evidence(&arm.timings).unwrap_or(0.0),
        );
    }

    let winner = arms.iter().max_by(|a, b| {
        a.report
            .overall_recall()
            .total_cmp(&b.report.overall_recall())
            .then_with(|| b.report.mean_prefill().total_cmp(&a.report.mean_prefill()))
            .then_with(|| b.label.cmp(&a.label))
    });
    if let Some(winner) = winner {
        print_report(
            &format!("fusion sweep winner: {} + {model} + graph", winner.label),
            &winner.report,
        );
    }
}

fn truncate(text: &str, width: usize) -> String {
    if text.chars().count() <= width {
        return text.to_string();
    }
    text.chars()
        .take(width.saturating_sub(1))
        .collect::<String>()
        + "…"
}
