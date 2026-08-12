//! The command-line client: ask one question, or measure the whole pipeline.
//!
//! `ask` compiles evidence and canonical prompt IDs, submits them to `lawosd`,
//! and renders its ordered event stream. `eval` remains deliberately model-free
//! because it measures retrieval rather than generation quality.

mod export;

use std::io::Write;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use lawdoc::{CleanOptions, LawDocument, LegalGraph};
use laweval::baseline::{ChunkOptions, chunk};
use laweval::corpus::Corpus;
use laweval::metrics::Report;
use laweval::{CacheState, Span, StageTimings};
use lawevidence::schema::STRUCTURED_ANSWER_SYSTEM;
use lawevidence::{AnswerOptions, CompileOptions, CoverageMode};
use lawos_protocol::{
    AdapterHandle, AdapterRequest, CapabilityHandle, ClientMessage, ClientMetrics, ClientRequest,
    EvidenceContext, EvidenceCoverage, EvidenceItem, ExecutionIntent, JobMetrics, ModelHandle,
    PROTOCOL_VERSION, ServerEvent, ServerMessage, Workflow, read_frame, write_frame,
};
use lawprompt::PromptCompiler;
use lawsearch::Index;
use lawsearch::analyze::{AnalyzeOptions, analyze};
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
        ),
        Command::Cancel { job } => cancel(job, &cli.socket),
        Command::Eval {
            limit,
            categories,
            max_seeds,
        } => {
            let filter: Option<Vec<String>> = categories.map(|raw| {
                raw.split(',')
                    .map(|name| name.trim().to_lowercase())
                    .collect()
            });
            eval(limit, filter.as_deref(), max_seeds)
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

fn ask(
    path: &PathBuf,
    question: &str,
    show_prompt: bool,
    socket: &PathBuf,
    intent: ExecutionIntent,
) -> Result<()> {
    let ask_started = Instant::now();
    let load_started = Instant::now();
    let raw =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let document_load = load_started.elapsed();
    let prepare_started = Instant::now();
    let cleaned = lawdoc::clean(&raw, &CleanOptions::default());
    let document = lawdoc::parse_cleaned(&cleaned);
    let graph = LegalGraph::build(&document);
    let analyze_options = AnalyzeOptions::default();
    let index = Index::build(&document, &analyze_options);
    let compiler = compiler()?;
    let document_prepare = prepare_started.elapsed();

    let answer_options = AnswerOptions {
        compile: CompileOptions {
            system: STRUCTURED_ANSWER_SYSTEM.to_owned(),
            ..CompileOptions::default()
        },
        ..AnswerOptions::default()
    };
    let answered = lawevidence::answer(
        &document,
        &graph,
        &index,
        question,
        &compiler,
        &answer_options,
    )
    .map_err(|error| anyhow::anyhow!("{error}"))?;

    println!("plan:     {:?}", answered.plan);
    println!("coverage: {:?}", answered.package.coverage);
    println!("prefill:  {} tokens", answered.package.token_count);
    if answered.package.requires_review() {
        println!("REVIEW REQUIRED: {:?}", answered.package.unqualified);
    }

    if show_prompt {
        println!("\n--- prompt ---");
        println!("{}", answered.prompt.rendered);
    }

    let evidence = answered
        .package
        .included()
        .filter_map(|node_id| {
            let node = document.node(node_id)?;
            let (raw_start, raw_end) = cleaned.raw_span(node.span);
            Some(EvidenceItem {
                address: node.address.to_string(),
                heading: node.heading.clone(),
                raw_start,
                raw_end,
                text: node.text.clone(),
                prompt_text: Some(compiler.reserved().escape(&node.text).0),
            })
        })
        .collect();
    let evidence_context = EvidenceContext {
        coverage: match answered.package.coverage {
            CoverageMode::Focused => EvidenceCoverage::Focused,
            CoverageMode::Exhaustive => EvidenceCoverage::Exhaustive,
            CoverageMode::InsufficientCoverage => EvidenceCoverage::Insufficient,
        },
        requires_review: answered.package.requires_review(),
    };
    let client_metrics = ClientMetrics {
        document_load_micros: Some(duration_micros(document_load)),
        document_prepare_micros: Some(duration_micros(document_prepare)),
        route_micros: Some(duration_micros(answered.timings.route)),
        retrieval_micros: Some(duration_micros(answered.timings.retrieval)),
        expansion_micros: Some(duration_micros(answered.timings.expansion)),
        prompt_compilation_micros: Some(duration_micros(answered.timings.compilation)),
        total_before_submit_micros: Some(duration_micros(ask_started.elapsed())),
    };
    submit_and_stream(
        socket,
        question,
        answered.prompt.ids,
        evidence,
        evidence_context,
        client_metrics,
        intent,
    )
}

fn submit_and_stream(
    socket: &PathBuf,
    question: &str,
    prompt_ids: Vec<u32>,
    evidence: Vec<EvidenceItem>,
    evidence_context: EvidenceContext,
    client_metrics: ClientMetrics,
    intent: ExecutionIntent,
) -> Result<()> {
    let mut stream = UnixStream::connect(socket)
        .with_context(|| format!("connecting to lawosd at {}", socket.display()))?;
    write_frame(
        &mut stream,
        &ClientMessage::current(ClientRequest::Submit {
            question: question.to_owned(),
            prompt_ids,
            evidence,
            evidence_context,
            client_metrics: Box::new(client_metrics),
            intent,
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
            ServerEvent::Accepted { job_id, selection } => {
                println!("job:      {job_id}");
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
            ServerEvent::CancellationResult { .. } => {
                anyhow::bail!("unexpected cancellation response on submission stream")
            }
        }
    }
}

fn print_answer_result(answer: lawos_protocol::AnswerResult) {
    println!("result:   {:?}", answer.answer.status);
    println!("finish:   {:?}", answer.finish_reason);
    for citation in answer.verification {
        println!(
            "citation: {} {:?}",
            citation.citation.section, citation.verdict
        );
    }
}

fn print_job_metrics(metrics: &JobMetrics) {
    println!("\nmetrics:");
    print_micros("document load", metrics.client.document_load_micros);
    print_micros("document prep", metrics.client.document_prepare_micros);
    print_micros("routing", metrics.client.route_micros);
    print_micros("retrieval", metrics.client.retrieval_micros);
    print_micros("graph expansion", metrics.client.expansion_micros);
    print_micros(
        "prompt compilation",
        metrics.client.prompt_compilation_micros,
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

fn duration_micros(duration: std::time::Duration) -> u64 {
    u64::try_from(duration.as_micros()).unwrap_or(u64::MAX)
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
        ServerEvent::Error { message, .. } => anyhow::bail!("lawosd: {message}"),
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

fn eval(limit: usize, categories: Option<&[String]>, max_seeds: usize) -> Result<()> {
    let labels = repo_root().join("artifacts/corpus/cuad-labels.json");
    let corpus = Corpus::load(&labels).map_err(|error| anyhow::anyhow!("{error}"))?;
    let text_dir = repo_root().join("artifacts/corpus/CUAD_v1/full_contract_txt");
    let compiler = compiler()?;
    let analyze_options = AnalyzeOptions::default();

    let mut pipeline = Report::default();
    let mut baseline = Report::default();
    let mut timings = Vec::new();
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
                },
                &question,
            )?;
            // CUAD offsets index the raw contract; node spans index cleaned text.
            pipeline.record(category, &spans, &retrieved, prefill);
            timings.push(stages);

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
    print_report("fixed 512-token chunks", &baseline);

    println!("\nquestions evaluated: {evaluated}");
    println!(
        "cache state: {:?} (indexes rebuilt per document)",
        CacheState::Cold
    );
    if let Some(mean) = mean_time_to_evidence(&timings) {
        println!("mean time to first evidence: {mean:.1} ms");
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
}

fn run_pipeline(inputs: &PipelineInputs<'_>, question: &str) -> Result<PipelineRun> {
    let PipelineInputs {
        document,
        graph,
        index,
        cleaned,
        compiler,
        analyze_options,
        max_seeds,
    } = *inputs;
    let started = Instant::now();
    let options = AnswerOptions {
        compile: CompileOptions::default(),
        analyze: analyze_options.clone(),
        max_seeds,
        ..AnswerOptions::default()
    };
    let answered = lawevidence::answer(document, graph, index, question, compiler, &options)
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    let compilation = started.elapsed();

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
            compilation,
            ..StageTimings::default()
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

fn truncate(text: &str, width: usize) -> String {
    if text.chars().count() <= width {
        return text.to_string();
    }
    text.chars()
        .take(width.saturating_sub(1))
        .collect::<String>()
        + "…"
}
