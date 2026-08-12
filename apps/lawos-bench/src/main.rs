//! Reproducible end-to-end model tournament over the production daemon path.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write as _};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context as _, Result};
use clap::{Parser, Subcommand, ValueEnum};
use laweval::quality::{
    AssertionKind, CaseScore, EvaluationSplit, QualityCase, VerifiedSuite, score_with_source,
};
use lawos_protocol::{
    AdapterRequest, AnswerResult, AnswerStatus, CapabilityHandle, ClientMessage, ClientRequest,
    DocumentHandle, EvidenceContext, EvidenceItem, ExecutionIntent, ExecutionSelection,
    IdempotencyKey, JobMetrics, JobState, ModelHandle, PROTOCOL_VERSION, ServerEvent,
    ServerMessage, SubmissionControl, Workflow, read_frame, write_frame,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

const MANIFEST_SCHEMA_VERSION: u16 = 2;
const CAPABILITY: &str = "lawos-benchmark";

#[derive(Debug, Parser)]
#[command(
    name = "lawos-bench",
    about = "Run the frozen LawOS target-model tournament"
)]
struct Args {
    #[command(subcommand)]
    command: BenchCommand,
}

#[derive(Debug, Subcommand)]
enum BenchCommand {
    /// Validate the matrix, hashes, suite, and benchmark gates without inference.
    Validate {
        /// Frozen tournament manifest.
        #[arg(long)]
        manifest: PathBuf,
        /// Permit an intentionally incomplete development matrix.
        #[arg(long)]
        smoke: bool,
    },
    /// Execute a split through fresh supervised lawosd processes.
    Run {
        /// Frozen tournament manifest.
        #[arg(long)]
        manifest: PathBuf,
        /// Split to execute. The held-out test split needs `--allow-test`.
        #[arg(long, value_enum, default_value_t = SplitArg::Validation)]
        split: SplitArg,
        /// New output bundle directory. Existing directories are refused.
        #[arg(long)]
        output: PathBuf,
        /// Explicitly unlock the held-out split after preregistration.
        #[arg(long)]
        allow_test: bool,
        /// Run only one exact case id, for targeted harness diagnostics.
        #[arg(long)]
        case_id: Option<String>,
        /// Run only one manifest candidate, for a recovery diagnostic.
        #[arg(long)]
        candidate_id: Option<String>,
        /// Run the first case, candidate, and context for harness verification.
        #[arg(long)]
        smoke: bool,
    },
    /// Capture the non-secret host manifest without running a model.
    Hardware {
        /// JSON output path.
        #[arg(long)]
        output: PathBuf,
    },
}

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
enum SplitArg {
    Development,
    #[default]
    Validation,
    Test,
}

impl From<SplitArg> for EvaluationSplit {
    fn from(value: SplitArg) -> Self {
        match value {
            SplitArg::Development => Self::Development,
            SplitArg::Validation => Self::Validation,
            SplitArg::Test => Self::Test,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct TournamentManifest {
    schema_version: u16,
    tournament_id: String,
    evaluation_tier: EvaluationTier,
    #[serde(default)]
    run_profile: RunProfile,
    benchmark_binary: PathBuf,
    benchmark_sha256: String,
    daemon_binary: PathBuf,
    daemon_sha256: String,
    suite_path: PathBuf,
    suite_sha256: String,
    tokenizer: Artifact,
    candidates: Vec<Candidate>,
    contexts: Vec<u32>,
    evidence: EvidenceSettings,
    generation: GenerationSettings,
    execution: ExecutionSettings,
    thermal: ThermalSettings,
    environment: EnvironmentDeclaration,
    gates: QualityGates,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum EvaluationTier {
    Silver,
    Gold,
}

/// Scope of the benchmark run. Screening is deliberately smaller and cannot
/// be treated as the final baseline-freezing tournament.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum RunProfile {
    #[default]
    Full,
    Screening,
    ContextDiagnostic,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Artifact {
    path: PathBuf,
    sha256: String,
    revision: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Candidate {
    id: String,
    model_id: String,
    revision: String,
    model_path: PathBuf,
    model_sha256: String,
    size_class: String,
    quantization: Quantization,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
enum Quantization {
    Q4KM,
    Q5KM,
    Q6K,
    Q8,
    HighPrecision,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct GenerationSettings {
    max_output_tokens: u32,
    batch_size: u32,
    micro_batch_size: u32,
    /// Omit for greedy decoding. A seed selects llama.cpp distribution sampling.
    seed: Option<u32>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct EvidenceSettings {
    prompt_schema_revision: String,
    token_budgets_by_context: BTreeMap<u32, usize>,
    max_seeds: usize,
    expansion_depth: usize,
    expansion_nodes: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ExecutionSettings {
    warmup_cases: usize,
    repetitions: usize,
    cold_load_rounds: usize,
    cold_load_policy: String,
    queue_timeout_seconds: u64,
    execution_timeout_seconds: u64,
    deterministic_order_seed: u64,
    /// Explicit, frozen subset used only by a screening profile.
    #[serde(default)]
    quality_case_ids: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ThermalSettings {
    sustained_seconds: u64,
    cooldown_seconds: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct EnvironmentDeclaration {
    power_source: String,
    low_power_mode: String,
    ambient_temperature_c: Option<f64>,
    notes: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[allow(clippy::struct_field_names)]
struct QualityGates {
    minimum_completion_rate: f64,
    minimum_status_accuracy: f64,
    minimum_retrieval_recall: f64,
    minimum_citation_support: f64,
    minimum_citation_precision: f64,
    minimum_citation_recall: f64,
    minimum_number_accuracy: f64,
    minimum_negation_accuracy: f64,
}

#[derive(Clone, Debug, Serialize)]
struct HostManifest {
    captured_unix_seconds: u64,
    os_version: Option<String>,
    kernel: Option<String>,
    hardware_model: Option<String>,
    chip: Option<String>,
    memory_bytes: Option<u64>,
    rustc: Option<String>,
    git_commit: Option<String>,
    git_dirty: Option<bool>,
    low_power_mode: Option<String>,
    thermal_state: Option<String>,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum RunPhase {
    Cold,
    Warmup,
    Quality,
    Thermal,
}

#[derive(Debug, Serialize)]
struct RunRecord {
    schema_version: u16,
    tournament_id: String,
    evaluation_tier: EvaluationTier,
    manifest_sha256: String,
    suite_sha256: String,
    candidate_id: String,
    size_class: String,
    quantization: Quantization,
    context_tokens: u32,
    phase: RunPhase,
    repetition: usize,
    sequence: usize,
    elapsed_thermal_seconds: Option<f64>,
    case_id: String,
    split: EvaluationSplit,
    generated_text: String,
    evidence: Vec<EvidenceItem>,
    evidence_context: Option<EvidenceContext>,
    selection: Option<ExecutionSelection>,
    terminal_state: Option<JobState>,
    error: Option<String>,
    answer: Option<AnswerResult>,
    metrics: Option<JobMetrics>,
    score: CaseScore,
    client_wall_micros: u64,
}

#[derive(Debug, Default)]
struct Observation {
    generated_text: String,
    evidence: Vec<EvidenceItem>,
    evidence_context: Option<EvidenceContext>,
    selection: Option<ExecutionSelection>,
    terminal_state: Option<JobState>,
    error: Option<String>,
    answer: Option<AnswerResult>,
    metrics: Option<JobMetrics>,
    client_wall_micros: u64,
}

#[derive(Debug, Serialize)]
struct TournamentSummary {
    tournament_id: String,
    evaluation_tier: EvaluationTier,
    manifest_sha256: String,
    suite_sha256: String,
    split: EvaluationSplit,
    groups: Vec<GroupSummary>,
}

#[derive(Debug, Serialize)]
struct GroupSummary {
    candidate_id: String,
    context_tokens: u32,
    quality_cases: usize,
    completion_rate: f64,
    status_accuracy: f64,
    retrieval_recall: Option<f64>,
    retrieval_precision: Option<f64>,
    citation_support: f64,
    citation_precision: f64,
    citation_recall: f64,
    assertion_accuracy: f64,
    number_accuracy: Option<f64>,
    negation_accuracy: Option<f64>,
    mean_quality_score: f64,
    quality_score_ci95: Option<[f64; 2]>,
    status_accuracy_ci95: Option<[f64; 2]>,
    p50_model_load_ms: Option<f64>,
    p95_model_load_ms: Option<f64>,
    p50_prefill_ms: Option<f64>,
    p95_prefill_ms: Option<f64>,
    p50_prefill_tokens_per_second: Option<f64>,
    p50_ttft_ms: Option<f64>,
    p95_ttft_ms: Option<f64>,
    p50_decode_tokens_per_second: Option<f64>,
    resident_memory_max_bytes: Option<u64>,
    thermal_decode_degradation: Option<f64>,
    thermal_prefill_degradation: Option<f64>,
    passes_quality_gates: bool,
}

fn main() -> Result<()> {
    match Args::parse().command {
        BenchCommand::Validate { manifest, smoke } => {
            let loaded = LoadedTournament::load(&manifest, smoke)?;
            println!("tournament: {}", loaded.manifest.tournament_id);
            println!("tier:       {:?}", loaded.manifest.evaluation_tier);
            println!("manifest:   sha256:{}", loaded.manifest_sha256);
            println!("suite:      sha256:{}", loaded.suite.sha256);
            println!("cases:      {}", loaded.suite.suite.cases.len());
            println!("candidates: {}", loaded.manifest.candidates.len());
            println!("contexts:   {:?}", loaded.manifest.contexts);
            Ok(())
        }
        BenchCommand::Hardware { output } => write_json(&output, &host_manifest()),
        BenchCommand::Run {
            manifest,
            split,
            output,
            allow_test,
            case_id,
            candidate_id,
            smoke,
        } => run_tournament(
            &manifest,
            split.into(),
            &output,
            allow_test,
            case_id.as_deref(),
            candidate_id.as_deref(),
            smoke,
        ),
    }
}

struct LoadedTournament {
    manifest: TournamentManifest,
    manifest_sha256: String,
    root: PathBuf,
    suite: VerifiedSuite,
}

impl LoadedTournament {
    fn load(path: &Path, smoke: bool) -> Result<Self> {
        let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let manifest_sha256 = digest(&bytes);
        let manifest: TournamentManifest = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing {}", path.display()))?;
        anyhow::ensure!(
            manifest.schema_version == MANIFEST_SCHEMA_VERSION,
            "unsupported tournament schema {}; expected {MANIFEST_SCHEMA_VERSION}",
            manifest.schema_version
        );
        let root = path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        validate_manifest(&manifest, &root, smoke)?;
        let suite_path = resolve(&root, &manifest.suite_path);
        let suite = VerifiedSuite::load(&suite_path).map_err(|error| anyhow::anyhow!(error))?;
        anyhow::ensure!(
            suite.sha256 == strip_sha256_prefix(&manifest.suite_sha256),
            "suite digest mismatch: manifest says {}, found {}",
            manifest.suite_sha256,
            suite.sha256
        );
        validate_suite_slices(&suite, smoke, manifest.evaluation_tier)?;
        validate_case_selection(&suite, &manifest.execution, manifest.run_profile)?;
        Ok(Self {
            manifest,
            manifest_sha256,
            root,
            suite,
        })
    }
}

#[allow(clippy::too_many_lines)]
fn validate_manifest(manifest: &TournamentManifest, root: &Path, smoke: bool) -> Result<()> {
    anyhow::ensure!(
        !manifest.tournament_id.trim().is_empty(),
        "tournament_id is empty"
    );
    anyhow::ensure!(
        manifest.generation.max_output_tokens > 0,
        "max_output_tokens must be positive"
    );
    anyhow::ensure!(
        manifest.generation.batch_size > 1
            && manifest.generation.micro_batch_size > 0
            && manifest.generation.micro_batch_size <= manifest.generation.batch_size,
        "generation batch sizes must satisfy 0 < micro_batch_size <= batch_size and batch_size > 1"
    );
    anyhow::ensure!(
        !manifest.evidence.prompt_schema_revision.trim().is_empty(),
        "prompt_schema_revision is empty"
    );
    let unique_contexts: BTreeSet<u32> = manifest.contexts.iter().copied().collect();
    anyhow::ensure!(
        !unique_contexts.is_empty() && unique_contexts.len() == manifest.contexts.len(),
        "contexts must be nonempty and unique"
    );
    for context in &manifest.contexts {
        let budget = manifest
            .evidence
            .token_budgets_by_context
            .get(context)
            .with_context(|| format!("missing evidence token budget for context {context}"))?;
        anyhow::ensure!(*budget > 0, "evidence token budget must be positive");
        anyhow::ensure!(
            *budget + manifest.generation.max_output_tokens as usize <= *context as usize,
            "evidence token budget {budget} plus max output tokens exceeds context {context}"
        );
    }
    anyhow::ensure!(
        manifest.evidence.token_budgets_by_context.len() == manifest.contexts.len(),
        "evidence token budgets must correspond exactly to the context matrix"
    );
    anyhow::ensure!(
        manifest.evidence.max_seeds > 0,
        "max_seeds must be positive"
    );
    anyhow::ensure!(
        manifest.evidence.expansion_nodes >= manifest.evidence.max_seeds,
        "expansion_nodes must cover all seeds"
    );
    anyhow::ensure!(
        manifest.execution.repetitions > 0,
        "repetitions must be positive"
    );
    anyhow::ensure!(
        manifest.execution.cold_load_rounds > 0,
        "cold_load_rounds must be positive"
    );
    anyhow::ensure!(
        !manifest.execution.cold_load_policy.trim().is_empty(),
        "cold_load_policy must name the operating-system cache state"
    );
    anyhow::ensure!(
        manifest.execution.execution_timeout_seconds > 0,
        "execution timeout must be positive"
    );
    validate_fraction(
        manifest.gates.minimum_completion_rate,
        "minimum_completion_rate",
    )?;
    validate_fraction(
        manifest.gates.minimum_status_accuracy,
        "minimum_status_accuracy",
    )?;
    validate_fraction(
        manifest.gates.minimum_retrieval_recall,
        "minimum_retrieval_recall",
    )?;
    validate_fraction(
        manifest.gates.minimum_citation_support,
        "minimum_citation_support",
    )?;
    validate_fraction(
        manifest.gates.minimum_citation_precision,
        "minimum_citation_precision",
    )?;
    validate_fraction(
        manifest.gates.minimum_citation_recall,
        "minimum_citation_recall",
    )?;
    validate_fraction(
        manifest.gates.minimum_number_accuracy,
        "minimum_number_accuracy",
    )?;
    validate_fraction(
        manifest.gates.minimum_negation_accuracy,
        "minimum_negation_accuracy",
    )?;

    let daemon = resolve(root, &manifest.daemon_binary);
    anyhow::ensure!(
        daemon.is_file(),
        "daemon binary is missing: {}",
        daemon.display()
    );
    verify_artifact(
        root,
        &manifest.daemon_binary,
        &manifest.daemon_sha256,
        "lawosd binary",
    )?;
    verify_artifact(
        root,
        &manifest.benchmark_binary,
        &manifest.benchmark_sha256,
        "lawos-bench binary",
    )?;
    let current_executable = fs::read(std::env::current_exe()?)?;
    anyhow::ensure!(
        digest(&current_executable) == strip_sha256_prefix(&manifest.benchmark_sha256),
        "the running lawos-bench binary does not match the frozen benchmark binary"
    );
    verify_artifact(
        root,
        &manifest.tokenizer.path,
        &manifest.tokenizer.sha256,
        "tokenizer",
    )?;
    let mut ids = BTreeSet::new();
    let mut sizes = BTreeSet::new();
    let mut quants = BTreeSet::new();
    for candidate in &manifest.candidates {
        anyhow::ensure!(
            ids.insert(candidate.id.clone()),
            "duplicate candidate id {}",
            candidate.id
        );
        sizes.insert(candidate.size_class.clone());
        quants.insert(candidate.quantization);
        verify_artifact(
            root,
            &candidate.model_path,
            &candidate.model_sha256,
            &candidate.id,
        )?;
    }
    if !smoke {
        match manifest.run_profile {
            RunProfile::Full => {
                anyhow::ensure!(
                    sizes.len() >= 2,
                    "full tournament requires at least two target size classes"
                );
                anyhow::ensure!(
                    quants.contains(&Quantization::Q4KM),
                    "full tournament requires Q4_K_M"
                );
                anyhow::ensure!(
                    quants.contains(&Quantization::Q5KM),
                    "full tournament requires Q5_K_M"
                );
                anyhow::ensure!(
                    quants.contains(&Quantization::Q6K)
                        || quants.contains(&Quantization::HighPrecision),
                    "full tournament requires Q6_K or a high-precision control"
                );
                anyhow::ensure!(
                    [4096, 8192, 16_384]
                        .into_iter()
                        .all(|context| unique_contexts.contains(&context)),
                    "full tournament requires 4K, 8K, and 16K contexts"
                );
                anyhow::ensure!(
                    manifest.execution.quality_case_ids.is_empty(),
                    "full tournament must use every case in its selected split"
                );
                anyhow::ensure!(
                    manifest.thermal.sustained_seconds >= 900,
                    "full sustained thermal run must be at least 900 seconds"
                );
            }
            RunProfile::Screening => {
                anyhow::ensure!(
                    sizes.len() >= 2,
                    "screening requires at least two target size classes"
                );
                anyhow::ensure!(
                    quants.contains(&Quantization::Q4KM)
                        && quants.contains(&Quantization::Q5KM)
                        && (quants.contains(&Quantization::Q6K)
                            || quants.contains(&Quantization::HighPrecision)),
                    "screening requires Q4_K_M, Q5_K_M, and Q6_K/high-precision controls"
                );
                anyhow::ensure!(
                    unique_contexts == BTreeSet::from([8192]),
                    "screening profile must use the comparable 8K context"
                );
                anyhow::ensure!(
                    manifest.execution.quality_case_ids.len() >= 12,
                    "screening profile needs at least 12 pinned validation cases"
                );
                anyhow::ensure!(
                    manifest.thermal.sustained_seconds >= 120,
                    "screening sustained phase must be at least 120 seconds"
                );
            }
            RunProfile::ContextDiagnostic => {
                anyhow::ensure!(
                    manifest.candidates.len() == 2,
                    "context diagnostic must compare exactly two selected candidates"
                );
                anyhow::ensure!(
                    unique_contexts.len() == 1
                        && unique_contexts
                            .iter()
                            .all(|context| { matches!(*context, 4096 | 8192 | 16_384) }),
                    "context diagnostic must use exactly one 4K, 8K, or 16K context"
                );
                anyhow::ensure!(
                    manifest.execution.quality_case_ids.len() >= 12,
                    "context diagnostic needs at least 12 pinned validation cases"
                );
                anyhow::ensure!(
                    manifest.thermal.sustained_seconds >= 120,
                    "context diagnostic sustained phase must be at least 120 seconds"
                );
            }
        }
    }
    Ok(())
}

fn validate_suite_slices(
    suite: &VerifiedSuite,
    smoke: bool,
    evaluation_tier: EvaluationTier,
) -> Result<()> {
    if smoke {
        return Ok(());
    }
    let test_cases: Vec<_> = suite
        .suite
        .cases
        .iter()
        .filter(|case| case.split == EvaluationSplit::Test)
        .collect();
    anyhow::ensure!(!test_cases.is_empty(), "suite has no held-out test cases");
    validate_evaluation_tier(suite, evaluation_tier)?;

    let mut source_splits = BTreeMap::new();
    for case in &suite.suite.cases {
        if let Some(previous) = source_splits.insert(case.source_sha256.clone(), case.split) {
            anyhow::ensure!(
                previous == case.split,
                "source {} leaks across evaluation splits",
                case.source_sha256
            );
        }
        if case.expected_status == AnswerStatus::Answered {
            anyhow::ensure!(
                !case.assertions.is_empty(),
                "answered case {} has no adjudicated answer assertions",
                case.id
            );
        }
        if case.tags.contains("number") && case.expected_status == AnswerStatus::Answered {
            anyhow::ensure!(
                case.assertions
                    .iter()
                    .any(|assertion| assertion.kind == AssertionKind::Number),
                "number case {} has no number assertion",
                case.id
            );
        }
        if case.tags.contains("negation") && case.expected_status == AnswerStatus::Answered {
            anyhow::ensure!(
                case.assertions
                    .iter()
                    .any(|assertion| assertion.kind == AssertionKind::Negation),
                "negation case {} has no negation assertion",
                case.id
            );
        }
    }
    anyhow::ensure!(
        test_cases.iter().any(|case| {
            case.tags.contains("number")
                && case
                    .assertions
                    .iter()
                    .any(|assertion| assertion.kind == AssertionKind::Number)
        }),
        "test split has no adjudicated number assertion"
    );
    anyhow::ensure!(
        test_cases.iter().any(|case| {
            case.tags.contains("negation")
                && case
                    .assertions
                    .iter()
                    .any(|assertion| assertion.kind == AssertionKind::Negation)
        }),
        "test split has no adjudicated negation assertion"
    );
    anyhow::ensure!(
        test_cases.iter().any(|case| case.tags.contains("absence")),
        "test split has no absence slice"
    );
    for required_tag in ["amendment", "cross_document", "late_evidence", "ocr"] {
        anyhow::ensure!(
            test_cases
                .iter()
                .any(|case| case.tags.contains(required_tag)),
            "test split has no {required_tag} slice"
        );
    }
    Ok(())
}

fn validate_case_selection(
    suite: &VerifiedSuite,
    execution: &ExecutionSettings,
    profile: RunProfile,
) -> Result<()> {
    let ids: BTreeSet<_> = execution.quality_case_ids.iter().collect();
    anyhow::ensure!(
        ids.len() == execution.quality_case_ids.len(),
        "quality_case_ids contains duplicates"
    );
    if matches!(profile, RunProfile::Full) {
        return Ok(());
    }
    for id in ids {
        let case = suite
            .suite
            .cases
            .iter()
            .find(|case| case.id == *id)
            .with_context(|| format!("screening case {id} is absent from the suite"))?;
        anyhow::ensure!(
            case.split == EvaluationSplit::Validation,
            "screening case {id} must belong to the validation split"
        );
    }
    Ok(())
}

fn validate_evaluation_tier(suite: &VerifiedSuite, evaluation_tier: EvaluationTier) -> Result<()> {
    let provenance = format!(
        "{} {} {}",
        suite.suite.suite_id,
        suite.suite.provenance.annotation_protocol,
        suite.suite.provenance.adjudication
    )
    .to_lowercase();
    anyhow::ensure!(
        !provenance.contains("draft"),
        "full suite must not be a draft"
    );
    match evaluation_tier {
        EvaluationTier::Gold => {
            anyhow::ensure!(
                suite.suite.provenance.annotators_per_case >= 2,
                "gold suite requires at least two independent annotators per case"
            );
            anyhow::ensure!(
                provenance.contains("adjudicat"),
                "gold suite provenance must record completed adjudication"
            );
        }
        EvaluationTier::Silver => {
            anyhow::ensure!(
                suite.suite.provenance.annotators_per_case < 2
                    && provenance.contains("silver")
                    && provenance.contains("provisional")
                    && provenance.contains("machine"),
                "silver suite provenance must explicitly record provisional machine labels"
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn run_tournament(
    manifest_path: &Path,
    split: EvaluationSplit,
    output: &Path,
    allow_test: bool,
    case_id: Option<&str>,
    candidate_id: Option<&str>,
    smoke: bool,
) -> Result<()> {
    anyhow::ensure!(
        split != EvaluationSplit::Test || allow_test,
        "the held-out test split is locked; preregister the manifest, then pass --allow-test"
    );
    let loaded = LoadedTournament::load(manifest_path, smoke)?;
    let selected_candidates: Vec<Candidate> = loaded
        .manifest
        .candidates
        .iter()
        .filter(|candidate| candidate_id.is_none_or(|id| candidate.id == id))
        .cloned()
        .collect();
    anyhow::ensure!(
        !selected_candidates.is_empty(),
        "manifest has no candidate matching {}",
        candidate_id.unwrap_or("the requested selection")
    );
    fs::create_dir(output).with_context(|| {
        format!(
            "creating new output bundle {}; it must not already exist",
            output.display()
        )
    })?;
    write_json(&output.join("hardware.json"), &host_manifest())?;
    fs::write(output.join("manifest.json"), fs::read(manifest_path)?)?;
    write_json(
        &output.join("integrity.json"),
        &serde_json::json!({
            "manifest_sha256": loaded.manifest_sha256,
            "suite_sha256": loaded.suite.sha256,
            "protocol_version": PROTOCOL_VERSION,
            "candidate_filter": candidate_id,
        }),
    )?;

    let cases: Vec<&QualityCase> = loaded
        .suite
        .suite
        .cases
        .iter()
        .filter(|case| {
            case.split == split
                && case_id.is_none_or(|id| case.id == id)
                && (loaded.manifest.execution.quality_case_ids.is_empty()
                    || loaded
                        .manifest
                        .execution
                        .quality_case_ids
                        .iter()
                        .any(|id| id == &case.id))
        })
        .collect();
    anyhow::ensure!(
        !cases.is_empty(),
        "suite has no {split:?} case matching {}",
        case_id.unwrap_or("the requested selection")
    );
    let candidates = if smoke {
        &selected_candidates[..1]
    } else {
        &selected_candidates
    };
    let contexts = if smoke {
        &loaded.manifest.contexts[..1]
    } else {
        &loaded.manifest.contexts
    };
    let mut writer = BufWriter::new(
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(output.join("runs.jsonl"))?,
    );
    let mut records = Vec::new();
    let mut sequence = 0_usize;

    for (candidate, context) in deterministic_matrix_order(
        candidates,
        contexts,
        loaded.manifest.execution.deterministic_order_seed,
    ) {
        let cold_rounds = if smoke {
            1
        } else {
            loaded.manifest.execution.cold_load_rounds
        };
        for round in 0..cold_rounds {
            let case = cases[round % cases.len()];
            let mut daemon = Daemon::start(&loaded, candidate, context, output, "cold", round)?;
            let result = run_case(
                &daemon.socket,
                &loaded,
                candidate,
                case,
                context,
                &format!("cold-{round}"),
            );
            let observation = daemon.diagnose(result)?;
            let record = make_record(
                &loaded,
                candidate,
                context,
                RunPhase::Cold,
                round,
                sequence,
                None,
                case,
                observation,
            )?;
            write_json_line(&mut writer, &record)?;
            records.push(record);
            sequence += 1;
            daemon.stop()?;
            cooldown(loaded.manifest.thermal.cooldown_seconds, smoke);
        }

        let mut daemon = Daemon::start(&loaded, candidate, context, output, "warm", 0)?;
        let warmups = if smoke {
            0
        } else {
            loaded.manifest.execution.warmup_cases
        };
        for index in 0..warmups {
            let case = cases[index % cases.len()];
            let result = run_case(
                &daemon.socket,
                &loaded,
                candidate,
                case,
                context,
                &format!("warmup-{index}"),
            );
            let observation = daemon.diagnose(result)?;
            let record = make_record(
                &loaded,
                candidate,
                context,
                RunPhase::Warmup,
                0,
                sequence,
                None,
                case,
                observation,
            )?;
            write_json_line(&mut writer, &record)?;
            records.push(record);
            sequence += 1;
        }

        let repetitions = if smoke {
            1
        } else {
            loaded.manifest.execution.repetitions
        };
        let quality_cases = if smoke { &cases[..1] } else { cases.as_slice() };
        for repetition in 0..repetitions {
            for case in deterministic_order(
                quality_cases,
                loaded.manifest.execution.deterministic_order_seed,
                repetition,
            ) {
                let result = run_case(
                    &daemon.socket,
                    &loaded,
                    candidate,
                    case,
                    context,
                    &format!("quality-{repetition}-{}", case.id),
                );
                let observation = daemon.diagnose(result)?;
                let record = make_record(
                    &loaded,
                    candidate,
                    context,
                    RunPhase::Quality,
                    repetition,
                    sequence,
                    None,
                    case,
                    observation,
                )?;
                write_json_line(&mut writer, &record)?;
                records.push(record);
                sequence += 1;
            }
        }

        if !smoke && loaded.manifest.thermal.sustained_seconds > 0 {
            let thermal_started = Instant::now();
            let thermal_limit = Duration::from_secs(loaded.manifest.thermal.sustained_seconds);
            let mut index = 0_usize;
            while thermal_started.elapsed() < thermal_limit {
                let case = quality_cases[index % quality_cases.len()];
                let result = run_case(
                    &daemon.socket,
                    &loaded,
                    candidate,
                    case,
                    context,
                    &format!("thermal-{index}-{}", case.id),
                );
                let observation = daemon.diagnose(result)?;
                let record = make_record(
                    &loaded,
                    candidate,
                    context,
                    RunPhase::Thermal,
                    0,
                    sequence,
                    Some(thermal_started.elapsed().as_secs_f64()),
                    case,
                    observation,
                )?;
                write_json_line(&mut writer, &record)?;
                records.push(record);
                sequence += 1;
                index += 1;
            }
        }
        daemon.stop()?;
        cooldown(loaded.manifest.thermal.cooldown_seconds, smoke);
    }
    writer.flush()?;
    let summary = summarize(&loaded, split, &records);
    write_json(&output.join("summary.json"), &summary)?;
    println!("wrote {}", output.display());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn make_record(
    loaded: &LoadedTournament,
    candidate: &Candidate,
    context: u32,
    phase: RunPhase,
    repetition: usize,
    sequence: usize,
    elapsed_thermal_seconds: Option<f64>,
    case: &QualityCase,
    observation: Observation,
) -> Result<RunRecord> {
    let retrieved_spans: Vec<_> = observation
        .evidence
        .iter()
        .map(|item| (item.raw_start, item.raw_end))
        .collect();
    let source_path = loaded.suite.source_path(case);
    let source = fs::read_to_string(&source_path)
        .with_context(|| format!("reading verified quality source {}", source_path.display()))?;
    let case_score =
        score_with_source(case, observation.answer.as_ref(), &retrieved_spans, &source);
    Ok(RunRecord {
        schema_version: 1,
        tournament_id: loaded.manifest.tournament_id.clone(),
        evaluation_tier: loaded.manifest.evaluation_tier,
        manifest_sha256: loaded.manifest_sha256.clone(),
        suite_sha256: loaded.suite.sha256.clone(),
        candidate_id: candidate.id.clone(),
        size_class: candidate.size_class.clone(),
        quantization: candidate.quantization,
        context_tokens: context,
        phase,
        repetition,
        sequence,
        elapsed_thermal_seconds,
        case_id: case.id.clone(),
        split: case.split,
        generated_text: observation.generated_text,
        evidence: observation.evidence,
        evidence_context: observation.evidence_context,
        selection: observation.selection,
        terminal_state: observation.terminal_state,
        error: observation.error,
        answer: observation.answer,
        metrics: observation.metrics,
        score: case_score,
        client_wall_micros: observation.client_wall_micros,
    })
}

struct Daemon {
    child: Child,
    socket: PathBuf,
}

impl Daemon {
    fn start(
        loaded: &LoadedTournament,
        candidate: &Candidate,
        context: u32,
        output: &Path,
        phase: &str,
        ordinal: usize,
    ) -> Result<Self> {
        let nonce = format!(
            "{}-{context}-{phase}-{ordinal}-{}",
            candidate.id,
            std::process::id()
        );
        let safe_nonce: String = nonce
            .chars()
            .map(|character| {
                if character.is_ascii_alphanumeric() {
                    character
                } else {
                    '-'
                }
            })
            .collect();
        let socket = PathBuf::from(format!("/tmp/lawos-bench-{safe_nonce}.sock"));
        let state = PathBuf::from(format!("/tmp/lawos-bench-{safe_nonce}.sqlite3"));
        remove_benchmark_state(&socket, &state)?;
        let registry = output.join(format!("registry-{safe_nonce}.json"));
        let handle = format!(
            "model/{}@{}",
            candidate.id,
            &strip_sha256_prefix(&candidate.model_sha256)[..12]
        );
        write_json(
            &registry,
            &serde_json::json!({
                "schema_version": 1,
                "models": [{
                    "handle": handle,
                    "model_id": candidate.model_id,
                    "revision": candidate.revision,
                    "priority": 0,
                    "workflows": ["contract_qa"],
                    "context_capacity": context,
                }],
                "adapters": [],
                "capabilities": [{
                    "handle": CAPABILITY,
                    "allowed_models": [handle],
                    "allowed_adapters": [],
                }],
            }),
        )?;
        let log = File::create(output.join(format!("daemon-{safe_nonce}.log")))?;
        let stderr = log.try_clone()?;
        let daemon_binary = resolve(&loaded.root, &loaded.manifest.daemon_binary);
        let evidence_token_budget = loaded
            .manifest
            .evidence
            .token_budgets_by_context
            .get(&context)
            .expect("validated context evidence budget");
        let mut command = Command::new(daemon_binary);
        command
            .arg("--socket")
            .arg(&socket)
            .arg("--state-db")
            .arg(&state)
            .arg("--backend")
            .arg("lawrt-mac")
            .arg("--registry")
            .arg(&registry)
            .arg("--model")
            .arg(resolve(&loaded.root, &candidate.model_path))
            .arg("--tokenizer")
            .arg(resolve(&loaded.root, &loaded.manifest.tokenizer.path))
            .arg("--model-handle")
            .arg(&handle)
            .arg("--max-tokens")
            .arg(loaded.manifest.generation.max_output_tokens.to_string())
            .arg("--context-size")
            .arg(context.to_string())
            .arg("--batch-size")
            .arg(loaded.manifest.generation.batch_size.to_string())
            .arg("--micro-batch-size")
            .arg(loaded.manifest.generation.micro_batch_size.to_string())
            .arg("--evidence-token-budget")
            .arg(evidence_token_budget.to_string())
            .arg("--max-seeds")
            .arg(loaded.manifest.evidence.max_seeds.to_string())
            .arg("--expansion-depth")
            .arg(loaded.manifest.evidence.expansion_depth.to_string())
            .arg("--expansion-nodes")
            .arg(loaded.manifest.evidence.expansion_nodes.to_string());
        for root in benchmark_document_roots(loaded)? {
            command.arg("--document-root").arg(root);
        }
        command.stdout(Stdio::from(log)).stderr(Stdio::from(stderr));
        if let Some(seed) = loaded.manifest.generation.seed {
            command.arg("--seed").arg(seed.to_string());
        }
        let child = command
            .spawn()
            .context("launching lawosd benchmark process")?;
        let mut daemon = Self { child, socket };
        daemon.wait_ready(Duration::from_mins(10))?;
        Ok(daemon)
    }

    fn wait_ready(&mut self, timeout: Duration) -> Result<()> {
        let started = Instant::now();
        loop {
            if let Some(status) = self.child.try_wait()? {
                anyhow::bail!("lawosd exited during startup with {status}");
            }
            if let Ok(mut stream) = UnixStream::connect(&self.socket) {
                write_frame(
                    &mut stream,
                    &ClientMessage::current(ClientRequest::Capabilities),
                )?;
                if let Some(message) = read_frame::<ServerMessage>(&mut stream)? {
                    match message.event {
                        ServerEvent::Capabilities { capabilities } => {
                            if let Some(error) = capabilities.load_failure {
                                anyhow::bail!("model load failed: {error}");
                            }
                            return Ok(());
                        }
                        ServerEvent::Error { message, .. } => anyhow::bail!(message),
                        _ => {}
                    }
                }
            }
            anyhow::ensure!(
                started.elapsed() < timeout,
                "timed out waiting for lawosd startup"
            );
            thread::sleep(Duration::from_millis(100));
        }
    }

    fn stop(&mut self) -> Result<()> {
        if self.child.try_wait()?.is_some() {
            return Ok(());
        }
        let status = Command::new("kill")
            .args(["-INT", &self.child.id().to_string()])
            .status()?;
        anyhow::ensure!(status.success(), "could not signal lawosd to stop");
        let started = Instant::now();
        while self.child.try_wait()?.is_none() {
            if started.elapsed() >= Duration::from_secs(10) {
                self.child.kill()?;
                let _status = self.child.wait()?;
                break;
            }
            thread::sleep(Duration::from_millis(50));
        }
        Ok(())
    }

    fn diagnose(&mut self, result: Result<Observation>) -> Result<Observation> {
        let Err(error) = result else {
            return result;
        };
        thread::sleep(Duration::from_millis(250));
        match self.child.try_wait()? {
            Some(status) => Err(error.context(format!("lawosd exited with {status}"))),
            None => Err(error.context("lawosd remained alive after closing the client stream")),
        }
    }
}

impl Drop for Daemon {
    fn drop(&mut self) {
        if self.child.try_wait().ok().flatten().is_none() {
            let _result = self.child.kill();
            let _result = self.child.wait();
        }
    }
}

fn benchmark_document_roots(loaded: &LoadedTournament) -> Result<BTreeSet<PathBuf>> {
    let mut roots = BTreeSet::new();
    for case in &loaded.suite.suite.cases {
        let source = fs::canonicalize(loaded.suite.source_path(case))
            .with_context(|| format!("canonicalizing benchmark source for {}", case.id))?;
        if let Some(parent) = source.parent() {
            roots.insert(parent.to_path_buf());
        }
    }
    Ok(roots)
}

#[allow(clippy::too_many_lines)]
fn run_case(
    socket: &Path,
    loaded: &LoadedTournament,
    candidate: &Candidate,
    case: &QualityCase,
    context: u32,
    run_key: &str,
) -> Result<Observation> {
    let source_path = loaded.suite.source_path(case);
    let document = mount_document(socket, &source_path)?;
    let now = unix_millis();
    let mut stream = UnixStream::connect(socket)
        .with_context(|| format!("connecting to {}", socket.display()))?;
    stream.set_read_timeout(Some(Duration::from_secs(
        loaded
            .manifest
            .execution
            .execution_timeout_seconds
            .saturating_add(30),
    )))?;
    write_frame(
        &mut stream,
        &ClientMessage::current(ClientRequest::InferSubmit {
            document_handle: document,
            question: case.question.clone(),
            execution_intent: ExecutionIntent {
                capability: CapabilityHandle::new(CAPABILITY),
                workflow: Workflow::ContractQa,
                model: Some(ModelHandle::new(format!(
                    "model/{}@{}",
                    candidate.id,
                    &strip_sha256_prefix(&candidate.model_sha256)[..12]
                ))),
                adapter: AdapterRequest::Disabled,
            },
            control: SubmissionControl {
                idempotency_key: IdempotencyKey::new(format!(
                    "bench:{}:{context}:{}:{run_key}",
                    loaded.manifest.tournament_id, candidate.id
                )),
                queue_deadline_unix_ms: Some(
                    now.saturating_add(
                        loaded
                            .manifest
                            .execution
                            .queue_timeout_seconds
                            .saturating_mul(1_000),
                    ),
                ),
                execution_deadline_unix_ms: Some(
                    now.saturating_add(
                        loaded
                            .manifest
                            .execution
                            .execution_timeout_seconds
                            .saturating_mul(1_000),
                    ),
                ),
                max_output_tokens: loaded.manifest.generation.max_output_tokens,
            },
        }),
    )
    .context("sending inference submission to lawosd")?;
    let started = Instant::now();
    let mut observation = Observation::default();
    let mut event_index = 0_usize;
    loop {
        let Some(message) = read_frame::<ServerMessage>(&mut stream)
            .with_context(|| format!("reading inference event {event_index} from lawosd"))?
        else {
            anyhow::bail!("lawosd closed the stream before completion");
        };
        event_index += 1;
        anyhow::ensure!(
            message.protocol_version == PROTOCOL_VERSION,
            "protocol mismatch: expected {PROTOCOL_VERSION}, got {}",
            message.protocol_version
        );
        match message.event {
            ServerEvent::Accepted { selection, .. } => observation.selection = Some(selection),
            ServerEvent::Evidence { items, context, .. } => {
                observation.evidence = items;
                observation.evidence_context = Some(context);
            }
            ServerEvent::Token { text, .. } => observation.generated_text.push_str(&text),
            ServerEvent::Completion {
                state,
                error,
                answer,
                metrics,
                ..
            } => {
                observation.terminal_state = Some(state);
                observation.error = error;
                observation.answer = answer;
                observation.metrics = Some(*metrics);
                observation.client_wall_micros = duration_micros(started.elapsed());
                return Ok(observation);
            }
            ServerEvent::Rejected { message, .. } | ServerEvent::Error { message, .. } => {
                observation.error = Some(message);
                observation.client_wall_micros = duration_micros(started.elapsed());
                return Ok(observation);
            }
            ServerEvent::StateChanged { .. }
            | ServerEvent::Capabilities { .. }
            | ServerEvent::CancellationResult { .. }
            | ServerEvent::DocumentReady { .. } => {}
        }
    }
}

fn mount_document(socket: &Path, source_path: &Path) -> Result<DocumentHandle> {
    let mut stream = UnixStream::connect(socket)?;
    write_frame(
        &mut stream,
        &ClientMessage::current(ClientRequest::DocumentMount {
            path: source_path.display().to_string(),
        }),
    )
    .context("sending document mount request to lawosd")?;
    let message = read_frame::<ServerMessage>(&mut stream)
        .context("reading document mount response from lawosd")?
        .context("lawosd closed document mount without a response")?;
    match message.event {
        ServerEvent::DocumentReady {
            document_handle, ..
        } => Ok(document_handle),
        ServerEvent::Error { message, .. } | ServerEvent::Rejected { message, .. } => {
            anyhow::bail!("document mount failed: {message}")
        }
        _ => anyhow::bail!("unexpected document mount response"),
    }
}

#[allow(clippy::too_many_lines)]
fn summarize(
    loaded: &LoadedTournament,
    split: EvaluationSplit,
    records: &[RunRecord],
) -> TournamentSummary {
    let mut grouped: BTreeMap<(&str, u32), Vec<&RunRecord>> = BTreeMap::new();
    for record in records {
        grouped
            .entry((&record.candidate_id, record.context_tokens))
            .or_default()
            .push(record);
    }
    let mut groups = Vec::new();
    for ((candidate_id, context_tokens), all) in grouped {
        let quality: Vec<_> = all
            .iter()
            .copied()
            .filter(|record| matches!(record.phase, RunPhase::Quality))
            .collect();
        let thermal: Vec<_> = all
            .iter()
            .copied()
            .filter(|record| matches!(record.phase, RunPhase::Thermal))
            .collect();
        let number = optional_mean(
            quality
                .iter()
                .filter_map(|record| record.score.number_accuracy),
        );
        let negation = optional_mean(
            quality
                .iter()
                .filter_map(|record| record.score.negation_accuracy),
        );
        let completion_rate = mean(
            quality
                .iter()
                .map(|record| f64::from(record.score.completed)),
        );
        let status_accuracy = mean(
            quality
                .iter()
                .map(|record| f64::from(record.score.status_correct)),
        );
        let retrieval_recall = optional_mean(
            quality
                .iter()
                .filter_map(|record| record.score.retrieval_recall),
        );
        let retrieval_precision = optional_mean(
            quality
                .iter()
                .filter_map(|record| record.score.retrieval_precision),
        );
        let citation_support = mean(quality.iter().map(|record| record.score.citation_support));
        let citation_precision = mean(quality.iter().map(|record| record.score.citation_precision));
        let citation_recall = mean(quality.iter().map(|record| record.score.citation_recall));
        let assertion_accuracy = mean(quality.iter().map(|record| record.score.assertion_accuracy));
        let passes_quality_gates = completion_rate >= loaded.manifest.gates.minimum_completion_rate
            && status_accuracy >= loaded.manifest.gates.minimum_status_accuracy
            && retrieval_recall
                .is_some_and(|value| value >= loaded.manifest.gates.minimum_retrieval_recall)
            && citation_support >= loaded.manifest.gates.minimum_citation_support
            && citation_precision >= loaded.manifest.gates.minimum_citation_precision
            && citation_recall >= loaded.manifest.gates.minimum_citation_recall
            && number.is_some_and(|value| value >= loaded.manifest.gates.minimum_number_accuracy)
            && negation
                .is_some_and(|value| value >= loaded.manifest.gates.minimum_negation_accuracy);
        let prefill: Vec<f64> = quality
            .iter()
            .filter_map(|record| record.metrics?.inference.prefill_micros)
            .map(micros_to_millis)
            .collect();
        let prefill_rate: Vec<f64> = quality
            .iter()
            .filter_map(|record| prefill_tokens_per_second(record.metrics.as_ref()?))
            .collect();
        let ttft: Vec<f64> = quality
            .iter()
            .filter_map(|record| record.metrics?.daemon_ttft_micros)
            .map(micros_to_millis)
            .collect();
        let decode: Vec<f64> = quality
            .iter()
            .filter_map(|record| record.metrics?.inference.decode_tokens_per_second())
            .collect();
        let resident_memory_max_bytes = all
            .iter()
            .filter_map(|record| record.metrics?.inference.resident_memory_bytes)
            .max();
        let model_load: Vec<f64> = all
            .iter()
            .copied()
            .filter(|record| matches!(record.phase, RunPhase::Cold))
            .filter_map(|record| record.metrics?.inference.model_load_micros)
            .map(micros_to_millis)
            .collect();
        groups.push(GroupSummary {
            candidate_id: candidate_id.to_owned(),
            context_tokens,
            quality_cases: quality.len(),
            completion_rate,
            status_accuracy,
            retrieval_recall,
            retrieval_precision,
            citation_support,
            citation_precision,
            citation_recall,
            assertion_accuracy,
            number_accuracy: number,
            negation_accuracy: negation,
            mean_quality_score: mean(quality.iter().map(|record| record.score.quality_score)),
            quality_score_ci95: clustered_bootstrap_ci(
                &quality,
                |record| record.score.quality_score,
                0x51a7_2026,
            ),
            status_accuracy_ci95: clustered_bootstrap_ci(
                &quality,
                |record| f64::from(record.score.status_correct),
                0x57a7_2026,
            ),
            p50_model_load_ms: percentile(&model_load, 0.50),
            p95_model_load_ms: percentile(&model_load, 0.95),
            p50_prefill_ms: percentile(&prefill, 0.50),
            p95_prefill_ms: percentile(&prefill, 0.95),
            p50_prefill_tokens_per_second: percentile(&prefill_rate, 0.50),
            p50_ttft_ms: percentile(&ttft, 0.50),
            p95_ttft_ms: percentile(&ttft, 0.95),
            p50_decode_tokens_per_second: percentile(&decode, 0.50),
            resident_memory_max_bytes,
            thermal_decode_degradation: thermal_degradation(&thermal, |record| {
                record.metrics?.inference.decode_tokens_per_second()
            }),
            thermal_prefill_degradation: thermal_degradation(&thermal, |record| {
                prefill_tokens_per_second(record.metrics.as_ref()?)
            }),
            passes_quality_gates,
        });
    }
    TournamentSummary {
        tournament_id: loaded.manifest.tournament_id.clone(),
        evaluation_tier: loaded.manifest.evaluation_tier,
        manifest_sha256: loaded.manifest_sha256.clone(),
        suite_sha256: loaded.suite.sha256.clone(),
        split,
        groups,
    }
}

fn thermal_degradation(
    records: &[&RunRecord],
    metric: impl Fn(&RunRecord) -> Option<f64>,
) -> Option<f64> {
    if records.len() < 6 {
        return None;
    }
    let window = records.len() / 3;
    let first = optional_mean(records[..window].iter().filter_map(|record| metric(record)))?;
    let last = optional_mean(
        records[records.len() - window..]
            .iter()
            .filter_map(|record| metric(record)),
    )?;
    (first > 0.0).then_some((first - last) / first)
}

fn prefill_tokens_per_second(metrics: &JobMetrics) -> Option<f64> {
    let tokens = u32::try_from(metrics.inference.prompt_tokens?).ok()?;
    let micros = u32::try_from(metrics.inference.prefill_micros?).ok()?;
    if micros == 0 {
        return None;
    }
    Some(f64::from(tokens) * 1_000_000.0 / f64::from(micros))
}

fn clustered_bootstrap_ci(
    records: &[&RunRecord],
    metric: impl Fn(&RunRecord) -> f64,
    seed: u64,
) -> Option<[f64; 2]> {
    let mut by_case: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    for record in records {
        by_case
            .entry(&record.case_id)
            .or_default()
            .push(metric(record));
    }
    let clusters: Vec<f64> = by_case
        .values()
        .map(|values| mean(values.iter().copied()))
        .collect();
    if clusters.len() < 2 {
        return None;
    }
    let mut state = seed;
    let mut samples = Vec::with_capacity(2_000);
    for _ in 0..2_000 {
        let mut sum = 0.0;
        for _ in 0..clusters.len() {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let index = usize::try_from(state % u64::try_from(clusters.len()).ok()?).ok()?;
            sum += clusters[index];
        }
        #[allow(clippy::cast_precision_loss)]
        let sample = sum / clusters.len() as f64;
        samples.push(sample);
    }
    Some([percentile(&samples, 0.025)?, percentile(&samples, 0.975)?])
}

fn deterministic_order<'a>(
    cases: &'a [&QualityCase],
    seed: u64,
    repetition: usize,
) -> Vec<&'a QualityCase> {
    let mut ordered = cases.to_vec();
    ordered.sort_by_key(|case| {
        let value = format!("{seed}:{repetition}:{}", case.id);
        Sha256::digest(value.as_bytes()).to_vec()
    });
    ordered
}

fn deterministic_matrix_order<'a>(
    candidates: &'a [Candidate],
    contexts: &[u32],
    seed: u64,
) -> Vec<(&'a Candidate, u32)> {
    let mut cells: Vec<_> = candidates
        .iter()
        .flat_map(|candidate| {
            contexts
                .iter()
                .copied()
                .map(move |context| (candidate, context))
        })
        .collect();
    cells.sort_by_key(|(candidate, context)| {
        let value = format!("{seed}:{}:{context}", candidate.id);
        Sha256::digest(value.as_bytes()).to_vec()
    });
    cells
}

fn host_manifest() -> HostManifest {
    let (profile_model, profile_chip, profile_memory) = hardware_profile();
    HostManifest {
        captured_unix_seconds: unix_seconds(),
        os_version: command_output("sw_vers", &["-productVersion"]),
        kernel: command_output("uname", &["-a"]),
        hardware_model: command_output("sysctl", &["-n", "hw.model"]).or(profile_model),
        chip: command_output("sysctl", &["-n", "machdep.cpu.brand_string"]).or(profile_chip),
        memory_bytes: command_output("sysctl", &["-n", "hw.memsize"])
            .and_then(|value| value.parse().ok())
            .or(profile_memory),
        rustc: command_output("rustc", &["-Vv"]),
        git_commit: command_output("git", &["rev-parse", "HEAD"]),
        git_dirty: command_status("git", &["diff", "--quiet"]).map(|clean| !clean),
        low_power_mode: command_output("pmset", &["-g", "custom"]),
        thermal_state: command_output("pmset", &["-g", "therm"])
            .filter(|value| !value.contains("Error:")),
    }
}

fn hardware_profile() -> (Option<String>, Option<String>, Option<u64>) {
    let output = Command::new("system_profiler")
        .args(["SPHardwareDataType", "-json"])
        .output()
        .ok();
    let value: serde_json::Value = output
        .filter(|output| output.status.success())
        .and_then(|output| serde_json::from_slice(&output.stdout).ok())
        .unwrap_or_default();
    let hardware = value
        .get("SPHardwareDataType")
        .and_then(serde_json::Value::as_array)
        .and_then(|entries| entries.first());
    let model = hardware
        .and_then(|entry| entry.get("machine_model"))
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned);
    let chip = hardware
        .and_then(|entry| entry.get("chip_type"))
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned);
    let memory = hardware
        .and_then(|entry| entry.get("physical_memory"))
        .and_then(serde_json::Value::as_str)
        .and_then(parse_memory_bytes);
    (model, chip, memory)
}

fn parse_memory_bytes(value: &str) -> Option<u64> {
    let mut parts = value.split_whitespace();
    let amount = parts.next()?.parse::<u64>().ok()?;
    match parts.next()?.to_ascii_lowercase().as_str() {
        "gb" => amount.checked_mul(1024_u64.pow(3)),
        "mb" => amount.checked_mul(1024_u64.pow(2)),
        _ => None,
    }
}

fn command_output(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn command_status(program: &str, args: &[&str]) -> Option<bool> {
    Command::new(program)
        .args(args)
        .status()
        .ok()
        .map(|status| status.success())
}

fn verify_artifact(root: &Path, path: &Path, expected: &str, name: &str) -> Result<()> {
    let path = resolve(root, path);
    let bytes = fs::read(&path).with_context(|| format!("reading {name} at {}", path.display()))?;
    let actual = digest(&bytes);
    anyhow::ensure!(
        actual == strip_sha256_prefix(expected),
        "{name} digest mismatch: expected {expected}, found {actual}"
    );
    Ok(())
}

fn remove_benchmark_state(socket: &Path, state: &Path) -> Result<()> {
    for path in [
        socket.to_path_buf(),
        state.to_path_buf(),
        state.with_extension("sqlite3-shm"),
        state.with_extension("sqlite3-wal"),
    ] {
        match fs::remove_file(&path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(error)
                    .with_context(|| format!("removing stale benchmark file {}", path.display()));
            }
        }
    }
    Ok(())
}

fn cooldown(seconds: u64, smoke: bool) {
    if !smoke && seconds > 0 {
        thread::sleep(Duration::from_secs(seconds));
    }
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut writer = BufWriter::new(File::create(path)?);
    serde_json::to_writer_pretty(&mut writer, value)?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}

fn write_json_line(writer: &mut BufWriter<File>, value: &impl Serialize) -> Result<()> {
    serde_json::to_writer(&mut *writer, value)?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}

fn resolve(root: &Path, path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        root.join(path)
    }
}

fn validate_fraction(value: f64, name: &str) -> Result<()> {
    anyhow::ensure!(
        (0.0..=1.0).contains(&value),
        "{name} must be between zero and one"
    );
    Ok(())
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
fn percentile(values: &[f64], quantile: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let last = sorted.len() - 1;
    let index = ((last as f64) * quantile).ceil() as usize;
    sorted.get(index).copied()
}

#[allow(clippy::cast_precision_loss)]
fn mean(values: impl Iterator<Item = f64>) -> f64 {
    let values: Vec<f64> = values.collect();
    if values.is_empty() {
        return 0.0;
    }
    values.iter().sum::<f64>() / values.len() as f64
}

fn optional_mean(values: impl Iterator<Item = f64>) -> Option<f64> {
    let values: Vec<f64> = values.collect();
    (!values.is_empty()).then(|| mean(values.into_iter()))
}

#[allow(clippy::cast_precision_loss)]
fn micros_to_millis(value: u64) -> f64 {
    value as f64 / 1_000.0
}

fn duration_micros(value: Duration) -> u64 {
    u64::try_from(value.as_micros()).unwrap_or(u64::MAX)
}

fn unix_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| {
            u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
        })
}

fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn strip_sha256_prefix(value: &str) -> &str {
    value.strip_prefix("sha256:").unwrap_or(value)
}

#[cfg(test)]
mod tests {
    use super::{TournamentManifest, parse_memory_bytes, percentile};

    #[test]
    fn committed_tournament_template_matches_the_strict_schema() {
        let template = include_str!("../../../benchmarks/tournament/qwen3-4b-8b.template.json");
        let manifest: TournamentManifest = serde_json::from_str(template).expect("valid template");
        assert_eq!(manifest.candidates.len(), 6);
        assert_eq!(manifest.contexts, [4096, 8192, 16_384]);
    }

    #[test]
    fn hardware_memory_is_recorded_without_serial_identifiers() {
        assert_eq!(parse_memory_bytes("24 GB"), Some(24 * 1024_u64.pow(3)));
        assert_eq!(parse_memory_bytes("512 MB"), Some(512 * 1024_u64.pow(2)));
        assert_eq!(parse_memory_bytes("unknown"), None);
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn percentile_is_bounded_for_small_samples() {
        assert_eq!(percentile(&[], 0.95), None);
        assert_eq!(percentile(&[4.0], 0.95), Some(4.0));
        assert_eq!(percentile(&[1.0, 2.0, 3.0, 4.0], 0.50), Some(3.0));
        assert_eq!(percentile(&[1.0, 2.0, 3.0, 4.0], 0.95), Some(4.0));
    }
}
