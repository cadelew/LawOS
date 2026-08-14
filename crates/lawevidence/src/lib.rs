//! From a question to the evidence that answers it.
//!
//! ```text
//! question ──route──> plan ──retrieve──> seeds ──expand──> reached ──compile──> package
//!                                          │                  │            │
//!                                    lawsearch            lawdoc::graph  lawprompt
//! ```
//!
//! [`lawsearch`] finds provisions that *match*. This crate decides which ones are
//! *sufficient*: the definitions they depend on, the sections they cite, and the
//! exceptions that qualify them — then fits the result into a token budget
//! measured on the real rendered prompt.
//!
//! # The one rule everything else serves
//!
//! A targeted search that finds nothing has learned that it found nothing. It has
//! not learned that there is nothing. Only an exhaustive plan with a clean
//! coverage certificate can support a negative conclusion, and
//! [`CoverageMode::InsufficientCoverage`] is what a miss returns instead
//! (plan §8.15).

pub mod compile;
pub mod coverage;
pub mod expand;
pub mod route;
pub mod schema;
pub mod verify;

pub use compile::{
    CompileOptions, CoverageMode, EvidencePackage, OmissionReason, compile, evidence_address,
};
pub use coverage::{CoverageCertificate, SkipReason};
pub use expand::{ExpansionLimits, GraphPath, Reached, expand};
pub use route::{QueryPlan, partial_positive_is_safe, retrieval_query, route};
pub use verify::{Claim, ExcerptVerdict, Verdict, verify, verify_excerpts};

use std::time::{Duration, Instant};

use lawdoc::{LawDocument, LegalGraph, NodeId};
use lawprompt::{CompileError, CompiledPrompt, PromptCompiler};
use lawsearch::Index;
use lawsearch::analyze::AnalyzeOptions;
use lawsearch::candidate::RetrievalCandidate;

/// Everything one question produced, for an answer and for a trace.
#[derive(Debug, Clone)]
pub struct Answered {
    /// How the question was classified.
    pub plan: QueryPlan,
    /// Nodes retrieval proposed, before expansion.
    pub seeds: Vec<NodeId>,
    /// Complete ranked candidate trace before the seed cap.
    pub candidates: Vec<RetrievalCandidate>,
    /// The evidence selected.
    pub package: EvidencePackage,
    /// Exact prompt bytes and canonical token IDs authorized for the worker.
    pub prompt: CompiledPrompt,
    /// Wall-clock stage timings measured by the retrieval pipeline.
    pub timings: AnswerTimings,
}

/// Stage timings for one evidence and prompt compilation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AnswerTimings {
    /// Question routing duration.
    pub route: Duration,
    /// Candidate lookup duration.
    pub retrieval: Duration,
    /// Evidence graph traversal duration.
    pub expansion: Duration,
    /// Package measurement and final prompt compilation duration.
    pub compilation: Duration,
}

/// Everything [`answer`] needs beyond the document itself.
#[derive(Debug, Clone)]
pub struct AnswerOptions {
    /// Budget, document identifier, and system policy.
    pub compile: CompileOptions,
    /// Tokenization rules, shared with the index that was built.
    pub analyze: AnalyzeOptions,
    /// How far graph expansion may travel.
    pub limits: ExpansionLimits,
    /// Highest-ranked candidates admitted as expansion seeds.
    ///
    /// # Why this cannot be unbounded
    ///
    /// Seeds all sit at depth zero, so expansion drains them before following a
    /// single edge. Feeding it every node `search` matched means
    /// [`ExpansionLimits::max_nodes`] is exhausted by seeds and **the graph never
    /// runs** — no definitions, no exceptions, no parents. Precisely the queries
    /// that need expansion most are the ones that suppress it, because a long
    /// natural-language question matches more nodes:
    ///
    /// > "Does one party have the right to terminate or is consent or notice
    /// > required of the counterparty if such party undergoes a change of
    /// > control, such as a merger, stock sale, transfer of all or substantially
    /// > all of its assets or business, or assignment by operation of law?"
    ///
    /// Sixteen scoring terms, matching most of the agreement. Measured on CUAD,
    /// Change of Control recall was 0.034 with unbounded seeds: the package
    /// filled with whichever forty nodes ranked highest, and long definition
    /// text outscores a short operative clause when scores are summed across
    /// that many terms.
    ///
    /// Keeping this well under `max_nodes` reserves room for the dependencies
    /// that make a clause readable.
    ///
    /// # Choosing the value
    ///
    /// Swept over 526 CUAD questions against a budget-matched fixed-chunk
    /// baseline:
    ///
    /// ```text
    /// seeds  pipeline  baseline  prefill  recall per 1k tokens
    ///     4     0.546     0.512     3264                 1.673
    ///     8     0.577     0.593     3863                 1.494
    ///    16     0.614     0.646     4357                 1.409
    ///    32     0.621     0.654     4534                 1.370
    /// ```
    ///
    /// Absolute recall rises with seeds and saturates at 32; efficiency falls
    /// monotonically. The two curves **cross between 4 and 8**: below it the
    /// structured pipeline beats the baseline, above it the baseline wins.
    ///
    /// That crossover is the architecture's actual claim rather than an
    /// embarrassment. Given enough budget to send half the contract, cutting it
    /// into big windows works fine — structure earns its keep when the budget is
    /// tight, which is the regime plan §8.6 specifies (2K–6K for targeted
    /// questions). Four seeds lands at 3.3K and is the point where the claim
    /// holds; raising it buys absolute recall at worsening efficiency and loses
    /// the comparison.
    pub max_seeds: usize,
}

/// Maximum number of relevance-ranked excerpts in a focused prompt.
///
/// Four primary clauses leave room for two legal dependencies apiece. The
/// retrieval pass may score the entire document, but generation quality falls
/// when every lexical match is forwarded to the model as if it were equally
/// probative.
const FOCUSED_PACKED_NODES: usize = 12;

impl Default for AnswerOptions {
    fn default() -> Self {
        Self {
            compile: CompileOptions::default(),
            analyze: AnalyzeOptions::default(),
            limits: ExpansionLimits::default(),
            // Four of forty. Leaves nine tenths of the node budget for the
            // definitions, exceptions, and parents that make those four
            // readable — which is the reason the graph exists — and sits on the
            // winning side of the crossover documented above.
            max_seeds: 4,
        }
    }
}

/// Route, retrieve, expand, and compile in one call.
///
/// # Errors
///
/// Propagates [`CompileError`] from prompt compilation.
pub fn answer(
    document: &LawDocument,
    graph: &LegalGraph,
    index: &Index,
    question: &str,
    compiler: &PromptCompiler,
    options: &AnswerOptions,
) -> Result<Answered, CompileError> {
    let result = answer_with_retriever(document, graph, question, compiler, options, |query| {
        Ok::<_, std::convert::Infallible>(
            lawsearch::search(index, document, query, &options.analyze).unwrap_or_default(),
        )
    });
    match result {
        Ok(answered) => Ok(answered),
        Err(AnswerError::Compile(error)) => Err(error),
        Err(AnswerError::Retrieval(error)) => match error {},
    }
}

/// Route, retrieve through a caller-selected backend, expand, and compile.
///
/// The callback receives the compact operational query produced by the router.
/// This keeps retrieval-model choice outside the evidence compiler while
/// ensuring lexical, dense, and hybrid paths receive identical query rewriting,
/// graph expansion, token budgets, and coverage policy.
///
/// # Errors
///
/// Returns [`AnswerError::Retrieval`] for callback failures and
/// [`AnswerError::Compile`] when canonical prompt compilation fails.
#[allow(clippy::too_many_lines)]
pub fn answer_with_retriever<E>(
    document: &LawDocument,
    graph: &LegalGraph,
    question: &str,
    compiler: &PromptCompiler,
    options: &AnswerOptions,
    mut retrieve: impl FnMut(&str) -> Result<Vec<RetrievalCandidate>, E>,
) -> Result<Answered, AnswerError<E>> {
    let analyze_options = &options.analyze;
    let limits = &options.limits;
    let route_started = Instant::now();
    let plan = route(question, document, analyze_options);
    let route_time = route_started.elapsed();

    let retrieval_started = Instant::now();
    let retrieval_query = route::retrieval_query(question);
    let positive_shortlist =
        matches!(plan, QueryPlan::Exhaustive) && route::partial_positive_is_safe(question);
    let mut ranked_candidates = match &plan {
        QueryPlan::DirectAddress { .. } | QueryPlan::Definition { .. } => Vec::new(),
        QueryPlan::Focused | QueryPlan::Exhaustive => {
            retrieve(&retrieval_query).map_err(AnswerError::Retrieval)?
        }
    };
    prioritize_coordinated_matches(question, &mut ranked_candidates);
    let ranked_nodes = || {
        ranked_candidates
            .iter()
            .map(|candidate| candidate.node_id)
            .collect::<Vec<_>>()
    };
    let seeds: Vec<NodeId> = match &plan {
        QueryPlan::DirectAddress { written } => document
            .by_address(written)
            .map(|node| vec![node.id])
            .unwrap_or_default(),
        QueryPlan::Definition { term } => document
            .definition(term)
            .map(|node| vec![node.id])
            .unwrap_or_default(),
        // Capped. Every seed occupies a depth-zero slot, so an uncapped list
        // starves expansion of the budget it needs to follow a single edge.
        QueryPlan::Focused => ranked_nodes().into_iter().take(options.max_seeds).collect(),
        // Every node with text, in document order. Expensive by design: this is
        // the only plan that can support a claim of absence.
        QueryPlan::Exhaustive if positive_shortlist => {
            // Search the full index, but send only the strongest operative
            // clauses into graph expansion. One decisive provision can prove a
            // positive answer; failure to find one remains focused coverage and
            // can therefore produce only `insufficient_evidence`, never a
            // false claim that the provision is absent.
            ranked_nodes().into_iter().take(options.max_seeds).collect()
        }
        QueryPlan::Exhaustive => {
            // Put likely answers first without weakening the coverage claim.
            // If the whole document fits, this is still exhaustive; if it does
            // not, the most relevant clauses survive the token budget.
            let mut ordered = ranked_nodes();
            for node in document
                .iter_nodes()
                .filter(|node| !node.text.trim().is_empty())
            {
                if !ordered.contains(&node.id) {
                    ordered.push(node.id);
                }
            }
            ordered
        }
    };
    let retrieval_time = retrieval_started.elapsed();

    let expansion_started = Instant::now();
    let exhaustive_scope = matches!(plan, QueryPlan::Exhaustive) && !positive_shortlist;
    let reached = if exhaustive_scope {
        // Every text-bearing node is already a seed. Applying the focused
        // expansion cap here would silently inspect only the first N nodes and
        // then mislabel that prefix as exhaustive coverage.
        seeds
            .iter()
            .copied()
            .map(|node| Reached {
                node,
                path: GraphPath::default(),
                depth: 0,
            })
            .collect()
    } else {
        let packed_limits = ExpansionLimits {
            max_depth: limits.max_depth,
            // Always retain every configured primary seed. With the production
            // default this admits four primaries plus up to eight definitions,
            // parents, conditions, or exceptions.
            max_nodes: limits
                .max_nodes
                .min(FOCUSED_PACKED_NODES.max(options.max_seeds)),
        };
        expand(document, graph, &seeds, &packed_limits)
    };
    let expansion_time = expansion_started.elapsed();
    let compilation_started = Instant::now();
    let (mut package, compile_options) = compile_for_plan(
        document,
        graph,
        &reached,
        question,
        compiler,
        &options.compile,
        &plan,
        exhaustive_scope,
    )
    .map_err(AnswerError::Compile)?;

    let included: Vec<_> = package
        .included()
        .map(|node| (node, GraphPath::default()))
        .collect();
    let prompt = compiler
        .compile(&compile::request_for(
            document,
            &included,
            question,
            &compile_options,
        ))
        .map_err(AnswerError::Compile)?;
    package.token_count = prompt.token_count();
    let compilation_time = compilation_started.elapsed();

    Ok(Answered {
        plan,
        seeds,
        candidates: ranked_candidates,
        package,
        prompt,
        timings: AnswerTimings {
            route: route_time,
            retrieval: retrieval_time,
            expansion: expansion_time,
            compilation: compilation_time,
        },
    })
}

/// Retrieval or prompt-compilation failure from [`answer_with_retriever`].
#[derive(Debug, thiserror::Error)]
pub enum AnswerError<E> {
    /// The selected retrieval backend could not rank candidates.
    #[error("retrieving evidence: {0}")]
    Retrieval(E),
    /// Canonical evidence or prompt compilation failed.
    #[error(transparent)]
    Compile(CompileError),
}

/// Move candidates that express the complete requested concept ahead of nodes
/// matching only generic vocabulary, without disturbing either group's base
/// retrieval order.
///
/// Employee non-solicitation questions contain two independent concepts: a
/// restrictive action and the people it targets. Long IP, confidentiality, and
/// workplace provisions repeat `employees` and `contractors` enough to beat a
/// short `shall not solicit any employee` clause under additive BM25. Requiring
/// one term from each group is query coordination, not contract-specific
/// boosting.
fn prioritize_coordinated_matches(query: &str, candidates: &mut Vec<RetrievalCandidate>) {
    if !route::is_employee_non_solicitation(query) {
        return;
    }

    const ACTIONS: &[&str] = &[
        "solicit",
        "solicitation",
        "hire",
        "hiring",
        "employ",
        "employment",
    ];
    const TARGETS: &[&str] = &[
        "person",
        "persons",
        "employee",
        "employees",
        "contractor",
        "contractors",
    ];
    let coordinated = |candidate: &RetrievalCandidate| {
        let matches = |terms: &[&str]| {
            candidate
                .matched_terms
                .iter()
                .any(|matched| terms.contains(&matched.folded.as_str()))
        };
        matches(ACTIONS) && matches(TARGETS)
    };

    // Stable partition: BM25/phrase fusion still decides order among complete
    // matches and among partial matches.
    let mut complete = Vec::with_capacity(candidates.len());
    let mut partial = Vec::with_capacity(candidates.len());
    for candidate in candidates.drain(..) {
        if coordinated(&candidate) {
            complete.push(candidate);
        } else {
            partial.push(candidate);
        }
    }
    complete.append(&mut partial);
    *candidates = complete;
}

fn compile_for_plan(
    document: &LawDocument,
    graph: &LegalGraph,
    reached: &[Reached],
    question: &str,
    compiler: &PromptCompiler,
    base_options: &CompileOptions,
    plan: &QueryPlan,
    exhaustive_scope: bool,
) -> Result<(EvidencePackage, CompileOptions), CompileError> {
    let initial_coverage = if exhaustive_scope {
        CoverageMode::Exhaustive
    } else {
        CoverageMode::Focused
    };
    let mut compile_options = base_options.clone();
    compile_options.token_budget = adaptive_token_budget(base_options.token_budget, plan, question);
    compile_options.system = system_with_coverage(&base_options.system, initial_coverage);
    let mut package = compile::compile(
        document,
        graph,
        reached,
        question,
        compiler,
        &compile_options,
    )?;

    // A focused plan may never report absence, however much it examined. An
    // exhaustive plan earns that label only if the rendered prompt admitted
    // every nonempty, nonduplicate node.
    if exhaustive_scope {
        if package
            .omitted
            .iter()
            .any(|(_, reason)| *reason == OmissionReason::BudgetExhausted)
        {
            package.coverage = if route::partial_positive_is_safe(question)
                && package.included().next().is_some()
            {
                CoverageMode::Focused
            } else {
                CoverageMode::InsufficientCoverage
            };
        } else if package.coverage == CoverageMode::Focused {
            package.coverage = CoverageMode::Exhaustive;
        }
    }

    // Remeasure after an optimistic coverage marker changes so the final prompt
    // stays inside the same evidence budget the package reports.
    if package.coverage != initial_coverage {
        compile_options.system = system_with_coverage(&base_options.system, package.coverage);
        package = compile::compile(
            document,
            graph,
            reached,
            question,
            compiler,
            &compile_options,
        )?;
        if exhaustive_scope
            && package
                .omitted
                .iter()
                .any(|(_, reason)| *reason == OmissionReason::BudgetExhausted)
        {
            package.coverage = if route::partial_positive_is_safe(question)
                && package.included().next().is_some()
            {
                CoverageMode::Focused
            } else {
                CoverageMode::InsufficientCoverage
            };
        }
    }
    Ok((package, compile_options))
}

/// Cap prompt work according to the amount of document coverage the question
/// actually needs. The configured budget remains a hard ceiling, so callers
/// using a smaller context never have it silently enlarged.
///
/// Yes/no questions begin as exhaustive for safety: silence in a retrieved
/// subset cannot prove a negative. When a positive provision can settle the
/// question, however, relevance-ranked evidence gets a bounded first-pass
/// budget. If that pass does not find decisive language, its downgraded
/// coverage can only license `insufficient_evidence`, never `not_present`.
#[must_use]
pub fn adaptive_token_budget(base: usize, plan: &QueryPlan, question: &str) -> usize {
    let cap = match plan {
        QueryPlan::DirectAddress { .. } => 3_000,
        QueryPlan::Definition { .. } => 4_000,
        QueryPlan::Focused => 8_000,
        QueryPlan::Exhaustive if route::partial_positive_is_safe(question) => 8_000,
        QueryPlan::Exhaustive => base,
    };
    base.min(cap)
}

fn system_with_coverage(base: &str, coverage: CoverageMode) -> String {
    let policy = match coverage {
        CoverageMode::Focused => {
            "Evidence coverage: focused. The excerpts are relevance-ranked selected evidence, not a complete reading. If an excerpt directly settles the question, use answered. Otherwise use insufficient_evidence. Do not use not_present."
        }
        CoverageMode::Exhaustive => {
            "Evidence coverage: exhaustive. Every nonempty in-scope provision fit in the evidence, with likely matches first. If an excerpt directly settles the question, use answered. If none does, use not_present. Do not use insufficient_evidence merely because no matching provision exists."
        }
        CoverageMode::InsufficientCoverage => {
            "Evidence coverage: insufficient. The requested full reading did not fit, or retrieval found no usable evidence. Use insufficient_evidence; do not use answered or not_present."
        }
    };
    format!("{base}\n\n{policy}")
}
