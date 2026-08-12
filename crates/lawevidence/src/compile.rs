//! Turning reached nodes into the smallest self-contained evidence package.
//!
//! # The budget is measured on the rendered prompt
//!
//! Not on the raw text, and not on a character estimate. Unit 3's escaping
//! expands untrusted text — a document containing a literal `<|im_end|>` grows
//! when it is made safe to put in a prompt — so a package that fits before
//! rendering can overflow after. The only number that governs anything is
//! [`lawprompt::CompiledPrompt::token_count`], so that is what is measured, by
//! actually compiling.
//!
//! # Deduplication is exact
//!
//! Near-duplicate provisions are a documented hazard (plan §16.5): two clauses
//! differing by one word, where the word is `not`. Any similarity threshold
//! loose enough to be useful is loose enough to merge those two, and the merge
//! is invisible afterwards. So identical text is collapsed and everything else
//! is kept, even at the cost of tokens.

use lawdoc::{DocumentNode, EdgeKind, LawDocument, LegalGraph, NodeId};
use lawprompt::{CompileError, EvidenceFrame, PromptCompiler, PromptRequest, Trusted, Untrusted};

use crate::expand::{GraphPath, Reached};

/// What a package is allowed to claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoverageMode {
    /// Targeted retrieval. May show that something exists; may never show that
    /// nothing does.
    Focused,
    /// Every in-scope node was examined. Can support a negative conclusion, if
    /// its certificate is clean.
    Exhaustive,
    /// Retrieval found nothing usable. Not the same as "there is nothing".
    InsufficientCoverage,
}

/// Why a candidate did not make it into the package.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OmissionReason {
    /// The token budget was exhausted before this node.
    BudgetExhausted,
    /// Its text is byte-identical to a node already included.
    Duplicate,
    /// It carries no text.
    Empty,
}

/// Address a prompt excerpt with a legal section when one exists, otherwise
/// with its stable node id. Root and unstructured evidence has no legal address,
/// but the structured-answer schema still requires a nonempty citation target.
#[must_use]
pub fn evidence_address(node: &DocumentNode) -> String {
    let address = node.address.to_string();
    if address.is_empty() {
        node.id.to_string()
    } else {
        address
    }
}

/// The evidence selected for one question.
#[derive(Debug, Clone)]
pub struct EvidencePackage {
    /// Nodes retrieval matched directly, in document order.
    pub primary: Vec<NodeId>,
    /// Nodes pulled in by graph expansion, with how they were reached.
    pub dependencies: Vec<(NodeId, GraphPath)>,
    /// Candidates left out, and why.
    pub omitted: Vec<(NodeId, OmissionReason)>,
    /// Tokens in the compiled prompt, including system text and question.
    pub token_count: usize,
    /// What this package licenses the answer to say.
    pub coverage: CoverageMode,
    /// Included nodes whose qualifying provision could not be fitted.
    ///
    /// Non-empty means the package is not safe to answer from: a rule is present
    /// without its exception.
    pub unqualified: Vec<NodeId>,
}

impl EvidencePackage {
    /// Every included node, primaries first, in selection order.
    pub fn included(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.primary
            .iter()
            .copied()
            .chain(self.dependencies.iter().map(|(node, _)| *node))
    }

    /// Whether an answer built from this package needs a human first.
    #[must_use]
    pub fn requires_review(&self) -> bool {
        !self.unqualified.is_empty() || self.coverage == CoverageMode::InsufficientCoverage
    }
}

/// Knobs for [`compile`].
#[derive(Debug, Clone)]
pub struct CompileOptions {
    /// Maximum tokens in the finished prompt.
    pub token_budget: usize,
    /// Opaque identifier for the document, used in evidence headers.
    pub document_id: String,
    /// System policy text.
    pub system: String,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            // Plan §8.6: targeted active context is ordinarily 2K–6K tokens.
            token_budget: 6000,
            document_id: "document".to_string(),
            system: "Answer only from the evidence provided. Cite the section of \
                     every statement. If the evidence does not settle the question, \
                     say so."
                .to_string(),
        }
    }
}

/// Assemble a package, adding nodes until the rendered prompt fills the budget.
///
/// # Errors
///
/// Propagates [`CompileError`] from prompt compilation, which refuses rather than
/// degrades when untrusted text lands a control token where the renderer does not
/// own one.
pub fn compile(
    document: &LawDocument,
    graph: &LegalGraph,
    reached: &[Reached],
    question: &str,
    compiler: &PromptCompiler,
    options: &CompileOptions,
) -> Result<EvidencePackage, CompileError> {
    let mut primary = Vec::new();
    let mut dependencies = Vec::new();
    let mut omitted = Vec::new();
    let mut accepted: Vec<(NodeId, GraphPath)> = Vec::new();
    let mut seen_text: Vec<String> = Vec::new();
    let mut token_count = measure(document, &[], question, compiler, options)?;

    for entry in reached {
        let Some(node) = document.node(entry.node) else {
            continue;
        };
        if node.text.trim().is_empty() {
            omitted.push((entry.node, OmissionReason::Empty));
            continue;
        }

        // Exact match only. See the module docs: a threshold able to catch
        // rewordings also merges `shall` with `shall not`.
        let normalized = node.text.split_whitespace().collect::<Vec<_>>().join(" ");
        if seen_text.contains(&normalized) {
            omitted.push((entry.node, OmissionReason::Duplicate));
            continue;
        }

        let mut trial: Vec<(NodeId, GraphPath)> = accepted.clone();
        trial.push((entry.node, entry.path.clone()));
        let measured = measure(document, &trial, question, compiler, options)?;
        if measured > options.token_budget {
            omitted.push((entry.node, OmissionReason::BudgetExhausted));
            continue;
        }

        token_count = measured;
        seen_text.push(normalized);
        accepted.push((entry.node, entry.path.clone()));
        if entry.path.is_seed() {
            primary.push(entry.node);
        } else {
            dependencies.push((entry.node, entry.path.clone()));
        }
    }

    let included: Vec<NodeId> = accepted.iter().map(|(node, _)| *node).collect();
    let unqualified = unqualified_rules(graph, &included);

    let coverage = if included.is_empty() {
        CoverageMode::InsufficientCoverage
    } else {
        CoverageMode::Focused
    };

    Ok(EvidencePackage {
        primary,
        dependencies,
        omitted,
        token_count,
        coverage,
        unqualified,
    })
}

/// Included nodes whose general rule or exception was left out.
///
/// Checked in both directions. An exception without its rule states a carve-out
/// as if it were the rule; a rule without its exception states a prohibition that
/// the contract does not impose. Both read as confident and complete.
fn unqualified_rules(graph: &LegalGraph, included: &[NodeId]) -> Vec<NodeId> {
    let mut missing = Vec::new();

    for edge in graph.edges() {
        if !matches!(edge.kind, EdgeKind::ExceptionTo | EdgeKind::ConditionOf) {
            continue;
        }
        let Some(target) = edge.to.resolved() else {
            continue;
        };
        let exception_in = included.contains(&edge.from);
        let rule_in = included.contains(&target);

        if exception_in && !rule_in && !missing.contains(&edge.from) {
            missing.push(edge.from);
        }
        if rule_in && !exception_in && !missing.contains(&target) {
            missing.push(target);
        }
    }

    missing.sort_unstable();
    missing
}

/// Render a candidate package and count its tokens.
fn measure(
    document: &LawDocument,
    nodes: &[(NodeId, GraphPath)],
    question: &str,
    compiler: &PromptCompiler,
    options: &CompileOptions,
) -> Result<usize, CompileError> {
    let request = request_for(document, nodes, question, options);
    Ok(compiler.compile(&request)?.token_count())
}

/// Build the prompt request a package corresponds to.
///
/// Exposed within the crate so callers can send the exact request that was
/// measured, rather than rebuilding one and hoping it matches.
pub(crate) fn request_for(
    document: &LawDocument,
    nodes: &[(NodeId, GraphPath)],
    question: &str,
    options: &CompileOptions,
) -> PromptRequest {
    let evidence = nodes
        .iter()
        .filter_map(|(id, _)| {
            let node = document.node(*id)?;
            Some(EvidenceFrame {
                node_id: node.id.to_string(),
                document: options.document_id.clone(),
                section: evidence_address(node),
                // Pages arrive with a paginated extractor; a `.txt` source has
                // none, and `unknown` is the honest rendering.
                page: None,
                text: Untrusted::new(node.text.clone()),
            })
        })
        .collect();

    PromptRequest {
        system: Trusted::new(options.system.clone()),
        evidence,
        final_instruction: options
            .system
            .rfind("Evidence coverage:")
            .map(|start| {
                Trusted::new(format!(
                    "{} Apply this status rule before writing. Return only valid JSON. If answered, use the fewest shortest decisive verbatim citations: normally one and never more than two. Copy each section and quote exactly, and preserve material numbers and negation. If insufficient_evidence or not_present, answer must be null and citations must be [].",
                    &options.system[start..]
                ))
            }),
        question: Untrusted::new(question.to_string()),
    }
}
