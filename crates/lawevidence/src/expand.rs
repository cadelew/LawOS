//! Following the graph from a matched clause to everything that governs it.
//!
//! Retrieval answers "which provision is about this?". Expansion answers "what
//! else do I need in order to read it correctly?" — the definitions it uses, the
//! sections it cites, the parent whose scope it sits under, and above all the
//! exceptions that qualify it.
//!
//! # Termination is a correctness property, not a performance one
//!
//! Real agreements contain reference cycles: 8.1 refers to 8.2, which refers
//! back to 8.1. Definitions do it too — `Affiliate` is defined in terms of
//! `Control`, which is defined in terms of `Affiliate`. Expansion therefore
//! tracks visited nodes and bounds both depth and breadth, and the bound is
//! enforced rather than hoped for.

use std::collections::VecDeque;

use lawdoc::{EdgeKind, LawDocument, LegalGraph, NodeId};

/// How far expansion may go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpansionLimits {
    /// Maximum edges followed from any seed.
    pub max_depth: usize,
    /// Maximum nodes returned, seeds included.
    pub max_nodes: usize,
}

impl Default for ExpansionLimits {
    fn default() -> Self {
        // Two hops reaches a clause's definitions and the sections it cites, plus
        // one level beyond — `Affiliate` needs `Person`. Three reliably pulls in
        // most of a definitions article.
        Self {
            max_depth: 2,
            max_nodes: 40,
        }
    }
}

/// How one node was reached.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GraphPath {
    /// Edges followed, nearest the seed first.
    pub steps: Vec<(EdgeKind, NodeId)>,
}

impl GraphPath {
    /// Whether this node was a seed rather than an expansion.
    #[must_use]
    pub fn is_seed(&self) -> bool {
        self.steps.is_empty()
    }

    /// The relationship that pulled this node in, if any.
    #[must_use]
    pub fn reason(&self) -> Option<EdgeKind> {
        self.steps.last().map(|&(kind, _)| kind)
    }
}

/// A node reached by expansion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reached {
    /// The node.
    pub node: NodeId,
    /// How it was reached. Empty for seeds.
    pub path: GraphPath,
    /// Edges followed to get here.
    pub depth: usize,
}

/// Edge kinds expansion follows, in the order it follows them.
///
/// Order is fixed because breadth-first traversal reaches equal-depth nodes in
/// edge order, and the token budget is spent in that order too. Whatever comes
/// first is what survives a tight budget, so this list is a priority ranking:
///
/// 1. [`EdgeKind::ExceptionTo`] and [`EdgeKind::ConditionOf`] — a rule delivered
///    without its exception is worse than no rule at all.
/// 2. [`EdgeKind::UsesDefinition`] — a clause whose terms are undefined is not
///    readable.
/// 3. [`EdgeKind::ChildOf`] — the parent supplies scope for a bare subsection.
/// 4. [`EdgeKind::References`] — cited sections, which usually modify.
const FOLLOWED: &[EdgeKind] = &[
    EdgeKind::ExceptionTo,
    EdgeKind::ConditionOf,
    EdgeKind::UsesDefinition,
    EdgeKind::ChildOf,
    EdgeKind::References,
];

/// Expand seeds into the provisions needed to read them.
///
/// Breadth-first, so shallower dependencies are kept when the budget binds.
/// Deterministic: seeds in the given order, then edges in [`FOLLOWED`] order,
/// then graph emission order within each kind.
#[must_use]
pub fn expand(
    document: &LawDocument,
    graph: &LegalGraph,
    seeds: &[NodeId],
    limits: &ExpansionLimits,
) -> Vec<Reached> {
    let inverse = InverseExceptions::of(graph);

    let mut out: Vec<Reached> = Vec::new();
    let mut visited: Vec<NodeId> = Vec::new();
    let mut queue: VecDeque<Reached> = VecDeque::new();

    for &seed in seeds {
        if document.node(seed).is_none() || visited.contains(&seed) {
            continue;
        }
        visited.push(seed);
        queue.push_back(Reached {
            node: seed,
            path: GraphPath::default(),
            depth: 0,
        });
    }

    while let Some(current) = queue.pop_front() {
        if out.len() >= limits.max_nodes {
            break;
        }
        let depth = current.depth;
        let node = current.node;
        let path = current.path.clone();
        out.push(current);

        if depth >= limits.max_depth {
            continue;
        }

        for &kind in FOLLOWED {
            for edge in graph.from(node).filter(|edge| edge.kind == kind) {
                let Some(target) = edge.to.resolved() else {
                    // Unresolved and ambiguous edges are not followed — there is
                    // nothing to follow to. They are counted in the coverage
                    // certificate instead, where they lower confidence rather
                    // than silently doing nothing.
                    continue;
                };
                push(
                    document,
                    &mut visited,
                    &mut queue,
                    target,
                    &path,
                    kind,
                    depth,
                );
            }
        }

        // A general rule must arrive with the exceptions that qualify it, not
        // only the reverse. Retrieval often matches the broad statement — it is
        // the one using the query's vocabulary — while the carve-out that
        // decides the answer sits in the next subsection and shares almost no
        // wording with it.
        for &source in inverse.qualifiers_of(node) {
            push(
                document,
                &mut visited,
                &mut queue,
                source,
                &path,
                EdgeKind::ExceptionTo,
                depth,
            );
        }
    }

    out
}

/// Queue a node if it is real and unvisited.
fn push(
    document: &LawDocument,
    visited: &mut Vec<NodeId>,
    queue: &mut VecDeque<Reached>,
    target: NodeId,
    path: &GraphPath,
    kind: EdgeKind,
    depth: usize,
) {
    if document.node(target).is_none() || visited.contains(&target) {
        return;
    }
    visited.push(target);
    let mut steps = path.steps.clone();
    steps.push((kind, target));
    queue.push_back(Reached {
        node: target,
        path: GraphPath { steps },
        depth: depth + 1,
    });
}

/// Which nodes qualify a given node, i.e. reversed exception and condition edges.
struct InverseExceptions {
    /// `(qualified node, qualifying node)`, in graph emission order.
    pairs: Vec<(NodeId, NodeId)>,
}

impl InverseExceptions {
    fn of(graph: &LegalGraph) -> Self {
        let pairs = graph
            .edges()
            .iter()
            .filter(|edge| matches!(edge.kind, EdgeKind::ExceptionTo | EdgeKind::ConditionOf))
            .filter_map(|edge| edge.to.resolved().map(|target| (target, edge.from)))
            .collect();
        Self { pairs }
    }

    fn qualifiers_of(&self, node: NodeId) -> Vec<&NodeId> {
        self.pairs
            .iter()
            .filter(|(qualified, _)| *qualified == node)
            .map(|(_, qualifier)| qualifier)
            .collect()
    }
}
