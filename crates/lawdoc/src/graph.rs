//! Typed edges between provisions.
//!
//! # Why a clause is not self-contained
//!
//! Retrieval finds the provision that matches a question. That provision is
//! rarely the whole answer: it uses terms defined elsewhere, it cites sections
//! that change its effect, and it may be the general rule to which the *next*
//! subsection is the exception. Handing a model the matched clause alone can
//! tell it the opposite of what the contract says.
//!
//! This module records those relationships so the context compiler can follow
//! them deterministically.
//!
//! # Three things an edge must be able to say
//!
//! Real agreements are not tidy, and a graph that can only express "this points
//! there" has to lie about the rest. [`Target`] carries all three cases:
//!
//! - **Resolved.** The reference names a provision this document contains.
//! - **Unresolved.** It names one that does not exist. Template drafting leaves
//!   these behind constantly — `as set forth in Section 15.3` in an agreement
//!   ending at 14. Dropping the edge would turn a hole in the evidence into
//!   silence.
//! - **Ambiguous.** The written form has two readings and the document contains
//!   both. Unit 5 established that `(i)` is genuinely the ninth letter *and* the
//!   first roman numeral; the tree can settle it from sibling context, but a
//!   citation sitting in body text has no siblings. Guessing is wrong half the
//!   time and silent every time.

use std::collections::HashMap;

use crate::address::LegalAddress;
use crate::ir::{LawDocument, NodeId, NodeType};

/// What one provision is to another.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum EdgeKind {
    /// Target is this node's parent.
    ChildOf,
    /// Target is one of this node's children.
    ParentOf,
    /// Target is the preceding sibling.
    Previous,
    /// Target is the following sibling.
    Next,
    /// This node defines a term.
    Defines,
    /// This node materially uses a term defined by the target.
    UsesDefinition,
    /// This node's text cites the target.
    References,
    /// This node qualifies or overrides the target.
    ExceptionTo,
    /// This node's effect is conditioned on the target.
    ConditionOf,
}

/// How an edge was derived.
///
/// Kept per edge so that a package assembled from confident structural edges can
/// be told apart from one resting on a text heuristic. Plan §8.11 requires this
/// even where extraction is deterministic today.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Extraction {
    /// Read off the tree. Certain.
    Structural,
    /// Matched a named textual rule.
    Rule(&'static str),
}

/// What an edge points at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Target {
    /// A provision in this document.
    Node(NodeId),
    /// A citation naming something this document does not contain.
    Unresolved(String),
    /// A citation whose written form matches more than one provision.
    Ambiguous(Vec<NodeId>),
}

impl Target {
    /// The node this points at, when exactly one does.
    #[must_use]
    pub fn resolved(&self) -> Option<NodeId> {
        match self {
            Self::Node(id) => Some(*id),
            Self::Unresolved(_) | Self::Ambiguous(_) => None,
        }
    }

    /// Whether following this edge requires a human.
    #[must_use]
    pub fn needs_review(&self) -> bool {
        matches!(self, Self::Unresolved(_) | Self::Ambiguous(_))
    }
}

/// One typed relationship.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Edge {
    /// The provision the relationship starts from.
    pub from: NodeId,
    /// What it points at.
    pub to: Target,
    /// What kind of relationship it is.
    pub kind: EdgeKind,
    /// How it was derived.
    pub how: Extraction,
}

/// Every typed relationship in one document.
#[derive(Debug, Clone)]
pub struct LegalGraph {
    edges: Vec<Edge>,
    by_source: HashMap<NodeId, Vec<usize>>,
}

impl LegalGraph {
    /// Derive every edge.
    ///
    /// Emission order is fixed — nodes in document order, and within a node by
    /// [`EdgeKind`] then by position in the text. Expansion follows edges in this
    /// order, so an unstable one would make evidence packages differ between runs
    /// on identical input.
    #[must_use]
    pub fn build(document: &LawDocument) -> Self {
        let definitions = DefinedTerms::collect(document);
        let mut edges = Vec::new();

        for node in document.iter_nodes() {
            structural_edges(document, node.id, &mut edges);

            if node.defined_term.is_some() {
                edges.push(Edge {
                    from: node.id,
                    to: Target::Node(node.id),
                    kind: EdgeKind::Defines,
                    how: Extraction::Structural,
                });
            }

            for (target, term) in definitions.used_in(&node.text) {
                if target == node.id {
                    continue;
                }
                edges.push(Edge {
                    from: node.id,
                    to: Target::Node(target),
                    kind: EdgeKind::UsesDefinition,
                    how: Extraction::Rule(term),
                });
            }

            for citation in citations(&node.text) {
                let target = resolve(document, &citation);
                if target.resolved() == Some(node.id) {
                    continue;
                }
                edges.push(Edge {
                    from: node.id,
                    to: target,
                    kind: EdgeKind::References,
                    how: Extraction::Rule("cross-reference"),
                });
            }

            qualifier_edges(document, node.id, &mut edges);
        }

        let mut by_source: HashMap<NodeId, Vec<usize>> = HashMap::new();
        for (index, edge) in edges.iter().enumerate() {
            by_source.entry(edge.from).or_default().push(index);
        }

        Self { edges, by_source }
    }

    /// Every edge, in build order.
    #[must_use]
    pub fn edges(&self) -> &[Edge] {
        &self.edges
    }

    /// Edges leaving one node, in build order.
    pub fn from(&self, node: NodeId) -> impl Iterator<Item = &Edge> {
        self.by_source
            .get(&node)
            .into_iter()
            .flatten()
            .filter_map(|&index| self.edges.get(index))
    }

    /// Edges that could not be followed, for a coverage certificate.
    pub fn unresolved(&self) -> impl Iterator<Item = &Edge> {
        self.edges.iter().filter(|edge| edge.to.needs_review())
    }
}

/// Parent, child, and sibling links.
fn structural_edges(document: &LawDocument, node: NodeId, edges: &mut Vec<Edge>) {
    let Some(entry) = document.node(node) else {
        return;
    };

    if let Some(parent) = entry.parent {
        edges.push(Edge {
            from: node,
            to: Target::Node(parent),
            kind: EdgeKind::ChildOf,
            how: Extraction::Structural,
        });

        if let Some(siblings) = document.node(parent).map(|p| &p.children) {
            let position = siblings.iter().position(|&id| id == node);
            if let Some(position) = position {
                if position > 0 {
                    edges.push(Edge {
                        from: node,
                        to: Target::Node(siblings[position - 1]),
                        kind: EdgeKind::Previous,
                        how: Extraction::Structural,
                    });
                }
                if let Some(&next) = siblings.get(position + 1) {
                    edges.push(Edge {
                        from: node,
                        to: Target::Node(next),
                        kind: EdgeKind::Next,
                        how: Extraction::Structural,
                    });
                }
            }
        }
    }

    for &child in &entry.children {
        edges.push(Edge {
            from: node,
            to: Target::Node(child),
            kind: EdgeKind::ParentOf,
            how: Extraction::Structural,
        });
    }
}

/// Phrases that make a provision qualify another one.
///
/// Each entry is `(phrase, kind, rule name)`. Order matters: the first match
/// wins, so the more specific phrases come first.
const QUALIFIERS: &[(&str, EdgeKind, &str)] = &[
    (
        "notwithstanding the foregoing",
        EdgeKind::ExceptionTo,
        "notwithstanding-the-foregoing",
    ),
    (
        "notwithstanding anything",
        EdgeKind::ExceptionTo,
        "notwithstanding-anything",
    ),
    ("notwithstanding", EdgeKind::ExceptionTo, "notwithstanding"),
    (
        "provided, however",
        EdgeKind::ExceptionTo,
        "provided-however",
    ),
    ("provided that", EdgeKind::ConditionOf, "provided-that"),
    ("except as", EdgeKind::ExceptionTo, "except-as"),
    (
        "except to the extent",
        EdgeKind::ExceptionTo,
        "except-to-the-extent",
    ),
    ("subject to", EdgeKind::ConditionOf, "subject-to"),
];

/// Exception and condition edges, from the phrases legal drafting uses to
/// reverse or qualify a rule.
///
/// The anchor is the previous sibling when there is one, and the parent
/// otherwise. `Notwithstanding the foregoing` opening the *first* child of a
/// section has no foregoing sibling — the rule it reverses is the parent's — and
/// a lookup that assumed one would be reaching past the start of the list.
fn qualifier_edges(document: &LawDocument, node: NodeId, edges: &mut Vec<Edge>) {
    let Some(entry) = document.node(node) else {
        return;
    };
    let opening: String = entry
        .text
        .chars()
        .take(120)
        .collect::<String>()
        .to_lowercase();

    // This conventional phrase makes the current provision subject to the
    // agreement as a whole; it does not make the preceding sibling a qualifier.
    // Treating it as a local edge poisons self-contained assignment clauses
    // such as "Except as expressly set forth ... neither party may assign ...
    // Notwithstanding the foregoing ..." even when the complete clause is in
    // evidence.
    if opening.contains("except as expressly set forth in this agreement") {
        return;
    }

    let Some(&(_, kind, rule)) = QUALIFIERS
        .iter()
        .find(|(phrase, _, _)| opening.contains(phrase))
    else {
        return;
    };

    let Some(parent) = entry.parent else {
        return;
    };
    let anchor = document
        .node(parent)
        .and_then(|p| {
            let position = p.children.iter().position(|&id| id == node)?;
            position.checked_sub(1).map(|before| p.children[before])
        })
        .unwrap_or(parent);

    if anchor == node {
        return;
    }
    edges.push(Edge {
        from: node,
        to: Target::Node(anchor),
        kind,
        how: Extraction::Rule(rule),
    });
}

/// Words that introduce a cross-reference.
const CITATION_KEYWORDS: &[&str] = &[
    "section",
    "sections",
    "article",
    "articles",
    "clause",
    "clauses",
    "paragraph",
    "subsection",
];

/// Address tokens cited in body text.
///
/// Deliberately keyword-anchored. A bare `12.4` in prose is far more often a
/// quantity or a date than a citation — the Unit 5 reality check found
/// `1.5 million in damages` sitting at the start of a line, indistinguishable
/// from a section number without the surrounding word.
fn citations(text: &str) -> Vec<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut out = Vec::new();

    for (index, word) in words.iter().enumerate() {
        let keyword = word.trim_matches(|c: char| !c.is_alphanumeric());
        if !CITATION_KEYWORDS.contains(&keyword.to_lowercase().as_str()) {
            continue;
        }
        let Some(candidate) = words.get(index + 1) else {
            continue;
        };
        // Strip sentence punctuation but keep the parentheses of an enumerator:
        // `12.4(b),` is a citation to `12.4(b)`, not to `12.4(b),`.
        let token = candidate.trim_end_matches([',', ';', ':', '.']);
        let token = token.trim_matches(|c: char| c == '"' || c == '\u{201c}' || c == '\u{201d}');
        if token.is_empty() || !token.starts_with(|c: char| c.is_alphanumeric() || c == '(') {
            continue;
        }
        out.push(token.to_string());
    }

    out
}

/// Resolve a citation against every reading of its written form.
fn resolve(document: &LawDocument, written: &str) -> Target {
    let mut found: Vec<NodeId> = LegalAddress::parse_all(written)
        .iter()
        .filter_map(|address| document.node_at(address).map(|node| node.id))
        .collect();
    found.sort_unstable();
    found.dedup();

    match found.len() {
        0 => Target::Unresolved(written.to_string()),
        1 => Target::Node(found[0]),
        _ => Target::Ambiguous(found),
    }
}

/// The document's defined terms, ordered for longest-match resolution.
struct DefinedTerms {
    /// `(lowercased term, word count, defining node)`, longest first.
    entries: Vec<(String, usize, NodeId)>,
}

impl DefinedTerms {
    fn collect(document: &LawDocument) -> Self {
        let mut entries: Vec<(String, usize, NodeId)> = document
            .iter_nodes()
            .filter_map(|node| {
                let term = node.defined_term.as_ref()?;
                let folded = term.to_lowercase();
                let words = folded.split_whitespace().count();
                (words > 0).then_some((folded, words, node.id))
            })
            .collect();

        // Longest first, so `Third Party` is matched before `Party`. Matching the
        // shorter one would resolve a use of `Third Party` to the definition of
        // `Party` — a different defined term with a different meaning, and no
        // error anywhere.
        entries.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then(b.0.len().cmp(&a.0.len()))
                .then(a.0.cmp(&b.0))
        });
        Self { entries }
    }

    /// Definitions materially used in `text`, in order of first use.
    ///
    /// Requires the occurrence to be capitalized. Contracts define `Person`,
    /// `Control`, `Interest`, and `Note` — all of which are also ordinary English
    /// words appearing constantly. Treating every lowercase occurrence as a use
    /// would drag every definition in the agreement into every evidence package
    /// and blow the token budget on the first query.
    fn used_in(&self, text: &str) -> Vec<(NodeId, &'static str)> {
        let words: Vec<&str> = text.split_whitespace().collect();
        let folded: Vec<String> = words
            .iter()
            .map(|word| {
                word.trim_matches(|c: char| !c.is_alphanumeric())
                    .to_lowercase()
            })
            .collect();

        let mut out = Vec::new();
        let mut seen = Vec::new();
        let mut at = 0usize;

        while at < words.len() {
            let mut matched = 0usize;
            for (term, count, node) in &self.entries {
                if at + count > words.len() {
                    continue;
                }
                if folded[at..at + count].join(" ") != *term {
                    continue;
                }
                // Capitalized as the defined term, not as the ordinary word.
                let capitalized = words[at]
                    .trim_start_matches(|c: char| !c.is_alphanumeric())
                    .starts_with(char::is_uppercase);
                if !capitalized {
                    continue;
                }
                if !seen.contains(node) {
                    seen.push(*node);
                    out.push((*node, "defined-term-use"));
                }
                matched = *count;
                break;
            }
            at += matched.max(1);
        }

        out
    }
}

/// Whether a node is the kind of thing that can carry an operative rule.
#[must_use]
pub fn is_operative(node_type: NodeType) -> bool {
    matches!(
        node_type,
        NodeType::Section | NodeType::Subsection | NodeType::Article | NodeType::Exhibit
    )
}
