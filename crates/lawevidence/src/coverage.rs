//! What was searched, and what was not.
//!
//! # The distinction the whole module exists for
//!
//! "I did not find a non-compete" and "there is no non-compete" are different
//! claims, and only the second is useful to a lawyer. A system that cannot tell
//! them apart will eventually make the second one when it has only earned the
//! first (plan §8.15).
//!
//! # Why coverage is counted in bytes
//!
//! The tempting measure is nodes: scanned 46 of 46, therefore complete. It is
//! wrong, and quietly. Unit 5's reality check found **96%** of the cleaned text
//! attached to a node on a real 40-page agreement — the rest fell between
//! provisions during parsing. A node-based certificate reports full coverage
//! while 4% of the document was never searched, and that 4% is exactly the
//! irregular material (tables, signature blocks, stray headings) where an
//! unusual clause hides.
//!
//! Cleaning removes bytes too. [`lawdoc::CleanedText::removed`] records every
//! dropped line and why; a line that looks operative rather than like page
//! furniture is a reason to ask for review, not to quietly search less.

use lawdoc::{CleanedText, LawDocument, LegalGraph, NodeId, RemovalReason};

/// Why a node was not searched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkipReason {
    /// The node carries no text of its own — a heading with its body in children.
    NoText,
}

/// What a search actually covered.
#[derive(Debug, Clone)]
pub struct CoverageCertificate {
    /// Nodes whose text was searched.
    pub nodes_scanned: usize,
    /// Nodes that were not, and why.
    pub nodes_skipped: Vec<(NodeId, SkipReason)>,
    /// Bytes of cleaned text in the document.
    pub source_bytes_total: usize,
    /// Bytes of cleaned text that reached a node.
    pub source_bytes_in_nodes: usize,
    /// Bytes dropped by cleaning as page furniture.
    pub source_bytes_removed_by_cleaning: usize,
    /// Removed lines that did not look like furniture.
    pub suspicious_removals: Vec<String>,
    /// Cross-references that could not be followed.
    pub unresolved_edges: usize,
}

impl CoverageCertificate {
    /// Measure what a scan over `document` could have reached.
    #[must_use]
    pub fn measure(cleaned: &CleanedText, document: &LawDocument, graph: &LegalGraph) -> Self {
        let mut nodes_scanned = 0;
        let mut nodes_skipped = Vec::new();
        let mut source_bytes_in_nodes = 0usize;

        for node in document.iter_nodes() {
            if node.text.is_empty() {
                nodes_skipped.push((node.id, SkipReason::NoText));
            } else {
                nodes_scanned += 1;
                source_bytes_in_nodes += node.text.len();
            }
        }

        let suspicious_removals = cleaned
            .removed
            .iter()
            .filter(|line| looks_operative(&line.text, line.reason))
            .map(|line| line.text.clone())
            .collect();

        Self {
            nodes_scanned,
            nodes_skipped,
            source_bytes_total: cleaned.text.len(),
            source_bytes_in_nodes,
            source_bytes_removed_by_cleaning: cleaned
                .removed
                .iter()
                .map(|line| line.text.len())
                .sum(),
            suspicious_removals,
            unresolved_edges: graph.unresolved().count(),
        }
    }

    /// Fraction of cleaned bytes that a scan could reach, in `0.0..=1.0`.
    ///
    /// Byte counts are converted through `u32`, which is lossless for any
    /// document that fits in memory and saturates rather than rounding for one
    /// that does not.
    #[must_use]
    pub fn byte_coverage(&self) -> f64 {
        if self.source_bytes_total == 0 {
            return 1.0;
        }
        let inside = u32::try_from(self.source_bytes_in_nodes).unwrap_or(u32::MAX);
        let total = u32::try_from(self.source_bytes_total).unwrap_or(u32::MAX);
        (f64::from(inside) / f64::from(total)).min(1.0)
    }

    /// Every node is accounted for, one way or the other.
    #[must_use]
    pub fn total_nodes(&self) -> usize {
        self.nodes_scanned + self.nodes_skipped.len()
    }

    /// Whether a negative conclusion drawn from this scan needs a human first.
    ///
    /// Deliberately strict. An exhaustive search is the only thing that licenses
    /// "the contract does not say X", and it earns that only if essentially
    /// everything was reachable and nothing operative was thrown away.
    #[must_use]
    pub fn requires_review(&self) -> bool {
        self.byte_coverage() < 0.98
            || !self.suspicious_removals.is_empty()
            || self.unresolved_edges > 0
    }
}

/// Whether a line dropped by cleaning looks like it carried meaning.
///
/// Page furniture is short, repetitive, and structurally inert. A removed line
/// with a verb and a clause's worth of words is more likely a paragraph that
/// happened to repeat — a duplicated covenant across schedules, say — and
/// deleting one of those is a change to the contract.
fn looks_operative(text: &str, reason: RemovalReason) -> bool {
    // Page-number and Bates rules match narrow shapes and are trustworthy; the
    // repeat detector is the one that generalizes, so it is the one to doubt.
    if reason != RemovalReason::RepeatedAcrossPages {
        return false;
    }
    let trimmed = text.trim();
    let words = trimmed.split_whitespace().count();
    words >= 6
        && trimmed
            .to_lowercase()
            .split_whitespace()
            .any(|word| OPERATIVE_VERBS.contains(&word))
}

/// Words that carry obligation. Their presence marks text as substantive.
const OPERATIVE_VERBS: &[&str] = &[
    "shall",
    "must",
    "may",
    "will",
    "agrees",
    "grants",
    "represents",
    "warrants",
    "indemnify",
    "undertakes",
];
