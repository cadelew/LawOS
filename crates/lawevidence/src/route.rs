//! Choosing how hard to work on a question.
//!
//! Running the full pipeline on every query wastes the thing the architecture
//! exists to protect — time to first evidence. A question naming a section
//! should resolve through the address map and never touch an index (plan §8.7).
//!
//! The routing decision that actually matters is the last one. An **exhaustive**
//! plan is the only thing that can support "the contract does not say X", and it
//! is far more expensive than a focused one. Getting that classification wrong in
//! the cheap direction produces a confident claim of absence off a search that
//! examined a handful of provisions.

use lawdoc::LawDocument;
use lawsearch::analyze::{AnalyzeOptions, analyze};

/// How a question should be answered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QueryPlan {
    /// The question names a provision outright. Resolve it and stop.
    DirectAddress {
        /// The written address, as the question gave it.
        written: String,
    },
    /// The question names a defined term.
    Definition {
        /// The term, as the question gave it.
        term: String,
    },
    /// Ordinary question. Lexical retrieval, then expansion.
    Focused,
    /// The answer depends on there being no other instance. Every in-scope node
    /// must be examined.
    Exhaustive,
}

/// Phrases that make an answer depend on the *absence* of something.
///
/// A question containing any of these cannot be answered from a handful of
/// retrieved clauses, because the claim is about everything that was not
/// retrieved. Deliberately generous: the cost of an unnecessary exhaustive scan
/// is latency, and the cost of a missed one is a false statement about a
/// contract.
const EXHAUSTIVE_MARKERS: &[&str] = &[
    "all ",
    "any ",
    "every ",
    "each ",
    "list ",
    "anywhere",
    "no ",
    "not mention",
    "does not",
    "doesn't",
    "absent",
    "missing",
    "silent",
    "fail to",
    "anything else",
    "other than",
    "elsewhere",
];

/// Classify a question.
#[must_use]
pub fn route(query: &str, document: &LawDocument, options: &AnalyzeOptions) -> QueryPlan {
    let lowered = query.to_lowercase();

    // Absence questions first. A question can both name a section and ask
    // whether anything *else* addresses the point, and the expensive reading is
    // the safe one.
    if EXHAUSTIVE_MARKERS
        .iter()
        .any(|marker| lowered.contains(marker))
    {
        return QueryPlan::Exhaustive;
    }

    // A term the document defines, given in full.
    let trimmed = query
        .trim()
        .trim_matches(['"', '\u{201c}', '\u{201d}', '?']);
    if document.definition(trimmed).is_some() {
        return QueryPlan::Definition {
            term: trimmed.to_string(),
        };
    }

    // A token that resolves to a provision this document contains. Uses the
    // analyzer so that `12.4(b)(ii)` survives as one token — splitting it would
    // leave `12` and never resolve.
    for term in analyze(query, options).terms {
        if term.surface.chars().any(|c| c.is_ascii_digit())
            && document.by_address(&term.surface).is_some()
        {
            return QueryPlan::DirectAddress {
                written: term.surface,
            };
        }
    }

    QueryPlan::Focused
}
