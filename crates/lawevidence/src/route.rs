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
use std::borrow::Cow;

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

/// Yes/no questions can only be answered `no` after checking the whole scope.
/// Retrieval cannot know in advance whether a matching provision exists, so
/// routing only known-negative benchmark labels exhaustively would leak the
/// expected answer into production behavior.
const EXHAUSTIVE_PREFIXES: &[&str] = &[
    "are ", "can ", "could ", "did ", "do ", "does ", "has ", "have ", "is ", "may ", "must ",
    "should ", "was ", "were ", "will ", "would ",
];

/// Whether a partial scan can still license a positive answer.
///
/// A yes/no question can be settled positively by one decisive provision, even
/// though a negative answer still requires exhaustive coverage. Explicit
/// absence and enumeration questions are different: a partial scan cannot
/// establish either result.
#[must_use]
pub fn partial_positive_is_safe(query: &str) -> bool {
    let lowered = query.to_lowercase();
    let trimmed = lowered.trim_start();
    let Some(prefix) = EXHAUSTIVE_PREFIXES
        .iter()
        .find(|prefix| trimmed.starts_with(**prefix))
    else {
        return false;
    };
    let subject = trimmed[prefix.len()..].trim_start();
    let asks_for_a_universal = ["all ", "every ", "each "]
        .iter()
        .any(|quantifier| subject.starts_with(quantifier));
    let asks_for_absence = [
        " no ",
        " not ",
        "not mention",
        "does not",
        "doesn't",
        "absent",
        "missing",
        "silent",
        "fail to",
    ]
    .iter()
    .any(|marker| lowered.contains(marker));

    !asks_for_a_universal && !asks_for_absence
}

/// Reduce verbose legal-category questions to the terms that occur in the
/// operative clause.
///
/// Benchmark and product questions often explain a concept with a long list of
/// examples. Feeding every explanatory word to BM25 rewards broad boilerplate
/// and definitions over the short provision that actually answers the question.
/// These conservative rewrites preserve the requested concept while adding the
/// drafting synonyms contracts ordinarily use.
#[must_use]
pub fn retrieval_query(query: &str) -> Cow<'_, str> {
    let lowered = query.to_lowercase();
    let focused = if lowered.contains("change of control") {
        Some(
            "change control merger consolidation terminate termination consent notice assignment assets",
        )
    } else if is_employee_non_solicitation(query) {
        Some(
            "solicit solicitation employ employment hire hiring person persons employee employees contractor contractors",
        )
    } else if lowered.contains("governs the interpretation") || lowered.contains("governing law") {
        Some("governed governing construed interpreted laws law state country")
    } else if lowered.contains("renewal term") || lowered.contains("automatic extensions") {
        Some("renewal renew automatically successive extension term")
    } else if lowered.contains("initial term expire") {
        Some("initial term expire expiration anniversary")
    } else if lowered.contains("date of the contract") {
        Some("agreement dated as of entered into date")
    } else if lowered.contains("date when the contract is effective") {
        Some("effective date agreement made entered into")
    } else if lowered.contains("exclusive dealing") {
        Some("exclusive exclusivity requirements purchase procure license sell third parties")
    } else if lowered.contains("third party") && lowered.contains("better terms") {
        Some("most favored better favorable terms price pricing")
    } else if lowered.contains("beneficiary") && lowered.contains("enforce") {
        Some("third party beneficiary beneficiaries enforce rights")
    } else if lowered.contains("fee increase") && lowered.contains("threshold") {
        Some("fee increase additional exceeds excess threshold usage consent")
    } else if lowered.contains("intellectual property created")
        || (lowered.contains("intellectual property") && lowered.contains("property of"))
    {
        Some("intellectual property created work product ownership own owned assign")
    } else {
        None
    };

    focused.map_or_else(
        || Cow::Borrowed(query),
        |value| Cow::Owned(value.to_owned()),
    )
}

/// Whether the question asks about employee/contractor non-solicitation.
///
/// Kept alongside the retrieval rewrite so ranking and query expansion cannot
/// silently disagree about which intent is being handled.
pub(crate) fn is_employee_non_solicitation(query: &str) -> bool {
    let lowered = query.to_lowercase();
    lowered.contains("soliciting or hiring") || lowered.contains("non-solicitation")
}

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
        || EXHAUSTIVE_PREFIXES
            .iter()
            .any(|prefix| lowered.trim_start().starts_with(prefix))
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
