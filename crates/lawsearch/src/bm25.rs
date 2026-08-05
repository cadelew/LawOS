//! BM25 scoring.
//!
//! # The formula
//!
//! ```text
//!                                    tf * (k1 + 1)
//! score(q, n) = sum over terms  idf * ---------------------------------
//!                                    tf + k1 * (1 - b + b * len / avgdl)
//! ```
//!
//! `k1` controls how fast term frequency saturates — the tenth mention of
//! `indemnify` should not count ten times the first. `b` controls length
//! normalization: a long section naturally contains more of everything.
//!
//! # The trap specific to this corpus
//!
//! BM25's `N` is a count of *documents*. Here the documents are the nodes of one
//! contract, so `N` is in the dozens and terms like `Agreement`, `Party`, and
//! `shall` genuinely appear in every one of them. The textbook Robertson IDF
//!
//! ```text
//! ln((N - df + 0.5) / (df + 0.5))
//! ```
//!
//! goes **negative** when `df` exceeds roughly half of `N`, and at `df == N` it
//! is comfortably below zero. A negative term contribution means a node
//! containing the query term scores *lower* than one that does not. Nothing
//! errors; the ranking simply inverts for common legal vocabulary.
//!
//! Pick a resolution deliberately — the `+1` smoothed variant, or a floor at a
//! small epsilon — and let [`idf`] state it.

use std::collections::BTreeMap;

use lawdoc::NodeId;

use crate::analyze::{Analysis, AnalyzeOptions};
use crate::index::Index;

/// BM25 tuning parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bm25Params {
    /// Term-frequency saturation. Higher means frequency matters longer.
    pub k1: f32,
    /// Length normalization, `0.0` (off) to `1.0` (full).
    pub b: f32,
    /// Let definition nodes compete as primary candidates. Off by default.
    ///
    /// # Why this exists
    ///
    /// Measured on the Armstrong IP agreement, a query for a defined term
    /// returns *nothing but* definitions in the top seven results:
    ///
    /// ```text
    /// "Assigned Copyrights"  best definition rank 0 (4.14)   best clause rank 7 (1.74)
    /// "Know-How"             best definition rank 0 (2.74)   best clause rank 7 (1.61)
    /// ```
    ///
    /// Length normalization is not the cause — the ordering is unchanged at
    /// `b = 0`. The cause is structural: a definitions article is where a
    /// contract's vocabulary is densest, and every definition cites its
    /// neighbours, while an operative clause uses each term once or twice.
    ///
    /// A weight tuned to flip that ordering would have to be severe enough to
    /// demote seven nodes, and would be fitted to one fixture. The architecture
    /// already answers it instead: plan §8.13 makes definitions an *expansion*,
    /// reached through `USES_DEFINITION` edges once a clause is selected, never a
    /// primary candidate. A question naming a term outright is the router's
    /// direct-lookup path through [`lawdoc::LawDocument::definition`], which does
    /// not touch this index at all.
    ///
    /// So definitions are excluded here rather than down-weighted. They stay
    /// fully indexed and retrievable; they just do not answer "what does this
    /// contract *do* about X" with "here is what X means".
    pub include_definitions: bool,
}

impl Default for Bm25Params {
    fn default() -> Self {
        Self {
            k1: 1.2,
            b: 0.75,
            include_definitions: false,
        }
    }
}

/// Inverse document frequency for a term.
///
/// Uses the **`+1` smoothed** Lucene variant
///
/// ```text
/// ln(1 + (N - df + 0.5) / (df + 0.5))
/// ```
///
/// rather than the unsmoothed Robertson form. The `1 +` inside the logarithm is
/// the whole point: its argument is always greater than one, so the result is
/// always positive, including at `df == N` where the classic formula returns
/// roughly `-ln(2N)`.
///
/// Chosen over clamping a negative value to zero because clamping makes every
/// term above the `df > N/2` threshold *equally* worthless, whereas smoothing
/// keeps them ordered: on a 46-node contract that boundary falls around 23
/// nodes, which a term like `Agreement` clears easily and a term like `escrow`
/// does not.
#[must_use]
pub fn idf(doc_freq: usize, node_count: usize) -> f32 {
    let n = node_count as f64;
    let df = (doc_freq as f64).min(n);
    (1.0 + (n - df + 0.5) / (df + 0.5)).ln() as f32
}

/// Score every node containing at least one scoring term.
///
/// Results are sorted by descending score, ties broken by ascending
/// [`NodeId`] — document order. Deterministic tie-breaking is not cosmetic: an
/// unstable order makes every latency and recall benchmark irreproducible.
///
/// Accumulate per-node contributions in a deterministic order too. `f32`
/// addition is not associative, so summing postings in `HashMap` iteration order
/// yields different totals from run to run and silently reorders near-ties.
///
#[must_use]
pub fn score(
    index: &Index,
    query: &Analysis,
    options: &AnalyzeOptions,
    params: &Bm25Params,
) -> Vec<Scored> {
    // Deduplicated and sorted so a repeated query term counts once and the
    // iteration order does not depend on the query's word order.
    let mut wanted: Vec<&str> = query
        .scoring_terms(options)
        .map(|term| term.folded.as_str())
        .collect();
    wanted.sort_unstable();
    wanted.dedup();
    if wanted.is_empty() {
        return Vec::new();
    }

    // Statistics over the pool being scored, not over everything indexed.
    let stats = index.corpus(params.include_definitions);
    let node_count = stats.node_count;
    let avgdl = f64::from(stats.avgdl);
    let k1 = f64::from(params.k1);
    let b = f64::from(params.b);

    // Keyed by node index and accumulated in ascending node order below, so the
    // summation order is fixed. `f32` addition is not associative: summing in
    // `HashMap` order gives different totals run to run, which silently reorders
    // near-ties and makes every benchmark irreproducible.
    let mut totals: BTreeMap<NodeId, f64> = BTreeMap::new();

    for folded in wanted {
        let postings = index.postings(folded);
        if postings.is_empty() {
            continue;
        }
        // Document frequency counts only the pool being scored, for the same
        // reason `N` does: a term appearing in thirty definitions and one clause
        // is rare *among clauses*, and that is the corpus the query searches.
        let in_pool = |node| {
            params.include_definitions || index.node_type(node) != lawdoc::NodeType::Definition
        };
        let doc_freq = postings
            .iter()
            .filter(|posting| in_pool(posting.node))
            .count();
        if doc_freq == 0 {
            continue;
        }
        let weight = f64::from(idf(doc_freq, node_count));

        for posting in postings {
            if !in_pool(posting.node) {
                continue;
            }
            let tf = f64::from(posting.term_frequency());
            let len = f64::from(index.node_len(posting.node));
            let denominator = tf + k1 * (1.0 - b + b * len / avgdl);
            if denominator == 0.0 {
                continue;
            }
            *totals.entry(posting.node).or_insert(0.0) += weight * (tf * (k1 + 1.0)) / denominator;
        }
    }

    let mut scored: Vec<Scored> = totals
        .into_iter()
        .map(|(node, total)| Scored {
            node,
            score: total as f32,
        })
        .filter(|s| s.score.is_finite() && s.score > 0.0)
        .collect();

    // Descending score, ties by ascending node — document order. `total_cmp`
    // rather than `partial_cmp` so the comparator is total and cannot panic.
    scored.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.node.cmp(&b.node)));
    scored
}

/// One scored node.
#[derive(Debug, Clone, PartialEq)]
pub struct Scored {
    /// The node.
    pub node: NodeId,
    /// Its BM25 score.
    pub score: f32,
}
