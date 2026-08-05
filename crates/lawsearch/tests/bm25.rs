//! Scoring, statistics, and the arithmetic that misbehaves on one document.

use lawdoc::{CleanOptions, LawDocument};
use lawsearch::analyze::{AnalyzeOptions, analyze};
use lawsearch::bm25::{Bm25Params, idf, score};
use lawsearch::index::Index;

const REAL: &str = include_str!("../../lawdoc/tests/fixtures/real_extraction.txt");

fn build(raw: &str) -> (LawDocument, Index) {
    let cleaned = lawdoc::clean(raw, &CleanOptions::default());
    let doc = lawdoc::parse_cleaned(&cleaned);
    let index = Index::build(&doc, &AnalyzeOptions::default());
    (doc, index)
}

/// IDF must never go negative, however common a term is.
///
/// The corpus is the nodes of one contract, so `Agreement`, `Party`, and `shall`
/// legitimately appear in every node. Textbook Robertson IDF is negative once
/// `df` passes half of `N`, and a negative contribution ranks a node containing
/// the query term *below* one that lacks it. No error, inverted ranking.
#[test]
fn idf_is_never_negative() {
    for node_count in [1usize, 2, 5, 46, 500] {
        for doc_freq in 1..=node_count {
            let value = idf(doc_freq, node_count);
            assert!(value >= 0.0, "idf(df={doc_freq}, n={node_count}) = {value}");
        }
    }
}

/// A term in every node contributes nothing rather than something negative.
#[test]
fn a_term_in_every_node_has_no_discriminating_power() {
    let n = 46;
    assert!(idf(n, n) < idf(n - 1, n), "rarer must score higher");
    assert!(idf(n, n) >= 0.0);
}

/// The same index queried twice must produce bit-identical scores.
///
/// `f32` addition is not associative, so accumulating postings in `HashMap`
/// iteration order gives different totals run to run. The differences are tiny
/// and reorder near-ties, which is enough to make every recall and latency
/// benchmark in Unit 8 irreproducible.
#[test]
fn scores_are_bitwise_identical_across_runs() {
    let (_, index) = build(REAL);
    let options = AnalyzeOptions::default();
    let query = analyze("assignment of copyrights", &options);

    let first = score(&index, &query, &options, &Bm25Params::default());
    for _ in 0..5 {
        let again = score(&index, &query, &options, &Bm25Params::default());
        assert_eq!(first.len(), again.len());
        for (a, b) in first.iter().zip(&again) {
            assert_eq!(a.node, b.node, "ranking order changed");
            assert_eq!(
                a.score.to_bits(),
                b.score.to_bits(),
                "score for {} changed between runs",
                a.node,
            );
        }
    }
}

/// Rebuilding the index from the same source must give the same scores.
///
/// Separate from the above: this catches nondeterminism in *index construction*
/// rather than in scoring.
#[test]
fn rebuilding_the_index_reproduces_the_ranking() {
    let options = AnalyzeOptions::default();
    let query = analyze("prior written consent", &options);
    let (_, first) = build(REAL);
    let (_, second) = build(REAL);
    assert_eq!(first.revision(), second.revision());
    let a = score(&first, &query, &options, &Bm25Params::default());
    let b = score(&second, &query, &options, &Bm25Params::default());
    let nodes = |v: &[lawsearch::Scored]| v.iter().map(|s| s.node).collect::<Vec<_>>();
    assert_eq!(nodes(&a), nodes(&b));
}

/// Ties break in document order, not in whatever order the map yielded.
#[test]
fn ties_break_in_document_order() {
    let (_, index) = build(REAL);
    let options = AnalyzeOptions::default();
    let query = analyze("Agreement", &options);
    let results = score(&index, &query, &options, &Bm25Params::default());
    for pair in results.windows(2) {
        let [a, b] = pair else { continue };
        if a.score.to_bits() == b.score.to_bits() {
            assert!(
                a.node < b.node,
                "tie between {} and {} out of order",
                a.node,
                b.node
            );
        }
    }
}

/// An empty or single-node document must not divide by zero.
#[test]
fn degenerate_corpora_do_not_divide_by_zero() {
    for raw in [
        "",
        "   \n\n   ",
        "A single sentence with no structure at all.",
    ] {
        let (_, index) = build(raw);
        let avgdl = index.avgdl();
        assert!(avgdl.is_finite(), "avgdl was {avgdl} for {raw:?}");
        let options = AnalyzeOptions::default();
        let query = analyze("sentence", &options);
        let results = score(&index, &query, &options, &Bm25Params::default());
        assert!(results.iter().all(|s| s.score.is_finite()));
    }
}

/// A query of nothing but stopwords returns nothing, not an arbitrary top-k.
///
/// Returning the highest-scoring nodes for a query carrying no information is
/// how a retrieval system produces confident, well-formatted nonsense.
#[test]
fn an_all_stopword_query_returns_no_candidates() {
    let (_, index) = build(REAL);
    let options = AnalyzeOptions::default();
    let query = analyze("the of a and", &options);
    let results = score(&index, &query, &options, &Bm25Params::default());
    assert!(results.is_empty(), "got {} candidates", results.len());
}

/// Node length must count the node's own text only.
///
/// Indexing `text_with_descendants` would count every subsection again inside
/// its parent, inflating `avgdl` and letting an article outrank the subsection
/// that holds the answer. The check: total indexed length is bounded by the
/// number of terms in the document, not a multiple of it.
#[test]
fn no_node_is_indexed_inside_its_own_ancestor() {
    let (doc, index) = build(REAL);
    let options = AnalyzeOptions::default();
    let total_indexed: u32 = doc.iter_nodes().map(|n| index.node_len(n.id)).sum();
    let total_terms: u32 = doc
        .iter_nodes()
        .map(|n| {
            u32::try_from(analyze(&n.text, &options).scoring_terms(&options).count())
                .unwrap_or(u32::MAX)
        })
        .sum();
    assert_eq!(
        total_indexed, total_terms,
        "indexed term count does not match the document's own text",
    );
}

/// A query naming a term used in both a definition and an operative clause
/// should not be dominated by the definitions article.
///
/// "Where does it say I can't assign this?" answered with the definition of
/// `Assignment` is a product failure, not a scoring curiosity. If this fails,
/// the finding is the unit's result and the response is a node-type prior or a
/// different `b` — recorded in the learning log either way.
#[test]
fn an_operative_provision_competes_with_its_own_definition() {
    let (doc, index) = build(REAL);
    let options = AnalyzeOptions::default();
    let query = analyze("Assigned Copyrights", &options);
    let results = score(&index, &query, &options, &Bm25Params::default());
    let top = results.first().expect("expected candidates");
    let node = doc.node(top.node).expect("node exists");
    assert_ne!(
        node.node_type,
        lawdoc::NodeType::Definition,
        "top hit was the definition at {}, not an operative provision",
        node.address,
    );
}
