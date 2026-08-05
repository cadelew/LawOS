//! Exact phrases, positions, and revision pinning.

use lawdoc::{CleanOptions, CleanedText, LawDocument};
use lawsearch::analyze::{AnalyzeOptions, analyze};
use lawsearch::index::{Index, Revision};
use lawsearch::phrase::phrase;
use lawsearch::{SearchError, search};

const REAL: &str = include_str!("../../lawdoc/tests/fixtures/real_extraction.txt");

fn build(raw: &str) -> (CleanedText, LawDocument, Index) {
    let cleaned = lawdoc::clean(raw, &CleanOptions::default());
    let doc = lawdoc::parse_cleaned(&cleaned);
    let index = Index::build(&doc, &AnalyzeOptions::default());
    (cleaned, doc, index)
}

/// Every phrase hit's span must slice the phrase out of the source.
///
/// The strongest available statement of "this match is real". A hit whose span
/// does not contain the phrase is a false positive that survives every other
/// check, gets rendered into an evidence card, and reads as authoritative.
#[test]
fn phrase_hits_slice_out_of_the_cleaned_source() {
    let (cleaned, _, index) = build(REAL);
    let options = AnalyzeOptions::default();
    for text in [
        "Assigned Copyrights",
        "this Agreement",
        "Intellectual Property",
    ] {
        let query = analyze(text, &options);
        for hit in phrase(&index, &query) {
            assert!(hit.span.start < hit.span.end, "empty span for {text:?}");
            let slice = &cleaned.text[hit.span.clone()];
            let normalized: Vec<String> = analyze(slice, &options)
                .terms
                .into_iter()
                .map(|t| t.folded)
                .collect();
            let expected: Vec<String> = query.terms.iter().map(|t| t.folded.clone()).collect();
            assert_eq!(normalized, expected, "hit at {:?} for {text:?}", hit.span);
        }
    }
}

/// A phrase must never be assembled across a node boundary.
///
/// Term positions restart per node. Intersecting postings without checking node
/// identity manufactures matches for phrases that appear nowhere: the last word
/// of one section and the first of the next look adjacent in a naive posting
/// intersection.
#[test]
fn phrases_do_not_span_node_boundaries() {
    let (_, doc, index) = build(REAL);
    let options = AnalyzeOptions::default();
    for text in ["Assigned Copyrights", "written consent", "this Agreement"] {
        let query = analyze(text, &options);
        for hit in phrase(&index, &query) {
            let node = doc.node(hit.node).expect("hit names a real node");
            let (start, end) = node.span;
            assert!(
                hit.span.start >= start && hit.span.end <= end,
                "{text:?} hit {:?} escapes node {} span {:?}",
                hit.span,
                node.address,
                node.span,
            );
        }
    }
}

/// `may not assign` must not match text reading `may assign`.
///
/// This works only if stopped terms consume positions. It is the concrete
/// consequence of the position-accounting rule, and the failure is a clause that
/// means the opposite of the one retrieved.
#[test]
fn a_negated_phrase_does_not_match_its_affirmative() {
    let source = "Section 1.\nRIGHTS\n1.1\nThe Company may assign this Agreement freely.\n";
    let (_, _, index) = build(source);
    let options = AnalyzeOptions::default();

    let affirmative = phrase(&index, &analyze("may assign", &options));
    assert_eq!(affirmative.len(), 1, "the affirmative phrase is present");

    let negated = phrase(&index, &analyze("may not assign", &options));
    assert!(
        negated.is_empty(),
        "matched a phrase the document does not contain"
    );
}

/// A one-term phrase is still a phrase.
#[test]
fn a_single_term_phrase_returns_every_occurrence() {
    let (_, _, index) = build(REAL);
    let options = AnalyzeOptions::default();
    let query = analyze("Agreement", &options);
    let hits = phrase(&index, &query);
    let postings_total: usize = index
        .postings("agreement")
        .iter()
        .map(|p| p.positions.len())
        .sum();
    assert_eq!(hits.len(), postings_total);
}

/// An empty phrase query must return nothing rather than everything.
#[test]
fn an_empty_phrase_matches_nothing() {
    let (_, _, index) = build(REAL);
    let options = AnalyzeOptions::default();
    assert!(phrase(&index, &analyze("", &options)).is_empty());
    assert!(phrase(&index, &analyze("   ", &options)).is_empty());
}

/// A stale index must refuse the query, not answer it.
///
/// `NodeId` is a `Vec` index. After a recompile the same id names a different
/// provision, so answering from a stale index yields real-looking citations
/// pointing at the wrong clauses — the failure mode that is worse than an error
/// because it is invisible. Plan §8.17.
#[test]
fn a_stale_index_refuses_the_query() {
    let (_, original, index) = build(REAL);

    let mut amended = String::from("PREAMBLE\n\nAn added recital shifts every node.\n\n");
    amended.push_str(REAL);
    let (_, revised, _) = build(&amended);

    assert_ne!(
        Revision::of(&original),
        Revision::of(&revised),
        "an amended document must not share a revision",
    );

    let error = search(&index, &revised, "assignment", &AnalyzeOptions::default())
        .expect_err("querying a stale index must fail");
    assert!(matches!(error, SearchError::RevisionMismatch { .. }));
}

/// A single-word edit must change the revision.
///
/// Content addressing that normalizes away "insignificant" differences is how a
/// cache silently serves the wrong document — and near-duplicate agreements
/// differing by one material word are a documented hazard (plan §16.5).
#[test]
fn revision_is_sensitive_to_the_text_it_covers() {
    let (_, a, _) = build(REAL);
    let (_, b, _) = build(&REAL.replace("Agreement", "Agreemnet"));
    assert_ne!(Revision::of(&a), Revision::of(&b));
}
