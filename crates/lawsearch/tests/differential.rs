//! The independent oracle.
//!
//! Unit 2 compared the Rust `tokenizers` crate against Python bindings *over that
//! same crate* and passed 36/36 — it could only ever have caught version drift.
//! Unit 4 pointed the same harness at llama.cpp, which shares no code, and found
//! a real divergence on the first run. That is the entire reason this crate is
//! hand-written and tantivy is a dev-dependency.
//!
//! # What is and is not being asserted
//!
//! **Not** score equality. Tantivy's analyzer is not this one — it cannot be,
//! since preserving `12.4(b)(ii)` and refusing to stop `not` are the points of
//! difference. Scores will differ.
//!
//! **Rank order** is the signal. When both engines see the same terms, a
//! disagreement about which node is more relevant is either a bug here, a
//! documented default difference there, or a deliberate parameter choice. Every
//! disagreement gets triaged into one of those three and written into the
//! learning log; the triage is the deliverable, not a green check.
//!
//! Run with `cargo test -p lawsearch --test differential -- --ignored`.

use lawdoc::{CleanOptions, LawDocument};
use lawsearch::analyze::AnalyzeOptions;
use lawsearch::index::Index;
use tantivy::collector::TopDocs;
use tantivy::query::QueryParser;
use tantivy::schema::{Field, STORED, Schema, TEXT, TantivyDocument, Value};
use tantivy::{Index as TantivyIdx, IndexWriter, doc};

const REAL: &str = include_str!("../../lawdoc/tests/fixtures/real_extraction.txt");

fn build(raw: &str) -> (LawDocument, Index) {
    let cleaned = lawdoc::clean(raw, &CleanOptions::default());
    let doc = lawdoc::parse_cleaned(&cleaned);
    let index = Index::build(&doc, &AnalyzeOptions::default());
    (doc, index)
}

/// A tantivy index over the same nodes, for comparison only.
///
/// Definition nodes are excluded, matching
/// [`lawsearch::Bm25Params::include_definitions`]. That is a documented policy
/// decision rather than a scoring one, and leaving it in would make every query
/// disagree for a reason already understood — drowning the disagreements that
/// carry information.
fn tantivy_oracle(document: &LawDocument) -> TantivyIndex {
    let mut schema_builder = Schema::builder();
    let body = schema_builder.add_text_field("body", TEXT);
    let node = schema_builder.add_u64_field("node", STORED);
    let schema = schema_builder.build();

    let index = TantivyIdx::create_in_ram(schema);
    let mut writer: IndexWriter = index.writer(15_000_000).expect("writer");
    for entry in document.iter_nodes() {
        if entry.text.is_empty() || entry.node_type == lawdoc::NodeType::Definition {
            continue;
        }
        writer
            .add_document(doc!(body => entry.text.clone(), node => entry.id.0 as u64))
            .expect("add document");
    }
    writer.commit().expect("commit");

    let reader = index.reader().expect("reader");
    TantivyIndex {
        parser: QueryParser::for_index(&index, vec![body]),
        reader,
        node,
    }
}

/// Handle to the oracle index.
struct TantivyIndex {
    reader: tantivy::IndexReader,
    parser: QueryParser,
    node: Field,
}

impl TantivyIndex {
    /// Ranked node ids for a query, best first.
    fn ranked(&self, query: &str) -> Vec<lawdoc::NodeId> {
        let searcher = self.reader.searcher();
        let Ok(parsed) = self.parser.parse_query(query) else {
            return Vec::new();
        };
        // `TopDocs` is not itself a `Collector` in tantivy 0.26; ordering has to
        // be chosen explicitly.
        let collector = TopDocs::with_limit(64).order_by_score();
        let Ok(hits) = searcher.search(&parsed, &collector) else {
            return Vec::new();
        };
        hits.into_iter()
            .filter_map(|(_score, address)| {
                let stored: TantivyDocument = searcher.doc(address).ok()?;
                let raw = stored.get_first(self.node)?.as_u64()?;
                Some(lawdoc::NodeId(usize::try_from(raw).ok()?))
            })
            .collect()
    }
}

/// Queries drawn from the document's own vocabulary.
///
/// Generated rather than hand-picked. Hand-picked queries test the failures
/// already imagined — the lesson from the Unit 5 reality check, where 25
/// self-written adversarial fixtures passed and the first real document broke
/// the parser three ways.
fn queries_from_vocabulary(index: &Index, count: usize) -> Vec<String> {
    let vocabulary = index.vocabulary();
    let mut out = Vec::new();
    // Deterministic stride rather than a random sample, so a failing query is
    // reproducible from the test name alone.
    let stride = (vocabulary.len() / count.max(1)).max(1);
    let mut i = 0;
    while i < vocabulary.len() && out.len() < count {
        out.push(vocabulary[i].to_string());
        if i + stride < vocabulary.len() {
            out.push(format!("{} {}", vocabulary[i], vocabulary[i + stride]));
        }
        i += stride;
    }
    out
}

/// Every top-hit disagreement must fall into a category already understood.
///
/// # The triage, run on the Armstrong IP agreement
///
/// Seven of 200 queries disagreed. None was a scoring bug:
///
/// 1. **Near-ties** (`agreement`, `assigns attached`). The two candidates are
///    within a fraction of a percent — `1.8465` against `1.8417` — and the order
///    is decided by length normalization, where the engines legitimately differ.
///    This one counts scoring terms; tantivy counts every token, having no
///    stoplist, and then quantizes the fieldnorm into a single byte. Either
///    difference alone flips a 0.26% margin.
///
/// 2. **Different tokenization** (`(5)`, `(5) (i)`, `14`, `14 2016`). Tantivy's
///    default tokenizer splits on punctuation, so `(5)` becomes `5`. Preserving
///    enumerators as single terms is the first rule of [`lawsearch::analyze`] and
///    the reason this crate does not use tantivy's analyzer. Mine is correct here
///    and the disagreement is the point, not a defect.
///
/// So the assertion is not "the rankings match" — that would be false, and
/// forcing it would mean adopting the analyzer whose behaviour the crate exists
/// to avoid. It is that every disagreement is a near-tie *or* a query the two
/// analyzers tokenize differently. Anything else is a real bug and fails.
#[test]
fn every_top_hit_disagreement_is_a_near_tie_or_a_tokenization_difference() {
    let (doc, index) = build(REAL);
    let oracle = tantivy_oracle(&doc);
    let options = AnalyzeOptions::default();
    let params = lawsearch::Bm25Params::default();

    let mut unexplained = Vec::new();
    for query in queries_from_vocabulary(&index, 200) {
        let analysis = lawsearch::analyze(&query, &options);
        let mine = lawsearch::bm25::score(&index, &analysis, &options, &params);
        let theirs = oracle.ranked(&query);

        let (Some(best), Some(&their_best)) = (mine.first(), theirs.first()) else {
            continue;
        };
        if best.node == their_best {
            continue;
        }
        if analyzers_diverge_on(&query, &options) {
            continue;
        }
        // Their pick, scored on my scale. If it is essentially tied with mine,
        // the two engines ranked the same evidence and broke a tie differently.
        let theirs_on_my_scale = mine
            .iter()
            .find(|scored| scored.node == their_best)
            .map_or(0.0, |scored| scored.score);
        let margin = (best.score - theirs_on_my_scale) / best.score.max(f32::EPSILON);
        let tolerance = quantization_tolerance(index.node_len(best.node))
            .max(quantization_tolerance(index.node_len(their_best)));
        if margin > tolerance {
            let address = |id| doc.node(id).map(|n| n.address.to_string());
            unexplained.push(format!(
                "{query:?}: mine {:?} ({:.4}) vs theirs {:?} ({:.4}), margin {:.1}%",
                address(best.node),
                best.score,
                address(their_best),
                theirs_on_my_scale,
                margin * 100.0,
            ));
        }
    }

    assert!(
        unexplained.is_empty(),
        "{} disagreements are neither near-ties nor tokenization differences:\n{}",
        unexplained.len(),
        unexplained.join("\n"),
    );
}

/// How much ranking difference tantivy's length encoding can produce on its own.
///
/// Tantivy stores a field's length in **one byte**, through the lookup table in
/// `fieldnorm/code.rs`. That table is exact to 40 and then widens:
///
/// ```text
///  248 ->  264   6.5%        344 ->  376   9.3%
///  280 ->  312  11.4%        440 ->  472   7.3%
/// ```
///
/// So for a node of a few hundred tokens tantivy simply cannot represent length
/// more finely than about a tenth, and a ranking difference below that is
/// unattributable — it may be quantization rather than any disagreement about
/// relevance. Below 40 the encoding is exact and only the stoplist differs, so
/// the tolerance there is tight enough to still catch a real scoring error.
///
/// Deriving the number from tantivy's own table rather than from the margins
/// this fixture happens to produce is what keeps the test from being fitted to
/// the one document it runs on.
fn quantization_tolerance(scoring_len: u32) -> f32 {
    if scoring_len <= 40 { 0.02 } else { 0.12 }
}

/// Whether the two analyzers are answering different questions for this query.
///
/// Two ways that happens, and the second is easy to miss:
///
/// **Query side.** Tantivy's default tokenizer keeps only alphanumeric runs, so
/// anything this analyzer preserves — enumerator parentheses, currency marks,
/// internal periods — is split by one engine and not the other.
///
/// **Document side.** A query can be identical under both analyzers and still
/// compare different things, because tantivy shredded an identifier in the
/// *text*. Section 1.2 of the fixture reads "Section 10.5 and 10.14 of the Stock
/// Purchase Agreement": tantivy indexes `10` and `14` there, so a query for `14`
/// matches a section that never mentions the number. Keeping `10.14` whole is
/// the behaviour this crate exists to provide, so any query carrying a digit is
/// outside what the oracle can adjudicate.
fn analyzers_diverge_on(query: &str, options: &AnalyzeOptions) -> bool {
    lawsearch::analyze(query, options).terms.iter().any(|term| {
        !term.surface.chars().all(char::is_alphanumeric)
            || term.surface.chars().any(|c| c.is_ascii_digit())
    })
}

/// Both engines must agree on which nodes contain a term at all.
///
/// Weaker than ranking and therefore far more diagnostic: scoring parameters
/// cannot cause a set difference. A node in one set and not the other means one
/// of the two indexes is wrong.
///
/// Restricted to single alphanumeric terms, where the two analyzers provably
/// agree on what the query *is*. Comparing membership for `(5)` would only
/// re-measure the tokenization difference the ranking test already accounts for.
#[test]
fn tantivy_agrees_on_which_nodes_contain_a_term() {
    let (doc, index) = build(REAL);
    let oracle = tantivy_oracle(&doc);
    let options = AnalyzeOptions::default();
    let params = lawsearch::Bm25Params::default();

    let mut compared = 0usize;
    for query in queries_from_vocabulary(&index, 200) {
        let analysis = lawsearch::analyze(&query, &options);
        if analysis.terms.len() != 1 || analyzers_diverge_on(&query, &options) {
            continue;
        }

        let mut mine: Vec<lawdoc::NodeId> =
            lawsearch::bm25::score(&index, &analysis, &options, &params)
                .into_iter()
                .map(|scored| scored.node)
                .collect();
        let mut theirs = oracle.ranked(&query);
        mine.sort_unstable();
        theirs.sort_unstable();

        let describe = |ids: &[lawdoc::NodeId]| {
            ids.iter()
                .filter_map(|&id| doc.node(id).map(|n| n.address.to_string()))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            mine,
            theirs,
            "matching set differs for {query:?}: mine {:?}, theirs {:?}",
            describe(&mine),
            describe(&theirs),
        );
        compared += 1;
    }

    // A test that silently skipped everything would pass forever. Unit 3's
    // vacuous-assertion lesson, applied to the harness itself.
    assert!(compared >= 20, "only {compared} queries were comparable");
}
