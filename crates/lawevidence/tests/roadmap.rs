//! Retrieval and evidence behaviour that does not exist yet.
//!
//! `#[ignore]`d with a note naming what must be built. Run with:
//!
//! ```text
//! cargo test -p lawevidence --test roadmap -- --ignored
//! ```
//!
//! Several of these encode measurements taken on CUAD rather than guesses, so
//! the number to beat is written into the assertion.

use std::path::Path;

use lawdoc::{CleanOptions, LawDocument, LegalGraph};
use lawevidence::{AnswerOptions, CoverageMode};
use lawprompt::PromptCompiler;
use lawsearch::analyze::AnalyzeOptions;
use lawsearch::{DenseEncoder, DenseIndex, Index, SemanticError};
use lawtoken::LawTokenizer;

fn compiler() -> PromptCompiler {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../artifacts/tokenizer/qwen3-8b/tokenizer.json");
    let tokenizer = LawTokenizer::load(&path)
        .unwrap_or_else(|e| panic!("run scripts/fetch-tokenizer.sh first: {e}"));
    PromptCompiler::new(tokenizer).expect("escapable")
}

fn build(raw: &str) -> (LawDocument, LegalGraph, Index) {
    let cleaned = lawdoc::clean(raw, &CleanOptions::default());
    let document = lawdoc::parse_cleaned(&cleaned);
    let graph = LegalGraph::build(&document);
    let index = Index::build(&document, &AnalyzeOptions::default());
    (document, graph, index)
}

const ASSIGNMENT: &str = "\
1.
DEFINITIONS
1.1
\"Affiliate\" means any entity controlled by a Party.
2.
TRANSFER
2.1
Assignment. Neither Party may assign this Agreement without the prior written
consent of the other Party.
2.2
Permitted Transfers. Notwithstanding the foregoing, either Party may transfer
this Agreement to an Affiliate without consent.
";

/// A paraphrase must reach the clause that answers it.
///
/// The gap lexical retrieval cannot close, and the reason plan §8.9 specifies a
/// semantic retriever. `transfer` and `assign` are the same act in a contract and
/// share no characters; a question asking about one will not rank the clause
/// using the other.
///
/// Asserted on *ranking*, not on inclusion. A four-node fixture is small enough
/// that the package swallows the whole document, so "did it appear" passes
/// without retrieval having done anything — which is what the first version of
/// this test measured.
#[test]
fn a_paraphrase_ranks_the_clause_it_describes_first() {
    struct ConceptEncoder;

    fn encode(text: &str) -> Vec<f32> {
        let folded = text.to_lowercase();
        if folded.contains("assign") || folded.contains("hand this contract over") {
            vec![1.0, 0.0]
        } else {
            vec![0.0, 1.0]
        }
    }

    impl DenseEncoder for ConceptEncoder {
        fn model_id(&self) -> &str {
            "roadmap-concept-encoder-v1"
        }

        fn encode_documents(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>, SemanticError> {
            Ok(texts.iter().map(|text| encode(text)).collect())
        }

        fn encode_query(&mut self, query: &str) -> Result<Vec<f32>, SemanticError> {
            Ok(encode(query))
        }
    }

    let (document, graph, _index) = build(ASSIGNMENT);
    let mut encoder = ConceptEncoder;
    let dense = DenseIndex::build(&document, &mut encoder).expect("builds dense index");
    let answered = lawevidence::answer_with_retriever(
        &document,
        &graph,
        "Can the buyer hand this contract over to somebody else?",
        &compiler(),
        &AnswerOptions {
            max_seeds: 1,
            ..AnswerOptions::default()
        },
        |query| {
            lawsearch::search_semantic(
                &dense,
                &document,
                query,
                &AnalyzeOptions::default(),
                &mut encoder,
            )
        },
    )
    .expect("compiles");

    let assignment = document.by_address("2.1").expect("2.1 exists").id;
    assert_eq!(
        answered.seeds.first().copied(),
        Some(assignment),
        "`hand over` and `assign` are the same act and share no characters, so \
        lexical retrieval ranked something else first",
    );
    assert_eq!(answered.candidates[0].semantic_rank, Some(0));
}

/// A positive yes/no question searches the full index but packs only the most
/// relevant clauses. That can prove presence without pretending that a miss
/// proves absence.
#[test]
fn a_positive_yes_no_plan_packs_decisive_evidence_without_claiming_absence() {
    // A document with more nodes than the expansion budget admits.
    use std::fmt::Write as _;
    let mut source = String::from("1.\nSCOPE\n");
    for n in 1..=60 {
        let _ = writeln!(
            source,
            "1.{n}\nClause {n}. The parties agree to term number {n}."
        );
    }
    source.push_str("1.61\nSurvival. Confidentiality survives termination indefinitely.\n");

    let (document, graph, index) = build(&source);
    let answered = lawevidence::answer(
        &document,
        &graph,
        &index,
        "Does any provision survive termination?",
        &compiler(),
        &AnswerOptions::default(),
    )
    .expect("compiles");

    let survival = document.by_address("1.61").expect("1.61 exists").id;
    assert_eq!(answered.package.coverage, CoverageMode::Focused);
    assert!(
        answered.package.included().any(|node| node == survival),
        "the relevance shortlist did not retain the decisive clause",
    );
    assert!(
        answered.package.included().count() <= 12,
        "focused generation context should not contain every lexical match",
    );
    assert!(
        answered
            .prompt
            .rendered
            .contains("Evidence coverage: focused")
    );
}

/// Retrieval must not be dominated by node length on multi-term questions.
///
/// Measured on CUAD: a sixteen-term natural-language question about change of
/// control scored long definition text above the short operative clause, because
/// BM25 sums a contribution per matching term and length normalization at
/// `b = 0.75` does not offset sixteen of them. Recall on that category was 0.034
/// before seeds were capped, and capping is mitigation rather than a fix.
///
/// A fix means scoring that accounts for query length — coordination-style
/// normalization by the fraction of query terms matched, or per-term saturation
/// across the query rather than only within a node.
#[test]
fn a_long_question_does_not_rank_bulk_over_precision() {
    let source = "\
1.
DEFINITIONS
1.1
\"Change of Control\" means any merger, consolidation, sale of all or
substantially all assets, transfer of business, stock sale, assignment by
operation of law, or other transaction by which a party transfers control of its
business or assets to another party, together with any related notice or consent
requirement arising under this Agreement or applicable law.
2.
TERMINATION
2.1
Change of Control. Either Party may terminate on notice upon a Change of Control
of the other Party.
";
    let (document, graph, index) = build(source);
    let question = "Does one party have the right to terminate or is consent or notice \
                    required of the counterparty if such party undergoes a change of \
                    control, such as a merger, stock sale, transfer of all or \
                    substantially all of its assets or business, or assignment by \
                    operation of law?";

    let answered = lawevidence::answer(
        &document,
        &graph,
        &index,
        question,
        &compiler(),
        &AnswerOptions {
            max_seeds: 1,
            ..AnswerOptions::default()
        },
    )
    .expect("compiles");

    let operative = document.by_address("2.1").expect("2.1 exists").id;
    let first = answered.seeds.first().copied();
    assert_eq!(
        first,
        Some(operative),
        "the single best candidate was the definition, not the clause that answers the question",
    );
}

/// Two documents must be searchable as one package with precedence resolved.
///
/// Plan §8.16: the unit of analysis is a versioned document set, not one PDF. A
/// base agreement plus a schedule that modifies it cannot be answered from either
/// alone, and where the documents state a precedence rule the answer must follow
/// it — while an unstated conflict must be reported rather than silently decided.
#[test]
#[ignore = "future: multi-document packages with precedence (plan §8.16)"]
fn a_schedule_that_modifies_the_base_agreement_is_resolved() {
    // The API this needs does not exist yet: `answer` takes one document.
    let base = "\
1.
PAYMENT
1.1
Terms. Payment is due within thirty (30) days of invoice.
1.2
Precedence. In the event of conflict, the Schedule controls.
";
    let schedule = "\
SCHEDULE A
A.1
Payment. Notwithstanding Section 1.1, payment is due within sixty (60) days.
";
    let (document, _, _) = build(base);
    let (_schedule_doc, _, _) = build(schedule);

    assert!(
        document.by_address("A.1").is_some(),
        "a document set is not representable: the schedule parses as a separate tree",
    );
}

/// A package must be rebuildable from disk without reparsing the contract.
///
/// Plan §8.14. Indexes are in-memory today, so every question on a 500-page
/// agreement pays full compilation — the CUAD run rebuilds per document and
/// spends most of its wall time there. The gate is that a mounted package answers
/// without touching the source text.
#[test]
#[ignore = "future: .lawdoc package format, content-addressed and memory-mapped"]
fn a_compiled_package_survives_a_restart() {
    let (document, _, _) = build(ASSIGNMENT);
    let _ = document;
    panic!("no serialization: Index, LegalGraph, and LawDocument are memory-only");
}

/// Superseded language must never be returned as operative.
///
/// Plan §8.12 requires the context compiler to replace superseded nodes with the
/// current version while retaining the version path for audit. Nothing tracks
/// authority status today, so an amended clause and its replacement are equally
/// eligible — and the older one often matches a query better, being the text the
/// amendment was written against.
#[test]
#[ignore = "future: AuthorityStatus per node, honoured by the context compiler"]
fn superseded_text_is_never_primary_evidence() {
    let (document, graph, index) = build(ASSIGNMENT);
    let answered = lawevidence::answer(
        &document,
        &graph,
        &index,
        "May a party assign the agreement?",
        &compiler(),
        &AnswerOptions::default(),
    )
    .expect("compiles");

    let has_status = format!("{:?}", answered.package).contains("Authority");
    assert!(
        has_status,
        "an evidence package carries no authority status, so superseded text is \
         indistinguishable from operative text",
    );
}
