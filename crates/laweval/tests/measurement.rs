//! Whether the measurement itself is trustworthy.
//!
//! The pipeline being measured is tested elsewhere. These tests ask the prior
//! question: does the harness place its ground truth correctly, compare like with
//! like, and refuse to let an aggregate hide a collapse?

use std::path::Path;

use laweval::baseline::{ChunkOptions, chunk};
use laweval::corpus::Corpus;
use laweval::metrics::{Report, is_covered};
use lawsearch::analyze::AnalyzeOptions;

fn labels_path() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../artifacts/corpus/cuad-labels.json")
}

fn text_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../artifacts/corpus/CUAD_v1/full_contract_txt")
}

fn corpus() -> Corpus {
    Corpus::load(&labels_path()).unwrap_or_else(|e| panic!("{e}"))
}

/// Every labelled span must slice out of the contract at the offset it claims.
///
/// CUAD's `answer_start` is a *character* offset into a Python `str`; Rust
/// indexes bytes. Over the first 60 contracts, 529 of 1604 labels land at a
/// different byte offset than character offset, the largest by 180 bytes — so
/// this is not a theoretical hazard on this corpus, it is a third of the ground
/// truth. Reading them unconverted would misplace those labels, and the pipeline
/// would be blamed for the resulting miss.
///
/// This is the Unit 2 char-versus-byte bug arriving in the evaluation harness.
#[test]
fn every_label_slices_out_of_its_own_contract() {
    let corpus = corpus();
    let directory = text_dir();
    let mut checked = 0usize;

    for document in &corpus.documents {
        let Ok(text) = corpus.text(&directory, &document.title) else {
            continue;
        };
        let raw = text.as_bytes();
        assert_eq!(
            raw.len(),
            document.text_bytes,
            "{} changed since labels were built",
            document.title,
        );

        for (category, label) in &document.categories {
            for (start, end) in label.ranges() {
                assert!(
                    end <= raw.len(),
                    "{}/{category}: span {start}..{end} exceeds {} bytes",
                    document.title,
                    raw.len(),
                );
                assert!(
                    text.is_char_boundary(start) && text.is_char_boundary(end),
                    "{}/{category}: span {start}..{end} splits a character",
                    document.title,
                );
                assert!(!text[start..end].trim().is_empty());
                checked += 1;
            }
        }
    }

    assert!(checked > 500, "only {checked} labels were checked");
}

/// Annotations the prep script could not verify are counted, not hidden.
///
/// Silently dropping unmatched labels inflates recall by removing exactly the
/// cases a pipeline handles worst. The count has to survive into the report so a
/// reader can judge how much ground truth was discarded.
#[test]
fn rejected_labels_are_reported() {
    let corpus = corpus();
    assert!(corpus.labels_checked > 0);
    let rate = f64::from(u32::try_from(corpus.labels_mismatched).unwrap_or(u32::MAX))
        / f64::from(u32::try_from(corpus.labels_checked).unwrap_or(u32::MAX));
    assert!(
        rate < 0.05,
        "{} of {} labels rejected ({:.1}%) — the conversion is wrong, not the corpus",
        corpus.labels_mismatched,
        corpus.labels_checked,
        rate * 100.0,
    );
}

/// The corpus must actually contain ground-truth absences.
///
/// `is_impossible` marks a category genuinely missing from a contract. They are
/// the only honest test of the rule that a targeted miss may not become a claim
/// of absence, so a corpus without them cannot test it at all.
#[test]
fn the_corpus_contains_ground_truth_absences() {
    let corpus = corpus();
    let absent = corpus.absent().count();
    assert!(absent > 100, "only {absent} absence labels");
    let answerable = corpus.answerable().count();
    assert!(answerable > 100, "only {answerable} answerable labels");
}

/// Recall is measured against the union of retrieved ranges, and a gap defeats it.
///
/// The first version of this test asserted that two abutting halves are *not*
/// recall — "the split point is where the condition sits". That was wrong, and
/// wrong in the direction that quietly punishes precise retrieval: both halves
/// are in the evidence package, so the model reads the clause whole. What
/// actually breaks a clause is a *hole*, not a seam.
///
/// Getting this backwards cost the section-first pipeline most of its score on
/// long-label categories, because it returns many small exact nodes where the
/// baseline returns one window big enough to swallow the label entire.
#[test]
fn recall_is_measured_against_the_union_of_retrieved_ranges() {
    let label = (100usize, 200usize);

    assert!(is_covered(label, &[(90, 210)]), "containment is recall");
    assert!(is_covered(label, &[(100, 200)]), "exact match is recall");

    assert!(!is_covered(label, &[(90, 150)]), "a prefix is not recall");
    assert!(!is_covered(label, &[(150, 210)]), "a suffix is not recall");
    assert!(!is_covered(label, &[]), "nothing retrieved is not recall");

    assert!(
        is_covered(label, &[(90, 150), (150, 210)]),
        "abutting ranges are contiguous text and the model sees both",
    );
    assert!(
        is_covered(label, &[(150, 210), (90, 150)]),
        "and order of retrieval must not matter",
    );
    assert!(
        is_covered(label, &[(90, 160), (140, 210)]),
        "overlapping ranges merge",
    );

    assert!(
        !is_covered(label, &[(90, 149), (151, 210)]),
        "a one-byte hole is still a hole, and it is where the proviso lives",
    );
    assert!(
        !is_covered(label, &[(0, 50), (250, 300)]),
        "ranges elsewhere in the document cover nothing",
    );

    // Degenerate ranges must not merge into coverage they do not provide.
    assert!(
        !is_covered(label, &[(150, 150)]),
        "an empty range covers nothing"
    );
    assert!(
        !is_covered(label, &[(100, 100), (200, 200)]),
        "two empty ranges do not span the gap between them",
    );
}

/// An aggregate that improves while a category collapses must still show the
/// collapse.
///
/// CUAD's categories are wildly imbalanced, and the aggregate is the number that
/// gets quoted. A report that only exposed the mean would let recall on rare but
/// material clauses fall to zero invisibly.
#[test]
fn recall_is_reported_per_category_not_only_in_aggregate() {
    let mut report = Report::default();
    // A common category doing well.
    for _ in 0..90 {
        report.record("Governing Law", &[(0, 10)], &[(0, 10)], 100);
    }
    // A rare, material one doing badly.
    for _ in 0..10 {
        report.record("Change of Control", &[(0, 10)], &[(50, 60)], 100);
    }

    assert!(
        report.overall_recall() > 0.85,
        "the aggregate looks healthy: {:.2}",
        report.overall_recall(),
    );

    let weak = report.weakest(0.5);
    assert_eq!(weak.len(), 1);
    assert_eq!(weak[0].0, "Change of Control");
    assert!((weak[0].1 - 0.0).abs() < f64::EPSILON);

    let per_category = &report.categories["Change of Control"];
    assert_eq!(per_category.recalled, 0);
    assert_eq!(per_category.labelled, 10);
}

/// Chunk spans must slice out of the text they were cut from.
#[test]
fn chunk_spans_are_exact() {
    let text = "The Supplier — “Acme” — shall deliver 契約の条項 within 30 days' notice. \
                Payment of $1,000,000 is due under Section 12.4(b)(ii) hereof.";
    let options = ChunkOptions {
        size: 6,
        overlap: 2,
    };
    let chunks = chunk(text, &options, &AnalyzeOptions::default());
    assert!(chunks.len() > 2, "expected several windows");
    for window in &chunks {
        assert_eq!(&text[window.span.0..window.span.1], window.text);
        assert!(text.is_char_boundary(window.span.0));
        assert!(text.is_char_boundary(window.span.1));
    }
}

/// Consecutive chunks must overlap, and the whole text must be reachable.
#[test]
fn chunks_overlap_and_cover_the_document() {
    let text = (0..300)
        .map(|n| format!("word{n}"))
        .collect::<Vec<_>>()
        .join(" ");
    let options = ChunkOptions {
        size: 50,
        overlap: 10,
    };
    let chunks = chunk(&text, &options, &AnalyzeOptions::default());

    assert!(chunks.len() > 1);
    for pair in chunks.windows(2) {
        let [a, b] = pair else { continue };
        assert!(
            b.span.0 < a.span.1,
            "windows {:?} and {:?} do not overlap, so a clause on the boundary is lost",
            a.span,
            b.span,
        );
    }
    let last = chunks.last().expect("non-empty");
    assert!(
        last.span.1 >= text.trim_end().len(),
        "the tail of the document was never chunked",
    );
}

/// Degenerate inputs must not panic or loop.
#[test]
fn chunking_handles_degenerate_input() {
    let options = AnalyzeOptions::default();
    for text in ["", "   ", "one"] {
        let chunks = chunk(text, &ChunkOptions::default(), &options);
        assert!(
            chunks.len() <= 1,
            "{text:?} produced {} chunks",
            chunks.len()
        );
    }
    // Overlap larger than the window must still make progress.
    let text = (0..50)
        .map(|n| format!("w{n}"))
        .collect::<Vec<_>>()
        .join(" ");
    let chunks = chunk(
        &text,
        &ChunkOptions {
            size: 4,
            overlap: 99,
        },
        &options,
    );
    assert!(chunks.len() < 200, "stride collapsed and the loop ran away");
}

/// The prefill distribution must describe the run, not an idealisation of it.
///
/// This is what the runtime profiler's `--prompt-lengths` is set from, so an
/// error here silently moves every kernel measurement to a shape the product
/// does not produce. The mean is deliberately not enough: the two runs below
/// share a mean and disagree about where the work is.
#[test]
fn prefill_distribution_reports_the_tail_the_mean_hides() {
    let span = [(0usize, 1usize)];

    let mut flat = Report::default();
    for _ in 0..20 {
        flat.record("Governing Law", &span, &[(0, 1)], 3_000);
    }

    let mut skewed = Report::default();
    for _ in 0..19 {
        skewed.record("Governing Law", &span, &[(0, 1)], 1_000);
    }
    skewed.record("Change Of Control", &span, &[(0, 1)], 41_000);

    // Same mean, 3000 tokens. Nothing else is the same.
    assert!((flat.mean_prefill() - skewed.mean_prefill()).abs() < 1e-9);

    let flat = flat.prefill_distribution().expect("20 questions recorded");
    let skewed = skewed
        .prefill_distribution()
        .expect("20 questions recorded");
    assert_eq!(flat.p50, 3_000);
    assert_eq!(flat.p95, 3_000);
    assert_eq!(skewed.p50, 1_000);
    assert_eq!(skewed.max, 41_000);
    assert_eq!(skewed.questions, 20);
}

/// An empty run has no operating point, and must not report zeros as one.
#[test]
fn prefill_distribution_of_an_empty_run_is_absent() {
    assert!(Report::default().prefill_distribution().is_none());
}

/// A single question is its own median and its own tail.
#[test]
fn prefill_distribution_of_one_question() {
    let mut report = Report::default();
    report.record("Governing Law", &[(0, 1)], &[(0, 1)], 4_096);
    let one = report
        .prefill_distribution()
        .expect("one question recorded");
    assert_eq!(
        (one.min, one.p50, one.p95, one.max),
        (4_096, 4_096, 4_096, 4_096)
    );
}
