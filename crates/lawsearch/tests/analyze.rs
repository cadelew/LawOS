//! Legal tokenization: the rules a general-purpose analyzer gets wrong.

use lawsearch::analyze::{
    AnalyzeOptions, AnalyzeWarning, DEFAULT_STOPLIST, NEVER_STOP, Term, analyze,
};

const REAL: &str = include_str!("../../lawdoc/tests/fixtures/real_extraction.txt");

fn terms(text: &str) -> Vec<String> {
    analyze(text, &AnalyzeOptions::default())
        .terms
        .into_iter()
        .map(|t| t.surface)
        .collect()
}

/// Legal identifiers are single units, not sequences of words.
///
/// Every one of these is shredded by a Unicode word-boundary tokenizer, and the
/// shredded pieces are common enough to match everywhere. `12.4(b)(ii)` becomes
/// `12`, `4`, `b`, `ii` — four terms of which three are near-worthless and one
/// is a roman numeral colliding with the pronoun-free abbreviation for `ii`.
#[test]
fn legal_identifiers_survive_as_single_terms() {
    let cases: &[(&str, &[&str])] = &[
        ("Section 12.4(b)(ii)", &["Section", "12.4(b)(ii)"]),
        (
            "a UCC-1 financing statement",
            &["a", "UCC-1", "financing", "statement"],
        ),
        (
            "not to exceed $1,000,000",
            &["not", "to", "exceed", "$1,000,000"],
        ),
        ("upon 30 days' notice", &["upon", "30", "days'", "notice"]),
        (
            "the Buyer's obligations",
            &["the", "Buyer's", "obligations"],
        ),
        ("increase of 5.5%", &["increase", "of", "5.5%"]),
        ("e.g. a merger", &["e.g.", "a", "merger"]),
        ("in Q4 2019", &["in", "Q4", "2019"]),
        ("Exhibit A-1 hereto", &["Exhibit", "A-1", "hereto"]),
    ];
    for (input, expected) in cases {
        assert_eq!(&terms(input), expected, "analyzing {input:?}");
    }
}

/// Every address the parser can produce must be one searchable term.
///
/// Property rather than a fixture list, and run over the real extraction so it
/// covers the address shapes that document actually contains — including the
/// doubled-letter enumerators `(aa)`..`(hh)` discovered during the Unit 5
/// reality check. Couples the analyzer to `LegalAddress`'s `Display`, so a
/// future change to address formatting cannot silently make every section
/// number unsearchable.
#[test]
fn every_address_in_the_corpus_analyzes_to_one_term() {
    let cleaned = lawdoc::clean(REAL, &lawdoc::CleanOptions::default());
    let doc = lawdoc::parse_cleaned(&cleaned);
    for node in doc.iter_nodes() {
        if node.address.is_root() {
            continue;
        }
        let written = node.address.to_string();
        let analyzed = terms(&written);
        assert_eq!(
            analyzed,
            vec![written.clone()],
            "address {written:?} did not survive analysis",
        );
    }
}

/// `Affiliate` and `affiliate` must remain distinguishable.
///
/// The defined term has a stipulated meaning that usually differs from the
/// English word, and the capital letter is the only thing marking it. Folding
/// for recall is right; discarding the signal entirely is not.
#[test]
fn capitalization_is_preserved_as_a_signal() {
    let analysis = analyze(
        "Affiliate means a company; an affiliate relationship is not enough.",
        &AnalyzeOptions::default(),
    );
    let hits: Vec<&Term> = analysis
        .terms
        .iter()
        .filter(|t| t.folded == "affiliate")
        .collect();
    assert_eq!(hits.len(), 2, "both spellings should be indexed");
    assert!(hits[0].was_capitalized, "the defined term is capitalized");
    assert!(!hits[1].was_capitalized, "the ordinary word is not");
    assert_eq!(hits[0].folded, hits[1].folded, "both share a lookup key");
}

/// The stoplist may not contain a word that inverts legal meaning.
///
/// Stated as an assertion rather than a comment because every off-the-shelf
/// English stoplist violates it, and the resulting failure is silent: a query
/// for `may not assign` quietly becomes `assign`.
#[test]
fn negation_words_are_never_stopwords() {
    for word in NEVER_STOP {
        assert!(
            !DEFAULT_STOPLIST.contains(word),
            "{word:?} is a stopword but changes what a clause means",
        );
    }
}

/// Stopped terms still occupy a position.
///
/// If they did not, removing `not` would close the gap and `may not assign`
/// would have the same position sequence as `may assign` — making the two
/// indistinguishable to phrase search.
#[test]
fn stopped_terms_still_consume_a_position() {
    let analysis = analyze("the Company may not assign", &AnalyzeOptions::default());
    let positions: Vec<u32> = analysis.terms.iter().map(|t| t.position).collect();
    assert_eq!(positions, vec![0, 1, 2, 3, 4]);
    let options = AnalyzeOptions::default();
    let scoring: Vec<&str> = analysis
        .scoring_terms(&options)
        .map(|t| t.surface.as_str())
        .collect();
    assert_eq!(scoring, vec!["Company", "may", "not", "assign"]);
}

/// Spans must locate the term in the text that was analyzed.
///
/// Byte offsets, never character offsets. This is Unit 2's failure arriving in a
/// new place, and it is the cheapest test in the crate: it catches every
/// off-by-one in the tokenizer's boundary handling.
#[test]
fn term_spans_slice_out_their_own_surface() {
    let text = "Le contrat — “Affiliate” — 契約の条項 §12.4(b) $1,000,000";
    let analysis = analyze(text, &AnalyzeOptions::default());
    assert!(!analysis.terms.is_empty(), "nothing was tokenized");
    for term in &analysis.terms {
        let slice = &text[term.span.clone()];
        let stripped: String = slice
            .chars()
            .filter(|c| !lawsearch::analyze::is_removable_format(*c))
            .collect();
        assert_eq!(
            stripped, term.surface,
            "span {:?} for {:?}",
            term.span, term.surface
        );
    }
}

/// A query typed with decomposed accents must match a composed document.
///
/// Unit 4 found the two tokenizers disagreeing on exactly this input. The same
/// gap reaches retrieval: `re\u{301}sume\u{301}` and `résumé` are different bytes
/// and the same word.
#[test]
fn decomposed_and_composed_forms_share_a_lookup_key() {
    let decomposed = analyze(
        "re\u{301}sume\u{301} of the guarantor",
        &AnalyzeOptions::default(),
    );
    let composed = analyze("résumé of the guarantor", &AnalyzeOptions::default());
    let folded =
        |a: lawsearch::Analysis| -> Vec<String> { a.terms.into_iter().map(|t| t.folded).collect() };
    assert_eq!(folded(decomposed), folded(composed));
}

/// A soft hyphen inside a word must not hide it from search.
///
/// Unit 2 established NFC is canonical-only: it composes decomposed accents but
/// leaves compatibility characters alone. U+00AD survives normalization, so
/// `indemni\u{ad}fication` stays unfindable unless stripped here — and PDF
/// extraction inserts these routinely.
#[test]
fn soft_hyphen_inside_a_term_is_findable() {
    let analysis = analyze(
        "indemni\u{ad}fication obligations",
        &AnalyzeOptions::default(),
    );
    assert_eq!(analysis.terms[0].folded, "indemnification");
    assert!(
        analysis
            .warnings
            .iter()
            .any(|w| matches!(w, AnalyzeWarning::FormatCharacterRemoved { .. })),
        "removal must be recorded, not silent",
    );
}

/// A homoglyph makes a term permanently unfindable, so it must be reported.
///
/// The Cyrillic `А` (U+0410) renders identically to Latin `A`. Nobody typing
/// `Agreement` will ever match it, and without a warning nothing in the pipeline
/// would ever say so — the document simply appears not to mention the word.
/// Plan §16.5.
#[test]
fn mixed_script_terms_are_flagged() {
    let analysis = analyze(
        "this \u{410}greement is binding",
        &AnalyzeOptions::default(),
    );
    assert!(
        analysis
            .warnings
            .iter()
            .any(|w| matches!(w, AnalyzeWarning::MixedScript { .. })),
        "expected a mixed-script warning, got {:?}",
        analysis.warnings,
    );
}

/// Degenerate inputs must not panic.
#[test]
fn handles_degenerate_input() {
    for input in ["", "   ", "\n\n", "—", "((()))", "\u{200b}"] {
        let analysis = analyze(input, &AnalyzeOptions::default());
        assert!(
            analysis.terms.iter().all(|t| t.span.start <= t.span.end),
            "inverted span on {input:?}",
        );
    }
}
