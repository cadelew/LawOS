//! Structure recovery against genuine PDF extractor output.
//!
//! # Why this file exists separately
//!
//! `structure.rs` uses fixtures I wrote, including a hand-authored simulation of
//! extraction damage. It passed comfortably — and then the first real document
//! broke the parser in three ways none of those fixtures anticipated. Writing
//! your own adversarial input tests the failures you already thought of.
//!
//! The fixture here is the opening of a real 40-page CUAD agreement
//! (Armstrong Flooring IP Agreement, SEC 8-K exhibit), extracted with `PyMuPDF`
//! and **not** edited afterwards. Regenerate with:
//!
//! ```sh
//! ./.venv/bin/python scripts/extract-pdf.py contract.pdf > out.txt
//! ```
//!
//! # What real extraction does that synthetic fixtures did not
//!
//! Section numbers sit alone on a line, separated from both their heading and
//! their body:
//!
//! ```text
//! 1.
//! DEFINITIONS AND INTERPRETATION
//! 1.1
//! Certain Definitions. As used herein, capitalized terms have the meaning …
//! (a)
//! "Arizona Assigned Copyrights" means all Copyrights …
//! ```
//!
//! Every regression below follows from that one layout difference.

#![allow(clippy::unwrap_used)]

use lawdoc::{LawDocument, NodeType, ParseOptions, parse};

const REAL: &str = include_str!("fixtures/real_extraction.txt");

fn doc() -> LawDocument {
    parse(REAL, &ParseOptions::default())
}

fn addresses(doc: &LawDocument) -> Vec<String> {
    doc.iter_nodes()
        .filter(|n| !n.address.is_root())
        .map(|n| n.address.to_string())
        .collect()
}

/// Regression: the furniture remover deleted the document's numbering.
///
/// With numbers on their own lines, `(a)` occurs once per subsection — dozens of
/// times in a definitions article. The repeat detector read that as a running
/// header and deleted every occurrence, and the page-number rule took `1.`
/// outright. The result was a document with no addresses at all, which is
/// indistinguishable from one that never had any.
#[test]
fn bare_enumerators_survive_furniture_removal() {
    let found = addresses(&doc());
    for want in ["1.1(a)", "1.1(b)", "1.1(c)"] {
        assert!(
            found.contains(&want.to_string()),
            "{want} was removed as page furniture; got {found:?}"
        );
    }
}

/// Regression: a bare page number became a section and adopted the subsections
/// that followed it.
///
/// The fix keys on the trailing period — drafting writes a top-level section as
/// `2.`, extractors emit a page number as `2`. Without it, definitions `(j)`
/// onward were reparented from `1.1` to a node named after page 2.
#[test]
fn page_numbers_do_not_become_sections() {
    let cleaned = lawdoc::clean(REAL, &lawdoc::CleanOptions::default());

    // The bare numbers between pages must be classified as furniture. Note the
    // document also has real sections `1.` through `5.`; only the periodless
    // forms are pages.
    let dropped_pages: Vec<&str> = cleaned
        .removed
        .iter()
        .filter(|r| r.reason == lawdoc::RemovalReason::PageNumber)
        .map(|r| r.text.trim())
        .collect();
    assert!(
        !dropped_pages.is_empty(),
        "no page numbers were recognized; the fixture spans page breaks"
    );

    let doc = lawdoc::parse_cleaned(&cleaned);

    // The real failure was structural: the definition run got split across
    // three parents as page numbers interrupted it. One contiguous run of
    // definitions must share one parent.
    let definition_parents: std::collections::BTreeSet<String> = doc
        .iter_nodes()
        .filter(|n| n.node_type == NodeType::Definition)
        .filter_map(|n| n.parent)
        .filter_map(|p| doc.node(p))
        .map(|p| p.address.to_string())
        .collect();
    assert_eq!(
        definition_parents,
        ["1.1".to_string()].into_iter().collect(),
        "the definition run was split across parents by page breaks"
    );

    // A page number promoted to a section arrives with no heading and no text.
    let empty_sections: Vec<String> = doc
        .iter_nodes()
        .filter(|n| n.node_type == NodeType::Section)
        .filter(|n| n.heading.is_none() && n.text.is_empty() && n.children.is_empty())
        .map(|n| n.address.to_string())
        .collect();
    assert!(
        empty_sections.is_empty(),
        "sections with no heading, text, or children look like promoted page \
         numbers: {empty_sections:?}"
    );
}

/// The same digit appears as both a section number and a page number in this
/// fixture, which is what makes the trailing-period rule necessary rather than
/// merely convenient.
///
/// Line 170 is `5.` opening section 5; line 175 is a bare `5` marking page 5,
/// immediately above the running footer. No rule based on the digit alone can
/// separate them.
#[test]
fn the_same_digit_is_both_a_section_and_a_page_number() {
    let cleaned = lawdoc::clean(REAL, &lawdoc::CleanOptions::default());
    let doc = lawdoc::parse_cleaned(&cleaned);

    let section_5 = doc
        .by_address("5")
        .expect("section 5 should exist, opened by `5.`");
    assert_eq!(
        section_5.heading.as_deref(),
        Some("GRANT OF PATENT LICENSE")
    );
    assert!(
        doc.by_address("5.1").is_some() && doc.by_address("5.2").is_some(),
        "section 5's subsections should survive the page break between them"
    );

    let dropped: Vec<&str> = cleaned
        .removed
        .iter()
        .filter(|r| r.reason == lawdoc::RemovalReason::PageNumber)
        .map(|r| r.text.trim())
        .collect();
    assert!(
        dropped.contains(&"5"),
        "the bare `5` page marker should be removed; dropped: {dropped:?}"
    );
}

/// Regression: headings were lost when the number sat on its own line.
///
/// `1.` / `DEFINITIONS AND INTERPRETATION` is a standalone title; `1.1` /
/// `Certain Definitions. As used herein…` is a run-in heading followed by
/// operative text. Both shapes appear in the same document.
#[test]
fn headings_are_recovered_from_the_following_line() {
    let doc = doc();

    let section_1 = doc.by_address("1").unwrap();
    assert_eq!(
        section_1.heading.as_deref(),
        Some("DEFINITIONS AND INTERPRETATION")
    );

    let section_1_1 = doc.by_address("1.1").unwrap();
    assert_eq!(section_1_1.heading.as_deref(), Some("Certain Definitions"));
    assert!(
        section_1_1.text.starts_with("As used herein"),
        "operative text was swallowed into the heading: {:?}",
        section_1_1.text
    );
}

/// Regression: definition lists run past `(z)` and the doubled forms were being
/// read as roman numerals.
///
/// `(cc)` is a valid roman numeral for 200, so it opened a spurious nesting
/// level at `1.1(z)(cc)` while `(aa)` and `(bb)` — not valid numerals — fell
/// through to body text and merged into the preceding definition.
#[test]
fn doubled_letter_enumerators_continue_the_run() {
    let found = addresses(&doc());
    for want in ["1.1(z)", "1.1(aa)", "1.1(bb)"] {
        assert!(
            found.contains(&want.to_string()),
            "missing {want}; got {found:?}"
        );
    }
    assert!(
        !found.iter().any(|a| a.starts_with("1.1(z)(")),
        "a doubled letter opened a spurious nesting level: {found:?}"
    );
}

/// The running footer repeats on every page and must not reach the text.
#[test]
fn repeated_page_footer_is_removed() {
    let doc = doc();
    let all: String = doc.iter_nodes().map(|n| n.text.as_str()).collect();
    assert!(
        !all.contains("Source: ARMSTRONG FLOORING"),
        "the per-page footer survived into document text"
    );
}

/// Definitions must be detected through real curly quotes, which is what
/// extractors emit — the straight-quote form in the synthetic fixture is the
/// easier case.
#[test]
fn defined_terms_are_extracted_from_curly_quoted_text() {
    let doc = doc();
    let terms = doc.defined_terms();
    for want in ["Arizona Assigned Copyrights", "Copyrights", "Know-How"] {
        assert!(terms.contains(&want), "missing definition {want:?}");
    }
    assert!(
        doc.definition("arizona assigned copyrights").is_some(),
        "case-insensitive lookup failed on a real definition"
    );
}

/// Almost all of the cleaned text must end up attached to some node.
///
/// A low number here means provisions are being dropped on the floor between
/// headings, which no per-address assertion would catch.
#[test]
fn nearly_all_text_lands_in_nodes() {
    let cleaned = lawdoc::clean(REAL, &lawdoc::CleanOptions::default());
    let doc = lawdoc::parse_cleaned(&cleaned);

    let in_nodes: usize = doc.iter_nodes().map(|n| n.text.len()).sum();
    // Integer comparison avoids a float cast lint and is exact.
    assert!(
        in_nodes * 100 > cleaned.text.len() * 90,
        "only {} of {} cleaned chars landed in nodes",
        in_nodes,
        cleaned.text.len()
    );
}

/// The tree invariants must hold on real input, not only on fixtures.
#[test]
fn tree_is_well_formed_on_real_extraction() {
    let doc = doc();
    for node in &doc.nodes {
        if let Some(parent) = node.parent {
            assert!(
                doc.node(parent).unwrap().children.contains(&node.id),
                "{} is not listed as a child of {parent}",
                node.id
            );
        }
        assert!(node.span.0 <= node.span.1, "inverted span on {}", node.id);
    }
    for node in doc.iter_nodes() {
        assert_eq!(
            doc.ancestors(node.id).last(),
            Some(&lawdoc::NodeId(0)),
            "{} does not reach the root",
            node.id
        );
    }
}

/// Spans must stay inside the cleaned source and on character boundaries.
#[test]
fn spans_are_valid_on_real_extraction() {
    let cleaned = lawdoc::clean(REAL, &lawdoc::CleanOptions::default());
    let doc = lawdoc::parse_cleaned(&cleaned);
    for node in doc.iter_nodes() {
        assert!(node.span.1 <= cleaned.text.len(), "span past end of source");
        assert!(cleaned.text.is_char_boundary(node.span.0));
        assert!(cleaned.text.is_char_boundary(node.span.1));
    }
}

/// Sanity floor on how much structure a real agreement should yield.
///
/// Deliberately loose. The point is to catch a change that silently collapses
/// recovery to nothing, not to pin an exact count that every parser improvement
/// would then have to update.
#[test]
fn recovers_a_plausible_amount_of_structure() {
    let doc = doc();
    let sections = doc
        .iter_nodes()
        .filter(|n| matches!(n.node_type, NodeType::Section))
        .count();
    let definitions = doc
        .iter_nodes()
        .filter(|n| n.node_type == NodeType::Definition)
        .count();

    assert!(sections >= 3, "only {sections} sections recovered");
    assert!(
        definitions >= 20,
        "only {definitions} definitions recovered"
    );
}
