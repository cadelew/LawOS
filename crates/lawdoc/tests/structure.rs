//! Structure recovery: the tree, the traps, and survival of real extraction.

#![allow(clippy::unwrap_used)]

use lawdoc::{LawDocument, NodeType, ParseOptions, parse};

const CLEAN: &str = include_str!("fixtures/clean_agreement.txt");
const EXTRACTED: &str = include_str!("fixtures/extracted_agreement.txt");

fn doc(text: &str) -> LawDocument {
    parse(text, &ParseOptions::default())
}

fn addresses(doc: &LawDocument) -> Vec<String> {
    doc.iter_nodes()
        .filter(|n| !n.address.is_root())
        .map(|n| n.address.to_string())
        .collect()
}

// --- basic structure ---------------------------------------------------

#[test]
fn recovers_the_expected_addresses() {
    let doc = doc(CLEAN);
    let found = addresses(&doc);
    for want in [
        "I",
        "1.1",
        "1.2",
        "1.3",
        "II",
        "2.1",
        "2.2",
        "XII",
        "12.4",
        "12.4(a)",
        "12.4(b)",
        "12.4(b)(i)",
        "12.4(b)(ii)",
        "12.4(b)(iii)",
        "12.5",
        "12.6",
    ] {
        assert!(
            found.contains(&want.to_string()),
            "missing {want}; got {found:?}"
        );
    }
}

#[test]
fn direct_address_lookup_resolves_without_search() {
    let doc = doc(CLEAN);
    for query in ["12.4", "Section 12.4", "§ 12.4", "12.4(b)(ii)"] {
        assert!(
            doc.by_address(query).is_some(),
            "could not resolve {query:?}"
        );
    }
    assert!(doc.by_address("99.9").is_none());
    assert!(doc.by_address("not an address").is_none());
}

#[test]
fn headings_are_captured_inline_and_on_the_next_line() {
    let doc = doc(CLEAN);
    assert_eq!(
        doc.by_address("12.4").unwrap().heading.as_deref(),
        Some("Assignment")
    );
    assert_eq!(
        doc.by_address("12.5").unwrap().heading.as_deref(),
        Some("Governing Law")
    );

    // Article titles sit on the line after the numeral.
    let article = doc
        .iter_nodes()
        .find(|n| n.node_type == NodeType::Article && n.address.to_string() == "I")
        .unwrap();
    assert_eq!(article.heading.as_deref(), Some("Definitions"));
}

#[test]
fn section_body_excludes_the_heading() {
    let doc = doc(CLEAN);
    let node = doc.by_address("12.5").unwrap();
    assert!(
        node.text.starts_with("This Agreement is governed"),
        "got {:?}",
        node.text
    );
    assert!(!node.text.contains("Governing Law"));
}

#[test]
fn collapsed_run_in_sections_become_independent_legal_nodes() {
    let source = "19.3.1 Divert or attempt to divert any customer. \
                  19.3.2 Employ or seek to employ any person employed by us. \
                  19.3.3 Own or operate a Competitive Business.";
    let parsed = doc(source);
    let found = addresses(&parsed);
    assert!(found.contains(&"19.3.1".to_owned()), "got {found:?}");

    assert_eq!(
        parsed.by_address("19.3.1").unwrap().text,
        "Divert or attempt to divert any customer."
    );
    assert_eq!(
        parsed.by_address("19.3.2").unwrap().text,
        "Employ or seek to employ any person employed by us."
    );
    assert_eq!(
        parsed.by_address("19.3.3").unwrap().text,
        "Own or operate a Competitive Business."
    );
}

#[test]
fn run_in_section_on_a_continuation_line_starts_a_new_chunk() {
    let source = "1.1 First Clause. The first clause begins here.\n\
                  Its final sentence is here. 1.2 Second Clause. The second clause is separate.";
    let parsed = doc(source);
    assert!(
        parsed
            .by_address("1.1")
            .unwrap()
            .text
            .contains("final sentence")
    );
    assert_eq!(
        parsed.by_address("1.2").unwrap().text,
        "The second clause is separate."
    );
}

#[test]
fn deeply_numbered_lowercase_provisions_are_structural() {
    let source = "19.5 Post-Term. The following restrictions apply: \
                  19.5.1 you will not transfer the location; \
                  19.5.2 you will not solicit customers.";
    let parsed = doc(source);
    assert_eq!(
        parsed.by_address("19.5.1").unwrap().text,
        "you will not transfer the location;"
    );
    assert_eq!(
        parsed.by_address("19.5.2").unwrap().text,
        "you will not solicit customers."
    );
}

#[test]
fn numbers_and_cross_references_inside_a_run_in_clause_do_not_split() {
    let source = "1.1 Effective Date. This Agreement is dated April 2, 2020. \
                  See Section 19.3.2 for the separate restriction.";
    let parsed = doc(source);
    let section = parsed.by_address("1.1").unwrap();
    assert!(section.text.contains("April 2, 2020"));
    assert!(section.text.contains("Section 19.3.2"));
    assert!(parsed.by_address("19.3.2").is_none());
}

// --- the (i) ambiguity -------------------------------------------------

/// `(i)` opening a new level is roman, not the ninth letter.
#[test]
fn leading_i_opens_a_roman_run() {
    let doc = doc(CLEAN);
    let found = addresses(&doc);
    assert!(found.contains(&"12.4(b)(i)".to_string()));
    assert!(found.contains(&"12.4(b)(ii)".to_string()));
    assert!(
        !found.iter().any(|a| a == "12.4(b)(a)"),
        "roman run was misread as alphabetic"
    );
}

/// `(i)` directly after `(h)` continues the alphabet.
#[test]
fn i_after_h_continues_the_alphabetic_run() {
    let text = "\
12.4 Assignment. The following apply:

(g) first item;

(h) second item;

(i) third item;

(j) fourth item.
";
    let found = addresses(&doc(text));
    for want in ["12.4(g)", "12.4(h)", "12.4(i)", "12.4(j)"] {
        assert!(
            found.contains(&want.to_string()),
            "missing {want}; got {found:?}"
        );
    }
}

/// `(v)` after `(u)` is a letter; `(v)` after `(iv)` is five.
#[test]
fn v_resolves_from_context_in_both_directions() {
    let alpha = addresses(&doc("12.4 Heading. Text:\n\n(t) a;\n\n(u) b;\n\n(v) c;\n"));
    assert!(alpha.contains(&"12.4(v)".to_string()), "got {alpha:?}");

    let roman = addresses(&doc(
        "12.4 Heading. Text:\n\n(iii) a;\n\n(iv) b;\n\n(v) c;\n",
    ));
    assert!(roman.contains(&"12.4(v)".to_string()), "got {roman:?}");
    // Both render `(v)`; what matters is that the run stayed in one scheme and
    // did not open a spurious nesting level.
    assert_eq!(
        roman.iter().filter(|a| a.starts_with("12.4(")).count(),
        3,
        "roman run should be three siblings, got {roman:?}"
    );
}

// --- false positives ---------------------------------------------------

/// Every one of these appears at line start in real extractions and must not
/// become a heading. A false heading splits a sentence in half, silently.
#[test]
fn prose_that_looks_like_headings_is_rejected() {
    let cases = [
        "1.5 million in damages shall be payable to Buyer.",
        "Section 12.4 provides that assignment requires consent.",
        "2026 was the year of formation.",
        "50% of the voting securities were transferred.",
        "1,250,000 dollars is the cap.",
    ];
    for text in cases {
        let doc = doc(text);
        let headings: Vec<String> = doc
            .iter_nodes()
            .filter(|n| matches!(n.node_type, NodeType::Section | NodeType::Article))
            .map(|n| n.address.to_string())
            .collect();
        assert!(
            headings.is_empty(),
            "{text:?} was misread as structure: {headings:?}"
        );
    }
}

/// Text mid-paragraph must never be promoted, however it is shaped.
#[test]
fn cross_references_inside_body_text_are_not_headings() {
    let text = "\
12.4 Assignment. Neither party may assign except as set forth in
Section 12.5 and subject to (a) consent and (b) notice.
";
    let doc = doc(text);
    let found = addresses(&doc);
    assert!(found.contains(&"12.4".to_string()));
    assert!(
        !found.contains(&"12.5".to_string()),
        "a cross-reference became a section: {found:?}"
    );
    // `(a)` and `(b)` appear mid-line, not at line start, so they are prose.
    assert!(!found.contains(&"12.4(a)".to_string()), "got {found:?}");
}

// --- tree invariants ---------------------------------------------------

#[test]
fn tree_is_well_formed() {
    for source in [CLEAN, EXTRACTED] {
        let doc = doc(source);

        assert_eq!(doc.root().node_type, NodeType::Root);
        assert!(doc.root().parent.is_none());

        for node in &doc.nodes {
            // Parent and child links agree in both directions.
            if let Some(parent) = node.parent {
                assert!(
                    doc.node(parent).unwrap().children.contains(&node.id),
                    "{} is not listed as a child of {}",
                    node.id,
                    parent
                );
            }
            for &child in &node.children {
                assert_eq!(
                    doc.node(child).unwrap().parent,
                    Some(node.id),
                    "child {child} disagrees about its parent"
                );
            }
            // Spans are ordered and in bounds.
            assert!(node.span.0 <= node.span.1, "inverted span on {}", node.id);
        }

        // No cycles: every node reaches the root in bounded steps.
        for node in doc.iter_nodes() {
            let ancestors = doc.ancestors(node.id);
            assert!(
                ancestors.len() < doc.nodes.len(),
                "cycle detected above {}",
                node.id
            );
            assert_eq!(
                ancestors.last(),
                Some(&lawdoc::NodeId(0)),
                "{} does not reach the root",
                node.id
            );
        }
    }
}

/// Addresses must nest with tree position for numeric paths.
#[test]
fn child_addresses_extend_parent_addresses() {
    let doc = doc(CLEAN);
    for node in doc.iter_nodes() {
        let Some(parent) = node.parent else { continue };
        let parent_address = &doc.node(parent).unwrap().address;
        if parent_address.is_root() || node.address.is_root() {
            continue;
        }
        // Articles number independently of the sections they contain, so the
        // containment is structural rather than lexical there.
        if doc.node(parent).unwrap().node_type == NodeType::Article {
            continue;
        }
        assert!(
            parent_address.is_ancestor_of(&node.address),
            "{} is a child of {} but its address does not extend it",
            node.address,
            parent_address
        );
    }
}

/// A section's meaning includes its subsections.
#[test]
fn text_with_descendants_includes_subsections() {
    let doc = doc(CLEAN);
    let section = doc.by_address("12.4").unwrap();
    let full = doc.text_with_descendants(section.id);
    assert!(full.contains("Neither party may assign"));
    assert!(full.contains("to an Affiliate"), "missing (a)");
    assert!(full.contains("acquiring entity assumes"), "missing (b)(i)");
    assert!(full.contains("no Event of Default"), "missing (b)(iii)");
    // Not a sibling's text.
    assert!(!full.contains("State of\nDelaware") && !full.contains("governed by"));
}

// --- definitions -------------------------------------------------------

#[test]
fn defined_terms_are_extracted_and_indexed() {
    let doc = doc(CLEAN);
    let terms = doc.defined_terms();
    assert!(terms.contains(&"Affiliate"), "got {terms:?}");
    assert!(terms.contains(&"Change of Control"), "got {terms:?}");

    let affiliate = doc.definition("affiliate").unwrap();
    assert_eq!(affiliate.node_type, NodeType::Definition);
    assert!(affiliate.text.contains("common control"));
    // Case-insensitive.
    assert_eq!(doc.definition("AFFILIATE").unwrap().id, affiliate.id);
}

/// Merely quoting a defined term must not register as defining it.
#[test]
fn using_a_term_is_not_defining_it() {
    let text = r#"
12.4 Assignment. The "Affiliate" referenced above shall remain liable.

12.5 Other. "Buyer" means Acme Holdings, Inc.
"#;
    let doc = doc(text);
    let terms = doc.defined_terms();
    assert!(terms.contains(&"Buyer"), "got {terms:?}");
    assert!(
        !terms.contains(&"Affiliate"),
        "a use was misread as a definition: {terms:?}"
    );
}

// --- survival of real extraction ---------------------------------------

/// The headline test for this unit: the same structure must come out of text
/// that has been through a PDF extractor, complete with running headers, Bates
/// stamps, page numbers, and a word hyphenated across a page break.
#[test]
fn extracted_text_yields_the_same_structure_as_clean_text() {
    let clean_addresses = addresses(&doc(CLEAN));
    let extracted_addresses = addresses(&doc(EXTRACTED));
    assert_eq!(
        clean_addresses, extracted_addresses,
        "extraction damage changed the recovered structure"
    );
}

#[test]
fn page_furniture_is_removed() {
    let doc = doc(EXTRACTED);
    let all_text: String = doc.iter_nodes().map(|n| n.text.as_str()).collect();
    for furniture in [
        "CONFIDENTIAL",
        "ATTORNEY WORK PRODUCT",
        "ACME-0000001",
        "Page 1 of 4",
        "Page 4 of 4",
    ] {
        assert!(
            !all_text.contains(furniture),
            "{furniture:?} survived into document text"
        );
    }
}

#[test]
fn hyphenation_across_a_page_break_is_repaired() {
    let doc = doc(EXTRACTED);
    let node = doc.by_address("12.4(a)").unwrap();
    assert!(
        node.text.contains("obligations hereunder"),
        "hyphenated word not rejoined: {:?}",
        node.text
    );
    assert!(!node.text.contains("obliga-"), "hyphen survived");
}

/// Furniture removal must not eat content that merely looks like furniture.
#[test]
fn short_repeated_content_lines_are_preserved() {
    let text = "\
12.1 Signatures.

Buyer:

Seller:

12.2 Counterparts. This Agreement may be executed in counterparts.
";
    let doc = doc(text);
    let all: String = doc.iter_nodes().map(|n| n.text.as_str()).collect();
    assert!(all.contains("Buyer:"), "signature block was stripped");
    assert!(all.contains("Seller:"), "signature block was stripped");
}

// --- edge cases --------------------------------------------------------

#[test]
fn handles_degenerate_inputs() {
    for text in ["", "\n", "   \n\n   \n", "\r\n\r\n", "no structure at all"] {
        let doc = doc(text);
        assert_eq!(doc.root().node_type, NodeType::Root);
        // Must not panic and must not invent structure.
        assert!(
            doc.iter_nodes().all(|n| n.node_type != NodeType::Section),
            "invented a section from {text:?}"
        );
    }
}

#[test]
fn handles_crlf_line_endings() {
    let lf = doc("12.4 Assignment. Neither party may assign.\n12.5 Notices. In writing.\n");
    let crlf = doc("12.4 Assignment. Neither party may assign.\r\n12.5 Notices. In writing.\r\n");
    assert_eq!(addresses(&lf), addresses(&crlf));
    assert_eq!(
        lf.by_address("12.4").unwrap().text,
        crlf.by_address("12.4").unwrap().text,
        "CRLF changed the extracted text"
    );
}

/// Numbering that restarts in a later article must not shadow the earlier node.
#[test]
fn duplicate_addresses_keep_the_first_and_stay_reachable() {
    let text = "\
ARTICLE I
First

1.1 Alpha. First occurrence.

ARTICLE II
Second

1.1 Beta. Second occurrence.
";
    let doc = doc(text);
    let first = doc.by_address("1.1").unwrap();
    assert!(
        first.text.contains("First occurrence"),
        "lookup returned the later duplicate: {:?}",
        first.text
    );
    // Both remain in the tree.
    let count = doc
        .iter_nodes()
        .filter(|n| n.address.to_string() == "1.1")
        .count();
    assert_eq!(count, 2, "the duplicate was dropped entirely");
}

#[test]
fn skipped_and_out_of_order_numbering_is_preserved_verbatim() {
    let text = "\
12.1 One. Text.

12.2 Two. Text.

12.7 Seven. Text.

12.4 Four. Text.
";
    let found = addresses(&doc(text));
    assert_eq!(found, vec!["12.1", "12.2", "12.7", "12.4"]);
}

/// Deep nesting must keep every level in the address.
#[test]
fn deep_nesting_is_addressable() {
    let text = "\
12.4 Assignment. Except:

(b) subject to:

(ii) provided that:

(A) written notice is given.
";
    let doc = doc(text);
    let deep = doc.by_address("12.4(b)(ii)(A)");
    assert!(
        deep.is_some(),
        "deep address unreachable; got {:?}",
        addresses(&doc)
    );
    assert!(deep.unwrap().text.contains("written notice"));
}

/// Every node's span must point at text that actually produced it.
#[test]
fn spans_map_back_into_the_cleaned_source() {
    let cleaned = lawdoc::clean(CLEAN, &lawdoc::CleanOptions::default());
    let doc = lawdoc::parse_cleaned(&cleaned);
    for node in doc.iter_nodes() {
        assert!(
            node.span.1 <= cleaned.text.len(),
            "{} span {:?} exceeds source length {}",
            node.id,
            node.span,
            cleaned.text.len()
        );
        assert!(
            cleaned.text.is_char_boundary(node.span.0),
            "span start splits a char"
        );
        assert!(
            cleaned.text.is_char_boundary(node.span.1),
            "span end splits a char"
        );
    }
}

/// Cleaned offsets must map back to raw offsets that land in the right place.
#[test]
fn cleaned_offsets_map_back_to_raw_source() {
    let cleaned = lawdoc::clean(EXTRACTED, &lawdoc::CleanOptions::default());
    let doc = lawdoc::parse_cleaned(&cleaned);

    let node = doc.by_address("12.5").unwrap();
    let (raw_start, _) = cleaned.raw_span(node.span);
    let window_end = (raw_start + 40).min(EXTRACTED.len());
    let window = &EXTRACTED[raw_start..window_end];
    assert!(
        window.contains("12.5") || window.contains("Governing"),
        "raw offset {raw_start} landed on {window:?}"
    );
}
