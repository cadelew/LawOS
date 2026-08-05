//! Behaviour the parser does not have yet, written as tests.
//!
//! Every test here is `#[ignore]`d with a note naming what must be built. They
//! are not broken tests and they are not aspirations — each one encodes a failure
//! observed on a real document, in the form that will confirm the fix.
//!
//! Run them deliberately:
//!
//! ```text
//! cargo test -p lawdoc --test roadmap -- --ignored
//! ```
//!
//! The reason to write them now rather than when the work starts: the evidence is
//! in hand today. In three months the CUAD contract that exposed the
//! table-of-contents bug will be one file among five hundred, and the specific
//! shape of the failure — a section whose body is the page number `8` — will have
//! to be rediscovered.

use lawdoc::{CleanOptions, LawDocument, LegalGraph};

fn parse(raw: &str) -> LawDocument {
    let cleaned = lawdoc::clean(raw, &CleanOptions::default());
    lawdoc::parse_cleaned(&cleaned)
}

/// A table of contents must not become document structure.
///
/// # The failure, as observed
///
/// `DovaPharmaceuticalsInc_20181108_10-Q_EX-10.2` opens with 86 lines shaped like
/// `2.1 Engagement; Grant of Rights. 8`. The parser reads each as a section whose
/// heading is the title and whose body is the page number. Three things then go
/// wrong, in increasing order of damage:
///
/// 1. Dozens of junk nodes whose entire text is one or two digits.
/// 2. `LawDocument::new` keeps the *first* node per address, so every one of
///    these permanently shadows the real section further down. `by_address("2.1")`
///    returns the contents line forever.
/// 3. Retrieval scores them, and an evidence package fills with page numbers.
///
/// Affects 2 of 60 CUAD contracts — rare, but silent and total on those two.
///
/// # What a fix has to distinguish
///
/// A contents line from a genuine run-in heading. The signals available: a
/// trailing bare integer, a cluster of sibling lines sharing that shape, position
/// near the start of the document, and — the strongest — the same address
/// appearing again later with substantive text.
#[test]
#[ignore = "future: detect and drop a table of contents before building the tree"]
fn a_table_of_contents_does_not_become_sections() {
    let source = "\
DISTRIBUTION AGREEMENT

TABLE OF CONTENTS

ARTICLE 1 DEFINITIONS 1

1.1 Certain Definitions. 1

ARTICLE 2 RIGHTS AND OBLIGATIONS 8

2.1 Engagement; Grant of Rights. 8

2.2 Retention of Rights. 9

ARTICLE 1
DEFINITIONS

1.1
Certain Definitions. As used herein, the following terms have the meanings set
out below.

ARTICLE 2
RIGHTS AND OBLIGATIONS

2.1
Engagement; Grant of Rights. Dova hereby engages Valeant as its exclusive
distributor for the Territory.

2.2
Retention of Rights. Dova retains all rights not expressly granted.
";
    let doc = parse(source);

    let section = doc.by_address("2.1").expect("2.1 resolves");
    assert!(
        section.text.contains("exclusive"),
        "2.1 resolved to the contents line, not the provision: {:?}",
        section.text,
    );

    // No node may be nothing but a page number.
    for node in doc.iter_nodes() {
        let text = node.text.trim();
        assert!(
            text.is_empty() || !text.chars().all(|c| c.is_ascii_digit()),
            "{} at {} is a page number: {text:?}",
            node.id,
            node.address,
        );
    }
}

/// An amendment must supersede the clause it replaces, not sit beside it.
///
/// Plan §8.16 requires clause-level supersession with the version path retained
/// for audit. Today both texts land in the tree as unrelated nodes, so retrieval
/// can return the superseded language with nothing marking it stale — the failure
/// mode where an answer is well-cited and describes a contract that no longer
/// exists.
#[test]
#[ignore = "future: AMENDS/SUPERSEDES edges and an authority status per node"]
fn an_amendment_supersedes_the_clause_it_replaces() {
    let source = "\
1.
TERM
1.1
Duration. The term of this Agreement is three (3) years.

AMENDMENT NO. 1

A.1
Section 1.1 of the Agreement is hereby amended and restated to read: The term of
this Agreement is five (5) years.
";
    let doc = parse(source);
    let graph = LegalGraph::build(&doc);

    let original = doc.by_address("1.1").expect("1.1 exists").id;

    // First hurdle, and the one it currently trips on: an amendment's own
    // numbering is not a shape the address parser accepts.
    let amendment = doc
        .by_address("A.1")
        .unwrap_or_else(|| panic!("amendment clause A.1 did not parse as an address"))
        .id;

    let supersedes = graph
        .from(amendment)
        .any(|edge| edge.to.resolved() == Some(original));
    assert!(
        supersedes,
        "the amendment must point at the clause it restates",
    );
}

/// A table must be identifiable as one, not merely survive as loose lines.
///
/// Plan §16.2 and §16.5: a table cell can hold the only operative exception. The
/// bytes do currently land in the enclosing node — but only by accident, as
/// undifferentiated body text, which is not enough for three things the product
/// needs:
///
/// - citing a *cell* rather than the whole section;
/// - keeping a row intact when extraction breaks it across a page boundary;
/// - telling `$10,000` under `Enterprise` from `$10,000` under `Standard`.
///
/// Asserting only that the characters are present passes today and proves
/// nothing, which is what the first version of this test did.
#[test]
#[ignore = "future: a Table node type with row and cell structure in the IR"]
fn a_table_is_represented_as_a_table() {
    let source = "\
1.
FEES
1.1
Schedule. The following fees apply:

Tier          Monthly Fee     Notice Period
Standard      $1,000          30 days
Enterprise    $10,000         90 days

1.2
Payment. Fees are due within thirty days.
";
    let doc = parse(source);

    let table = doc
        .iter_nodes()
        .find(|node| format!("{:?}", node.node_type) == "Table");
    assert!(
        table.is_some(),
        "the fee schedule is body text; no node marks it as tabular",
    );
}

/// An exhaustive scan must see text that never reached a node.
///
/// Unit 5 measured 96% of cleaned bytes attached to a node on a real agreement.
/// The remaining 4% is invisible to every plan, including the exhaustive one that
/// is supposed to license a claim of absence. Either coverage reaches 100% or the
/// unattached bytes become a node of their own.
#[test]
#[ignore = "future: an Orphan node type, or a parser that attaches every byte"]
fn every_byte_of_cleaned_text_reaches_some_node() {
    let raw = include_str!("fixtures/real_extraction.txt");
    let cleaned = lawdoc::clean(raw, &CleanOptions::default());
    let doc = lawdoc::parse_cleaned(&cleaned);

    let attached: u32 = doc
        .iter_nodes()
        .map(|node| u32::try_from(node.text.len()).unwrap_or(u32::MAX))
        .sum();
    let total = u32::try_from(cleaned.text.len()).unwrap_or(u32::MAX);
    let coverage = f64::from(attached) / f64::from(total);
    assert!(
        coverage >= 0.99,
        "only {:.1}% of cleaned bytes reached a node; the rest cannot be searched",
        coverage * 100.0,
    );
}

/// Node identity must survive an unrelated edit elsewhere in the document.
///
/// `NodeId` is a `Vec` index, so inserting a recital renumbers everything after
/// it. Any citation, cache key, or audit record that outlives one parse is
/// therefore wrong, and wrong silently — the id still resolves, to a different
/// provision. Plan §8.17 pins a query to one revision precisely because this is
/// unsolved.
#[test]
#[ignore = "future: content-derived stable node identity, separate from Vec index"]
fn node_identity_survives_an_edit_elsewhere() {
    let base = "\
1.
SCOPE
1.1
Delivery. The Seller shall deliver the Goods.
2.
PAYMENT
2.1
Terms. Payment is due within thirty days.
";
    let with_recital = format!("WHEREAS the parties wish to trade;\n\n{base}");

    let before = parse(base);
    let after = parse(&with_recital);

    let id_before = before.by_address("2.1").expect("2.1").id;
    let id_after = after.by_address("2.1").expect("2.1").id;
    assert_eq!(
        id_before, id_after,
        "adding a recital renumbered section 2.1, invalidating every stored citation",
    );
}
