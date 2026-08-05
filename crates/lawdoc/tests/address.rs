//! Legal address parsing, formatting, and the traps in between.

#![allow(clippy::unwrap_used)]

use lawdoc::address::{Enumerator, from_roman, parse_enumerator, to_roman};
use lawdoc::{AddressPart, LegalAddress};

fn parse(text: &str) -> Option<String> {
    LegalAddress::parse(text).map(|a| a.to_string())
}

#[test]
fn parses_and_renders_common_forms() {
    let cases = [
        ("12.4", "12.4"),
        ("12", "12"),
        ("1.1.1", "1.1.1"),
        ("Section 12.4", "12.4"),
        ("SECTION 12.4", "12.4"),
        ("section 12.4", "12.4"),
        ("Sec. 12.4", "12.4"),
        ("§ 12.4", "12.4"),
        ("12.4.", "12.4"),
        ("12.4:", "12.4"),
        ("  12.4  ", "12.4"),
        ("12.4(b)", "12.4(b)"),
        ("12.4(b)(ii)", "12.4(b)(ii)"),
        ("12.4(b)(ii)(A)", "12.4(b)(ii)(A)"),
        ("Article IV", "IV"),
        ("ARTICLE IV", "IV"),
        ("Article 4", "4"),
    ];
    for (input, want) in cases {
        assert_eq!(parse(input).as_deref(), Some(want), "parsing {input:?}");
    }
}

/// Things that look like addresses and are not. Each of these appearing at the
/// start of a line in a real extraction is what makes a naive parser split a
/// sentence in half.
#[test]
fn rejects_non_addresses() {
    let cases = [
        "",
        "   ",
        "Assignment",
        "The Buyer shall",
        "1,250,000",
        "2026-01-01",
        "$1.5",
        "(",
        "()",
        "(  )",
        "12.4(",
        "12.4(b",
        "12.4()",
        "(zz)",
        "(ab)",
        "(1)",
        "abc",
    ];
    for input in cases {
        assert_eq!(parse(input), None, "should reject {input:?}");
    }
}

/// Roman numerals must round-trip and malformed ones must be rejected.
///
/// Strictness matters more than it looks: ordinary English words are built from
/// roman digits. A permissive reader turns `mix`, `did`, and `civil` into
/// numbers, and then any line starting with one becomes a heading.
#[test]
fn roman_numerals_are_strict() {
    for value in 1u32..=200 {
        assert_eq!(
            from_roman(&to_roman(value)),
            Some(value),
            "round trip failed for {value}"
        );
    }

    let malformed = [
        "iiii", "vv", "xxxx", "ic", "im", "vx", "lc", "dm", "iix", "viv", "", "abc", "i1",
    ];
    for input in malformed {
        assert_eq!(from_roman(input), None, "should reject roman {input:?}");
    }

    // English words built entirely from roman digits. The round-trip check
    // rejects them because their canonical rendering differs.
    for word in ["did", "civil", "mild", "dim", "lid", "mimic"] {
        assert_eq!(from_roman(word), None, "{word:?} is a word, not a numeral");
    }

    // `mix` is the exception, and it is not a bug: MIX really is 1009, and
    // rejecting it would mean rejecting a well-formed numeral. Safety comes
    // from elsewhere — a bare word is only read as an article number when the
    // line actually says `ARTICLE`, which `article_keyword_is_required` covers.
    assert_eq!(from_roman("mix"), Some(1009));
    assert_eq!(to_roman(1009), "MIX");
}

/// A word that happens to be a valid numeral must not become a heading on its
/// own. The `ARTICLE` keyword is what licenses reading a bare numeral.
#[test]
fn article_keyword_is_required_for_bare_numerals() {
    let doc = lawdoc::parse(
        "mix of remedies shall be available\nARTICLE IV\nIndemnification\n",
        &lawdoc::ParseOptions::default(),
    );
    let articles: Vec<&str> = doc
        .iter_nodes()
        .filter(|n| n.node_type == lawdoc::NodeType::Article)
        .map(|n| n.heading.as_deref().unwrap_or(""))
        .collect();
    assert_eq!(articles.len(), 1, "only the ARTICLE line is an article");
    assert!(
        doc.iter_nodes().any(|n| n.text.contains("mix of remedies")),
        "the `mix` line must survive as body text"
    );
}

/// The tokens legal in both schemes must be reported as ambiguous rather than
/// silently resolved, because only surrounding context can decide.
///
/// The doubled forms are ambiguous for the same reason the single letters are.
/// `(ii)` is roman 2 and also the doubled ninth letter; `(cc)` is roman 200 and
/// the doubled third. Real definition lists reach both.
#[test]
fn dual_scheme_tokens_are_flagged_ambiguous() {
    for token in [
        "i", "v", "x", "I", "V", "X", // single letters
        "ii", "xx", "cc", "mm", "II", "XX", // doubled letters that are also numerals
    ] {
        assert!(
            matches!(parse_enumerator(token), Some(Enumerator::Ambiguous { .. })),
            "{token:?} should be ambiguous"
        );
    }
}

/// Alphabetic enumerators continue past `(z)` by doubling, which is what
/// drafters write and what CUAD definition sections actually contain.
#[test]
fn alphabetic_enumerators_continue_past_z_by_doubling() {
    use lawdoc::address::{alpha_ordinal, alpha_string};

    let cases = [("a", 1u32), ("z", 26), ("aa", 27), ("bb", 28), ("zz", 52)];
    for (token, ordinal) in cases {
        assert_eq!(alpha_ordinal(token), Some(ordinal), "ordinal for {token:?}");
        assert_eq!(alpha_string(ordinal), token, "rendering of {ordinal}");
    }

    // Doubling only. `(ab)` is not the 28th label in any drafting convention.
    for token in ["ab", "ba", "abc", "aaa", "a1", ""] {
        assert_eq!(alpha_ordinal(token), None, "should reject {token:?}");
    }
}

/// Everything else is unambiguous in exactly one scheme.
#[test]
fn other_enumerators_are_certain() {
    let cases = [
        ("a", AddressPart::Alpha(1)),
        ("b", AddressPart::Alpha(2)),
        ("z", AddressPart::Alpha(26)),
        ("A", AddressPart::UpperAlpha(1)),
        ("aa", AddressPart::Alpha(27)),
        // Three or more roman digits cannot be a doubled letter, so these stay
        // unambiguous even after doubling support.
        ("iv", AddressPart::Roman(4)),
        ("xii", AddressPart::Roman(12)),
        ("iii", AddressPart::Roman(3)),
    ];
    for (token, want) in cases {
        assert_eq!(
            parse_enumerator(token),
            Some(Enumerator::Certain(want)),
            "enumerator {token:?}"
        );
    }
    // Multi-character non-roman is not an enumerator at all.
    for token in ["ab", "hello", "1", "a1", "", "abc"] {
        assert_eq!(parse_enumerator(token), None, "should reject {token:?}");
    }
}

/// A written address cannot settle an ambiguous enumerator, so lookup has to
/// consider both readings and let the document decide.
///
/// `parse` commits to the roman reading because that is the convention and
/// because it must agree with how the tree builder opens a new level. `parse_all`
/// exposes the alternative so `by_address` can find whichever the document
/// actually contains.
#[test]
fn parse_all_offers_both_readings_of_an_ambiguous_enumerator() {
    let readings = LegalAddress::parse_all("12.4(i)");
    let rendered: Vec<String> = readings.iter().map(ToString::to_string).collect();

    assert_eq!(
        readings.first().map(ToString::to_string),
        Some("12.4(i)".to_string()),
        "the conventional roman reading must come first"
    );
    assert_eq!(
        readings.len(),
        2,
        "expected both readings, got {rendered:?}"
    );
    assert_ne!(
        readings[0].parts(),
        readings[1].parts(),
        "the two readings must differ structurally even though both render \
         as {rendered:?}"
    );

    // An unambiguous address has exactly one reading.
    assert_eq!(LegalAddress::parse_all("12.4(b)").len(), 1);
    assert_eq!(LegalAddress::parse_all("12.4").len(), 1);
    assert!(LegalAddress::parse_all("not an address").is_empty());
}

/// The alphabetic reading must be reachable when that is what the document used.
#[test]
fn lookup_finds_the_reading_the_document_actually_used() {
    // A list that reached `(h)` makes the next `(i)` alphabetic.
    let alpha_doc = lawdoc::parse(
        "12.4 Assignment. Text:\n\n(g) a;\n\n(h) b;\n\n(i) c;\n",
        &lawdoc::ParseOptions::default(),
    );
    assert!(
        alpha_doc.by_address("12.4(i)").is_some(),
        "could not resolve an alphabetic (i)"
    );

    // A level opening at `(i)` is roman.
    let roman_doc = lawdoc::parse(
        "12.4 Assignment. Text:\n\n(i) a;\n\n(ii) b;\n",
        &lawdoc::ParseOptions::default(),
    );
    assert!(
        roman_doc.by_address("12.4(i)").is_some(),
        "could not resolve a roman (i)"
    );
    assert!(
        roman_doc.by_address("12.4(ii)").is_some(),
        "could not resolve a roman (ii)"
    );
}

#[test]
fn ancestry_is_strict_and_prefix_based() {
    let a = LegalAddress::parse("12").unwrap();
    let b = LegalAddress::parse("12.4").unwrap();
    let c = LegalAddress::parse("12.4(b)").unwrap();
    let other = LegalAddress::parse("13.4").unwrap();

    assert!(a.is_ancestor_of(&b));
    assert!(a.is_ancestor_of(&c));
    assert!(b.is_ancestor_of(&c));

    assert!(!b.is_ancestor_of(&a));
    assert!(!a.is_ancestor_of(&a), "ancestry must be strict");
    assert!(!a.is_ancestor_of(&other));
    assert!(!other.is_ancestor_of(&c));

    // `1` must not be an ancestor of `12`. Prefix on *parts*, not on text.
    let one = LegalAddress::parse("1").unwrap();
    let twelve = LegalAddress::parse("12").unwrap();
    assert!(!one.is_ancestor_of(&twelve));
}

#[test]
fn parent_and_child_are_inverse() {
    let base = LegalAddress::parse("12.4").unwrap();
    let child = base.child(AddressPart::Alpha(2));
    assert_eq!(child.to_string(), "12.4(b)");
    assert_eq!(child.parent(), Some(base.clone()));
    assert_eq!(base.depth(), 2);
    assert_eq!(child.depth(), 3);
    assert_eq!(LegalAddress::root().parent(), None);
    assert!(LegalAddress::root().is_root());
}

/// Formatting must round-trip through parsing for every form we emit.
#[test]
fn display_round_trips_through_parse() {
    let cases = [
        "12",
        "12.4",
        "1.1.1",
        "12.4(b)",
        "12.4(b)(ii)",
        "12.4(b)(ii)(A)",
    ];
    for text in cases {
        let parsed = LegalAddress::parse(text).unwrap();
        let rendered = parsed.to_string();
        assert_eq!(rendered, text);
        assert_eq!(
            LegalAddress::parse(&rendered),
            Some(parsed),
            "re-parsing {rendered:?} changed the address"
        );
    }
}
