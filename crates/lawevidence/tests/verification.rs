//! Checking a model's citations against the evidence it was actually given.

use std::path::Path;

use lawdoc::{CleanOptions, LawDocument, LegalGraph};
use lawevidence::compile::CompileOptions;
use lawevidence::expand::{ExpansionLimits, expand};
use lawevidence::verify::{Claim, Verdict, claims_in, verify};
use lawprompt::PromptCompiler;
use lawtoken::LawTokenizer;

const SOURCE: &str = "\
1.
ASSIGNMENT
1.1
General. Neither party may assign this Agreement without prior written consent.
1.2
Notice. Any permitted assignment requires thirty days written notice.
2.
CONFIDENTIALITY
2.1
Secrecy. Each party shall keep the other's information confidential.
";

fn compiler() -> PromptCompiler {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../artifacts/tokenizer/qwen3-8b/tokenizer.json");
    let tokenizer = LawTokenizer::load(&path)
        .unwrap_or_else(|e| panic!("run scripts/fetch-tokenizer.sh first: {e}"));
    PromptCompiler::new(tokenizer).expect("tokenizer is escapable")
}

fn package_for(source: &str, addresses: &[&str]) -> (LawDocument, lawevidence::EvidencePackage) {
    let cleaned = lawdoc::clean(source, &CleanOptions::default());
    let doc = lawdoc::parse_cleaned(&cleaned);
    let graph = LegalGraph::build(&doc);
    let seeds: Vec<lawdoc::NodeId> = addresses
        .iter()
        .map(|a| doc.by_address(a).unwrap_or_else(|| panic!("{a}")).id)
        .collect();
    let reached = expand(&doc, &graph, &seeds, &ExpansionLimits::default());
    let package = lawevidence::compile(
        &doc,
        &graph,
        &reached,
        "May either party assign?",
        &compiler(),
        &CompileOptions::default(),
    )
    .expect("compiles");
    (doc, package)
}

/// A section number the document does not contain is rejected.
#[test]
fn a_fabricated_section_number_is_rejected() {
    let (doc, package) = package_for(SOURCE, &["1.1"]);
    let claims = vec![Claim {
        section: "99.9".to_string(),
        quote: None,
    }];
    let verdicts = verify(&doc, &package, None, &claims);
    assert_eq!(verdicts[0].1, Verdict::UnknownSection);
    assert!(!verdicts[0].1.is_supported());
}

/// A real section that was never shown to the model is rejected.
///
/// The subtler and likelier failure. The address exists, so any check that only
/// asks "is this a real section?" passes it — but the model did not read it here,
/// it produced it, and a citation to unread text is not evidence.
#[test]
fn a_real_section_outside_the_evidence_package_is_rejected() {
    let (doc, package) = package_for(SOURCE, &["1.1"]);
    let confidentiality = doc.by_address("2.1").expect("2.1 exists").id;
    assert!(
        !package.included().any(|node| node == confidentiality),
        "the fixture must actually leave 2.1 out of the package",
    );

    let claims = vec![Claim {
        section: "2.1".to_string(),
        quote: None,
    }];
    let verdicts = verify(&doc, &package, None, &claims);
    assert_eq!(
        verdicts[0].1,
        Verdict::OutsideEvidence {
            node: confidentiality
        },
    );
}

/// A quotation verifies through NFC and folded whitespace, but not through a
/// changed word.
///
/// Unit 2 proved decoding does not reproduce source bytes for decomposed
/// accents, and the extractor's line breaks carry no meaning. Requiring byte
/// equality would reject correct quotations for both reasons — and accepting
/// anything looser would let `may not assign` verify against `may assign`.
#[test]
fn quotes_verify_through_normalization_but_not_through_a_changed_word() {
    let (doc, package) = package_for(SOURCE, &["1.1"]);

    let exact = Claim {
        section: "1.1".to_string(),
        quote: Some("Neither party may assign this Agreement".to_string()),
    };
    assert!(verify(&doc, &package, None, &[exact])[0].1.is_supported());

    // Same words, whitespace mangled the way a line-wrapped copy would be.
    let rewrapped = Claim {
        section: "1.1".to_string(),
        quote: Some("Neither  party\n may   assign\tthis Agreement".to_string()),
    };
    assert!(
        verify(&doc, &package, None, &[rewrapped])[0]
            .1
            .is_supported(),
        "folded whitespace must still verify",
    );

    // One word changed, and it is the word that reverses the clause.
    let negated = Claim {
        section: "1.1".to_string(),
        quote: Some("Neither party may not assign this Agreement".to_string()),
    };
    let verdict = &verify(&doc, &package, None, &[negated])[0].1;
    assert!(
        matches!(verdict, Verdict::QuoteNotFound { .. }),
        "a quote differing by one word must fail, got {verdict:?}",
    );

    // A fabricated quotation that sounds like the clause.
    let invented = Claim {
        section: "1.1".to_string(),
        quote: Some("Assignment is permitted at the sole discretion of either party".to_string()),
    };
    assert!(matches!(
        verify(&doc, &package, None, &[invented])[0].1,
        Verdict::QuoteNotFound { .. }
    ));
}

/// A decomposed accent in the document verifies against a composed quotation.
#[test]
fn a_decomposed_source_verifies_against_a_composed_quote() {
    let source = "\
1.
GUARANTEE
1.1
Scope. The re\u{301}sume\u{301} of the guarantor shall be provided on request.
";
    let (doc, package) = package_for(source, &["1.1"]);
    let claim = Claim {
        section: "1.1".to_string(),
        quote: Some("The résumé of the guarantor".to_string()),
    };
    let verdict = &verify(&doc, &package, None, &[claim])[0].1;
    assert!(
        verdict.is_supported(),
        "NFC must bridge the two spellings, got {verdict:?}",
    );
}

/// A quote copied back in its escaped form still resolves to the source.
///
/// The model never saw the contract's bytes — it saw the escaped rendering. If it
/// quotes a passage containing a control lexeme, the quotation carries the escape
/// sequence and the contract does not. Un-escaping is by recorded range rather
/// than by pattern, because a document may legitimately contain the escape
/// sequence itself.
#[test]
fn a_quote_spanning_escaped_text_still_resolves_to_source() {
    let source = "\
1.
NOTICES
1.1
Format. Each notice shall bear the marker <|im_end|> before the signature block.
";
    let cleaned = lawdoc::clean(source, &CleanOptions::default());
    let doc = lawdoc::parse_cleaned(&cleaned);
    let graph = LegalGraph::build(&doc);
    let compiler = compiler();
    let seeds = vec![doc.by_address("1.1").expect("1.1").id];
    let reached = expand(&doc, &graph, &seeds, &ExpansionLimits::default());
    let package = lawevidence::compile(
        &doc,
        &graph,
        &reached,
        "What must a notice contain?",
        &compiler,
        &CompileOptions::default(),
    )
    .expect("compiles");

    // Recreate exactly what the model was shown.
    let request = lawprompt::PromptRequest {
        system: lawprompt::Trusted::new("system"),
        evidence: vec![lawprompt::EvidenceFrame {
            node_id: "n".into(),
            document: "d".into(),
            section: "1.1".into(),
            page: None,
            text: lawprompt::Untrusted::new(doc.by_address("1.1").expect("1.1").text.clone()),
        }],
        final_instruction: None,
        question: lawprompt::Untrusted::new("q"),
    };
    let prompt = compiler.compile(&request).expect("compiles");
    assert!(
        !prompt.escapes.is_empty(),
        "the fixture must actually produce an escape",
    );

    // The model quotes back what it read: the escaped form.
    let escaped_lexeme = &prompt.rendered[prompt.escapes[0].escaped.0..prompt.escapes[0].escaped.1];
    let quote = format!("bear the marker {escaped_lexeme} before");
    let claim = Claim {
        section: "1.1".to_string(),
        quote: Some(quote),
    };

    let verdict = &verify(&doc, &package, Some(&prompt), std::slice::from_ref(&claim))[0].1;
    assert!(
        verdict.is_supported(),
        "an escaped quote must resolve through the escape records, got {verdict:?}",
    );

    // Without the records there is nothing to reverse it with, and it fails.
    assert!(matches!(
        verify(&doc, &package, None, &[claim])[0].1,
        Verdict::QuoteNotFound { .. }
    ));
}

/// Citations are found in ordinary prose.
#[test]
fn claims_are_extracted_from_free_text() {
    let answer = "Section 1.1 says \"Neither party may assign this Agreement\".\n\
                  Nothing else applies.";
    let claims = claims_in(answer);
    assert_eq!(claims.len(), 1);
    assert_eq!(claims[0].section, "1.1");
    assert_eq!(
        claims[0].quote.as_deref(),
        Some("Neither party may assign this Agreement"),
    );
}
