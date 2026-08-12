//! Focused regressions for the Q6 product-quality recovery path.

use std::path::Path;

use lawevidence::{AnswerOptions, CompileOptions};
use lawos_protocol::{EvidenceCoverage, ExecutionIntent, IdempotencyKey, SubmissionControl};
use lawosd::documents::DocumentService;

const CERENCE: &str = include_str!(
    "../../../artifacts/corpus/CUAD_v1/full_contract_txt/CerenceInc_20191002_8-K_EX-10.4_11827494_EX-10.4_Intellectual Property Agreement.txt"
);
const AUDIBLE: &str = include_str!(
    "../../../artifacts/corpus/CUAD_v1/full_contract_txt/AudibleInc_20001113_10-Q_EX-10.32_2599586_EX-10.32_Co-Branding Agreement_ Marketing Agreement_ Investment Distribution Agreement.txt"
);
const OTIS: &str = include_str!(
    "../../../artifacts/corpus/CUAD_v1/full_contract_txt/OTISWORLDWIDECORP_04_03_2020-EX-10.4-INTELLECTUAL PROPERTY AGREEMENT by and among UNITED TECHNOLOGIES CORPORATION, OTIS WORLDWIDE CORPORATION and CARRIER ~1.txt"
);
const PENNTEX: &str = include_str!(
    "../../../artifacts/corpus/CUAD_v1/full_contract_txt/PenntexMidstreamPartnersLp_20150416_S-1A_EX-10.4_9042833_EX-10.4_Transportation Agreement.txt"
);
const GOOSEHEAD: &str = include_str!(
    "../../../artifacts/corpus/CUAD_v1/full_contract_txt/GOOSEHEADINSURANCE,INC_04_02_2018-EX-10.6-Franchise Agreement.txt"
);
const DUO: &str = include_str!(
    "../../../artifacts/corpus/CUAD_v1/full_contract_txt/DUOSTECHNOLOGIESGROUP,INC_04_21_2009-EX-10.1-STRATEGIC ALLIANCE AGREEMENT.txt"
);
const FULUCAI: &str = include_str!(
    "../../../artifacts/corpus/CUAD_v1/full_contract_txt/FulucaiProductionsLtd_20131223_10-Q_EX-10.9_8368347_EX-10.9_Content License Agreement.txt"
);
const NAKED: &str = include_str!(
    "../../../artifacts/corpus/CUAD_v1/full_contract_txt/NakedBrandGroupInc_20150731_POS AM (on S-1)_EX-10.75_9196027_EX-10.75_Endorsement Agreement.txt"
);

fn prepare(source: &str, question: &str, key: &str) -> lawosd::scheduler::SubmissionRequest {
    let tokenizer = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../artifacts/tokenizer/qwen3-8b/tokenizer.json");
    let service = DocumentService::load_with_options(
        &tokenizer,
        AnswerOptions {
            compile: CompileOptions {
                token_budget: 14_400,
                ..CompileOptions::default()
            },
            ..AnswerOptions::default()
        },
    )
    .expect("load tokenizer");
    let receipt = service
        .compile(source.to_owned(), Some(key.to_owned()))
        .expect("compile contract");
    service
        .prepare(
            &receipt.handle,
            question.to_owned(),
            ExecutionIntent::local_contract_qa(),
            SubmissionControl {
                idempotency_key: IdempotencyKey::new(key),
                queue_deadline_unix_ms: None,
                execution_deadline_unix_ms: None,
                max_output_tokens: 384,
            },
        )
        .expect("prepare evidence")
}

fn contains_span(request: &lawosd::scheduler::SubmissionRequest, start: usize, end: usize) -> bool {
    request
        .evidence
        .iter()
        .any(|item| item.raw_start < end && start < item.raw_end)
}

#[test]
fn truncated_exhaustive_scan_keeps_change_of_control_evidence_and_allows_yes() {
    let request = prepare(
        CERENCE,
        "Does one party have the right to terminate or is consent or notice required of the counterparty if such party undergoes a change of control, such as a merger, stock sale, transfer of all or substantially all of its assets or business, or assignment by operation of law?",
        "q6-change-control",
    );
    assert!(contains_span(&request, 38_702, 39_592));
    assert_eq!(request.evidence_context.coverage, EvidenceCoverage::Focused);
    assert!(!request.evidence_context.requires_review);
    let answer_index = request
        .evidence
        .iter()
        .position(|item| item.raw_start < 39_592 && 38_702 < item.raw_end)
        .expect("answer evidence");
    assert!(
        !request
            .evidence_context
            .qualifier_review_indices
            .contains(&answer_index),
        "the self-contained assignment clause was incorrectly marked as missing a qualifier"
    );
}

#[test]
fn governing_law_rewrite_reaches_late_evidence() {
    let request = prepare(
        AUDIBLE,
        "Which state/country's law governs the interpretation of the contract?",
        "q6-governing-law",
    );
    assert!(contains_span(&request, 74_858, 75_019));
}

#[test]
fn unrelated_qualifier_does_not_poison_the_contract_date_excerpt() {
    let request = prepare(OTIS, "The date of the contract", "q6-contract-date");
    let date_index = request
        .evidence
        .iter()
        .position(|item| item.text.contains("dated as of April 2, 2020"))
        .expect("date evidence should be retrieved");
    assert_ne!(
        request.evidence[date_index].address, "IX",
        "the table-of-contents article must not own the contract preamble"
    );
    assert!(
        !request
            .evidence_context
            .qualifier_review_indices
            .contains(&date_index),
        "the clean date excerpt was incorrectly marked as qualifier-sensitive"
    );
}

#[test]
fn contract_date_retrieval_includes_the_preamble() {
    let request = prepare(PENNTEX, "The date of the contract", "q6-penntex-date");
    assert!(contains_span(&request, 155, 179));
}

#[test]
fn employee_non_solicitation_retrieval_reaches_late_covenants() {
    let cleaned = lawdoc::clean(GOOSEHEAD, &lawdoc::CleanOptions::default());
    let parsed = lawdoc::parse_cleaned(&cleaned);
    let clause = parsed
        .by_address("19.3.2")
        .expect("collapsed employee covenant should parse as Section 19.3.2");
    assert!(clause.text.starts_with("Employ or seek to employ"));
    let request = prepare(
        GOOSEHEAD,
        "Is there a restriction on a party’s soliciting or hiring employees and/or contractors from the counterparty, whether during the contract or after the contract ends (or both)?",
        "q6-goosehead-nonsolicit",
    );
    assert!(
        request.evidence.iter().any(|item| {
            item.address == "19.3.2" && item.text.starts_with("Employ or seek to employ")
        }),
        "the employee covenant should be retrieved as its own legal chunk"
    );
    assert!(
        request.evidence.len() <= 12,
        "question-aware packing should keep decisive clauses and their dependencies, got {} excerpts",
        request.evidence.len()
    );
    assert_eq!(
        request.evidence_context.coverage,
        EvidenceCoverage::Focused,
        "a positive shortlist may prove presence but cannot prove absence"
    );
    assert!(
        contains_span(&request, 171_651, 172_041)
            || contains_span(&request, 172_298, 172_961)
            || contains_span(&request, 221_818, 222_116)
            || contains_span(&request, 222_523, 222_783),
        "retrieved evidence: {:?}",
        request
            .evidence
            .iter()
            .map(|item| (&item.address, item.raw_start, item.raw_end))
            .collect::<Vec<_>>()
    );
}

#[test]
fn employee_non_solicitation_coordination_beats_generic_employment_mentions() {
    let request = prepare(
        DUO,
        "Is there a restriction on a party’s soliciting or hiring employees and/or contractors from the counterparty, whether during the contract or after the contract ends (or both)?",
        "q6-duo-nonsolicit",
    );
    assert!(
        request.evidence.iter().any(|item| {
            let normalized = item.text.split_whitespace().collect::<Vec<_>>().join(" ");
            matches!(item.address.as_str(), "7.1" | "7.2")
                && normalized.contains("shall not solicit any employee")
        }),
        "the short operative restriction must outrank generic employment provisions: {:?}",
        request
            .evidence
            .iter()
            .map(|item| (&item.address, &item.text))
            .collect::<Vec<_>>()
    );
    assert!(request.evidence.len() <= 12);
    assert!(contains_span(&request, 21_066, 21_195));
    assert!(contains_span(&request, 22_642, 22_771));
    assert_eq!(request.evidence_context.coverage, EvidenceCoverage::Focused);
}

#[test]
fn renewal_retrieval_keeps_deal_terms() {
    let request = prepare(
        FULUCAI,
        "What is the renewal term after the initial term expires? This includes automatic extensions and unilateral extensions with prior notice.",
        "q6-renewal",
    );
    assert!(contains_span(&request, 703, 788));
}

#[test]
fn threshold_retrieval_keeps_the_answered_production_limits() {
    let request = prepare(
        NAKED,
        "Is there a fee increase or consent requirement, etc. if one party’s use of the product/services exceeds certain threshold?",
        "q6-threshold",
    );
    assert!(
        contains_span(&request, 9_442, 9_942)
            || contains_span(&request, 10_091, 10_423)
            || contains_span(&request, 10_572, 10_980)
    );
}
