//! Regression coverage for context budgets and compact focused evidence.

use std::path::Path;

use lawevidence::{AnswerOptions, CompileOptions};
use lawos_protocol::{EvidenceCoverage, ExecutionIntent, IdempotencyKey, SubmissionControl};
use lawosd::documents::DocumentService;

const LONG_CONTRACT: &str = include_str!(
    "../../../artifacts/corpus/CUAD_v1/full_contract_txt/XpresspaGroupInc_20190401_10-K_EX-10.28_11599457_EX-10.28_Marketing Agreement.txt"
);
const QUESTION: &str = "Is there a restriction on a party's soliciting or hiring employees and/or contractors from the counterparty, whether during the contract or after the contract ends (or both)?";

fn prepare(token_budget: usize) -> lawosd::scheduler::SubmissionRequest {
    let tokenizer = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../artifacts/tokenizer/qwen3-8b/tokenizer.json");
    let service = DocumentService::load_with_options(
        &tokenizer,
        AnswerOptions {
            compile: CompileOptions {
                token_budget,
                ..CompileOptions::default()
            },
            ..AnswerOptions::default()
        },
    )
    .expect("load tokenizer");
    let receipt = service
        .compile(LONG_CONTRACT.to_owned(), Some("long-contract".to_owned()))
        .expect("compile long contract");
    service
        .prepare(
            &receipt.handle,
            QUESTION.to_owned(),
            ExecutionIntent::local_contract_qa(),
            SubmissionControl {
                idempotency_key: IdempotencyKey::new(format!("context-budget-{token_budget}")),
                queue_deadline_unix_ms: None,
                execution_deadline_unix_ms: None,
                max_output_tokens: 384,
            },
        )
        .expect("prepare long-contract absence question")
}

#[test]
fn focused_questions_do_not_expand_to_fill_larger_context_cells() {
    let at_4k = prepare(3_600);
    let at_8k = prepare(7_200);
    let at_16k = prepare(14_400);

    assert!(at_4k.prompt_ids.len() <= 3_600);
    assert!(at_8k.prompt_ids.len() <= 7_200);
    assert!(at_16k.prompt_ids.len() <= 8_000);
    assert_eq!(at_4k.prompt_ids, at_8k.prompt_ids);
    assert_eq!(at_8k.prompt_ids, at_16k.prompt_ids);
    assert!(at_16k.evidence.len() <= 12);
    assert_eq!(at_4k.evidence_context.coverage, EvidenceCoverage::Focused);
    assert_eq!(at_8k.evidence_context.coverage, EvidenceCoverage::Focused);
    assert_eq!(at_16k.evidence_context.coverage, EvidenceCoverage::Focused);
    assert!(!at_4k.evidence_context.requires_review);
    assert!(!at_8k.evidence_context.requires_review);
    assert!(!at_16k.evidence_context.requires_review);
}
