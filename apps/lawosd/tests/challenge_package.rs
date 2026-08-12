//! Regression coverage for the generated multi-document amendment package.

use std::path::Path;

use lawevidence::{AnswerOptions, CompileOptions};
use lawos_protocol::{ExecutionIntent, IdempotencyKey, SubmissionControl};
use lawosd::documents::DocumentService;

const PACKAGE: &str =
    include_str!("../../../artifacts/evals/sources/federated-services-package.txt");

#[test]
fn amendment_package_compiles_and_prepares_inside_the_frozen_budget() {
    let tokenizer = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../artifacts/tokenizer/qwen3-8b/tokenizer.json");
    let service = DocumentService::load_with_options(
        &tokenizer,
        AnswerOptions {
            compile: CompileOptions {
                token_budget: 3_600,
                ..CompileOptions::default()
            },
            ..AnswerOptions::default()
        },
    )
    .expect("load tokenizer");
    let receipt = service
        .compile(
            PACKAGE.to_owned(),
            Some("federated-services-package".to_owned()),
        )
        .expect("compile package");
    let prepared = service
        .prepare(
            &receipt.handle,
            "What are the effective dates of the original Services Agreement, the first Amendment, and the Second Amendment, in chronological order?".to_owned(),
            ExecutionIntent::local_contract_qa(),
            SubmissionControl {
                idempotency_key: IdempotencyKey::new("challenge-package-regression"),
                queue_deadline_unix_ms: None,
                execution_deadline_unix_ms: None,
                max_output_tokens: 384,
            },
        )
        .expect("prepare package question");
    assert!(!prepared.prompt_ids.is_empty());
    assert!(!prepared.evidence.is_empty());
    assert!(prepared.prompt_ids.len() <= 3_600);
    eprintln!(
        "challenge prompt tokens={} evidence_nodes={}",
        prepared.prompt_ids.len(),
        prepared.evidence.len()
    );

    let long_context_service = DocumentService::load_with_options(
        &tokenizer,
        AnswerOptions {
            compile: CompileOptions {
                token_budget: 7_200,
                ..CompileOptions::default()
            },
            ..AnswerOptions::default()
        },
    )
    .expect("load tokenizer for 8K evidence budget");
    let long_context_receipt = long_context_service
        .compile(
            PACKAGE.to_owned(),
            Some("federated-services-package".to_owned()),
        )
        .expect("compile package for 8K evidence budget");
    let long_context = long_context_service
        .prepare(
            &long_context_receipt.handle,
            "What are the effective dates of the original Services Agreement, the first Amendment, and the Second Amendment, in chronological order?".to_owned(),
            ExecutionIntent::local_contract_qa(),
            SubmissionControl {
                idempotency_key: IdempotencyKey::new("challenge-package-regression-8k"),
                queue_deadline_unix_ms: None,
                execution_deadline_unix_ms: None,
                max_output_tokens: 384,
            },
        )
        .expect("prepare package question at 8K");
    assert!(long_context.prompt_ids.len() > prepared.prompt_ids.len());
    assert!(long_context.prompt_ids.len() <= 7_200);
    assert!(!long_context.evidence_context.requires_review);
    for quote in [
        "dated and effective as of January 1, 2004",
        "dated and effective as of March 30, 2009",
        "dated and effective as of March 1, 2016",
    ] {
        let start = PACKAGE.find(quote).expect("gold quote is present");
        let end = start + quote.len();
        assert!(
            long_context
                .evidence
                .iter()
                .any(|item| item.raw_start <= start && item.raw_end >= end),
            "8K evidence package omitted {quote:?}"
        );
    }
}
