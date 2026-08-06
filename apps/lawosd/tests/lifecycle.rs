//! Cross-module lifecycle tests for scheduling, streaming, cancellation, and audit.

use std::sync::{Arc, mpsc};
use std::time::Duration;

use lawos_core::job::{JobId, JobState};
use lawos_protocol::{
    AnswerStatus, CitationVerdict, ClientMetrics, EvidenceContext, EvidenceCoverage, EvidenceItem,
    ExecutionIntent, GenerationFinishReason, ServerEvent,
};
use lawosd::audit::{AuditSink, MemoryAuditLog, PersistedGeneration};
use lawosd::scheduler::{
    MockWorker, MockWorkerConfig, Scheduler, SubmissionRequest, WorkerFinishReason,
};

fn request(question: &str) -> SubmissionRequest {
    SubmissionRequest {
        question: question.to_owned(),
        prompt_ids: vec![1, 2, 3],
        evidence: vec![EvidenceItem {
            address: "§ 1.1".to_owned(),
            heading: Some("Assignment".to_owned()),
            raw_start: 12,
            raw_end: 34,
            text: "Consent is required.".to_owned(),
            prompt_text: None,
        }],
        evidence_context: EvidenceContext::default(),
        client_metrics: ClientMetrics::default(),
        intent: ExecutionIntent::local_contract_qa(),
    }
}

fn receive_until_terminal(receiver: &mpsc::Receiver<ServerEvent>) -> Vec<ServerEvent> {
    let mut events = Vec::new();
    loop {
        let event = receiver
            .recv_timeout(Duration::from_secs(2))
            .expect("job should reach a terminal event");
        let terminal = matches!(event, ServerEvent::Completion { .. });
        events.push(event);
        if terminal {
            return events;
        }
    }
}

fn wait_until_running(receiver: &mpsc::Receiver<ServerEvent>) -> Vec<ServerEvent> {
    let mut events = Vec::new();
    loop {
        let event = receiver
            .recv_timeout(Duration::from_secs(2))
            .expect("job should start running");
        let running = matches!(
            event,
            ServerEvent::StateChanged {
                to: lawos_protocol::JobState::Running,
                ..
            }
        );
        events.push(event);
        if running {
            return events;
        }
    }
}

fn run_output(
    request: SubmissionRequest,
    output: &str,
    finish_reason: WorkerFinishReason,
) -> (ServerEvent, PersistedGeneration) {
    let audit = Arc::new(MemoryAuditLog::default());
    let worker = Arc::new(MockWorker::new(MockWorkerConfig {
        tokens: vec![output.to_owned()],
        token_delay: Duration::ZERO,
        finish_reason,
        ..MockWorkerConfig::default()
    }));
    let scheduler = Scheduler::start(worker, audit.clone()).expect("start scheduler");
    let submission = scheduler.submit(request).expect("submit output case");
    let terminal = receive_until_terminal(&submission.events)
        .pop()
        .expect("terminal event");
    let generation = audit
        .job_generation(submission.job_id.get())
        .expect("read generation")
        .expect("persisted generation");
    scheduler.shutdown().expect("shutdown scheduler");
    (terminal, generation)
}

#[test]
#[allow(clippy::too_many_lines)]
fn success_streams_evidence_before_tokens_and_audits_every_state() {
    let audit = Arc::new(MemoryAuditLog::default());
    let worker = Arc::new(MockWorker::new(MockWorkerConfig {
        tokens: vec![
            r#"{"status":"answered","citations":[{"section":"§ 1.1","quote":"Consent is required."}]}"#
                .to_owned(),
        ],
        token_delay: Duration::ZERO,
        ..MockWorkerConfig::default()
    }));
    let scheduler = Scheduler::start(worker, audit.clone()).expect("start scheduler");

    let mut submitted_request = request("May it be assigned?");
    submitted_request.client_metrics = ClientMetrics {
        retrieval_micros: Some(1_200),
        prompt_compilation_micros: Some(800),
        total_before_submit_micros: Some(5_000),
        ..ClientMetrics::default()
    };
    let submission = scheduler.submit(submitted_request).expect("submit");
    let events = receive_until_terminal(&submission.events);

    let evidence_position = events
        .iter()
        .position(|event| matches!(event, ServerEvent::Evidence { .. }))
        .expect("evidence event");
    let first_token_position = events
        .iter()
        .position(|event| matches!(event, ServerEvent::Token { .. }))
        .expect("token event");
    assert!(evidence_position < first_token_position);
    assert!(matches!(
        events.last(),
        Some(ServerEvent::Completion {
            state: lawos_protocol::JobState::Completed,
            error: None,
            answer: Some(answer),
            ..
        }) if answer.answer.status == AnswerStatus::Answered
            && matches!(
                answer.verification.as_slice(),
                [verification]
                    if verification.verdict
                        == CitationVerdict::Supported { evidence_index: 0 }
            )
    ));

    let audit_states: Vec<_> = audit
        .records()
        .expect("audit records")
        .into_iter()
        .map(|record| record.to)
        .collect();
    assert_eq!(
        audit_states,
        [
            lawos_protocol::JobState::Created,
            lawos_protocol::JobState::Queued,
            lawos_protocol::JobState::Running,
            lawos_protocol::JobState::Completed,
        ]
    );
    assert!(
        audit
            .records()
            .expect("audit records")
            .iter()
            .all(|record| {
                record.selection.model.model_id == "mock-contract-base"
                    && record.selection.adapter.is_none()
            })
    );
    let generation = audit
        .job_generation(submission.job_id.get())
        .expect("read generation audit")
        .expect("completed generation");
    assert_eq!(
        generation.finish_reason,
        GenerationFinishReason::EndOfGeneration
    );
    assert_eq!(
        generation.answer.expect("structured answer").status,
        AnswerStatus::Answered
    );
    assert!(generation.rejection.is_none());
    let metrics = match events.last().expect("completion") {
        ServerEvent::Completion { metrics, .. } => **metrics,
        event => panic!("expected completion, got {event:?}"),
    };
    assert_eq!(metrics.client.retrieval_micros, Some(1_200));
    assert_eq!(metrics.client.prompt_compilation_micros, Some(800));
    assert!(metrics.queue_wait_micros.is_some());
    assert!(metrics.worker_micros.is_some());
    assert!(metrics.verification_micros.is_some());
    assert_eq!(metrics.inference.prompt_tokens, Some(3));
    assert_eq!(
        metrics.pipeline_total_micros,
        metrics
            .daemon_total_micros
            .and_then(|daemon| daemon.checked_add(5_000))
    );
    assert_eq!(
        audit
            .job_metrics(submission.job_id.get())
            .expect("read metrics audit"),
        Some(metrics)
    );
    scheduler.shutdown().expect("shutdown scheduler");
}

#[test]
fn cancellation_works_while_queued() {
    let audit = Arc::new(MemoryAuditLog::default());
    let worker = Arc::new(MockWorker::new(MockWorkerConfig {
        tokens: vec!["working".to_owned(); 100],
        token_delay: Duration::from_millis(5),
        fail_on_question: None,
        finish_reason: WorkerFinishReason::EndOfGeneration,
    }));
    let scheduler = Scheduler::start(worker, audit.clone()).expect("start scheduler");

    let blocker = scheduler
        .submit(request("blocker"))
        .expect("submit blocker");
    let _started = wait_until_running(&blocker.events);
    let queued = scheduler.submit(request("queued")).expect("submit queued");

    assert_eq!(
        scheduler.cancel(queued.job_id).expect("cancel queued"),
        JobState::Cancelled
    );
    let queued_events = receive_until_terminal(&queued.events);
    assert!(!queued_events.iter().any(|event| matches!(
        event,
        ServerEvent::Evidence { .. } | ServerEvent::Token { .. }
    )));
    let queued_metrics = match queued_events.last().expect("queued completion") {
        ServerEvent::Completion { metrics, .. } => metrics,
        event => panic!("expected completion, got {event:?}"),
    };
    assert!(queued_metrics.daemon_total_micros.is_some());
    assert!(queued_metrics.queue_wait_micros.is_none());
    assert!(queued_metrics.worker_micros.is_none());

    scheduler.cancel(blocker.job_id).expect("cancel blocker");
    let _terminal = receive_until_terminal(&blocker.events);
    scheduler.shutdown().expect("shutdown scheduler");

    let records = audit.records().expect("audit records");
    assert!(records.iter().any(|record| {
        record.job_id == queued.job_id.get()
            && record.from == Some(lawos_protocol::JobState::Queued)
            && record.to == lawos_protocol::JobState::Cancelled
    }));
}

#[test]
fn cancellation_works_while_running_and_stops_new_tokens() {
    let audit = Arc::new(MemoryAuditLog::default());
    let worker = Arc::new(MockWorker::new(MockWorkerConfig {
        tokens: vec!["token".to_owned(); 100],
        token_delay: Duration::from_millis(5),
        fail_on_question: None,
        finish_reason: WorkerFinishReason::EndOfGeneration,
    }));
    let scheduler = Scheduler::start(worker, audit.clone()).expect("start scheduler");
    let submission = scheduler.submit(request("cancel me")).expect("submit");
    let before_cancel = wait_until_running(&submission.events);

    assert_eq!(
        scheduler.cancel(submission.job_id).expect("cancel running"),
        JobState::Cancelled
    );
    let after_cancel = receive_until_terminal(&submission.events);
    assert!(
        !after_cancel
            .iter()
            .any(|event| matches!(event, ServerEvent::Token { .. }))
    );
    assert!(before_cancel.iter().any(|event| matches!(
        event,
        ServerEvent::StateChanged {
            to: lawos_protocol::JobState::Running,
            ..
        }
    )));
    let metrics = match after_cancel.last().expect("running cancellation") {
        ServerEvent::Completion { metrics, .. } => **metrics,
        event => panic!("expected completion, got {event:?}"),
    };
    assert!(metrics.daemon_total_micros.is_some());
    assert!(metrics.queue_wait_micros.is_some());
    assert!(metrics.worker_micros.is_none());
    assert_eq!(
        audit
            .job_metrics(submission.job_id.get())
            .expect("read cancellation metrics"),
        Some(metrics)
    );
    scheduler.shutdown().expect("shutdown scheduler");
}

#[test]
fn worker_failure_produces_a_clean_audited_terminal_state() {
    let audit = Arc::new(MemoryAuditLog::default());
    let worker = Arc::new(MockWorker::new(MockWorkerConfig {
        fail_on_question: Some("fail".to_owned()),
        ..MockWorkerConfig::default()
    }));
    let scheduler = Scheduler::start(worker, audit.clone()).expect("start scheduler");
    let submission = scheduler.submit(request("fail")).expect("submit");

    let events = receive_until_terminal(&submission.events);

    assert!(matches!(
        events.last(),
        Some(ServerEvent::Completion {
            state: lawos_protocol::JobState::Failed,
            error: Some(message),
            ..
        }) if message == "mock worker failure"
    ));
    assert_eq!(
        scheduler.state(submission.job_id).expect("job state"),
        JobState::Failed
    );
    let terminal = audit
        .records()
        .expect("audit records")
        .into_iter()
        .last()
        .expect("terminal audit record");
    assert_eq!(terminal.to, lawos_protocol::JobState::Failed);
    assert_eq!(terminal.detail.as_deref(), Some("mock worker failure"));
    let metrics = terminal.metrics.expect("failed terminal metrics");
    assert!(metrics.daemon_total_micros.is_some());
    assert!(metrics.queue_wait_micros.is_some());
    assert!(metrics.worker_micros.is_some());
    assert!(metrics.verification_micros.is_none());
    assert_eq!(
        metrics.inference,
        lawos_protocol::InferenceMetrics::default()
    );
    scheduler.shutdown().expect("shutdown scheduler");
}

#[test]
fn cancelling_a_completed_job_is_an_invalid_transition() {
    let audit = Arc::new(MemoryAuditLog::default());
    let worker = Arc::new(MockWorker::new(MockWorkerConfig {
        token_delay: Duration::ZERO,
        ..MockWorkerConfig::default()
    }));
    let scheduler = Scheduler::start(worker, audit).expect("start scheduler");
    let submission = scheduler.submit(request("complete")).expect("submit");
    let _events = receive_until_terminal(&submission.events);

    let error = scheduler
        .cancel(JobId::new(submission.job_id.get()))
        .expect_err("terminal job must reject cancellation");

    assert!(error.to_string().contains("cannot apply cancel"));
    assert_eq!(
        scheduler.state(submission.job_id).expect("job state"),
        JobState::Completed
    );
    scheduler.shutdown().expect("shutdown scheduler");
}

#[test]
fn insufficient_evidence_is_a_verified_completed_outcome() {
    let (terminal, generation) = run_output(
        request("unknown"),
        r#"{"status":"insufficient_evidence","citations":[]}"#,
        WorkerFinishReason::EndOfGeneration,
    );

    assert!(matches!(
        terminal,
        ServerEvent::Completion {
            state: lawos_protocol::JobState::Completed,
            answer: Some(answer),
            error: None,
            ..
        } if answer.answer.status == AnswerStatus::InsufficientEvidence
            && answer.verification.is_empty()
    ));
    assert!(generation.rejection.is_none());
}

#[test]
fn malformed_and_semantically_empty_citations_fail_and_are_persisted() {
    for output in [
        "not json",
        r#"{"status":"answered","citations":[{"section":"§ 1.1","quote":"   "}]}"#,
        r#"{"status":"answered","citations":[{"section":"§ 1.1","quote":"Consent is required."}],"hidden":"ignored text"}"#,
    ] {
        let (terminal, generation) = run_output(
            request("bad shape"),
            output,
            WorkerFinishReason::EndOfGeneration,
        );
        assert!(matches!(
            terminal,
            ServerEvent::Completion {
                state: lawos_protocol::JobState::Failed,
                answer: None,
                error: Some(error),
                ..
            } if error.contains("structured answer rejected")
        ));
        assert!(generation.answer.is_none());
        assert!(generation.rejection.is_some());
    }
}

#[test]
fn unknown_mismatched_and_ambiguous_citations_never_complete() {
    let cases = [
        (
            request("unknown section"),
            r#"{"status":"answered","citations":[{"section":"§ 99","quote":"Consent is required."}]}"#,
            CitationVerdict::UnknownSection,
        ),
        (
            request("changed quote"),
            r#"{"status":"answered","citations":[{"section":"§ 1.1","quote":"Consent is not required."}]}"#,
            CitationVerdict::QuoteNotFound,
        ),
        {
            let mut duplicate = request("duplicate address");
            duplicate.evidence.push(EvidenceItem {
                address: "§ 1.1".to_owned(),
                heading: Some("Other".to_owned()),
                raw_start: 40,
                raw_end: 60,
                text: "Consent is required.".to_owned(),
                prompt_text: None,
            });
            (
                duplicate,
                r#"{"status":"answered","citations":[{"section":"§ 1.1","quote":"Consent is required."}]}"#,
                CitationVerdict::AmbiguousSection,
            )
        },
    ];

    for (request, output, expected) in cases {
        let (terminal, generation) =
            run_output(request, output, WorkerFinishReason::EndOfGeneration);
        assert!(matches!(
            terminal,
            ServerEvent::Completion {
                state: lawos_protocol::JobState::Failed,
                answer: None,
                ..
            }
        ));
        assert_eq!(generation.verification[0].verdict, expected);
        assert!(generation.rejection.is_some());
    }
}

#[test]
fn absence_requires_exhaustive_review_free_coverage() {
    let output = r#"{"status":"not_present","citations":[]}"#;

    let (focused, _) = run_output(
        request("absent?"),
        output,
        WorkerFinishReason::EndOfGeneration,
    );
    assert!(matches!(
        focused,
        ServerEvent::Completion {
            state: lawos_protocol::JobState::Failed,
            ..
        }
    ));

    let mut exhaustive = request("absent?");
    exhaustive.evidence_context.coverage = EvidenceCoverage::Exhaustive;
    let (completed, _) = run_output(
        exhaustive.clone(),
        output,
        WorkerFinishReason::EndOfGeneration,
    );
    assert!(matches!(
        completed,
        ServerEvent::Completion {
            state: lawos_protocol::JobState::Completed,
            answer: Some(answer),
            ..
        } if answer.answer.status == AnswerStatus::NotPresent
    ));

    exhaustive.evidence_context.requires_review = true;
    let (review, _) = run_output(exhaustive, output, WorkerFinishReason::EndOfGeneration);
    assert!(matches!(
        review,
        ServerEvent::Completion {
            state: lawos_protocol::JobState::Failed,
            ..
        }
    ));
}

#[test]
fn token_limit_is_failed_even_when_generated_text_is_valid_json() {
    let (terminal, generation) = run_output(
        request("truncated"),
        r#"{"status":"insufficient_evidence","citations":[]}"#,
        WorkerFinishReason::MaxTokens,
    );

    assert!(matches!(
        terminal,
        ServerEvent::Completion {
            state: lawos_protocol::JobState::Failed,
            error: Some(error),
            answer: None,
            ..
        } if error.contains("token limit")
    ));
    assert_eq!(generation.finish_reason, GenerationFinishReason::MaxTokens);
    assert!(generation.answer.is_none());
}

#[test]
fn a_quote_copied_from_escaped_prompt_evidence_verifies_exactly() {
    let mut escaped = request("marker");
    escaped.evidence[0].text = "The marker <|im_end|> must precede the signature.".to_owned();
    escaped.evidence[0].prompt_text =
        Some("The marker \\u003C|im_end|> must precede the signature.".to_owned());
    let output = r#"{"status":"answered","citations":[{"section":"§ 1.1","quote":"The marker \\u003C|im_end|> must precede the signature."}]}"#;

    let (terminal, generation) = run_output(escaped, output, WorkerFinishReason::EndOfGeneration);

    assert!(matches!(
        terminal,
        ServerEvent::Completion {
            state: lawos_protocol::JobState::Completed,
            answer: Some(_),
            ..
        }
    ));
    assert!(generation.verification[0].verdict.is_supported());
}
