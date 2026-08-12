//! Cross-module lifecycle tests for scheduling, streaming, cancellation, and audit.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, mpsc};
use std::time::{Duration, Instant};

use lawos_core::job::{JobId, JobState};
use lawos_protocol::{
    AnswerStatus, CitationVerdict, DocumentId, EvidenceContext, EvidenceCoverage, EvidenceItem,
    ExecutionIntent, GenerationFinishReason, IdempotencyKey, PreparationMetrics, ServerEvent,
    SubmissionControl,
};
use lawosd::audit::{AuditSink, MemoryAuditLog, PersistedGeneration};
use lawosd::scheduler::{
    MockWorker, MockWorkerConfig, Scheduler, SchedulerConfig, SchedulerError, SubmissionRequest,
    WorkerFinishReason,
};

fn request(question: &str) -> SubmissionRequest {
    static REQUEST_ID: AtomicU64 = AtomicU64::new(1);
    SubmissionRequest {
        document_id: DocumentId("sha256:test-document".to_owned()),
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
        preparation_metrics: PreparationMetrics::default(),
        intent: ExecutionIntent::local_contract_qa(),
        control: SubmissionControl {
            idempotency_key: IdempotencyKey::new(format!(
                "lifecycle-{}",
                REQUEST_ID.fetch_add(1, Ordering::Relaxed)
            )),
            queue_deadline_unix_ms: None,
            execution_deadline_unix_ms: None,
            max_output_tokens: 256,
        },
    }
}

fn receive_until_terminal(receiver: &mpsc::Receiver<ServerEvent>) -> Vec<ServerEvent> {
    let mut events = Vec::new();
    loop {
        let event = receiver
            .recv_timeout(Duration::from_secs(10))
            .expect("job should reach a terminal event");
        let terminal = matches!(event, ServerEvent::Completion { .. });
        events.push(event);
        if terminal {
            return events;
        }
    }
}

fn unix_ms() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| {
            u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
        })
}

fn lifecycle_test_guard() -> MutexGuard<'static, ()> {
    static TEST: OnceLock<Mutex<()>> = OnceLock::new();
    TEST.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[test]
fn idempotent_resubmission_attaches_to_one_job_and_conflicts_are_rejected() {
    let _guard = lifecycle_test_guard();
    let audit = Arc::new(MemoryAuditLog::default());
    let worker = Arc::new(MockWorker::new(MockWorkerConfig {
        token_delay: Duration::from_millis(10),
        ..MockWorkerConfig::default()
    }));
    let scheduler = Scheduler::start(worker, audit).expect("scheduler");
    let original = request("same logical work");
    let first = scheduler.submit(original.clone()).expect("first submit");
    let resumed = scheduler.submit(original.clone()).expect("resubmit");
    assert_eq!(resumed.job_id, first.job_id);
    assert!(resumed.reused);

    let mut conflict = original;
    conflict.question = "different work".to_owned();
    assert!(matches!(
        scheduler.submit(conflict),
        Err(SchedulerError::IdempotencyConflict(_))
    ));
    let _first_terminal = receive_until_terminal(&first.events);
    let _resumed_terminal = receive_until_terminal(&resumed.events);
    scheduler.shutdown().expect("shutdown");
}

#[test]
fn bounded_queue_and_context_admission_reject_overload_explicitly() {
    let _guard = lifecycle_test_guard();
    let audit = Arc::new(MemoryAuditLog::default());
    let worker = Arc::new(MockWorker::new(MockWorkerConfig {
        tokens: vec!["token".to_owned(); 100],
        token_delay: Duration::from_millis(5),
        ..MockWorkerConfig::default()
    }));
    let scheduler = Scheduler::start_with_config(
        worker,
        audit,
        lawosd::registry::ExecutionRegistry::mock_default(),
        SchedulerConfig {
            max_queued_jobs: 1,
            ..SchedulerConfig::default()
        },
    )
    .expect("scheduler");
    let mut too_large = request("too much context");
    too_large.control.max_output_tokens = 8_192;
    assert!(matches!(
        scheduler.submit(too_large),
        Err(SchedulerError::ContextCapacity { .. })
    ));
    let running = scheduler.submit(request("running")).expect("running");
    let _started = wait_until_running(&running.events);
    let queued = scheduler.submit(request("queued bound")).expect("queued");
    assert!(matches!(
        scheduler.submit(request("overloaded")),
        Err(SchedulerError::QueueFull { limit: 1 })
    ));
    scheduler.cancel(queued.job_id).expect("cancel queued");
    scheduler.cancel(running.job_id).expect("cancel running");
    let _queued_terminal = receive_until_terminal(&queued.events);
    let _running_terminal = receive_until_terminal(&running.events);
    scheduler.shutdown().expect("shutdown");
}

#[test]
fn running_deadline_wins_once_and_stops_late_worker_completion() {
    let _guard = lifecycle_test_guard();
    let audit = Arc::new(MemoryAuditLog::default());
    let worker = Arc::new(MockWorker::new(MockWorkerConfig {
        token_delay: Duration::from_secs(2),
        ..MockWorkerConfig::default()
    }));
    let scheduler = Scheduler::start(worker, audit.clone()).expect("scheduler");
    let mut expiring = request("deadline");
    expiring.control.execution_deadline_unix_ms = Some(unix_ms().saturating_add(1_000));
    let submission = scheduler.submit(expiring).expect("submit");
    let events = receive_until_terminal(&submission.events);
    assert!(matches!(
        events.last(),
        Some(ServerEvent::Completion {
            state: lawos_protocol::JobState::Failed,
            error: Some(error),
            ..
        }) if error == "execution deadline exceeded"
    ));
    std::thread::sleep(Duration::from_millis(30));
    let terminals = audit
        .records()
        .expect("records")
        .into_iter()
        .filter(|record| record.job_id == submission.job_id.get() && record.to.is_terminal())
        .count();
    assert_eq!(terminals, 1);
    scheduler.shutdown().expect("shutdown");
}

#[test]
fn authorization_snapshot_expiration_fails_a_queued_job() {
    use lawos_protocol::{CapabilityHandle, ModelHandle, Workflow};
    use lawosd::registry::{
        CapabilityManifest, ExecutionRegistry, ModelManifest, RegistryManifest,
    };

    let _guard = lifecycle_test_guard();
    let model = ModelHandle::new("model/mock-contract-base@1");
    let registry = ExecutionRegistry::from_manifest(RegistryManifest {
        schema_version: 1,
        models: vec![ModelManifest {
            handle: model.clone(),
            model_id: "mock-contract-base".to_owned(),
            revision: "1".to_owned(),
            priority: 0,
            workflows: [Workflow::ContractQa].into_iter().collect(),
            context_capacity: Some(8_192),
            tokenizer_abi: Some("mock-tokenizer-v1".to_owned()),
        }],
        adapters: Vec::new(),
        capabilities: vec![CapabilityManifest {
            handle: CapabilityHandle::new("local-contract-reader"),
            allowed_models: [model].into_iter().collect(),
            allowed_adapters: BTreeSet::new(),
            expires_unix_ms: Some(unix_ms().saturating_add(1_000)),
        }],
    })
    .expect("registry");
    let worker = Arc::new(MockWorker::new(MockWorkerConfig {
        tokens: vec!["token".to_owned(); 300],
        token_delay: Duration::from_millis(5),
        ..MockWorkerConfig::default()
    }));
    let scheduler =
        Scheduler::start_with_registry(worker, Arc::new(MemoryAuditLog::default()), registry)
            .expect("scheduler");
    let blocker = scheduler.submit(request("auth blocker")).expect("blocker");
    let _started = wait_until_running(&blocker.events);
    let queued = scheduler.submit(request("auth queued")).expect("queued");
    let events = receive_until_terminal(&queued.events);
    assert!(matches!(
        events.last(),
        Some(ServerEvent::Completion {
            state: lawos_protocol::JobState::Failed,
            error: Some(error),
            ..
        }) if error == "authorization expired while queued"
    ));
    scheduler.cancel(blocker.job_id).expect("cancel blocker");
    let _terminal = receive_until_terminal(&blocker.events);
    scheduler.shutdown().expect("shutdown");
}

struct FailTerminalAudit;

impl lawosd::audit::AuditSink for FailTerminalAudit {
    fn record(&self, record: &lawosd::audit::AuditRecord) -> std::io::Result<()> {
        if record.to.is_terminal() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::StorageFull,
                "simulated full disk",
            ));
        }
        Ok(())
    }
}

#[test]
fn terminal_audit_failure_never_publishes_a_false_completion() {
    let _guard = lifecycle_test_guard();
    let scheduler = Scheduler::start(
        Arc::new(MockWorker::new(MockWorkerConfig {
            token_delay: Duration::ZERO,
            ..MockWorkerConfig::default()
        })),
        Arc::new(FailTerminalAudit),
    )
    .expect("scheduler");
    let submission = scheduler.submit(request("disk failure")).expect("submit");
    let deadline = Instant::now() + Duration::from_secs(1);
    loop {
        match submission.events.recv_timeout(Duration::from_millis(20)) {
            Ok(ServerEvent::Completion { .. }) => panic!("uncommitted completion was published"),
            Err(mpsc::RecvTimeoutError::Timeout) if Instant::now() >= deadline => break,
            Ok(_) | Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    assert_eq!(
        scheduler.state(submission.job_id).expect("state"),
        JobState::Running
    );
    scheduler.shutdown().expect("shutdown");
}

fn wait_until_running(receiver: &mpsc::Receiver<ServerEvent>) -> Vec<ServerEvent> {
    let mut events = Vec::new();
    loop {
        let event = receiver
            .recv_timeout(Duration::from_secs(10))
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
    let _guard = lifecycle_test_guard();
    let audit = Arc::new(MemoryAuditLog::default());
    let worker = Arc::new(MockWorker::new(MockWorkerConfig {
        tokens: vec![
            r#"{"status":"answered","answer":"Consent is required.","citations":[{"section":"§ 1.1","quote":"Consent is required."}]}"#
                .to_owned(),
        ],
        token_delay: Duration::ZERO,
        ..MockWorkerConfig::default()
    }));
    let scheduler = Scheduler::start(worker, audit.clone()).expect("start scheduler");

    let mut submitted_request = request("May it be assigned?");
    submitted_request.preparation_metrics = PreparationMetrics {
        retrieval_micros: Some(1_200),
        prompt_compilation_micros: Some(800),
        total_before_submit_micros: Some(5_000),
        ..PreparationMetrics::default()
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
    let source = match events.last().expect("completion") {
        ServerEvent::Completion {
            answer: Some(answer),
            ..
        } => answer.verification[0]
            .source
            .as_ref()
            .expect("supported citation source"),
        event => panic!("expected completed answer, got {event:?}"),
    };
    assert_eq!(source.document_id.0, "sha256:test-document");
    assert_eq!((source.raw_start, source.raw_end), (12, 34));
    assert!(source.node_id.contains(":node:12:34:"));
    assert!(source.span_id.contains(":span:12-34"));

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
    assert_eq!(metrics.preparation.retrieval_micros, Some(1_200));
    assert_eq!(metrics.preparation.prompt_compilation_micros, Some(800));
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
    let _guard = lifecycle_test_guard();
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
    let _guard = lifecycle_test_guard();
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
    let _guard = lifecycle_test_guard();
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
    let _guard = lifecycle_test_guard();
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
    let _guard = lifecycle_test_guard();
    let (terminal, generation) = run_output(
        request("unknown"),
        r#"{"status":"insufficient_evidence","answer":null,"citations":[]}"#,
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
    let _guard = lifecycle_test_guard();
    for output in [
        "not json",
        r#"{"status":"answered","answer":"Consent is required.","citations":[{"section":"§ 1.1","quote":"   "}]}"#,
        r#"{"status":"answered","answer":"Consent is required.","citations":[{"section":"§ 1.1","quote":"Consent is required."}],"hidden":"ignored text"}"#,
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
    let _guard = lifecycle_test_guard();
    let cases = [
        (
            request("changed quote"),
            r#"{"status":"answered","answer":"Consent is not required.","citations":[{"section":"§ 1.1","quote":"Consent is not required."}]}"#,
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
                r#"{"status":"answered","answer":"Consent is required.","citations":[{"section":"§ 1.1","quote":"Consent is required."}]}"#,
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
fn a_unique_exact_quote_recovers_and_canonicalizes_a_placeholder_section() {
    let _guard = lifecycle_test_guard();
    let output = r#"{"status":"answered","answer":"Consent is required.","citations":[{"section":"node-0001","quote":"Consent is required."}]}"#;
    let (terminal, generation) = run_output(
        request("placeholder section"),
        output,
        WorkerFinishReason::EndOfGeneration,
    );

    assert!(matches!(
        terminal,
        ServerEvent::Completion {
            state: lawos_protocol::JobState::Completed,
            answer: Some(answer),
            error: None,
            ..
        } if answer.answer.citations[0].section == "§ 1.1"
            && answer.verification[0].citation.section == "§ 1.1"
            && answer.verification[0].verdict.is_supported()
    ));
    assert_eq!(
        generation.answer.expect("canonical answer").citations[0].section,
        "§ 1.1"
    );
}

#[test]
fn a_unique_exact_quote_canonicalizes_a_wrong_legal_section() {
    let _guard = lifecycle_test_guard();
    let output = r#"{"status":"answered","answer":"Consent is required.","citations":[{"section":"§ 99","quote":"Consent is required."}]}"#;
    let (terminal, _) = run_output(
        request("wrong legal section"),
        output,
        WorkerFinishReason::EndOfGeneration,
    );

    assert!(matches!(
        terminal,
        ServerEvent::Completion {
            state: lawos_protocol::JobState::Completed,
            answer: Some(answer),
            error: None,
            ..
        } if answer.answer.citations[0].section == "§ 1.1"
            && answer.verification[0].verdict.is_supported()
    ));
}

#[test]
fn absence_requires_exhaustive_review_free_coverage() {
    let _guard = lifecycle_test_guard();
    let output = r#"{"status":"not_present","answer":null,"citations":[]}"#;

    let (focused, _) = run_output(
        request("absent?"),
        output,
        WorkerFinishReason::EndOfGeneration,
    );
    assert!(matches!(
        focused,
        ServerEvent::Completion {
            state: lawos_protocol::JobState::Completed,
            answer: Some(answer),
            error: None,
            ..
        } if answer.answer.status == AnswerStatus::InsufficientEvidence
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
            state: lawos_protocol::JobState::Completed,
            answer: Some(answer),
            error: None,
            ..
        } if answer.answer.status == AnswerStatus::InsufficientEvidence
    ));
}

#[test]
fn qualifier_review_only_blocks_answers_that_cite_the_affected_excerpt() {
    let _guard = lifecycle_test_guard();
    let mut clean = request("When was the agreement signed?");
    clean.evidence.push(EvidenceItem {
        address: "§ 9.2".to_owned(),
        heading: Some("Assignment".to_owned()),
        raw_start: 40,
        raw_end: 90,
        text: "A party may assign subject to omitted conditions.".to_owned(),
        prompt_text: None,
    });
    clean.evidence_context.qualifier_review_indices = vec![1];

    let clean_output = r#"{"status":"answered","answer":"January 1, 2026.","citations":[{"section":"§ 1.1","quote":"Consent is required."}]}"#;
    let (completed, _) = run_output(
        clean.clone(),
        clean_output,
        WorkerFinishReason::EndOfGeneration,
    );
    assert!(matches!(
        completed,
        ServerEvent::Completion {
            state: lawos_protocol::JobState::Completed,
            ..
        }
    ));

    let affected_output = r#"{"status":"answered","answer":"Assignment is allowed.","citations":[{"section":"§ 9.2","quote":"A party may assign subject to omitted conditions."}]}"#;
    let (degraded, generation) =
        run_output(clean, affected_output, WorkerFinishReason::EndOfGeneration);
    assert!(matches!(
        degraded,
        ServerEvent::Completion {
            state: lawos_protocol::JobState::Completed,
            answer: Some(answer),
            error: None,
            ..
        } if answer.answer.status == AnswerStatus::InsufficientEvidence
            && answer.answer.citations.is_empty()
            && answer.verification.is_empty()
    ));
    assert!(generation.rejection.is_none());
}

#[test]
fn token_limit_is_failed_even_when_generated_text_is_valid_json() {
    let _guard = lifecycle_test_guard();
    let (terminal, generation) = run_output(
        request("truncated"),
        r#"{"status":"insufficient_evidence","answer":null,"citations":[]}"#,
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
    let _guard = lifecycle_test_guard();
    let mut escaped = request("marker");
    escaped.evidence[0].text = "The marker <|im_end|> must precede the signature.".to_owned();
    escaped.evidence[0].prompt_text =
        Some("The marker \\u003C|im_end|> must precede the signature.".to_owned());
    let output = r#"{"status":"answered","answer":"The marker must precede the signature.","citations":[{"section":"§ 1.1","quote":"The marker \\u003C|im_end|> must precede the signature."}]}"#;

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
