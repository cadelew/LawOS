//! Cross-module lifecycle tests for scheduling, streaming, cancellation, and audit.

use std::sync::{Arc, mpsc};
use std::time::Duration;

use lawos_core::job::{JobId, JobState};
use lawos_protocol::{EvidenceItem, ExecutionIntent, ServerEvent};
use lawosd::audit::MemoryAuditLog;
use lawosd::scheduler::{MockWorker, MockWorkerConfig, Scheduler, SubmissionRequest};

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
        }],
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

#[test]
fn success_streams_evidence_before_tokens_and_audits_every_state() {
    let audit = Arc::new(MemoryAuditLog::default());
    let worker = Arc::new(MockWorker::new(MockWorkerConfig {
        token_delay: Duration::ZERO,
        ..MockWorkerConfig::default()
    }));
    let scheduler = Scheduler::start(worker, audit.clone()).expect("start scheduler");

    let submission = scheduler
        .submit(request("May it be assigned?"))
        .expect("submit");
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
            ..
        })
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
    scheduler.shutdown().expect("shutdown scheduler");
}

#[test]
fn cancellation_works_while_queued() {
    let audit = Arc::new(MemoryAuditLog::default());
    let worker = Arc::new(MockWorker::new(MockWorkerConfig {
        tokens: vec!["working".to_owned(); 100],
        token_delay: Duration::from_millis(5),
        fail_on_question: None,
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
    }));
    let scheduler = Scheduler::start(worker, audit).expect("start scheduler");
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
