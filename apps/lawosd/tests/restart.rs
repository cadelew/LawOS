//! Durable journal tests for daemon restart, ID continuity, and orphan recovery.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use lawos_core::job::JobState as DomainState;
use lawos_protocol::{
    AdmissionEstimate, DocumentId, EvidenceContext, EvidenceItem, ExecutionIntent, IdempotencyKey,
    JobState, PreparationMetrics, SubmissionControl,
};
use lawosd::audit::{
    AUDIT_SCHEMA_VERSION, AuditRecord, AuditSink, PersistedRequest, timestamp_unix_ms,
};
use lawosd::journal::SqliteJournal;
use lawosd::registry::ExecutionRegistry;
use lawosd::scheduler::{MockWorker, MockWorkerConfig, Scheduler, SubmissionRequest};

static PATH_SEQUENCE: AtomicU64 = AtomicU64::new(1);

struct TestDatabase {
    path: PathBuf,
}

impl TestDatabase {
    fn new() -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let sequence = PATH_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        Self {
            path: std::env::temp_dir().join(format!(
                "lawos-restart-{}-{nanos}-{sequence}.sqlite3",
                std::process::id()
            )),
        }
    }
}

impl Drop for TestDatabase {
    fn drop(&mut self) {
        remove_if_present(&self.path);
        remove_if_present(&PathBuf::from(format!("{}-wal", self.path.display())));
        remove_if_present(&PathBuf::from(format!("{}-shm", self.path.display())));
    }
}

fn remove_if_present(path: &Path) {
    match fs::remove_file(path) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => panic!("removing test database {}: {error}", path.display()),
    }
}

fn request(question: &str) -> SubmissionRequest {
    SubmissionRequest {
        document_id: DocumentId("sha256:test-document".to_owned()),
        question: question.to_owned(),
        prompt_ids: vec![11, 22, 33],
        evidence: vec![EvidenceItem {
            address: "4.2".to_owned(),
            heading: Some("Assignment".to_owned()),
            raw_start: 100,
            raw_end: 140,
            text: "Consent is required.".to_owned(),
            prompt_text: None,
        }],
        evidence_context: EvidenceContext::default(),
        preparation_metrics: PreparationMetrics::default(),
        intent: ExecutionIntent::local_contract_qa(),
        control: SubmissionControl {
            idempotency_key: IdempotencyKey::new(format!("restart-{question}")),
            queue_deadline_unix_ms: None,
            execution_deadline_unix_ms: None,
            max_output_tokens: 256,
        },
    }
}

fn persisted_request(question: &str) -> PersistedRequest {
    let registry = ExecutionRegistry::mock_default();
    let (selection, authorization) = registry
        .authorize(&ExecutionIntent::local_contract_qa(), 1)
        .expect("resolve mock runtime");
    let request = request(question);
    PersistedRequest {
        document_id: request.document_id,
        question: request.question,
        prompt_ids: request.prompt_ids,
        evidence: request.evidence,
        evidence_context: request.evidence_context,
        preparation_metrics: request.preparation_metrics,
        selection,
        admission: AdmissionEstimate {
            prompt_tokens: 3,
            output_tokens: 256,
            memory_bytes: 259 * 16 * 1024,
        },
        authorization,
        control: request.control,
    }
}

fn record(
    journal: &SqliteJournal,
    request: &PersistedRequest,
    sequence: u64,
    job_id: u64,
    event: &str,
    from: Option<JobState>,
    to: JobState,
) {
    journal
        .record(&AuditRecord {
            schema_version: AUDIT_SCHEMA_VERSION,
            sequence,
            timestamp_unix_ms: timestamp_unix_ms(),
            job_id,
            event: event.to_owned(),
            from,
            to,
            detail: None,
            selection: request.selection.clone(),
            generation: None,
            metrics: None,
        })
        .expect("persist transition");
}

fn wait_for_terminal(receiver: &mpsc::Receiver<lawos_protocol::ServerEvent>) {
    loop {
        let event = receiver
            .recv_timeout(Duration::from_secs(10))
            .expect("terminal event after restart test submission");
        if matches!(event, lawos_protocol::ServerEvent::Completion { .. }) {
            return;
        }
    }
}

#[test]
fn completed_state_ids_and_audit_sequences_continue_across_restart() {
    let database = TestDatabase::new();
    let worker = Arc::new(MockWorker::new(MockWorkerConfig {
        token_delay: Duration::ZERO,
        ..MockWorkerConfig::default()
    }));
    let journal = Arc::new(SqliteJournal::open(&database.path).expect("open journal"));
    let scheduler = Scheduler::start(worker.clone(), journal.clone()).expect("start scheduler");
    let first_request = request("first");
    let first = scheduler
        .submit(first_request.clone())
        .expect("submit first");
    assert_eq!(first.job_id.get(), 1);
    wait_for_terminal(&first.events);
    let generation = journal
        .job_generation(first.job_id.get())
        .expect("read persisted generation")
        .expect("completed generation");
    assert_eq!(
        generation.answer.expect("structured answer").status,
        lawos_protocol::AnswerStatus::InsufficientEvidence
    );
    assert!(generation.rejection.is_none());
    let metrics = journal
        .job_metrics(first.job_id.get())
        .expect("read persisted metrics")
        .expect("completed metrics");
    assert!(metrics.daemon_total_micros.is_some());
    assert!(metrics.worker_micros.is_some());
    scheduler.shutdown().expect("shutdown first scheduler");
    drop(scheduler);
    drop(journal);

    let journal = Arc::new(SqliteJournal::open(&database.path).expect("reopen journal"));
    let scheduler = Scheduler::start(worker, journal.clone()).expect("restart scheduler");
    assert_eq!(
        scheduler
            .state(lawos_core::job::JobId::new(1))
            .expect("persisted completed state"),
        DomainState::Completed
    );
    let resumed = scheduler
        .submit(first_request)
        .expect("idempotent submit after restart");
    assert_eq!(resumed.job_id.get(), 1);
    assert!(resumed.reused);
    wait_for_terminal(&resumed.events);
    let second = scheduler.submit(request("second")).expect("submit second");
    assert_eq!(second.job_id.get(), 2);
    wait_for_terminal(&second.events);

    let snapshot = journal.snapshot().expect("journal snapshot");
    assert_eq!(snapshot.next_job_id, 3);
    assert_eq!(snapshot.next_sequence, 9);
    scheduler.shutdown().expect("shutdown second scheduler");
}

#[test]
fn formerly_running_job_fails_cleanly_during_restart_reconciliation() {
    let database = TestDatabase::new();
    let request = persisted_request("interrupted");
    let journal = SqliteJournal::open(&database.path).expect("open journal");
    journal
        .store_request(7, &request)
        .expect("store recoverable request");
    record(&journal, &request, 10, 7, "create", None, JobState::Created);
    record(
        &journal,
        &request,
        11,
        7,
        "queue",
        Some(JobState::Created),
        JobState::Queued,
    );
    record(
        &journal,
        &request,
        12,
        7,
        "start",
        Some(JobState::Queued),
        JobState::Running,
    );
    drop(journal);

    let journal = Arc::new(SqliteJournal::open(&database.path).expect("reopen journal"));
    let scheduler = Scheduler::start(Arc::new(MockWorker::default()), journal.clone())
        .expect("restart scheduler");

    assert_eq!(
        scheduler
            .state(lawos_core::job::JobId::new(7))
            .expect("reconciled state"),
        DomainState::Failed
    );
    let snapshot = journal.snapshot().expect("journal snapshot");
    assert_eq!(snapshot.next_job_id, 8);
    assert_eq!(snapshot.next_sequence, 14);
    assert!(snapshot.recoverable_jobs.is_empty());
    scheduler.shutdown().expect("shutdown scheduler");
}

#[test]
fn queued_job_replays_the_original_authorized_request_after_restart() {
    let database = TestDatabase::new();
    let request = persisted_request("replay me");
    let journal = SqliteJournal::open(&database.path).expect("open journal");
    journal
        .store_request(3, &request)
        .expect("store recoverable request");
    record(&journal, &request, 1, 3, "create", None, JobState::Created);
    record(
        &journal,
        &request,
        2,
        3,
        "queue",
        Some(JobState::Created),
        JobState::Queued,
    );
    drop(journal);

    let journal = Arc::new(SqliteJournal::open(&database.path).expect("reopen journal"));
    let worker = Arc::new(MockWorker::new(MockWorkerConfig {
        token_delay: Duration::ZERO,
        ..MockWorkerConfig::default()
    }));
    let scheduler = Scheduler::start(worker, journal.clone()).expect("restart scheduler");

    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while scheduler
        .state(lawos_core::job::JobId::new(3))
        .expect("replayed job state")
        != DomainState::Completed
    {
        assert!(
            std::time::Instant::now() < deadline,
            "replayed job timed out"
        );
        std::thread::yield_now();
    }
    assert!(
        journal
            .snapshot()
            .expect("snapshot")
            .recoverable_jobs
            .is_empty()
    );
    scheduler.shutdown().expect("shutdown scheduler");
}
