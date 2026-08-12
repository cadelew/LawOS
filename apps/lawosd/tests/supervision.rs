//! Process-boundary crash and hang containment tests.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, mpsc};
use std::time::Duration;

use lawos_protocol::{
    DocumentId, EvidenceContext, ExecutionIntent, IdempotencyKey, PreparationMetrics, ServerEvent,
    SubmissionControl,
};
use lawosd::audit::MemoryAuditLog;
use lawosd::scheduler::{InferenceWorker, MockWorker, Scheduler, SubmissionRequest};
use lawosd::worker_process::{SupervisedProcessWorker, WorkerLaunchConfig};

fn request(key: &str) -> SubmissionRequest {
    SubmissionRequest {
        document_id: DocumentId("sha256:supervision".to_owned()),
        question: "supervise the worker".to_owned(),
        prompt_ids: vec![1, 2, 3],
        evidence: Vec::new(),
        evidence_context: EvidenceContext::default(),
        preparation_metrics: PreparationMetrics::default(),
        intent: ExecutionIntent::local_contract_qa(),
        control: SubmissionControl {
            idempotency_key: IdempotencyKey::new(key),
            queue_deadline_unix_ms: None,
            execution_deadline_unix_ms: None,
            max_output_tokens: 32,
        },
    }
}

fn failed_completion(receiver: &mpsc::Receiver<ServerEvent>) -> String {
    loop {
        if let ServerEvent::Completion {
            state: lawos_protocol::JobState::Failed,
            error: Some(error),
            ..
        } = receiver
            .recv_timeout(Duration::from_secs(10))
            .expect("supervised worker terminal event")
        {
            return error;
        }
    }
}

fn supervised(config: WorkerLaunchConfig, timeout: Duration) -> Arc<dyn InferenceWorker> {
    let expected = MockWorker::default().capabilities();
    Arc::new(SupervisedProcessWorker::launch_with_executable(
        config,
        expected,
        timeout,
        PathBuf::from(env!("CARGO_BIN_EXE_lawosd")),
    ))
}

fn process_test_guard() -> MutexGuard<'static, ()> {
    static PROCESS_TEST: OnceLock<Mutex<()>> = OnceLock::new();
    PROCESS_TEST
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[test]
fn worker_death_after_provisional_tokens_fails_and_discards_output() {
    let _guard = process_test_guard();
    let scheduler = Scheduler::start(
        supervised(
            WorkerLaunchConfig::TestCrashAfterToken,
            Duration::from_secs(1),
        ),
        Arc::new(MemoryAuditLog::default()),
    )
    .expect("scheduler");
    let submission = scheduler.submit(request("process-crash")).expect("submit");
    let error = failed_completion(&submission.events);
    assert!(
        error.contains("provisional output was discarded"),
        "{error}"
    );
    scheduler.shutdown().expect("shutdown");
}

#[test]
fn hung_worker_is_killed_by_the_supervisor() {
    let _guard = process_test_guard();
    let scheduler = Scheduler::start(
        supervised(WorkerLaunchConfig::TestHang, Duration::from_millis(50)),
        Arc::new(MemoryAuditLog::default()),
    )
    .expect("scheduler");
    let submission = scheduler.submit(request("process-hang")).expect("submit");
    let error = failed_completion(&submission.events);
    assert!(error.contains("hang detected"), "{error}");
    scheduler.shutdown().expect("shutdown");
}
