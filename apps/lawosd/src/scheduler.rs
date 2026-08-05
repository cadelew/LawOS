//! FIFO macro scheduler and mock streaming inference worker.

use std::collections::{HashMap, VecDeque};
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use lawos_core::job::{Job, JobEvent, JobId, JobState, StateChange, TransitionError};
use lawos_protocol::{EvidenceItem, ExecutionIntent, ExecutionSelection, ServerEvent};
use thiserror::Error;

use crate::audit::{AUDIT_SCHEMA_VERSION, AuditRecord, AuditSink, timestamp_unix_ms};
use crate::registry::{ExecutionRegistry, RegistryError};

/// Untrusted content and routing intent accepted from the local protocol.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SubmissionRequest {
    /// User question.
    pub question: String,
    /// Canonical prompt token IDs supplied unchanged after authorization.
    pub prompt_ids: Vec<u32>,
    /// Evidence that must precede generated tokens in the event stream.
    pub evidence: Vec<EvidenceItem>,
    /// Client execution preference subject to registry and capability policy.
    pub intent: ExecutionIntent,
}

/// Data authorized and prepared before a worker executes an answer request.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExecutionRequest {
    /// User question.
    pub question: String,
    /// Canonical prompt token IDs supplied unchanged to the worker.
    pub prompt_ids: Vec<u32>,
    /// Evidence that must precede generated tokens in the event stream.
    pub evidence: Vec<EvidenceItem>,
    /// Exact model and optional adapter authorized by the daemon.
    pub selection: ExecutionSelection,
}

/// Cooperative cancellation state shared with an executing worker.
#[derive(Clone, Default)]
pub struct CancellationToken {
    cancelled: Arc<AtomicBool>,
}

impl CancellationToken {
    /// Returns whether cancellation has been requested.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }
}

/// Sanitized error reported by an inference worker.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[error("{message}")]
pub struct WorkerError {
    message: String,
}

impl WorkerError {
    /// Creates a worker error safe to expose in terminal events and audit logs.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

/// Backend boundary owned by the macro scheduler.
pub trait InferenceWorker: Send + Sync + 'static {
    /// Executes one already-authorized request and emits stable text fragments.
    ///
    /// Workers own token execution only. They do not mutate job state, reorder
    /// evidence, or decide scheduling policy.
    ///
    /// # Errors
    ///
    /// Returns [`WorkerError`] when execution cannot finish successfully.
    fn execute(
        &self,
        request: &ExecutionRequest,
        cancellation: &CancellationToken,
        emit: &mut dyn FnMut(String),
    ) -> Result<(), WorkerError>;
}

/// Configuration for the deterministic first-milestone worker.
#[derive(Clone, Debug)]
pub struct MockWorkerConfig {
    /// Text fragments emitted in order.
    pub tokens: Vec<String>,
    /// Delay before each text fragment.
    pub token_delay: Duration,
    /// Exact question that triggers a clean worker failure in tests.
    pub fail_on_question: Option<String>,
}

impl Default for MockWorkerConfig {
    fn default() -> Self {
        Self {
            tokens: ["This", " is", " a", " mock", " answer."]
                .into_iter()
                .map(str::to_owned)
                .collect(),
            token_delay: Duration::from_millis(15),
            fail_on_question: None,
        }
    }
}

/// Deterministic streaming worker used until `lawrt-mac` implements the worker contract.
pub struct MockWorker {
    config: MockWorkerConfig,
}

impl MockWorker {
    /// Creates a mock worker with deterministic output and timing.
    #[must_use]
    pub const fn new(config: MockWorkerConfig) -> Self {
        Self { config }
    }
}

impl Default for MockWorker {
    fn default() -> Self {
        Self::new(MockWorkerConfig::default())
    }
}

impl InferenceWorker for MockWorker {
    fn execute(
        &self,
        request: &ExecutionRequest,
        cancellation: &CancellationToken,
        emit: &mut dyn FnMut(String),
    ) -> Result<(), WorkerError> {
        if self.config.fail_on_question.as_deref() == Some(request.question.as_str()) {
            return Err(WorkerError::new("mock worker failure"));
        }

        for token in &self.config.tokens {
            let started = Instant::now();
            while started.elapsed() < self.config.token_delay {
                if cancellation.is_cancelled() {
                    return Ok(());
                }
                let remaining = self.config.token_delay.saturating_sub(started.elapsed());
                thread::sleep(remaining.min(Duration::from_millis(2)));
            }
            if cancellation.is_cancelled() {
                return Ok(());
            }
            emit(token.clone());
        }
        Ok(())
    }
}

/// Scheduler operation failure.
#[derive(Debug, Error)]
pub enum SchedulerError {
    /// No submitted job has this ID.
    #[error("unknown job {0}")]
    UnknownJob(JobId),
    /// The domain state machine rejected the operation.
    #[error(transparent)]
    InvalidTransition(#[from] TransitionError),
    /// Model/adapter routing or authorization rejected the submission.
    #[error(transparent)]
    Selection(#[from] RegistryError),
    /// The audit sink rejected a transition before commit.
    #[error("writing lifecycle audit: {0}")]
    Audit(#[from] io::Error),
    /// Internal scheduler synchronization was poisoned.
    #[error("scheduler state lock poisoned")]
    Poisoned,
    /// Submission was attempted after shutdown.
    #[error("scheduler is shutting down")]
    ShuttingDown,
}

/// A newly submitted job and its ordered event receiver.
pub struct JobSubmission {
    /// Daemon-assigned ID.
    pub job_id: JobId,
    /// Exact authorized execution selected before the job was created.
    pub selection: ExecutionSelection,
    /// Ordered lifecycle, evidence, token, and completion events.
    pub events: mpsc::Receiver<ServerEvent>,
}

struct JobEntry {
    job: Job,
    request: ExecutionRequest,
    events: mpsc::Sender<ServerEvent>,
    cancellation: CancellationToken,
}

struct SchedulerState {
    next_job_id: u64,
    next_audit_sequence: u64,
    jobs: HashMap<JobId, JobEntry>,
    queue: VecDeque<JobId>,
    shutting_down: bool,
}

struct Shared {
    state: Mutex<SchedulerState>,
    ready: Condvar,
    worker: Arc<dyn InferenceWorker>,
    audit: Arc<dyn AuditSink>,
    registry: ExecutionRegistry,
}

/// Single-worker FIFO macro scheduler.
#[derive(Clone)]
pub struct Scheduler {
    shared: Arc<Shared>,
    worker_thread: Arc<Mutex<Option<JoinHandle<()>>>>,
}

impl Scheduler {
    /// Starts a scheduler thread around a worker and audit sink.
    ///
    /// # Errors
    ///
    /// Returns an I/O error when the worker thread cannot be spawned.
    pub fn start(worker: Arc<dyn InferenceWorker>, audit: Arc<dyn AuditSink>) -> io::Result<Self> {
        Self::start_with_registry(worker, audit, ExecutionRegistry::mock_default())
    }

    /// Starts a scheduler with an explicit validated execution registry.
    ///
    /// # Errors
    ///
    /// Returns an I/O error when the worker thread cannot be spawned.
    pub fn start_with_registry(
        worker: Arc<dyn InferenceWorker>,
        audit: Arc<dyn AuditSink>,
        registry: ExecutionRegistry,
    ) -> io::Result<Self> {
        let shared = Arc::new(Shared {
            state: Mutex::new(SchedulerState {
                next_job_id: 1,
                next_audit_sequence: 1,
                jobs: HashMap::new(),
                queue: VecDeque::new(),
                shutting_down: false,
            }),
            ready: Condvar::new(),
            worker,
            audit,
            registry,
        });
        let worker_shared = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name("lawos-scheduler".to_owned())
            .spawn(move || worker_loop(&worker_shared))?;
        Ok(Self {
            shared,
            worker_thread: Arc::new(Mutex::new(Some(handle))),
        })
    }

    /// Creates, audits, queues, and returns one job stream.
    ///
    /// # Errors
    ///
    /// Returns [`SchedulerError`] when the scheduler is shutting down, auditing
    /// fails, or internal synchronization has been poisoned.
    pub fn submit(&self, request: SubmissionRequest) -> Result<JobSubmission, SchedulerError> {
        let selection = self.shared.registry.resolve(&request.intent)?;
        let request = ExecutionRequest {
            question: request.question,
            prompt_ids: request.prompt_ids,
            evidence: request.evidence,
            selection: selection.clone(),
        };
        let (sender, events) = mpsc::channel();
        let mut state = self
            .shared
            .state
            .lock()
            .map_err(|_| SchedulerError::Poisoned)?;
        if state.shutting_down {
            return Err(SchedulerError::ShuttingDown);
        }

        let job_id = JobId::new(state.next_job_id);
        state.next_job_id += 1;
        record_audit(
            &mut state,
            self.shared.audit.as_ref(),
            job_id,
            "create",
            None,
            JobState::Created,
            None,
            &selection,
        )?;
        let entry = JobEntry {
            job: Job::new(job_id),
            request,
            events: sender,
            cancellation: CancellationToken::default(),
        };
        send_event(
            &entry.events,
            ServerEvent::StateChanged {
                job_id: job_id.get(),
                from: None,
                to: wire_state(JobState::Created),
            },
        );
        state.jobs.insert(job_id, entry);
        transition(
            &mut state,
            self.shared.audit.as_ref(),
            job_id,
            JobEvent::Queue,
            None,
        )?;
        state.queue.push_back(job_id);
        drop(state);
        self.shared.ready.notify_one();

        Ok(JobSubmission {
            job_id,
            selection,
            events,
        })
    }

    /// Cancels a queued or running job and closes its stream cleanly.
    ///
    /// # Errors
    ///
    /// Returns [`SchedulerError`] for an unknown job, an invalid lifecycle
    /// transition, an audit failure, or poisoned synchronization.
    pub fn cancel(&self, job_id: JobId) -> Result<JobState, SchedulerError> {
        let mut state = self
            .shared
            .state
            .lock()
            .map_err(|_| SchedulerError::Poisoned)?;
        if !state.jobs.contains_key(&job_id) {
            return Err(SchedulerError::UnknownJob(job_id));
        }
        let change = transition(
            &mut state,
            self.shared.audit.as_ref(),
            job_id,
            JobEvent::Cancel,
            None,
        )?;
        state.queue.retain(|queued| *queued != job_id);
        if let Some(entry) = state.jobs.get(&job_id) {
            entry.cancellation.cancel();
            send_event(
                &entry.events,
                ServerEvent::Completion {
                    job_id: job_id.get(),
                    state: wire_state(JobState::Cancelled),
                    error: None,
                },
            );
        }
        Ok(change.to)
    }

    /// Returns the current authoritative state of a job.
    ///
    /// # Errors
    ///
    /// Returns [`SchedulerError`] for an unknown job or poisoned synchronization.
    pub fn state(&self, job_id: JobId) -> Result<JobState, SchedulerError> {
        self.shared
            .state
            .lock()
            .map_err(|_| SchedulerError::Poisoned)?
            .jobs
            .get(&job_id)
            .map(|entry| entry.job.state())
            .ok_or(SchedulerError::UnknownJob(job_id))
    }

    /// Stops the worker loop after its current execution returns.
    ///
    /// # Errors
    ///
    /// Returns [`SchedulerError`] if synchronization is poisoned.
    pub fn shutdown(&self) -> Result<(), SchedulerError> {
        self.shared
            .state
            .lock()
            .map_err(|_| SchedulerError::Poisoned)?
            .shutting_down = true;
        self.shared.ready.notify_all();
        let handle = self
            .worker_thread
            .lock()
            .map_err(|_| SchedulerError::Poisoned)?
            .take();
        if let Some(handle) = handle {
            let _result = handle.join();
        }
        Ok(())
    }
}

fn worker_loop(shared: &Arc<Shared>) {
    loop {
        let selected = {
            let Ok(mut state) = shared.state.lock() else {
                return;
            };
            while state.queue.is_empty() && !state.shutting_down {
                let Ok(next) = shared.ready.wait(state) else {
                    return;
                };
                state = next;
            }
            if state.shutting_down && state.queue.is_empty() {
                return;
            }
            let Some(job_id) = state.queue.pop_front() else {
                continue;
            };
            let Ok(_) = transition(
                &mut state,
                shared.audit.as_ref(),
                job_id,
                JobEvent::Start,
                None,
            ) else {
                continue;
            };
            let Some(entry) = state.jobs.get(&job_id) else {
                continue;
            };
            send_event(
                &entry.events,
                ServerEvent::Evidence {
                    job_id: job_id.get(),
                    items: entry.request.evidence.clone(),
                },
            );
            (job_id, entry.request.clone(), entry.cancellation.clone())
        };

        let (job_id, request, cancellation) = selected;
        let mut emit = |text: String| emit_token(shared, job_id, text);
        let result = shared.worker.execute(&request, &cancellation, &mut emit);

        let Ok(mut state) = shared.state.lock() else {
            return;
        };
        let Some(entry) = state.jobs.get(&job_id) else {
            continue;
        };
        if entry.job.state() != JobState::Running {
            continue;
        }
        let (event, error) = match result {
            Ok(()) => (JobEvent::Complete, None),
            Err(error) => (JobEvent::Fail, Some(error.to_string())),
        };
        if transition(
            &mut state,
            shared.audit.as_ref(),
            job_id,
            event,
            error.clone(),
        )
        .is_err()
        {
            continue;
        }
        let Some(entry) = state.jobs.get(&job_id) else {
            continue;
        };
        send_event(
            &entry.events,
            ServerEvent::Completion {
                job_id: job_id.get(),
                state: wire_state(entry.job.state()),
                error,
            },
        );
    }
}

fn emit_token(shared: &Shared, job_id: JobId, text: String) {
    let Ok(state) = shared.state.lock() else {
        return;
    };
    let Some(entry) = state.jobs.get(&job_id) else {
        return;
    };
    if entry.job.state() == JobState::Running {
        send_event(
            &entry.events,
            ServerEvent::Token {
                job_id: job_id.get(),
                text,
            },
        );
    }
}

fn transition(
    state: &mut SchedulerState,
    audit: &dyn AuditSink,
    job_id: JobId,
    event: JobEvent,
    detail: Option<String>,
) -> Result<StateChange, SchedulerError> {
    let entry = state
        .jobs
        .get(&job_id)
        .ok_or(SchedulerError::UnknownJob(job_id))?;
    let mut candidate = entry.job.clone();
    let selection = entry.request.selection.clone();
    let change = candidate.apply(event)?;
    record_audit(
        state,
        audit,
        job_id,
        &event.to_string(),
        Some(change.from),
        change.to,
        detail,
        &selection,
    )?;
    let entry = state
        .jobs
        .get_mut(&job_id)
        .ok_or(SchedulerError::UnknownJob(job_id))?;
    entry.job = candidate;
    send_event(
        &entry.events,
        ServerEvent::StateChanged {
            job_id: job_id.get(),
            from: Some(wire_state(change.from)),
            to: wire_state(change.to),
        },
    );
    Ok(change)
}

#[allow(clippy::too_many_arguments)]
fn record_audit(
    state: &mut SchedulerState,
    audit: &dyn AuditSink,
    job_id: JobId,
    event: &str,
    from: Option<JobState>,
    to: JobState,
    detail: Option<String>,
    selection: &ExecutionSelection,
) -> io::Result<()> {
    let record = AuditRecord {
        schema_version: AUDIT_SCHEMA_VERSION,
        sequence: state.next_audit_sequence,
        timestamp_unix_ms: timestamp_unix_ms(),
        job_id: job_id.get(),
        event: event.to_owned(),
        from: from.map(wire_state),
        to: wire_state(to),
        detail,
        selection: selection.clone(),
    };
    audit.record(&record)?;
    state.next_audit_sequence += 1;
    Ok(())
}

fn send_event(sender: &mpsc::Sender<ServerEvent>, event: ServerEvent) {
    let _result = sender.send(event);
}

const fn wire_state(state: JobState) -> lawos_protocol::JobState {
    match state {
        JobState::Created => lawos_protocol::JobState::Created,
        JobState::Queued => lawos_protocol::JobState::Queued,
        JobState::Running => lawos_protocol::JobState::Running,
        JobState::Completed => lawos_protocol::JobState::Completed,
        JobState::Cancelled => lawos_protocol::JobState::Cancelled,
        JobState::Failed => lawos_protocol::JobState::Failed,
    }
}
