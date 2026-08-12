//! Durable bounded macro scheduler and inference worker contract.

use std::collections::{HashMap, VecDeque};
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use lawevidence::schema::{
    AnswerStatus as EvidenceAnswerStatus, StructuredAnswer as EvidenceStructuredAnswer,
};
use lawevidence::verify::canonical_excerpt_quote;
use lawevidence::{ExcerptVerdict, verify_excerpts};
use lawos_core::job::{Job, JobEvent, JobId, JobState, StateChange, TransitionError};
use lawos_protocol::{
    AdmissionEstimate, AnswerResult, AnswerStatus, AuthorizationSnapshot, Citation, CitationSource,
    CitationVerdict, CitationVerification, DocumentId, EvidenceContext, EvidenceCoverage,
    EvidenceItem, ExecutionIntent, ExecutionSelection, GenerationFinishReason, InferenceMetrics,
    JobMetrics, PreparationMetrics, SelectedModel, ServerEvent, StructuredAnswer,
    SubmissionControl, WorkerCapabilities,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::audit::{
    AUDIT_SCHEMA_VERSION, AuditRecord, AuditSink, PersistedGeneration, PersistedOutcome,
    PersistedRequest, RecoveredJob, SubmissionClaim, timestamp_unix_ms,
};
use crate::registry::{ExecutionRegistry, RegistryError};

/// Daemon-prepared inference input plus the client's untrusted routing intent.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SubmissionRequest {
    /// Immutable source identity established by daemon document compilation.
    pub document_id: DocumentId,
    /// User question.
    pub question: String,
    /// Canonical prompt token IDs supplied unchanged after authorization.
    pub prompt_ids: Vec<u32>,
    /// Evidence that must precede generated tokens in the event stream.
    pub evidence: Vec<EvidenceItem>,
    /// Coverage and review constraints produced with the evidence package.
    pub evidence_context: EvidenceContext,
    /// Daemon-owned retrieval and prompt construction measurements.
    pub preparation_metrics: PreparationMetrics,
    /// Client execution preference subject to registry and capability policy.
    pub intent: ExecutionIntent,
    /// Durable idempotency, token reservation, and deadline controls.
    pub control: SubmissionControl,
}

/// Data authorized and prepared before a worker executes an answer request.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ExecutionRequest {
    /// Immutable source identity used to construct citation locators.
    pub document_id: DocumentId,
    /// User question.
    pub question: String,
    /// Canonical prompt token IDs supplied unchanged to the worker.
    pub prompt_ids: Vec<u32>,
    /// Evidence that must precede generated tokens in the event stream.
    pub evidence: Vec<EvidenceItem>,
    /// Coverage and review constraints governing output validation.
    pub evidence_context: EvidenceContext,
    /// Daemon-owned retrieval and prompt construction measurements.
    pub preparation_metrics: PreparationMetrics,
    /// Exact model and optional adapter authorized by the daemon.
    pub selection: ExecutionSelection,
    /// Durable client lifecycle controls.
    pub control: SubmissionControl,
    /// Daemon-owned admission reservation.
    pub admission: AdmissionEstimate,
    /// Capability grant frozen at admission.
    pub authorization: AuthorizationSnapshot,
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
    metrics: Box<InferenceMetrics>,
}

/// Why an inference worker returned control to the scheduler.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum WorkerFinishReason {
    /// The model emitted its end-of-generation marker.
    EndOfGeneration,
    /// The configured generation limit was reached.
    MaxTokens,
    /// The worker observed cooperative cancellation.
    Cancelled,
}

/// Successful worker execution metadata.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct WorkerOutput {
    /// Why generation ended.
    pub finish_reason: WorkerFinishReason,
    /// Backend-owned counters and durations.
    pub metrics: InferenceMetrics,
}

impl WorkerError {
    /// Creates a worker error safe to expose in terminal events and audit logs.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            metrics: Box::default(),
        }
    }

    /// Attaches partial backend metrics to a failed execution.
    #[must_use]
    pub fn with_metrics(mut self, metrics: InferenceMetrics) -> Self {
        self.metrics = Box::new(metrics);
        self
    }

    const fn metrics(&self) -> InferenceMetrics {
        *self.metrics
    }

    pub(crate) const fn wire_metrics(&self) -> InferenceMetrics {
        self.metrics()
    }

    pub(crate) fn wire_message(&self) -> &str {
        &self.message
    }
}

/// Backend boundary owned by the macro scheduler.
pub trait InferenceWorker: Send + Sync + 'static {
    /// Returns the worker handshake used for dispatch compatibility checks.
    fn capabilities(&self) -> WorkerCapabilities;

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
    ) -> Result<WorkerOutput, WorkerError>;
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
    /// Finish reason returned after all configured fragments are emitted.
    pub finish_reason: WorkerFinishReason,
}

impl Default for MockWorkerConfig {
    fn default() -> Self {
        Self {
            tokens: [r#"{"status":"insufficient_evidence","answer":null,"citations":[]}"#]
                .into_iter()
                .map(str::to_owned)
                .collect(),
            token_delay: Duration::from_millis(15),
            fail_on_question: None,
            finish_reason: WorkerFinishReason::EndOfGeneration,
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
    fn capabilities(&self) -> WorkerCapabilities {
        WorkerCapabilities {
            model: SelectedModel {
                handle: lawos_protocol::ModelHandle::new("model/mock-contract-base@1"),
                model_id: "mock-contract-base".to_owned(),
                revision: "1".to_owned(),
            },
            context_capacity: 8_192,
            tokenizer_abi: "mock-tokenizer-v1".to_owned(),
            cancellation: true,
            adapters: false,
            telemetry: ["prompt_tokens", "generated_tokens", "worker_micros"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
            load_failure: None,
        }
    }

    fn execute(
        &self,
        request: &ExecutionRequest,
        cancellation: &CancellationToken,
        emit: &mut dyn FnMut(String),
    ) -> Result<WorkerOutput, WorkerError> {
        if self.config.fail_on_question.as_deref() == Some(request.question.as_str()) {
            return Err(WorkerError::new("mock worker failure"));
        }

        for token in &self.config.tokens {
            let started = Instant::now();
            while started.elapsed() < self.config.token_delay {
                if cancellation.is_cancelled() {
                    return Ok(WorkerOutput {
                        finish_reason: WorkerFinishReason::Cancelled,
                        metrics: mock_metrics(request),
                    });
                }
                let remaining = self.config.token_delay.saturating_sub(started.elapsed());
                thread::sleep(remaining.min(Duration::from_millis(2)));
            }
            if cancellation.is_cancelled() {
                return Ok(WorkerOutput {
                    finish_reason: WorkerFinishReason::Cancelled,
                    metrics: mock_metrics(request),
                });
            }
            emit(token.clone());
        }
        Ok(WorkerOutput {
            finish_reason: self.config.finish_reason,
            metrics: mock_metrics(request),
        })
    }
}

/// Worker placeholder that keeps the daemon available after a model load failure.
pub struct UnavailableWorker {
    capabilities: WorkerCapabilities,
    failure: String,
}

impl UnavailableWorker {
    /// Creates a worker handshake that durably rejects dispatch until restart.
    #[must_use]
    pub fn new(model: SelectedModel, context_capacity: u64, failure: impl Into<String>) -> Self {
        let failure = failure.into();
        Self {
            capabilities: WorkerCapabilities {
                model,
                context_capacity,
                tokenizer_abi: "unavailable".to_owned(),
                cancellation: true,
                adapters: false,
                telemetry: Vec::new(),
                load_failure: Some(failure.clone()),
            },
            failure,
        }
    }
}

impl InferenceWorker for UnavailableWorker {
    fn capabilities(&self) -> WorkerCapabilities {
        self.capabilities.clone()
    }

    fn execute(
        &self,
        _request: &ExecutionRequest,
        _cancellation: &CancellationToken,
        _emit: &mut dyn FnMut(String),
    ) -> Result<WorkerOutput, WorkerError> {
        Err(WorkerError::new(self.failure.clone()))
    }
}

fn mock_metrics(request: &ExecutionRequest) -> InferenceMetrics {
    InferenceMetrics {
        prompt_tokens: Some(u64::try_from(request.prompt_ids.len()).unwrap_or(u64::MAX)),
        ..InferenceMetrics::default()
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
    /// A durable idempotency key was reused for different work.
    #[error("idempotency key {0:?} was already used for a different request")]
    IdempotencyConflict(String),
    /// The key is empty or too large to store safely.
    #[error("idempotency key must contain 1..=256 bytes")]
    InvalidIdempotencyKey,
    /// The bounded scheduler queue has no free slot.
    #[error("scheduler overloaded: queued job limit {limit} reached")]
    QueueFull {
        /// Configured queue bound.
        limit: usize,
    },
    /// Aggregate token reservation would exceed the configured limit.
    #[error("scheduler overloaded: token admission requires {requested}, {available} available")]
    TokenOverload {
        /// Request reservation.
        requested: u64,
        /// Remaining capacity.
        available: u64,
    },
    /// Aggregate memory reservation would exceed the configured limit.
    #[error(
        "scheduler overloaded: memory admission requires {requested} bytes, {available} available"
    )]
    MemoryOverload {
        /// Request reservation.
        requested: u64,
        /// Remaining capacity.
        available: u64,
    },
    /// Prompt and output reservation exceeds worker context.
    #[error("request reserves {requested} tokens but worker context capacity is {capacity}")]
    ContextCapacity {
        /// Total request tokens.
        requested: u64,
        /// Worker limit.
        capacity: u64,
    },
    /// A supplied deadline was already expired or internally inconsistent.
    #[error("invalid or expired request deadlines")]
    InvalidDeadline,
}

/// Bounded scheduler admission policy.
#[derive(Clone, Debug)]
pub struct SchedulerConfig {
    /// Maximum waiting jobs; the currently running job is not counted.
    pub max_queued_jobs: usize,
    /// Maximum prompt plus reserved output tokens across queued/running jobs.
    pub max_admitted_tokens: u64,
    /// Maximum conservative request-owned memory across queued/running jobs.
    pub max_admitted_memory_bytes: u64,
    /// Conservative KV/workspace estimate per admitted token.
    pub estimated_bytes_per_token: u64,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_queued_jobs: 32,
            max_admitted_tokens: 131_072,
            max_admitted_memory_bytes: 2 * 1024 * 1024 * 1024,
            estimated_bytes_per_token: 16 * 1024,
        }
    }
}

/// A newly submitted job and its ordered event receiver.
pub struct JobSubmission {
    /// Daemon-assigned ID.
    pub job_id: JobId,
    /// Exact authorized execution selected before the job was created.
    pub selection: ExecutionSelection,
    /// Ordered lifecycle, evidence, token, and completion events.
    pub events: mpsc::Receiver<ServerEvent>,
    /// True when this is an attachment to an existing durable job.
    pub reused: bool,
    /// Committed request resource reservation.
    pub admission: AdmissionEstimate,
    /// Original authorization snapshot.
    pub authorization: AuthorizationSnapshot,
}

struct JobEntry {
    job: Job,
    request: ExecutionRequest,
    events: Vec<mpsc::Sender<ServerEvent>>,
    cancellation: CancellationToken,
    timing: JobTiming,
    generated_text: String,
    terminal: Option<TerminalSnapshot>,
    admission_released: bool,
}

#[derive(Clone)]
struct TerminalSnapshot {
    error: Option<String>,
    answer: Option<AnswerResult>,
    metrics: JobMetrics,
}

struct JobTiming {
    accepted: Instant,
    queued: Instant,
    started: Option<Instant>,
    first_token: Option<Instant>,
    recovered: bool,
}

struct SchedulerState {
    next_job_id: u64,
    next_audit_sequence: u64,
    jobs: HashMap<JobId, JobEntry>,
    queue: VecDeque<JobId>,
    shutting_down: bool,
    idempotency: HashMap<String, (String, JobId)>,
    admitted_tokens: u64,
    admitted_memory_bytes: u64,
}

struct Shared {
    state: Mutex<SchedulerState>,
    ready: Condvar,
    worker: Arc<dyn InferenceWorker>,
    audit: Arc<dyn AuditSink>,
    registry: ExecutionRegistry,
    capabilities: WorkerCapabilities,
    config: SchedulerConfig,
    worker_stopped: AtomicBool,
}

/// Single-worker FIFO scheduler with durable admission and deadline policy.
#[derive(Clone)]
pub struct Scheduler {
    shared: Arc<Shared>,
    worker_thread: Arc<Mutex<Option<JoinHandle<()>>>>,
    deadline_thread: Arc<Mutex<Option<JoinHandle<()>>>>,
}

impl Scheduler {
    /// Starts a scheduler thread around a worker and audit sink.
    ///
    /// # Errors
    ///
    /// Returns an I/O error when the worker thread cannot be spawned.
    pub fn start(worker: Arc<dyn InferenceWorker>, audit: Arc<dyn AuditSink>) -> io::Result<Self> {
        Self::start_with_config(
            worker,
            audit,
            ExecutionRegistry::mock_default(),
            SchedulerConfig::default(),
        )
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
        Self::start_with_config(worker, audit, registry, SchedulerConfig::default())
    }

    /// Starts a scheduler with explicit registry and bounded admission policy.
    ///
    /// # Errors
    ///
    /// Returns an I/O error when durable recovery or thread startup fails.
    pub fn start_with_config(
        worker: Arc<dyn InferenceWorker>,
        audit: Arc<dyn AuditSink>,
        registry: ExecutionRegistry,
        config: SchedulerConfig,
    ) -> io::Result<Self> {
        let snapshot = audit.snapshot()?;
        let idempotency = snapshot
            .idempotency
            .iter()
            .map(|record| {
                (
                    record.key.clone(),
                    (
                        record.request_fingerprint.clone(),
                        JobId::new(record.job_id),
                    ),
                )
            })
            .collect();
        let mut state = SchedulerState {
            next_job_id: snapshot.next_job_id,
            next_audit_sequence: snapshot.next_sequence,
            jobs: HashMap::new(),
            queue: VecDeque::new(),
            shutting_down: false,
            idempotency,
            admitted_tokens: 0,
            admitted_memory_bytes: 0,
        };
        for recovered in snapshot.recoverable_jobs {
            restore_job(&mut state, recovered)?;
        }
        let (admitted_tokens, admitted_memory_bytes) =
            state
                .jobs
                .values()
                .fold((0_u64, 0_u64), |(tokens, memory), entry| {
                    (
                        tokens
                            .saturating_add(entry.request.admission.prompt_tokens)
                            .saturating_add(entry.request.admission.output_tokens),
                        memory.saturating_add(entry.request.admission.memory_bytes),
                    )
                });
        state.admitted_tokens = admitted_tokens;
        state.admitted_memory_bytes = admitted_memory_bytes;
        let recovered_ids: Vec<_> = state.jobs.keys().copied().collect();
        for job_id in recovered_ids {
            let Some(job_state) = state.jobs.get(&job_id).map(|entry| entry.job.state()) else {
                continue;
            };
            match job_state {
                JobState::Created => {
                    transition(&mut state, audit.as_ref(), job_id, JobEvent::Queue, None)
                        .map_err(io::Error::other)?;
                    state.queue.push_back(job_id);
                }
                JobState::Queued => state.queue.push_back(job_id),
                JobState::Running => {
                    transition(
                        &mut state,
                        audit.as_ref(),
                        job_id,
                        JobEvent::Fail,
                        Some("daemon restarted while worker execution was in flight".to_owned()),
                    )
                    .map_err(io::Error::other)?;
                    release_admission(&mut state, job_id);
                }
                JobState::Completed | JobState::Cancelled | JobState::Failed => {}
            }
        }
        let capabilities = worker.capabilities();
        audit.record_worker_status(&capabilities)?;
        let shared = Arc::new(Shared {
            state: Mutex::new(state),
            ready: Condvar::new(),
            worker,
            audit,
            registry,
            capabilities,
            config,
            worker_stopped: AtomicBool::new(false),
        });
        let worker_shared = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name("lawos-scheduler".to_owned())
            .spawn(move || {
                worker_loop(&worker_shared);
                worker_shared.worker_stopped.store(true, Ordering::Release);
                worker_shared.ready.notify_all();
            })?;
        let deadline_shared = Arc::clone(&shared);
        let deadline_handle = thread::Builder::new()
            .name("lawos-deadlines".to_owned())
            .spawn(move || deadline_loop(&deadline_shared))?;
        Ok(Self {
            shared,
            worker_thread: Arc::new(Mutex::new(Some(handle))),
            deadline_thread: Arc::new(Mutex::new(Some(deadline_handle))),
        })
    }

    /// Creates, audits, queues, and returns one job stream.
    ///
    /// # Errors
    ///
    /// Returns [`SchedulerError`] when the scheduler is shutting down, auditing
    /// fails, or internal synchronization has been poisoned.
    #[allow(clippy::too_many_lines)]
    pub fn submit(&self, request: SubmissionRequest) -> Result<JobSubmission, SchedulerError> {
        let key = request.control.idempotency_key.as_str();
        if key.is_empty() || key.len() > 256 {
            return Err(SchedulerError::InvalidIdempotencyKey);
        }
        let fingerprint = request_fingerprint(&request)?;
        let mut state = self
            .shared
            .state
            .lock()
            .map_err(|_| SchedulerError::Poisoned)?;
        if state.shutting_down {
            return Err(SchedulerError::ShuttingDown);
        }
        if let Some((existing_fingerprint, job_id)) = state.idempotency.get(key).cloned() {
            if existing_fingerprint != fingerprint {
                return Err(SchedulerError::IdempotencyConflict(key.to_owned()));
            }
            return attach_existing(&mut state, self.shared.audit.as_ref(), job_id);
        }

        let now = now_unix_ms();
        validate_deadlines(&request.control, now)?;
        let (selection, authorization) = self.shared.registry.authorize(&request.intent, now)?;
        self.shared
            .registry
            .negotiate(&selection, &self.shared.capabilities)?;
        let admission = admission_estimate(&request, &self.shared.config);
        let total_tokens = admission
            .prompt_tokens
            .saturating_add(admission.output_tokens);
        if total_tokens > self.shared.capabilities.context_capacity {
            return Err(SchedulerError::ContextCapacity {
                requested: total_tokens,
                capacity: self.shared.capabilities.context_capacity,
            });
        }
        if state.queue.len() >= self.shared.config.max_queued_jobs {
            return Err(SchedulerError::QueueFull {
                limit: self.shared.config.max_queued_jobs,
            });
        }
        let available_tokens = self
            .shared
            .config
            .max_admitted_tokens
            .saturating_sub(state.admitted_tokens);
        if total_tokens > available_tokens {
            return Err(SchedulerError::TokenOverload {
                requested: total_tokens,
                available: available_tokens,
            });
        }
        let available_memory = self
            .shared
            .config
            .max_admitted_memory_bytes
            .saturating_sub(state.admitted_memory_bytes);
        if admission.memory_bytes > available_memory {
            return Err(SchedulerError::MemoryOverload {
                requested: admission.memory_bytes,
                available: available_memory,
            });
        }

        let request = ExecutionRequest {
            document_id: request.document_id,
            question: request.question,
            prompt_ids: request.prompt_ids,
            evidence: request.evidence,
            evidence_context: request.evidence_context.clone(),
            preparation_metrics: request.preparation_metrics,
            selection: selection.clone(),
            control: request.control,
            admission,
            authorization: authorization.clone(),
        };
        let (sender, events) = mpsc::channel();
        let accepted = Instant::now();

        let job_id = JobId::new(state.next_job_id);
        let persisted = PersistedRequest {
            document_id: request.document_id.clone(),
            question: request.question.clone(),
            prompt_ids: request.prompt_ids.clone(),
            evidence: request.evidence.clone(),
            evidence_context: request.evidence_context.clone(),
            preparation_metrics: request.preparation_metrics,
            selection: selection.clone(),
            control: request.control.clone(),
            admission,
            authorization: authorization.clone(),
        };
        let create = AuditRecord {
            schema_version: AUDIT_SCHEMA_VERSION,
            sequence: state.next_audit_sequence,
            timestamp_unix_ms: timestamp_unix_ms(),
            job_id: job_id.get(),
            event: "create".to_owned(),
            from: None,
            to: lawos_protocol::JobState::Created,
            detail: None,
            selection: selection.clone(),
            generation: None,
            metrics: None,
        };
        let queued = AuditRecord {
            schema_version: AUDIT_SCHEMA_VERSION,
            sequence: state.next_audit_sequence.saturating_add(1),
            timestamp_unix_ms: timestamp_unix_ms(),
            job_id: job_id.get(),
            event: "queue".to_owned(),
            from: Some(lawos_protocol::JobState::Created),
            to: lawos_protocol::JobState::Queued,
            detail: None,
            selection: selection.clone(),
            generation: None,
            metrics: None,
        };
        match self.shared.audit.claim_submission(
            request.control.idempotency_key.as_str(),
            &fingerprint,
            job_id.get(),
            &persisted,
            &create,
            &queued,
        )? {
            SubmissionClaim::Created => {}
            SubmissionClaim::Existing {
                job_id: existing,
                request_fingerprint,
            } => {
                if request_fingerprint != fingerprint {
                    return Err(SchedulerError::IdempotencyConflict(
                        request.control.idempotency_key.0,
                    ));
                }
                state.idempotency.insert(
                    request.control.idempotency_key.0,
                    (request_fingerprint, JobId::new(existing)),
                );
                return attach_existing(
                    &mut state,
                    self.shared.audit.as_ref(),
                    JobId::new(existing),
                );
            }
        }
        state.next_job_id = state.next_job_id.saturating_add(1);
        state.next_audit_sequence = state.next_audit_sequence.saturating_add(2);
        state.idempotency.insert(
            request.control.idempotency_key.0.clone(),
            (fingerprint, job_id),
        );
        let mut job = Job::new(job_id);
        let _queued_change = job.apply(JobEvent::Queue)?;
        let entry = JobEntry {
            job,
            request,
            events: vec![sender],
            cancellation: CancellationToken::default(),
            timing: JobTiming {
                accepted,
                queued: accepted,
                started: None,
                first_token: None,
                recovered: false,
            },
            generated_text: String::new(),
            terminal: None,
            admission_released: false,
        };
        broadcast_event(
            &entry.events,
            &ServerEvent::StateChanged {
                job_id: job_id.get(),
                from: None,
                to: wire_state(JobState::Created),
            },
        );
        broadcast_event(
            &entry.events,
            &ServerEvent::StateChanged {
                job_id: job_id.get(),
                from: Some(lawos_protocol::JobState::Created),
                to: lawos_protocol::JobState::Queued,
            },
        );
        state.jobs.insert(job_id, entry);
        state.admitted_tokens = state.admitted_tokens.saturating_add(total_tokens);
        state.admitted_memory_bytes = state
            .admitted_memory_bytes
            .saturating_add(admission.memory_bytes);
        state.queue.push_back(job_id);
        drop(state);
        self.shared.ready.notify_all();

        Ok(JobSubmission {
            job_id,
            selection,
            events,
            reused: false,
            admission,
            authorization,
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
        let metrics = state
            .jobs
            .get(&job_id)
            .map(|entry| {
                terminal_metrics(
                    entry,
                    InferenceMetrics::default(),
                    None,
                    None,
                    Instant::now(),
                )
            })
            .ok_or(SchedulerError::UnknownJob(job_id))?;
        let change = transition_with_generation(
            &mut state,
            self.shared.audit.as_ref(),
            job_id,
            JobEvent::Cancel,
            None,
            None,
            Some(Box::new(metrics)),
        )?;
        state.queue.retain(|queued| *queued != job_id);
        if let Some(entry) = state.jobs.get_mut(&job_id) {
            entry.cancellation.cancel();
            entry.terminal = Some(TerminalSnapshot {
                error: None,
                answer: None,
                metrics,
            });
            broadcast_event(
                &entry.events,
                &ServerEvent::Completion {
                    job_id: job_id.get(),
                    state: wire_state(JobState::Cancelled),
                    error: None,
                    answer: None,
                    metrics: Box::new(metrics),
                },
            );
        }
        release_admission(&mut state, job_id);
        Ok(change.to)
    }

    /// Returns the current authoritative state of a job.
    ///
    /// # Errors
    ///
    /// Returns [`SchedulerError`] for an unknown job or poisoned synchronization.
    pub fn state(&self, job_id: JobId) -> Result<JobState, SchedulerError> {
        let current = self
            .shared
            .state
            .lock()
            .map_err(|_| SchedulerError::Poisoned)?
            .jobs
            .get(&job_id)
            .map(|entry| entry.job.state());
        if let Some(current) = current {
            return Ok(current);
        }
        self.shared
            .audit
            .job_state(job_id.get())?
            .map(domain_state)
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
        let deadline_handle = self
            .deadline_thread
            .lock()
            .map_err(|_| SchedulerError::Poisoned)?
            .take();
        if let Some(handle) = deadline_handle {
            let _result = handle.join();
        }
        Ok(())
    }

    /// Returns the worker contract negotiated by this daemon generation.
    #[must_use]
    pub fn capabilities(&self) -> WorkerCapabilities {
        self.shared.capabilities.clone()
    }
}

fn restore_job(state: &mut SchedulerState, recovered: RecoveredJob) -> io::Result<()> {
    let job_id = JobId::new(recovered.job_id);
    let mut job = Job::new(job_id);
    match recovered.state {
        lawos_protocol::JobState::Created => {}
        lawos_protocol::JobState::Queued => {
            job.apply(JobEvent::Queue).map_err(io::Error::other)?;
        }
        lawos_protocol::JobState::Running => {
            job.apply(JobEvent::Queue).map_err(io::Error::other)?;
            job.apply(JobEvent::Start).map_err(io::Error::other)?;
        }
        terminal => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("terminal state {terminal:?} appeared in recovery snapshot"),
            ));
        }
    }
    let (events, _receiver) = mpsc::channel();
    state.jobs.insert(
        job_id,
        JobEntry {
            job,
            request: ExecutionRequest {
                document_id: recovered.request.document_id,
                question: recovered.request.question,
                prompt_ids: recovered.request.prompt_ids,
                evidence: recovered.request.evidence,
                evidence_context: recovered.request.evidence_context,
                preparation_metrics: recovered.request.preparation_metrics,
                selection: recovered.request.selection,
                control: recovered.request.control,
                admission: recovered.request.admission,
                authorization: recovered.request.authorization,
            },
            events: vec![events],
            cancellation: CancellationToken::default(),
            timing: JobTiming {
                accepted: Instant::now(),
                queued: Instant::now(),
                started: None,
                first_token: None,
                recovered: true,
            },
            generated_text: String::new(),
            terminal: None,
            admission_released: false,
        },
    );
    Ok(())
}

fn attach_existing(
    state: &mut SchedulerState,
    audit: &dyn AuditSink,
    job_id: JobId,
) -> Result<JobSubmission, SchedulerError> {
    let (sender, events) = mpsc::channel();
    if let Some(entry) = state.jobs.get_mut(&job_id) {
        let current = entry.job.state();
        let selection = entry.request.selection.clone();
        let admission = entry.request.admission;
        let authorization = entry.request.authorization.clone();
        let _result = sender.send(ServerEvent::StateChanged {
            job_id: job_id.get(),
            from: None,
            to: wire_state(current),
        });
        if matches!(
            current,
            JobState::Running | JobState::Completed | JobState::Failed
        ) {
            let _result = sender.send(ServerEvent::Evidence {
                job_id: job_id.get(),
                items: entry.request.evidence.clone(),
                context: entry.request.evidence_context.clone(),
            });
            if !entry.generated_text.is_empty() {
                let _result = sender.send(ServerEvent::Token {
                    job_id: job_id.get(),
                    text: entry.generated_text.clone(),
                });
            }
        }
        if let Some(terminal) = &entry.terminal {
            let _result = sender.send(ServerEvent::Completion {
                job_id: job_id.get(),
                state: wire_state(current),
                error: terminal.error.clone(),
                answer: terminal.answer.clone(),
                metrics: Box::new(terminal.metrics),
            });
        }
        entry.events.push(sender);
        return Ok(JobSubmission {
            job_id,
            selection,
            events,
            reused: true,
            admission,
            authorization,
        });
    }

    let outcome = audit
        .job_outcome(job_id.get())?
        .ok_or(SchedulerError::UnknownJob(job_id))?;
    terminal_submission(job_id, outcome, events, &sender)
}

fn terminal_submission(
    job_id: JobId,
    outcome: PersistedOutcome,
    events: mpsc::Receiver<ServerEvent>,
    sender: &mpsc::Sender<ServerEvent>,
) -> Result<JobSubmission, SchedulerError> {
    if !outcome.state.is_terminal() {
        return Err(SchedulerError::UnknownJob(job_id));
    }
    let answer = outcome.generation.as_ref().and_then(|generation| {
        if outcome.state != lawos_protocol::JobState::Completed || generation.rejection.is_some() {
            return None;
        }
        Some(AnswerResult {
            answer: generation.answer.clone()?,
            verification: generation.verification.clone(),
            finish_reason: generation.finish_reason,
        })
    });
    let _result = sender.send(ServerEvent::StateChanged {
        job_id: job_id.get(),
        from: None,
        to: outcome.state,
    });
    let _result = sender.send(ServerEvent::Completion {
        job_id: job_id.get(),
        state: outcome.state,
        error: (outcome.state == lawos_protocol::JobState::Failed)
            .then_some(outcome.detail)
            .flatten(),
        answer,
        metrics: Box::new(outcome.metrics.unwrap_or_default()),
    });
    Ok(JobSubmission {
        job_id,
        selection: outcome.selection,
        events,
        reused: true,
        admission: outcome.admission,
        authorization: outcome.authorization,
    })
}

fn request_fingerprint(request: &SubmissionRequest) -> Result<String, SchedulerError> {
    let value = serde_json::json!({
        "document_id": request.document_id,
        "question": request.question,
        "prompt_ids": request.prompt_ids,
        "evidence": request.evidence,
        "evidence_context": request.evidence_context,
        "intent": request.intent,
        "control": request.control,
    });
    let bytes = serde_json::to_vec(&value)
        .map_err(|error| SchedulerError::Audit(io::Error::other(error)))?;
    Ok(format!("sha256:{:x}", Sha256::digest(bytes)))
}

fn validate_deadlines(control: &SubmissionControl, now: u64) -> Result<(), SchedulerError> {
    if control.max_output_tokens == 0
        || control
            .queue_deadline_unix_ms
            .is_some_and(|deadline| deadline <= now)
        || control
            .execution_deadline_unix_ms
            .is_some_and(|deadline| deadline <= now)
        || control
            .queue_deadline_unix_ms
            .zip(control.execution_deadline_unix_ms)
            .is_some_and(|(queue, execution)| queue > execution)
    {
        return Err(SchedulerError::InvalidDeadline);
    }
    Ok(())
}

fn admission_estimate(request: &SubmissionRequest, config: &SchedulerConfig) -> AdmissionEstimate {
    let prompt_tokens = u64::try_from(request.prompt_ids.len()).unwrap_or(u64::MAX);
    let output_tokens = u64::from(request.control.max_output_tokens);
    AdmissionEstimate {
        prompt_tokens,
        output_tokens,
        memory_bytes: prompt_tokens
            .saturating_add(output_tokens)
            .saturating_mul(config.estimated_bytes_per_token),
    }
}

fn release_admission(state: &mut SchedulerState, job_id: JobId) {
    let Some(entry) = state.jobs.get_mut(&job_id) else {
        return;
    };
    if entry.admission_released {
        return;
    }
    entry.admission_released = true;
    let tokens = entry
        .request
        .admission
        .prompt_tokens
        .saturating_add(entry.request.admission.output_tokens);
    let memory = entry.request.admission.memory_bytes;
    state.admitted_tokens = state.admitted_tokens.saturating_sub(tokens);
    state.admitted_memory_bytes = state.admitted_memory_bytes.saturating_sub(memory);
}

fn deadline_loop(shared: &Arc<Shared>) {
    loop {
        let Ok(mut state) = shared.state.lock() else {
            return;
        };
        if state.shutting_down && shared.worker_stopped.load(Ordering::Acquire) {
            return;
        }
        let now = now_unix_ms();
        let expired: Vec<_> = state
            .jobs
            .iter()
            .filter_map(|(job_id, entry)| {
                let reason = match entry.job.state() {
                    JobState::Queued
                        if entry
                            .request
                            .authorization
                            .expires_unix_ms
                            .is_some_and(|deadline| deadline <= now) =>
                    {
                        Some("authorization expired while queued")
                    }
                    JobState::Queued
                        if entry
                            .request
                            .control
                            .queue_deadline_unix_ms
                            .is_some_and(|deadline| deadline <= now) =>
                    {
                        Some("queue deadline exceeded")
                    }
                    JobState::Running
                        if entry
                            .request
                            .control
                            .execution_deadline_unix_ms
                            .is_some_and(|deadline| deadline <= now) =>
                    {
                        Some("execution deadline exceeded")
                    }
                    _ => None,
                };
                reason.map(|reason| (*job_id, reason.to_owned()))
            })
            .collect();
        for (job_id, reason) in expired {
            expire_job(&mut state, shared.audit.as_ref(), job_id, reason);
        }
        let Ok((next, _timeout)) = shared.ready.wait_timeout(state, Duration::from_millis(10))
        else {
            return;
        };
        drop(next);
    }
}

fn expire_job(state: &mut SchedulerState, audit: &dyn AuditSink, job_id: JobId, reason: String) {
    let Some(entry) = state.jobs.get(&job_id) else {
        return;
    };
    let metrics = terminal_metrics(
        entry,
        InferenceMetrics::default(),
        None,
        None,
        Instant::now(),
    );
    if transition_with_generation(
        state,
        audit,
        job_id,
        JobEvent::Fail,
        Some(reason.clone()),
        None,
        Some(Box::new(metrics)),
    )
    .is_err()
    {
        return;
    }
    state.queue.retain(|queued| *queued != job_id);
    if let Some(entry) = state.jobs.get_mut(&job_id) {
        entry.cancellation.cancel();
        entry.terminal = Some(TerminalSnapshot {
            error: Some(reason.clone()),
            answer: None,
            metrics,
        });
        broadcast_event(
            &entry.events,
            &ServerEvent::Completion {
                job_id: job_id.get(),
                state: lawos_protocol::JobState::Failed,
                error: Some(reason),
                answer: None,
                metrics: Box::new(metrics),
            },
        );
    }
    release_admission(state, job_id);
}

fn now_unix_ms() -> u64 {
    u64::try_from(timestamp_unix_ms()).unwrap_or(u64::MAX)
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
            let Some(entry) = state.jobs.get_mut(&job_id) else {
                continue;
            };
            entry.timing.started = Some(Instant::now());
            broadcast_event(
                &entry.events,
                &ServerEvent::Evidence {
                    job_id: job_id.get(),
                    items: entry.request.evidence.clone(),
                    context: entry.request.evidence_context.clone(),
                },
            );
            (job_id, entry.request.clone(), entry.cancellation.clone())
        };

        let (job_id, request, cancellation) = selected;
        let outcome = execute_job(shared, job_id, &request, &cancellation);
        finish_job(shared, job_id, outcome);
    }
}

struct TerminalOutcome {
    event: JobEvent,
    error: Option<String>,
    answer: Option<AnswerResult>,
    generation: Option<PersistedGeneration>,
    inference: InferenceMetrics,
    worker_micros: u64,
    verification_micros: Option<u64>,
}

fn execute_job(
    shared: &Shared,
    job_id: JobId,
    request: &ExecutionRequest,
    cancellation: &CancellationToken,
) -> TerminalOutcome {
    let mut generated_text = String::new();
    let mut emit = |text: String| {
        generated_text.push_str(&text);
        emit_token(shared, job_id, text);
    };
    let worker_started = Instant::now();
    let result = shared.worker.execute(request, cancellation, &mut emit);
    let worker_micros = duration_micros(worker_started.elapsed());
    match result {
        Ok(output) => {
            let verification_started = Instant::now();
            let evaluation = evaluate_output(request, &generated_text, output.finish_reason);
            let verification_micros = Some(duration_micros(verification_started.elapsed()));
            match evaluation.answer {
                Ok(answer) => TerminalOutcome {
                    event: JobEvent::Complete,
                    error: None,
                    answer: Some(answer),
                    generation: Some(evaluation.generation),
                    inference: output.metrics,
                    worker_micros,
                    verification_micros,
                },
                Err(error) => TerminalOutcome {
                    event: JobEvent::Fail,
                    error: Some(error),
                    answer: None,
                    generation: Some(evaluation.generation),
                    inference: output.metrics,
                    worker_micros,
                    verification_micros,
                },
            }
        }
        Err(error) => TerminalOutcome {
            event: JobEvent::Fail,
            error: Some(error.to_string()),
            answer: None,
            generation: None,
            inference: error.metrics(),
            worker_micros,
            verification_micros: None,
        },
    }
}

fn finish_job(shared: &Shared, job_id: JobId, outcome: TerminalOutcome) {
    let Ok(mut state) = shared.state.lock() else {
        return;
    };
    let Some(entry) = state.jobs.get(&job_id) else {
        return;
    };
    if entry.job.state() != JobState::Running {
        return;
    }
    let metrics = terminal_metrics(
        entry,
        outcome.inference,
        Some(outcome.worker_micros),
        outcome.verification_micros,
        Instant::now(),
    );
    if transition_with_generation(
        &mut state,
        shared.audit.as_ref(),
        job_id,
        outcome.event,
        outcome.error.clone(),
        outcome.generation,
        Some(Box::new(metrics)),
    )
    .is_err()
    {
        return;
    }
    let Some(entry) = state.jobs.get_mut(&job_id) else {
        return;
    };
    entry.terminal = Some(TerminalSnapshot {
        error: outcome.error.clone(),
        answer: outcome.answer.clone(),
        metrics,
    });
    broadcast_event(
        &entry.events,
        &ServerEvent::Completion {
            job_id: job_id.get(),
            state: wire_state(entry.job.state()),
            error: outcome.error,
            answer: outcome.answer,
            metrics: Box::new(metrics),
        },
    );
    release_admission(&mut state, job_id);
}

fn emit_token(shared: &Shared, job_id: JobId, text: String) {
    let Ok(mut state) = shared.state.lock() else {
        return;
    };
    let Some(entry) = state.jobs.get_mut(&job_id) else {
        return;
    };
    if entry.job.state() == JobState::Running {
        entry.timing.first_token.get_or_insert_with(Instant::now);
        entry.generated_text.push_str(&text);
        broadcast_event(
            &entry.events,
            &ServerEvent::Token {
                job_id: job_id.get(),
                text,
            },
        );
    }
}

fn terminal_metrics(
    entry: &JobEntry,
    inference: InferenceMetrics,
    worker_micros: Option<u64>,
    verification_micros: Option<u64>,
    terminal: Instant,
) -> JobMetrics {
    let queue_wait_micros = (!entry.timing.recovered)
        .then_some(entry.timing.started)
        .flatten()
        .and_then(|started| started.checked_duration_since(entry.timing.queued))
        .map(duration_micros);
    let daemon_ttft_micros = entry
        .timing
        .started
        .zip(entry.timing.first_token)
        .and_then(|(started, first)| first.checked_duration_since(started))
        .map(duration_micros);
    let daemon_total_micros = (!entry.timing.recovered)
        .then(|| terminal.checked_duration_since(entry.timing.accepted))
        .flatten()
        .map(duration_micros);
    let pipeline_total_micros = entry
        .request
        .preparation_metrics
        .total_before_submit_micros
        .zip(daemon_total_micros)
        .and_then(|(preparation, daemon)| preparation.checked_add(daemon));
    JobMetrics {
        preparation: entry.request.preparation_metrics,
        queue_wait_micros,
        daemon_ttft_micros,
        worker_micros,
        verification_micros,
        daemon_total_micros,
        pipeline_total_micros,
        inference,
    }
}

fn duration_micros(duration: Duration) -> u64 {
    u64::try_from(duration.as_micros()).unwrap_or(u64::MAX)
}

struct OutputEvaluation {
    generation: PersistedGeneration,
    answer: Result<AnswerResult, String>,
}

fn evaluate_output(
    request: &ExecutionRequest,
    generated_text: &str,
    finish_reason: WorkerFinishReason,
) -> OutputEvaluation {
    let finish_reason = wire_finish_reason(finish_reason);
    let mut generation = PersistedGeneration {
        generated_text: generated_text.to_owned(),
        finish_reason,
        answer: None,
        verification: Vec::new(),
        rejection: None,
    };

    if let Some(rejection) = unfinished_rejection(finish_reason) {
        let rejection = rejection.to_owned();
        generation.rejection = Some(rejection.clone());
        return OutputEvaluation {
            generation,
            answer: Err(rejection),
        };
    }

    let parsed = match EvidenceStructuredAnswer::parse_model_output(generated_text) {
        Ok(answer) => answer,
        Err(error) => {
            let rejection = format!("structured answer rejected: {error}");
            generation.rejection = Some(rejection.clone());
            return OutputEvaluation {
                generation,
                answer: Err(rejection),
            };
        }
    };
    let mut answer = wire_answer(&parsed);

    let excerpts: Vec<_> = request
        .evidence
        .iter()
        .map(|item| {
            (
                item.address.as_str(),
                item.text.as_str(),
                item.prompt_text.as_deref(),
            )
        })
        .collect();
    let verdicts = verify_excerpts(&excerpts, &parsed.claims());
    let verification: Vec<_> = answer
        .citations
        .iter()
        .cloned()
        .zip(
            verdicts
                .into_iter()
                .map(|(_, verdict)| wire_verdict(&verdict)),
        )
        .map(|(mut citation, verdict)| {
            let source = match verdict {
                CitationVerdict::Supported { evidence_index } => {
                    request.evidence.get(evidence_index).map(|item| {
                        // Exact-quote recovery may have resolved a small
                        // model's placeholder or a duplicated legal address.
                        // Never expose that untrusted label as the citation.
                        citation.section.clone_from(&item.address);
                        if let Some(canonical_quote) =
                            canonical_excerpt_quote(&item.text, &citation.quote)
                        {
                            citation.quote = canonical_quote;
                        }
                        citation_source(&request.document_id, item)
                    })
                }
                _ => None,
            };
            CitationVerification {
                citation,
                verdict,
                source,
            }
        })
        .collect();
    answer.citations = verification
        .iter()
        .map(|item| item.citation.clone())
        .collect();
    generation.answer = Some(answer.clone());
    generation.verification.clone_from(&verification);

    let rejection = policy_rejection(&answer, &request.evidence_context, &verification);
    if rejection.is_some()
        && status_is_unlicensed(&answer, &request.evidence_context, &verification)
    {
        // A syntactically valid model response that overclaims the evidence is
        // not an inference-system failure. Return the only answer licensed by
        // every such context: an explicit refusal. The raw generation remains
        // in `generated_text` for audit and model-quality analysis.
        answer = StructuredAnswer {
            status: AnswerStatus::InsufficientEvidence,
            answer: None,
            citations: Vec::new(),
        };
        generation.answer = Some(answer.clone());
        generation.verification.clear();
    } else if let Some(rejection) = rejection {
        generation.rejection = Some(rejection.clone());
        return OutputEvaluation {
            generation,
            answer: Err(rejection),
        };
    }

    let result_verification = generation.verification.clone();
    OutputEvaluation {
        generation,
        answer: Ok(AnswerResult {
            answer,
            verification: result_verification,
            finish_reason,
        }),
    }
}

fn status_is_unlicensed(
    answer: &StructuredAnswer,
    context: &EvidenceContext,
    verification: &[CitationVerification],
) -> bool {
    match answer.status {
        AnswerStatus::Answered => {
            context.coverage == EvidenceCoverage::Insufficient
                || context.requires_review
                || verification.iter().any(|item| {
                    matches!(
                        item.verdict,
                        CitationVerdict::Supported { evidence_index }
                            if context.qualifier_review_indices.contains(&evidence_index)
                    )
                })
        }
        AnswerStatus::NotPresent => {
            context.coverage != EvidenceCoverage::Exhaustive
                || context.requires_review
                || !context.qualifier_review_indices.is_empty()
        }
        AnswerStatus::InsufficientEvidence => false,
    }
}

const fn unfinished_rejection(reason: GenerationFinishReason) -> Option<&'static str> {
    match reason {
        GenerationFinishReason::EndOfGeneration => None,
        GenerationFinishReason::MaxTokens => {
            Some("generation reached the token limit before an end marker")
        }
        GenerationFinishReason::Cancelled => {
            Some("worker observed cancellation without an audited job cancellation")
        }
    }
}

fn policy_rejection(
    answer: &StructuredAnswer,
    context: &EvidenceContext,
    verification: &[CitationVerification],
) -> Option<String> {
    match answer.status {
        AnswerStatus::Answered if context.coverage == EvidenceCoverage::Insufficient => {
            Some("answered output is not licensed by insufficient evidence coverage".to_owned())
        }
        AnswerStatus::Answered if context.requires_review => {
            Some("answered output requires review because evidence coverage is unsafe".to_owned())
        }
        AnswerStatus::Answered
            if verification.iter().any(|item| {
                matches!(
                    item.verdict,
                    CitationVerdict::Supported { evidence_index }
                        if context.qualifier_review_indices.contains(&evidence_index)
                )
            }) =>
        {
            Some("answered output cites evidence that may omit a qualifier".to_owned())
        }
        AnswerStatus::Answered if verification.iter().any(|item| !item.verdict.is_supported()) => {
            Some("one or more answer citations are unsupported by emitted evidence".to_owned())
        }
        AnswerStatus::NotPresent if context.coverage != EvidenceCoverage::Exhaustive => {
            Some("not_present requires exhaustive evidence coverage".to_owned())
        }
        AnswerStatus::NotPresent
            if context.requires_review || !context.qualifier_review_indices.is_empty() =>
        {
            Some("not_present is unsafe while evidence requires review".to_owned())
        }
        AnswerStatus::Answered | AnswerStatus::InsufficientEvidence | AnswerStatus::NotPresent => {
            None
        }
    }
}

fn wire_answer(answer: &EvidenceStructuredAnswer) -> StructuredAnswer {
    StructuredAnswer {
        status: match answer.status {
            EvidenceAnswerStatus::Answered => AnswerStatus::Answered,
            EvidenceAnswerStatus::InsufficientEvidence => AnswerStatus::InsufficientEvidence,
            EvidenceAnswerStatus::NotPresent => AnswerStatus::NotPresent,
        },
        answer: answer.answer.clone(),
        citations: answer
            .citations
            .iter()
            .map(|citation| Citation {
                section: citation.section.clone(),
                quote: citation.quote.clone(),
            })
            .collect(),
    }
}

fn citation_source(document_id: &DocumentId, item: &EvidenceItem) -> CitationSource {
    let node_id = format!(
        "{}:node:{}:{}:{}",
        document_id.0, item.raw_start, item.raw_end, item.address
    );
    CitationSource {
        document_id: document_id.clone(),
        span_id: format!("{node_id}:span:{}-{}", item.raw_start, item.raw_end),
        node_id,
        raw_start: item.raw_start,
        raw_end: item.raw_end,
        page: None,
        pdf_rect: None,
    }
}

const fn wire_verdict(verdict: &ExcerptVerdict) -> CitationVerdict {
    match verdict {
        ExcerptVerdict::Supported { evidence_index } => CitationVerdict::Supported {
            evidence_index: *evidence_index,
        },
        ExcerptVerdict::UnknownSection => CitationVerdict::UnknownSection,
        ExcerptVerdict::AmbiguousSection => CitationVerdict::AmbiguousSection,
        ExcerptVerdict::QuoteNotFound => CitationVerdict::QuoteNotFound,
    }
}

const fn wire_finish_reason(reason: WorkerFinishReason) -> GenerationFinishReason {
    match reason {
        WorkerFinishReason::EndOfGeneration => GenerationFinishReason::EndOfGeneration,
        WorkerFinishReason::MaxTokens => GenerationFinishReason::MaxTokens,
        WorkerFinishReason::Cancelled => GenerationFinishReason::Cancelled,
    }
}

fn transition(
    state: &mut SchedulerState,
    audit: &dyn AuditSink,
    job_id: JobId,
    event: JobEvent,
    detail: Option<String>,
) -> Result<StateChange, SchedulerError> {
    transition_with_generation(state, audit, job_id, event, detail, None, None)
}

fn transition_with_generation(
    state: &mut SchedulerState,
    audit: &dyn AuditSink,
    job_id: JobId,
    event: JobEvent,
    detail: Option<String>,
    generation: Option<PersistedGeneration>,
    metrics: Option<Box<JobMetrics>>,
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
        generation,
        metrics,
    )?;
    let entry = state
        .jobs
        .get_mut(&job_id)
        .ok_or(SchedulerError::UnknownJob(job_id))?;
    entry.job = candidate;
    broadcast_event(
        &entry.events,
        &ServerEvent::StateChanged {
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
    generation: Option<PersistedGeneration>,
    metrics: Option<Box<JobMetrics>>,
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
        generation,
        metrics,
    };
    audit.record(&record)?;
    state.next_audit_sequence += 1;
    Ok(())
}

fn broadcast_event(senders: &[mpsc::Sender<ServerEvent>], event: &ServerEvent) {
    for sender in senders {
        let _result = sender.send(event.clone());
    }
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

const fn domain_state(state: lawos_protocol::JobState) -> JobState {
    match state {
        lawos_protocol::JobState::Created => JobState::Created,
        lawos_protocol::JobState::Queued => JobState::Queued,
        lawos_protocol::JobState::Running => JobState::Running,
        lawos_protocol::JobState::Completed => JobState::Completed,
        lawos_protocol::JobState::Cancelled => JobState::Cancelled,
        lawos_protocol::JobState::Failed => JobState::Failed,
    }
}
