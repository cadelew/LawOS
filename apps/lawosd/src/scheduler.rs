//! FIFO macro scheduler and mock streaming inference worker.

use std::collections::{HashMap, VecDeque};
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use lawevidence::schema::{
    AnswerStatus as EvidenceAnswerStatus, StructuredAnswer as EvidenceStructuredAnswer,
};
use lawevidence::{ExcerptVerdict, verify_excerpts};
use lawos_core::job::{Job, JobEvent, JobId, JobState, StateChange, TransitionError};
use lawos_protocol::{
    AnswerResult, AnswerStatus, Citation, CitationVerdict, CitationVerification, ClientMetrics,
    EvidenceContext, EvidenceCoverage, EvidenceItem, ExecutionIntent, ExecutionSelection,
    GenerationFinishReason, InferenceMetrics, JobMetrics, ServerEvent, StructuredAnswer,
};
use thiserror::Error;

use crate::audit::{
    AUDIT_SCHEMA_VERSION, AuditRecord, AuditSink, PersistedGeneration, PersistedRequest,
    RecoveredJob, timestamp_unix_ms,
};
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
    /// Coverage and review constraints produced with the evidence package.
    pub evidence_context: EvidenceContext,
    /// Client-owned retrieval and prompt construction measurements.
    pub client_metrics: ClientMetrics,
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
    /// Coverage and review constraints governing output validation.
    pub evidence_context: EvidenceContext,
    /// Client-owned retrieval and prompt construction measurements.
    pub client_metrics: ClientMetrics,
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
    metrics: Box<InferenceMetrics>,
}

/// Why an inference worker returned control to the scheduler.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorkerFinishReason {
    /// The model emitted its end-of-generation marker.
    EndOfGeneration,
    /// The configured generation limit was reached.
    MaxTokens,
    /// The worker observed cooperative cancellation.
    Cancelled,
}

/// Successful worker execution metadata.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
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
            tokens: [r#"{"status":"insufficient_evidence","citations":[]}"#]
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
    timing: JobTiming,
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
        let snapshot = audit.snapshot()?;
        let mut state = SchedulerState {
            next_job_id: snapshot.next_job_id,
            next_audit_sequence: snapshot.next_sequence,
            jobs: HashMap::new(),
            queue: VecDeque::new(),
            shutting_down: false,
        };
        for recovered in snapshot.recoverable_jobs {
            restore_job(&mut state, recovered)?;
        }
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
                }
                JobState::Completed | JobState::Cancelled | JobState::Failed => {}
            }
        }
        let shared = Arc::new(Shared {
            state: Mutex::new(state),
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
            evidence_context: request.evidence_context,
            client_metrics: request.client_metrics,
            selection: selection.clone(),
        };
        let (sender, events) = mpsc::channel();
        let accepted = Instant::now();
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
        self.shared.audit.store_request(
            job_id.get(),
            &PersistedRequest {
                question: request.question.clone(),
                prompt_ids: request.prompt_ids.clone(),
                evidence: request.evidence.clone(),
                evidence_context: request.evidence_context,
                client_metrics: request.client_metrics,
                selection: selection.clone(),
            },
        )?;
        record_audit(
            &mut state,
            self.shared.audit.as_ref(),
            job_id,
            "create",
            None,
            JobState::Created,
            None,
            &selection,
            None,
            None,
        )?;
        let entry = JobEntry {
            job: Job::new(job_id),
            request,
            events: sender,
            cancellation: CancellationToken::default(),
            timing: JobTiming {
                accepted,
                queued: accepted,
                started: None,
                first_token: None,
                recovered: false,
            },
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
        if let Some(entry) = state.jobs.get(&job_id) {
            entry.cancellation.cancel();
            send_event(
                &entry.events,
                ServerEvent::Completion {
                    job_id: job_id.get(),
                    state: wire_state(JobState::Cancelled),
                    error: None,
                    answer: None,
                    metrics: Box::new(metrics),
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
        Ok(())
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
                question: recovered.request.question,
                prompt_ids: recovered.request.prompt_ids,
                evidence: recovered.request.evidence,
                evidence_context: recovered.request.evidence_context,
                client_metrics: recovered.request.client_metrics,
                selection: recovered.request.selection,
            },
            events,
            cancellation: CancellationToken::default(),
            timing: JobTiming {
                accepted: Instant::now(),
                queued: Instant::now(),
                started: None,
                first_token: None,
                recovered: true,
            },
        },
    );
    Ok(())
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
            send_event(
                &entry.events,
                ServerEvent::Evidence {
                    job_id: job_id.get(),
                    items: entry.request.evidence.clone(),
                    context: entry.request.evidence_context,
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
    let Some(entry) = state.jobs.get(&job_id) else {
        return;
    };
    send_event(
        &entry.events,
        ServerEvent::Completion {
            job_id: job_id.get(),
            state: wire_state(entry.job.state()),
            error: outcome.error,
            answer: outcome.answer,
            metrics: Box::new(metrics),
        },
    );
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
        send_event(
            &entry.events,
            ServerEvent::Token {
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
        .client_metrics
        .total_before_submit_micros
        .zip(daemon_total_micros)
        .and_then(|(client, daemon)| client.checked_add(daemon));
    JobMetrics {
        client: entry.request.client_metrics,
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

    let parsed = match EvidenceStructuredAnswer::parse(generated_text) {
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
    let answer = wire_answer(&parsed);
    generation.answer = Some(answer.clone());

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
        .map(|(citation, verdict)| CitationVerification { citation, verdict })
        .collect();
    generation.verification.clone_from(&verification);

    let rejection = policy_rejection(&answer, request.evidence_context, &verification);

    if let Some(rejection) = rejection {
        generation.rejection = Some(rejection.clone());
        return OutputEvaluation {
            generation,
            answer: Err(rejection),
        };
    }

    OutputEvaluation {
        generation,
        answer: Ok(AnswerResult {
            answer,
            verification,
            finish_reason,
        }),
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
    context: EvidenceContext,
    verification: &[CitationVerification],
) -> Option<String> {
    match answer.status {
        AnswerStatus::Answered if context.coverage == EvidenceCoverage::Insufficient => {
            Some("answered output is not licensed by insufficient evidence coverage".to_owned())
        }
        AnswerStatus::Answered if context.requires_review => {
            Some("answered output requires review because evidence may omit a qualifier".to_owned())
        }
        AnswerStatus::Answered if verification.iter().any(|item| !item.verdict.is_supported()) => {
            Some("one or more answer citations are unsupported by emitted evidence".to_owned())
        }
        AnswerStatus::NotPresent if context.coverage != EvidenceCoverage::Exhaustive => {
            Some("not_present requires exhaustive evidence coverage".to_owned())
        }
        AnswerStatus::NotPresent if context.requires_review => {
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
