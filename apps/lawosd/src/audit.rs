//! Append-only audit sinks for daemon-owned lifecycle transitions.

use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::Path;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use lawos_protocol::{
    AdmissionEstimate, AuthorizationSnapshot, CitationVerification, DocumentId, EvidenceContext,
    EvidenceItem, ExecutionSelection, GenerationFinishReason, JobMetrics, JobState,
    PreparationMetrics, StructuredAnswer, SubmissionControl, WorkerCapabilities,
};
use serde::{Deserialize, Serialize};

/// Audit schema used by the first complete request lifecycle.
pub const AUDIT_SCHEMA_VERSION: u16 = 5;

/// One durable lifecycle record.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct AuditRecord {
    /// Audit schema version.
    pub schema_version: u16,
    /// Daemon-process monotonic record sequence.
    pub sequence: u64,
    /// Milliseconds since the Unix epoch.
    pub timestamp_unix_ms: u128,
    /// Affected job.
    pub job_id: u64,
    /// Domain event name.
    pub event: String,
    /// Prior state, absent for initial creation.
    pub from: Option<JobState>,
    /// New authoritative state.
    pub to: JobState,
    /// Sanitized transition metadata, such as a worker failure.
    pub detail: Option<String>,
    /// Exact authorized model, adapter, capability, and workflow used.
    pub selection: ExecutionSelection,
    /// Generated output and its validation result, recorded on generation terminals.
    pub generation: Option<PersistedGeneration>,
    /// Terminal job measurements, absent on non-terminal transitions.
    pub metrics: Option<Box<JobMetrics>>,
}

/// Durable record of output parsing and citation verification.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct PersistedGeneration {
    /// Exact stable text fragments concatenated in emission order.
    pub generated_text: String,
    /// Why the worker stopped generating.
    pub finish_reason: GenerationFinishReason,
    /// Parsed structured answer, absent when schema parsing failed.
    pub answer: Option<StructuredAnswer>,
    /// Citation verdicts, empty when parsing failed or no citations were present.
    pub verification: Vec<CitationVerification>,
    /// Sanitized reason the output was rejected, absent for a verified answer.
    pub rejection: Option<String>,
}

/// Complete authorized request retained while a job may need recovery.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct PersistedRequest {
    /// Immutable source identity used in verified citation locators.
    #[serde(default)]
    pub document_id: DocumentId,
    /// User question.
    pub question: String,
    /// Canonical prompt token IDs.
    pub prompt_ids: Vec<u32>,
    /// Evidence supplied to the worker.
    pub evidence: Vec<EvidenceItem>,
    /// Coverage and review constraints that govern answer validation.
    #[serde(default)]
    pub evidence_context: EvidenceContext,
    /// Daemon-owned retrieval and prompt construction timings.
    #[serde(default, alias = "client_metrics")]
    pub preparation_metrics: PreparationMetrics,
    /// Exact authorized execution selection.
    pub selection: ExecutionSelection,
    /// Durable client lifecycle controls.
    #[serde(default)]
    pub control: SubmissionControl,
    /// Daemon-owned resource reservation.
    #[serde(default)]
    pub admission: AdmissionEstimate,
    /// Immutable capability grant captured at admission.
    #[serde(default = "legacy_authorization")]
    pub authorization: AuthorizationSnapshot,
}

fn legacy_authorization() -> AuthorizationSnapshot {
    AuthorizationSnapshot {
        capability: lawos_protocol::CapabilityHandle::new("legacy-unknown"),
        registry_revision: "legacy-unknown".to_owned(),
        authorized_unix_ms: 0,
        expires_unix_ms: None,
    }
}

/// Durable mapping from a logical client submission to its daemon job.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DurableIdempotency {
    /// Opaque client key.
    pub key: String,
    /// Hash of all behavior-affecting request fields.
    pub request_fingerprint: String,
    /// Existing daemon job.
    pub job_id: u64,
}

/// Result of atomically claiming an idempotency key.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SubmissionClaim {
    /// The supplied request and creation audit were committed.
    Created,
    /// The key was already committed for this job and fingerprint.
    Existing {
        /// Existing daemon job ID.
        job_id: u64,
        /// Fingerprint originally committed for the key.
        request_fingerprint: String,
    },
}

/// Durable terminal data used to answer idempotent resubmissions after restart.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PersistedOutcome {
    /// Terminal job state.
    pub state: JobState,
    /// Exact original routing decision.
    pub selection: ExecutionSelection,
    /// Persisted generation, when worker execution produced one.
    pub generation: Option<PersistedGeneration>,
    /// Terminal measurements.
    pub metrics: Option<JobMetrics>,
    /// Sanitized terminal diagnostic.
    pub detail: Option<String>,
    /// Original resource reservation.
    pub admission: AdmissionEstimate,
    /// Original authorization snapshot.
    pub authorization: AuthorizationSnapshot,
}

/// One non-terminal job reconstructed during daemon startup.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecoveredJob {
    /// Persistent job identifier.
    pub job_id: u64,
    /// Last durably committed state.
    pub state: JobState,
    /// Original authorized request.
    pub request: PersistedRequest,
}

/// Durable counters and recoverable work loaded before scheduling starts.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AuditSnapshot {
    /// First ID safe to assign in this daemon generation.
    pub next_job_id: u64,
    /// First audit sequence safe to assign in this daemon generation.
    pub next_sequence: u64,
    /// Non-terminal jobs that need replay or reconciliation.
    pub recoverable_jobs: Vec<RecoveredJob>,
    /// All durable idempotency claims, including terminal jobs.
    pub idempotency: Vec<DurableIdempotency>,
}

impl Default for AuditSnapshot {
    fn default() -> Self {
        Self {
            next_job_id: 1,
            next_sequence: 1,
            recoverable_jobs: Vec::new(),
            idempotency: Vec::new(),
        }
    }
}

/// Destination for ordered audit records.
pub trait AuditSink: Send + Sync {
    /// Persists the latest worker capability handshake or load failure.
    ///
    /// # Errors
    ///
    /// Returns an I/O error when the status cannot be committed.
    fn record_worker_status(&self, _capabilities: &WorkerCapabilities) -> io::Result<()> {
        Ok(())
    }

    /// Persists one record before the corresponding state is made visible.
    ///
    /// # Errors
    ///
    /// Returns an I/O error when the record cannot be durably accepted.
    fn record(&self, record: &AuditRecord) -> io::Result<()>;

    /// Stores the authorized request before its creation record is committed.
    ///
    /// Volatile audit sinks may accept and discard this data.
    ///
    /// # Errors
    ///
    /// Returns an I/O error when recovery data cannot be persisted.
    fn store_request(&self, _job_id: u64, _request: &PersistedRequest) -> io::Result<()> {
        Ok(())
    }

    /// Atomically claims an idempotency key with request storage and creation audit.
    ///
    /// # Errors
    ///
    /// Returns an I/O error when the durable transaction cannot commit.
    fn claim_submission(
        &self,
        _key: &str,
        _request_fingerprint: &str,
        job_id: u64,
        request: &PersistedRequest,
        create: &AuditRecord,
        queue: &AuditRecord,
    ) -> io::Result<SubmissionClaim> {
        self.store_request(job_id, request)?;
        self.record(create)?;
        self.record(queue)?;
        Ok(SubmissionClaim::Created)
    }

    /// Loads durable counters and non-terminal work during daemon startup.
    ///
    /// # Errors
    ///
    /// Returns an I/O error when durable state cannot be decoded consistently.
    fn snapshot(&self) -> io::Result<AuditSnapshot> {
        Ok(AuditSnapshot::default())
    }

    /// Looks up a durably known job state.
    ///
    /// # Errors
    ///
    /// Returns an I/O error when persistent state cannot be queried.
    fn job_state(&self, _job_id: u64) -> io::Result<Option<JobState>> {
        Ok(None)
    }

    /// Loads the durable generation record for a terminal job.
    ///
    /// # Errors
    ///
    /// Returns an I/O error when persistent output cannot be queried or decoded.
    fn job_generation(&self, _job_id: u64) -> io::Result<Option<PersistedGeneration>> {
        Ok(None)
    }

    /// Loads durable terminal metrics for a job.
    ///
    /// # Errors
    ///
    /// Returns an I/O error when persistent metrics cannot be queried or decoded.
    fn job_metrics(&self, _job_id: u64) -> io::Result<Option<JobMetrics>> {
        Ok(None)
    }

    /// Loads a terminal result for reconnecting idempotent clients.
    ///
    /// # Errors
    ///
    /// Returns an I/O error when durable state cannot be queried or decoded.
    fn job_outcome(&self, _job_id: u64) -> io::Result<Option<PersistedOutcome>> {
        Ok(None)
    }
}

/// JSON Lines audit sink that flushes every accepted transition.
pub struct FileAuditLog {
    file: Mutex<File>,
}

impl FileAuditLog {
    /// Opens or creates an append-only audit file.
    ///
    /// # Errors
    ///
    /// Returns an I/O error when the path cannot be opened for append.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        Ok(Self {
            file: Mutex::new(file),
        })
    }
}

impl AuditSink for FileAuditLog {
    fn record(&self, record: &AuditRecord) -> io::Result<()> {
        let bytes = serde_json::to_vec(record).map_err(io::Error::other)?;
        let mut file = self
            .file
            .lock()
            .map_err(|_| io::Error::other("audit file lock poisoned"))?;
        file.write_all(&bytes)?;
        file.write_all(b"\n")?;
        file.flush()
    }
}

/// Thread-safe audit sink used by lifecycle tests and embedded deployments.
#[derive(Default)]
pub struct MemoryAuditLog {
    records: Mutex<Vec<AuditRecord>>,
}

impl MemoryAuditLog {
    /// Returns a stable snapshot of all accepted records.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if another thread panicked while holding the sink.
    pub fn records(&self) -> io::Result<Vec<AuditRecord>> {
        self.records
            .lock()
            .map(|records| records.clone())
            .map_err(|_| io::Error::other("memory audit lock poisoned"))
    }
}

impl AuditSink for MemoryAuditLog {
    fn record(&self, record: &AuditRecord) -> io::Result<()> {
        self.records
            .lock()
            .map_err(|_| io::Error::other("memory audit lock poisoned"))?
            .push(record.clone());
        Ok(())
    }

    fn job_generation(&self, job_id: u64) -> io::Result<Option<PersistedGeneration>> {
        Ok(self
            .records()?
            .into_iter()
            .rev()
            .find(|record| record.job_id == job_id)
            .and_then(|record| record.generation))
    }

    fn job_metrics(&self, job_id: u64) -> io::Result<Option<JobMetrics>> {
        Ok(self
            .records()?
            .into_iter()
            .rev()
            .find(|record| record.job_id == job_id)
            .and_then(|record| record.metrics.map(|metrics| *metrics)))
    }
}

/// Returns a wall-clock timestamp for an audit record.
#[must_use]
pub fn timestamp_unix_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_millis())
}
