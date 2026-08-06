//! Append-only audit sinks for daemon-owned lifecycle transitions.

use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::Path;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use lawos_protocol::{
    CitationVerification, ClientMetrics, EvidenceContext, EvidenceItem, ExecutionSelection,
    GenerationFinishReason, JobMetrics, JobState, StructuredAnswer,
};
use serde::{Deserialize, Serialize};

/// Audit schema used by the first complete request lifecycle.
pub const AUDIT_SCHEMA_VERSION: u16 = 4;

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
    /// User question.
    pub question: String,
    /// Canonical prompt token IDs.
    pub prompt_ids: Vec<u32>,
    /// Evidence supplied to the worker.
    pub evidence: Vec<EvidenceItem>,
    /// Coverage and review constraints that govern answer validation.
    #[serde(default)]
    pub evidence_context: EvidenceContext,
    /// Client-owned retrieval and prompt construction timings.
    #[serde(default)]
    pub client_metrics: ClientMetrics,
    /// Exact authorized execution selection.
    pub selection: ExecutionSelection,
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
}

impl Default for AuditSnapshot {
    fn default() -> Self {
        Self {
            next_job_id: 1,
            next_sequence: 1,
            recoverable_jobs: Vec::new(),
        }
    }
}

/// Destination for ordered audit records.
pub trait AuditSink: Send + Sync {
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
