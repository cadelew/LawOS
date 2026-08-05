//! Append-only audit sinks for daemon-owned lifecycle transitions.

use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::Path;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use lawos_protocol::{ExecutionSelection, JobState};
use serde::{Deserialize, Serialize};

/// Audit schema used by the first complete request lifecycle.
pub const AUDIT_SCHEMA_VERSION: u16 = 2;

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
}

/// Destination for ordered audit records.
pub trait AuditSink: Send + Sync {
    /// Persists one record before the corresponding state is made visible.
    ///
    /// # Errors
    ///
    /// Returns an I/O error when the record cannot be durably accepted.
    fn record(&self, record: &AuditRecord) -> io::Result<()>;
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
}

/// Returns a wall-clock timestamp for an audit record.
#[must_use]
pub fn timestamp_unix_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_millis())
}
