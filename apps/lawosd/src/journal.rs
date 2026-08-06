//! SQLite/WAL-backed job state and lifecycle audit journal.

use std::io;
use std::path::Path;
use std::sync::Mutex;

use lawos_protocol::{JobMetrics, JobState};
use rusqlite::{Connection, OptionalExtension, params};

use crate::audit::{
    AuditRecord, AuditSink, AuditSnapshot, PersistedGeneration, PersistedRequest, RecoveredJob,
};

/// Current durable database schema version.
pub const JOURNAL_SCHEMA_VERSION: u32 = 3;

/// Durable journal that commits authoritative state and its audit record in one transaction.
pub struct SqliteJournal {
    connection: Mutex<Connection>,
}

impl SqliteJournal {
    /// Opens or creates a journal and enables WAL durability.
    ///
    /// # Errors
    ///
    /// Returns an I/O error when `SQLite` cannot open or initialize the journal.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let connection = Connection::open(path).map_err(sql_error)?;
        Self::initialize(connection)
    }

    /// Creates an in-memory journal for focused tests.
    ///
    /// # Errors
    ///
    /// Returns an I/O error when `SQLite` cannot initialize the schema.
    pub fn in_memory() -> io::Result<Self> {
        let connection = Connection::open_in_memory().map_err(sql_error)?;
        Self::initialize(connection)
    }

    fn initialize(mut connection: Connection) -> io::Result<Self> {
        let mut schema_version: u32 = connection
            .pragma_query_value(None, "user_version", |row| row.get(0))
            .map_err(sql_error)?;
        if schema_version > JOURNAL_SCHEMA_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported LawOS journal schema {schema_version}; expected {JOURNAL_SCHEMA_VERSION}"
                ),
            ));
        }
        connection
            .execute_batch(
                "PRAGMA journal_mode = WAL;
                 PRAGMA synchronous = FULL;
                 PRAGMA foreign_keys = ON;
                 CREATE TABLE IF NOT EXISTS job_requests (
                     job_id       INTEGER PRIMARY KEY,
                     request_json TEXT NOT NULL
                 );
                 CREATE TABLE IF NOT EXISTS jobs (
                     job_id         INTEGER PRIMARY KEY,
                     state          TEXT NOT NULL,
                     selection_json TEXT NOT NULL,
                     generation_json TEXT,
                     metrics_json    TEXT,
                     updated_unix_ms TEXT NOT NULL
                 );
                 CREATE TABLE IF NOT EXISTS audit_events (
                     sequence        INTEGER PRIMARY KEY,
                     schema_version  INTEGER NOT NULL,
                     timestamp_unix_ms TEXT NOT NULL,
                     job_id          INTEGER NOT NULL,
                     event           TEXT NOT NULL,
                     from_state      TEXT,
                     to_state        TEXT NOT NULL,
                     detail          TEXT,
                     selection_json  TEXT NOT NULL,
                     generation_json TEXT,
                     metrics_json    TEXT
                 );
                 CREATE INDEX IF NOT EXISTS audit_events_job_id
                     ON audit_events(job_id, sequence);",
            )
            .map_err(sql_error)?;
        if schema_version == 1 {
            let transaction = connection.transaction().map_err(sql_error)?;
            transaction
                .execute_batch(
                    "ALTER TABLE jobs ADD COLUMN generation_json TEXT;
                     ALTER TABLE audit_events ADD COLUMN generation_json TEXT;",
                )
                .map_err(sql_error)?;
            transaction
                .pragma_update(None, "user_version", 2)
                .map_err(sql_error)?;
            transaction.commit().map_err(sql_error)?;
            schema_version = 2;
        }
        if schema_version == 2 {
            let transaction = connection.transaction().map_err(sql_error)?;
            transaction
                .execute_batch(
                    "ALTER TABLE jobs ADD COLUMN metrics_json TEXT;
                     ALTER TABLE audit_events ADD COLUMN metrics_json TEXT;",
                )
                .map_err(sql_error)?;
            transaction
                .pragma_update(None, "user_version", JOURNAL_SCHEMA_VERSION)
                .map_err(sql_error)?;
            transaction.commit().map_err(sql_error)?;
        }
        if schema_version == 0 {
            connection
                .pragma_update(None, "user_version", JOURNAL_SCHEMA_VERSION)
                .map_err(sql_error)?;
        }
        Ok(Self {
            connection: Mutex::new(connection),
        })
    }
}

impl AuditSink for SqliteJournal {
    fn record(&self, record: &AuditRecord) -> io::Result<()> {
        let mut connection = self
            .connection
            .lock()
            .map_err(|_| io::Error::other("SQLite journal lock poisoned"))?;
        let transaction = connection.transaction().map_err(sql_error)?;
        let selection_json = serde_json::to_string(&record.selection).map_err(io::Error::other)?;
        let generation_json = record
            .generation
            .as_ref()
            .map(serde_json::to_string)
            .transpose()
            .map_err(io::Error::other)?;
        let metrics_json = record
            .metrics
            .as_ref()
            .map(serde_json::to_string)
            .transpose()
            .map_err(io::Error::other)?;
        transaction
            .execute(
                "INSERT INTO audit_events (
                     sequence, schema_version, timestamp_unix_ms, job_id, event,
                     from_state, to_state, detail, selection_json, generation_json,
                     metrics_json
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
                params![
                    to_sql_integer(record.sequence)?,
                    i64::from(record.schema_version),
                    record.timestamp_unix_ms.to_string(),
                    to_sql_integer(record.job_id)?,
                    record.event,
                    record.from.map(state_name),
                    state_name(record.to),
                    record.detail,
                    selection_json,
                    generation_json,
                    metrics_json,
                ],
            )
            .map_err(sql_error)?;
        transaction
            .execute(
                "INSERT INTO jobs (
                     job_id, state, selection_json, generation_json, metrics_json,
                     updated_unix_ms
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                 ON CONFLICT(job_id) DO UPDATE SET
                     state = excluded.state,
                     selection_json = excluded.selection_json,
                     generation_json = COALESCE(excluded.generation_json, jobs.generation_json),
                     metrics_json = COALESCE(excluded.metrics_json, jobs.metrics_json),
                     updated_unix_ms = excluded.updated_unix_ms",
                params![
                    to_sql_integer(record.job_id)?,
                    state_name(record.to),
                    serde_json::to_string(&record.selection).map_err(io::Error::other)?,
                    generation_json,
                    metrics_json,
                    record.timestamp_unix_ms.to_string(),
                ],
            )
            .map_err(sql_error)?;
        if record.to.is_terminal() {
            transaction
                .execute(
                    "DELETE FROM job_requests WHERE job_id = ?1",
                    [to_sql_integer(record.job_id)?],
                )
                .map_err(sql_error)?;
        }
        transaction.commit().map_err(sql_error)
    }

    fn store_request(&self, job_id: u64, request: &PersistedRequest) -> io::Result<()> {
        let request_json = serde_json::to_string(request).map_err(io::Error::other)?;
        self.connection
            .lock()
            .map_err(|_| io::Error::other("SQLite journal lock poisoned"))?
            .execute(
                "INSERT INTO job_requests (job_id, request_json) VALUES (?1, ?2)
                 ON CONFLICT(job_id) DO UPDATE SET request_json = excluded.request_json",
                params![to_sql_integer(job_id)?, request_json],
            )
            .map(|_| ())
            .map_err(sql_error)
    }

    fn snapshot(&self) -> io::Result<AuditSnapshot> {
        let connection = self
            .connection
            .lock()
            .map_err(|_| io::Error::other("SQLite journal lock poisoned"))?;
        let max_job_id: i64 = connection
            .query_row(
                "SELECT MAX(job_id) FROM (
                     SELECT job_id FROM jobs UNION ALL SELECT job_id FROM job_requests
                 )",
                [],
                |row| row.get::<_, Option<i64>>(0),
            )
            .map_err(sql_error)?
            .unwrap_or(0);
        let max_sequence: i64 = connection
            .query_row("SELECT MAX(sequence) FROM audit_events", [], |row| {
                row.get::<_, Option<i64>>(0)
            })
            .map_err(sql_error)?
            .unwrap_or(0);
        let mut statement = connection
            .prepare(
                "SELECT jobs.job_id, jobs.state, job_requests.request_json
                 FROM jobs
                 JOIN job_requests USING (job_id)
                 WHERE jobs.state IN ('created', 'queued', 'running')
                 ORDER BY jobs.job_id",
            )
            .map_err(sql_error)?;
        let rows = statement
            .query_map([], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                ))
            })
            .map_err(sql_error)?;
        let mut recoverable_jobs = Vec::new();
        for row in rows {
            let (job_id, state, request_json) = row.map_err(sql_error)?;
            recoverable_jobs.push(RecoveredJob {
                job_id: u64::try_from(job_id)
                    .map_err(|_| io::Error::other("negative SQLite job ID"))?,
                state: parse_state(&state)?,
                request: serde_json::from_str(&request_json).map_err(io::Error::other)?,
            });
        }
        Ok(AuditSnapshot {
            next_job_id: next_counter(max_job_id, "job ID")?,
            next_sequence: next_counter(max_sequence, "audit sequence")?,
            recoverable_jobs,
        })
    }

    fn job_state(&self, job_id: u64) -> io::Result<Option<JobState>> {
        let connection = self
            .connection
            .lock()
            .map_err(|_| io::Error::other("SQLite journal lock poisoned"))?;
        let state = connection
            .query_row(
                "SELECT state FROM jobs WHERE job_id = ?1",
                [to_sql_integer(job_id)?],
                |row| row.get::<_, String>(0),
            )
            .optional()
            .map_err(sql_error)?;
        state.map(|state| parse_state(&state)).transpose()
    }

    fn job_generation(&self, job_id: u64) -> io::Result<Option<PersistedGeneration>> {
        let connection = self
            .connection
            .lock()
            .map_err(|_| io::Error::other("SQLite journal lock poisoned"))?;
        let generation = connection
            .query_row(
                "SELECT generation_json FROM jobs WHERE job_id = ?1",
                [to_sql_integer(job_id)?],
                |row| row.get::<_, Option<String>>(0),
            )
            .optional()
            .map_err(sql_error)?
            .flatten();
        generation
            .map(|value| serde_json::from_str(&value).map_err(io::Error::other))
            .transpose()
    }

    fn job_metrics(&self, job_id: u64) -> io::Result<Option<JobMetrics>> {
        let connection = self
            .connection
            .lock()
            .map_err(|_| io::Error::other("SQLite journal lock poisoned"))?;
        let metrics = connection
            .query_row(
                "SELECT metrics_json FROM jobs WHERE job_id = ?1",
                [to_sql_integer(job_id)?],
                |row| row.get::<_, Option<String>>(0),
            )
            .optional()
            .map_err(sql_error)?
            .flatten();
        metrics
            .map(|value| serde_json::from_str(&value).map_err(io::Error::other))
            .transpose()
    }
}

fn state_name(state: JobState) -> &'static str {
    match state {
        JobState::Created => "created",
        JobState::Queued => "queued",
        JobState::Running => "running",
        JobState::Completed => "completed",
        JobState::Cancelled => "cancelled",
        JobState::Failed => "failed",
    }
}

fn parse_state(state: &str) -> io::Result<JobState> {
    match state {
        "created" => Ok(JobState::Created),
        "queued" => Ok(JobState::Queued),
        "running" => Ok(JobState::Running),
        "completed" => Ok(JobState::Completed),
        "cancelled" => Ok(JobState::Cancelled),
        "failed" => Ok(JobState::Failed),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unknown persisted job state {other:?}"),
        )),
    }
}

fn to_sql_integer(value: u64) -> io::Result<i64> {
    i64::try_from(value).map_err(|_| io::Error::other("value exceeds SQLite integer range"))
}

fn next_counter(maximum: i64, name: &str) -> io::Result<u64> {
    let next = maximum
        .checked_add(1)
        .ok_or_else(|| io::Error::other(format!("{name} exhausted")))?;
    u64::try_from(next).map_err(|_| io::Error::other(format!("invalid persisted {name}")))
}

fn sql_error(error: rusqlite::Error) -> io::Error {
    io::Error::other(error)
}

#[cfg(test)]
mod tests {
    use rusqlite::Connection;

    use super::{JOURNAL_SCHEMA_VERSION, SqliteJournal};

    #[test]
    fn unknown_database_schema_is_rejected_explicitly() {
        let connection = Connection::open_in_memory().expect("open SQLite");
        connection
            .pragma_update(None, "user_version", 99)
            .expect("set unsupported schema");

        let result = SqliteJournal::initialize(connection);

        assert!(result.err().is_some_and(|error| {
            error
                .to_string()
                .contains("unsupported LawOS journal schema")
        }));
    }

    #[test]
    fn version_one_database_is_migrated_without_dropping_lifecycle_rows() {
        let connection = Connection::open_in_memory().expect("open SQLite");
        connection
            .execute_batch(
                "CREATE TABLE jobs (
                     job_id INTEGER PRIMARY KEY,
                     state TEXT NOT NULL,
                     selection_json TEXT NOT NULL,
                     updated_unix_ms TEXT NOT NULL
                 );
                 CREATE TABLE audit_events (
                     sequence INTEGER PRIMARY KEY,
                     schema_version INTEGER NOT NULL,
                     timestamp_unix_ms TEXT NOT NULL,
                     job_id INTEGER NOT NULL,
                     event TEXT NOT NULL,
                     from_state TEXT,
                     to_state TEXT NOT NULL,
                     detail TEXT,
                     selection_json TEXT NOT NULL
                 );
                 INSERT INTO jobs VALUES (7, 'completed', '{}', '1');
                 PRAGMA user_version = 1;",
            )
            .expect("create version one schema");

        let journal = SqliteJournal::initialize(connection).expect("migrate journal");
        let connection = journal.connection.lock().expect("journal connection");
        let version: u32 = connection
            .pragma_query_value(None, "user_version", |row| row.get(0))
            .expect("read migrated version");
        assert_eq!(version, JOURNAL_SCHEMA_VERSION);
        let row: (String, Option<String>, Option<String>) = connection
            .query_row(
                "SELECT state, generation_json, metrics_json FROM jobs WHERE job_id = 7",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .expect("read retained job");
        assert_eq!(row, ("completed".to_owned(), None, None));
        connection
            .prepare("SELECT generation_json, metrics_json FROM audit_events")
            .expect("audit terminal columns");
    }

    #[test]
    fn version_two_database_adds_metrics_without_dropping_generation() {
        let connection = Connection::open_in_memory().expect("open SQLite");
        connection
            .execute_batch(
                "CREATE TABLE jobs (
                     job_id INTEGER PRIMARY KEY,
                     state TEXT NOT NULL,
                     selection_json TEXT NOT NULL,
                     generation_json TEXT,
                     updated_unix_ms TEXT NOT NULL
                 );
                 CREATE TABLE audit_events (
                     sequence INTEGER PRIMARY KEY,
                     schema_version INTEGER NOT NULL,
                     timestamp_unix_ms TEXT NOT NULL,
                     job_id INTEGER NOT NULL,
                     event TEXT NOT NULL,
                     from_state TEXT,
                     to_state TEXT NOT NULL,
                     detail TEXT,
                     selection_json TEXT NOT NULL,
                     generation_json TEXT
                 );
                 INSERT INTO jobs VALUES (8, 'completed', '{}', '{\"answer\":null}', '1');
                 PRAGMA user_version = 2;",
            )
            .expect("create version two schema");

        let journal = SqliteJournal::initialize(connection).expect("migrate journal");
        let connection = journal.connection.lock().expect("journal connection");
        let version: u32 = connection
            .pragma_query_value(None, "user_version", |row| row.get(0))
            .expect("read migrated version");
        assert_eq!(version, JOURNAL_SCHEMA_VERSION);
        let row: (Option<String>, Option<String>) = connection
            .query_row(
                "SELECT generation_json, metrics_json FROM jobs WHERE job_id = 8",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .expect("read retained generation");
        assert_eq!(row, (Some(r#"{"answer":null}"#.to_owned()), None));
        connection
            .prepare("SELECT generation_json, metrics_json FROM audit_events")
            .expect("audit metrics column");
    }
}
