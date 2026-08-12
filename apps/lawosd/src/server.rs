//! Unix-domain socket transport for lifecycle requests and event streams.

use std::fs;
use std::io;
use std::os::unix::fs::FileTypeExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use lawos_core::job::JobId;
use lawos_protocol::{
    ClientMessage, ClientRequest, PROTOCOL_VERSION, ServerEvent, ServerMessage, read_frame,
    write_frame,
};

use crate::documents::{DocumentError, DocumentReceipt, DocumentService};
use crate::scheduler::Scheduler;
use crate::scheduler::SchedulerError;

/// Listening daemon endpoint backed by one macro scheduler.
pub struct DaemonServer {
    listener: UnixListener,
    socket_path: PathBuf,
    scheduler: Scheduler,
    documents: DocumentService,
}

impl DaemonServer {
    /// Binds the daemon socket, replacing only an unreachable stale socket.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if the path belongs to a live daemon, names a
    /// non-socket file, cannot be cleaned up, or cannot be bound.
    pub fn bind(
        path: impl AsRef<Path>,
        scheduler: Scheduler,
        documents: DocumentService,
    ) -> io::Result<Self> {
        let path = path.as_ref();
        prepare_socket_path(path)?;
        let listener = UnixListener::bind(path)?;
        Ok(Self {
            listener,
            socket_path: path.to_path_buf(),
            scheduler,
            documents,
        })
    }

    /// Accepts clients forever, with one lightweight thread per connection.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if the listening socket can no longer accept
    /// connections.
    pub fn run(&self) -> io::Result<()> {
        for stream in self.listener.incoming() {
            let stream = stream?;
            let scheduler = self.scheduler.clone();
            let documents = self.documents.clone();
            thread::Builder::new()
                .name("lawos-client".to_owned())
                .spawn(move || {
                    if let Err(error) = handle_client(stream, &scheduler, &documents) {
                        eprintln!("lawosd client connection failed: {error}");
                    }
                })?;
        }
        Ok(())
    }

    /// Accepts clients until shutdown is requested, drains admitted work, and
    /// waits for active client streams to observe their terminal events.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if listener configuration, accepting, scheduler
    /// shutdown, or a client thread fails.
    pub fn run_until(&self, shutdown: &AtomicBool) -> io::Result<()> {
        self.listener.set_nonblocking(true)?;
        let mut clients = Vec::new();
        while !shutdown.load(Ordering::Acquire) {
            match self.listener.accept() {
                Ok((stream, _address)) => {
                    // Accepted sockets can inherit O_NONBLOCK from the listener
                    // on macOS. Client handlers use framed blocking I/O; leaving
                    // this set lets a large Evidence event fail after a partial
                    // write with WouldBlock and truncates the client frame.
                    stream.set_nonblocking(false)?;
                    let scheduler = self.scheduler.clone();
                    let documents = self.documents.clone();
                    clients.push(
                        thread::Builder::new()
                            .name("lawos-client".to_owned())
                            .spawn(move || handle_client(stream, &scheduler, &documents))?,
                    );
                }
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(error) => return Err(error),
            }
        }
        self.scheduler.shutdown().map_err(io::Error::other)?;
        for client in clients {
            client
                .join()
                .map_err(|_| io::Error::other("client thread panicked during shutdown"))??;
        }
        Ok(())
    }
}

impl Drop for DaemonServer {
    fn drop(&mut self) {
        let _result = fs::remove_file(&self.socket_path);
    }
}

/// Serves exactly one request from a connected local client.
///
/// Exposed for protocol integration tests; production callers use
/// [`DaemonServer::run`].
///
/// # Errors
///
/// Returns an I/O error when reading or writing the framed connection fails.
pub fn handle_client(
    mut stream: UnixStream,
    scheduler: &Scheduler,
    documents: &DocumentService,
) -> io::Result<()> {
    let Some(message) = read_frame::<ClientMessage>(&mut stream)? else {
        return Ok(());
    };
    if message.protocol_version != PROTOCOL_VERSION {
        return write_event(
            &mut stream,
            ServerEvent::Error {
                job_id: None,
                message: format!(
                    "unsupported protocol version {}; expected {PROTOCOL_VERSION}",
                    message.protocol_version
                ),
            },
        );
    }

    match message.request {
        ClientRequest::DocumentCompile {
            source_name,
            source_text,
        } => write_document_result(&mut stream, documents.compile(source_text, source_name)),
        ClientRequest::DocumentMount { path } => {
            write_document_result(&mut stream, documents.mount(Path::new(&path)))
        }
        ClientRequest::InferSubmit {
            document_handle,
            question,
            execution_intent,
            control,
        } => handle_inference(
            &mut stream,
            scheduler,
            documents,
            &document_handle,
            question,
            execution_intent,
            control,
        ),
        ClientRequest::Capabilities => write_event(
            &mut stream,
            ServerEvent::Capabilities {
                capabilities: scheduler.capabilities(),
            },
        ),
        ClientRequest::Cancel { job_id } => {
            let event = match scheduler.cancel(JobId::new(job_id)) {
                Ok(state) => ServerEvent::CancellationResult {
                    job_id,
                    state: wire_state(state),
                },
                Err(error) => ServerEvent::Error {
                    job_id: Some(job_id),
                    message: error.to_string(),
                },
            };
            write_event(&mut stream, event)
        }
    }
}

fn write_document_result(
    stream: &mut UnixStream,
    result: Result<DocumentReceipt, DocumentError>,
) -> io::Result<()> {
    let event = match result {
        Ok(receipt) => ServerEvent::DocumentReady {
            document_handle: receipt.handle,
            document_id: receipt.document_id,
            node_count: receipt.node_count,
        },
        Err(error) => ServerEvent::Error {
            job_id: None,
            message: error.to_string(),
        },
    };
    write_event(stream, event)
}

fn handle_inference(
    stream: &mut UnixStream,
    scheduler: &Scheduler,
    documents: &DocumentService,
    document_handle: &lawos_protocol::DocumentHandle,
    question: String,
    intent: lawos_protocol::ExecutionIntent,
    control: lawos_protocol::SubmissionControl,
) -> io::Result<()> {
    let prepared = match documents.prepare(document_handle, question, intent, control) {
        Ok(prepared) => prepared,
        Err(error) => {
            return write_event(
                stream,
                ServerEvent::Error {
                    job_id: None,
                    message: error.to_string(),
                },
            );
        }
    };
    let submission = match scheduler.submit(prepared) {
        Ok(submission) => submission,
        Err(error) => {
            return write_event(stream, submission_rejection(&error));
        }
    };
    write_event(
        stream,
        ServerEvent::Accepted {
            job_id: submission.job_id.get(),
            selection: submission.selection,
            reused: submission.reused,
            admission: submission.admission,
            authorization: submission.authorization,
        },
    )?;
    for event in submission.events {
        let terminal = matches!(event, ServerEvent::Completion { .. });
        write_event(stream, event)?;
        if terminal {
            break;
        }
    }
    Ok(())
}

fn submission_rejection(error: &SchedulerError) -> ServerEvent {
    use lawos_protocol::RejectionCode;
    let (code, retryable) = match &error {
        SchedulerError::QueueFull { .. }
        | SchedulerError::TokenOverload { .. }
        | SchedulerError::MemoryOverload { .. }
        | SchedulerError::ShuttingDown => (RejectionCode::Overloaded, true),
        SchedulerError::IdempotencyConflict(_) => (RejectionCode::IdempotencyConflict, false),
        SchedulerError::InvalidDeadline => (RejectionCode::InvalidDeadline, false),
        SchedulerError::Selection(crate::registry::RegistryError::WorkerCapability(_)) => {
            (RejectionCode::WorkerUnavailable, true)
        }
        SchedulerError::Selection(_) => (RejectionCode::Unauthorized, false),
        SchedulerError::InvalidIdempotencyKey | SchedulerError::ContextCapacity { .. } => {
            (RejectionCode::InvalidRequest, false)
        }
        SchedulerError::Audit(_)
        | SchedulerError::Poisoned
        | SchedulerError::UnknownJob(_)
        | SchedulerError::InvalidTransition(_) => (RejectionCode::WorkerUnavailable, true),
    };
    ServerEvent::Rejected {
        code,
        retryable,
        message: error.to_string(),
    }
}

fn prepare_socket_path(path: &Path) -> io::Result<()> {
    let Ok(metadata) = fs::symlink_metadata(path) else {
        return Ok(());
    };
    if !metadata.file_type().is_socket() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!("refusing to replace non-socket path {}", path.display()),
        ));
    }
    if UnixStream::connect(path).is_ok() {
        return Err(io::Error::new(
            io::ErrorKind::AddrInUse,
            format!("a daemon is already listening at {}", path.display()),
        ));
    }
    fs::remove_file(path)
}

fn write_event(stream: &mut UnixStream, event: ServerEvent) -> io::Result<()> {
    write_frame(stream, &ServerMessage::current(event))
}

const fn wire_state(state: lawos_core::job::JobState) -> lawos_protocol::JobState {
    match state {
        lawos_core::job::JobState::Created => lawos_protocol::JobState::Created,
        lawos_core::job::JobState::Queued => lawos_protocol::JobState::Queued,
        lawos_core::job::JobState::Running => lawos_protocol::JobState::Running,
        lawos_core::job::JobState::Completed => lawos_protocol::JobState::Completed,
        lawos_core::job::JobState::Cancelled => lawos_protocol::JobState::Cancelled,
        lawos_core::job::JobState::Failed => lawos_protocol::JobState::Failed,
    }
}
