//! Unix-domain socket transport for lifecycle requests and event streams.

use std::fs;
use std::io;
use std::os::unix::fs::FileTypeExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::thread;

use lawos_core::job::JobId;
use lawos_protocol::{
    ClientMessage, ClientRequest, PROTOCOL_VERSION, ServerEvent, ServerMessage, read_frame,
    write_frame,
};

use crate::scheduler::{Scheduler, SubmissionRequest};

/// Listening daemon endpoint backed by one macro scheduler.
pub struct DaemonServer {
    listener: UnixListener,
    socket_path: PathBuf,
    scheduler: Scheduler,
}

impl DaemonServer {
    /// Binds the daemon socket, replacing only an unreachable stale socket.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if the path belongs to a live daemon, names a
    /// non-socket file, cannot be cleaned up, or cannot be bound.
    pub fn bind(path: impl AsRef<Path>, scheduler: Scheduler) -> io::Result<Self> {
        let path = path.as_ref();
        prepare_socket_path(path)?;
        let listener = UnixListener::bind(path)?;
        Ok(Self {
            listener,
            socket_path: path.to_path_buf(),
            scheduler,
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
            thread::Builder::new()
                .name("lawos-client".to_owned())
                .spawn(move || {
                    if let Err(error) = handle_client(stream, &scheduler) {
                        eprintln!("lawosd client connection failed: {error}");
                    }
                })?;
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
pub fn handle_client(mut stream: UnixStream, scheduler: &Scheduler) -> io::Result<()> {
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
        ClientRequest::Submit {
            question,
            prompt_ids,
            evidence,
            evidence_context,
            client_metrics,
            intent,
        } => {
            let submission = match scheduler.submit(SubmissionRequest {
                question,
                prompt_ids,
                evidence,
                evidence_context,
                client_metrics: *client_metrics,
                intent,
            }) {
                Ok(submission) => submission,
                Err(error) => {
                    return write_event(
                        &mut stream,
                        ServerEvent::Error {
                            job_id: None,
                            message: error.to_string(),
                        },
                    );
                }
            };
            write_event(
                &mut stream,
                ServerEvent::Accepted {
                    job_id: submission.job_id.get(),
                    selection: submission.selection,
                },
            )?;
            for event in submission.events {
                let terminal = matches!(event, ServerEvent::Completion { .. });
                write_event(&mut stream, event)?;
                if terminal {
                    break;
                }
            }
            Ok(())
        }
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
