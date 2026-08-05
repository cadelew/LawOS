//! Versioned local wire messages shared by `lawos`, `lawosd`, and workers.
//!
//! Messages use length-prefixed JSON for the first lifecycle milestone. The
//! framing functions isolate that temporary encoding choice so protobuf can
//! replace it without changing scheduler or domain APIs.

use std::io::{self, Read, Write};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

/// Current wire-contract version.
pub const PROTOCOL_VERSION: u16 = 2;

const MAX_FRAME_BYTES: usize = 8 * 1024 * 1024;

/// One evidence item compiled by the CLI before inference.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct EvidenceItem {
    /// Stable legal address within the submitted document.
    pub address: String,
    /// Section heading, when present.
    pub heading: Option<String>,
    /// Start offset in the raw source document.
    pub raw_start: usize,
    /// End offset in the raw source document.
    pub raw_end: usize,
    /// Evidence text supplied to the answer worker.
    pub text: String,
}

/// Opaque authority granted to a local client by the daemon configuration.
#[derive(Clone, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct CapabilityHandle(pub String);

impl CapabilityHandle {
    /// Creates a handle from its wire representation.
    #[must_use]
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// Returns the opaque wire representation.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Opaque handle for one immutable model revision.
#[derive(Clone, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct ModelHandle(pub String);

impl ModelHandle {
    /// Creates a handle from its wire representation.
    #[must_use]
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// Returns the opaque wire representation.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Opaque handle for one immutable adapter revision.
#[derive(Clone, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct AdapterHandle(pub String);

impl AdapterHandle {
    /// Creates a handle from its wire representation.
    #[must_use]
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// Returns the opaque wire representation.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Stable workflow class used by model and adapter routing.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Workflow {
    /// Evidence-grounded question answering over a contract.
    ContractQa,
    /// Clause and field extraction into structured output.
    ClauseExtraction,
    /// Multi-provision contract synthesis.
    ContractSynthesis,
}

/// Client policy for resolving the request's optional runtime `LoRA`.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum AdapterRequest {
    /// Select the highest-priority authorized compatible adapter, or none.
    Auto,
    /// Execute the base model without a runtime adapter.
    Disabled,
    /// Require one exact authorized adapter revision.
    Exact {
        /// Opaque adapter handle previously granted by the daemon.
        adapter: AdapterHandle,
    },
}

/// Untrusted execution preference supplied by a client.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ExecutionIntent {
    /// Authority under which model and adapter access is requested.
    pub capability: CapabilityHandle,
    /// Stable workflow class used for deterministic routing.
    pub workflow: Workflow,
    /// Exact model to use, or `None` to let policy choose.
    pub model: Option<ModelHandle>,
    /// Runtime adapter selection policy.
    pub adapter: AdapterRequest,
}

impl ExecutionIntent {
    /// Default intent used by the local contract-question CLI.
    #[must_use]
    pub fn local_contract_qa() -> Self {
        Self {
            capability: CapabilityHandle::new("local-contract-reader"),
            workflow: Workflow::ContractQa,
            model: None,
            adapter: AdapterRequest::Auto,
        }
    }
}

/// Public identity of a daemon-authorized model revision.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct SelectedModel {
    /// Opaque model handle used for execution.
    pub handle: ModelHandle,
    /// Stable package identifier suitable for audit and display.
    pub model_id: String,
    /// Immutable package revision.
    pub revision: String,
}

/// Public identity of a daemon-authorized adapter revision.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct SelectedAdapter {
    /// Opaque adapter handle used for execution.
    pub handle: AdapterHandle,
    /// Stable package identifier suitable for audit and display.
    pub adapter_id: String,
    /// Immutable package revision.
    pub revision: String,
}

/// Exact execution decision authorized by `lawosd` and supplied to a worker.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ExecutionSelection {
    /// Capability that authorized this decision.
    pub capability: CapabilityHandle,
    /// Workflow used for routing.
    pub workflow: Workflow,
    /// Exact selected model revision.
    pub model: SelectedModel,
    /// Exact selected runtime `LoRA`, with v1 limited to zero or one.
    pub adapter: Option<SelectedAdapter>,
}

/// A client request wrapped with an explicit protocol version.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ClientMessage {
    /// Version used to encode [`Self::request`].
    pub protocol_version: u16,
    /// Requested daemon operation.
    pub request: ClientRequest,
}

impl ClientMessage {
    /// Wraps a request using [`PROTOCOL_VERSION`].
    #[must_use]
    pub const fn current(request: ClientRequest) -> Self {
        Self {
            protocol_version: PROTOCOL_VERSION,
            request,
        }
    }
}

/// Operations accepted by `lawosd`.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientRequest {
    /// Submit one evidence-grounded answer job.
    Submit {
        /// User question.
        question: String,
        /// Canonical prompt token IDs supplied unchanged to the worker.
        prompt_ids: Vec<u32>,
        /// Evidence that must be streamed before generated tokens.
        evidence: Vec<EvidenceItem>,
        /// Model/adapter routing request subject to daemon authorization.
        #[serde(default = "ExecutionIntent::local_contract_qa")]
        intent: ExecutionIntent,
    },
    /// Cancel one queued or running job.
    Cancel {
        /// Daemon-assigned job identifier.
        job_id: u64,
    },
}

/// Lifecycle states exposed on the wire.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    /// The daemon accepted the job.
    Created,
    /// The job is waiting for a worker.
    Queued,
    /// A worker is executing the job.
    Running,
    /// The worker finished successfully.
    Completed,
    /// The user cancelled the job.
    Cancelled,
    /// The worker failed.
    Failed,
}

impl JobState {
    /// Returns whether the state ends an event stream.
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Cancelled | Self::Failed)
    }
}

/// One daemon event wrapped with an explicit protocol version.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ServerMessage {
    /// Version used to encode [`Self::event`].
    pub protocol_version: u16,
    /// Streamed daemon event.
    pub event: ServerEvent,
}

impl ServerMessage {
    /// Wraps an event using [`PROTOCOL_VERSION`].
    #[must_use]
    pub const fn current(event: ServerEvent) -> Self {
        Self {
            protocol_version: PROTOCOL_VERSION,
            event,
        }
    }
}

/// Events streamed from `lawosd` to a client.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerEvent {
    /// Confirms daemon ownership of a newly assigned ID.
    Accepted {
        /// Daemon-assigned job identifier.
        job_id: u64,
        /// Exact authorized model and optional adapter selected for execution.
        selection: ExecutionSelection,
    },
    /// Reports an audited lifecycle transition.
    StateChanged {
        /// Affected job.
        job_id: u64,
        /// Prior state, absent for the initial creation record.
        from: Option<JobState>,
        /// New authoritative state.
        to: JobState,
    },
    /// Delivers the complete evidence package before any token event.
    Evidence {
        /// Affected job.
        job_id: u64,
        /// Evidence compiled for the request.
        items: Vec<EvidenceItem>,
    },
    /// Delivers one stable generated text fragment.
    Token {
        /// Affected job.
        job_id: u64,
        /// Generated text fragment.
        text: String,
    },
    /// Ends a submitted job's stream.
    Completion {
        /// Affected job.
        job_id: u64,
        /// Terminal state.
        state: JobState,
        /// Sanitized worker failure, present only for failed jobs.
        error: Option<String>,
    },
    /// Confirms the result of a separate cancellation request.
    CancellationResult {
        /// Target job.
        job_id: u64,
        /// State after processing cancellation.
        state: JobState,
    },
    /// Reports a request or protocol error.
    Error {
        /// Related job when known.
        job_id: Option<u64>,
        /// Stable human-readable error.
        message: String,
    },
}

/// Writes one length-prefixed JSON message.
///
/// # Errors
///
/// Returns an I/O error when serialization fails, the frame exceeds the limit,
/// or the writer cannot accept the complete frame.
pub fn write_frame<T: Serialize>(writer: &mut impl Write, value: &T) -> io::Result<()> {
    let bytes = serde_json::to_vec(value).map_err(io::Error::other)?;
    if bytes.len() > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "LawOS protocol frame exceeds 8 MiB",
        ));
    }
    let length = u32::try_from(bytes.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "frame length overflows u32"))?;
    writer.write_all(&length.to_be_bytes())?;
    writer.write_all(&bytes)?;
    writer.flush()
}

/// Reads one length-prefixed JSON message, returning `None` at clean EOF.
///
/// # Errors
///
/// Returns an I/O error when the frame is truncated, exceeds the size limit, or
/// does not contain a valid value of `T`.
pub fn read_frame<T: DeserializeOwned>(reader: &mut impl Read) -> io::Result<Option<T>> {
    let mut length_bytes = [0_u8; 4];
    let mut read = 0;
    while read < length_bytes.len() {
        match reader.read(&mut length_bytes[read..])? {
            0 if read == 0 => return Ok(None),
            0 => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated LawOS frame length",
                ));
            }
            count => read += count,
        }
    }

    let length = u32::from_be_bytes(length_bytes) as usize;
    if length > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "LawOS protocol frame exceeds 8 MiB",
        ));
    }
    let mut bytes = vec![0; length];
    reader.read_exact(&mut bytes)?;
    serde_json::from_slice(&bytes)
        .map(Some)
        .map_err(io::Error::other)
}

#[cfg(test)]
mod tests {
    use super::{ClientMessage, ClientRequest, read_frame, write_frame};

    #[test]
    fn frame_round_trips_a_versioned_message() {
        let expected = ClientMessage::current(ClientRequest::Cancel { job_id: 42 });
        let mut bytes = Vec::new();
        write_frame(&mut bytes, &expected).expect("write frame");

        let actual = read_frame(&mut bytes.as_slice()).expect("read frame");

        assert_eq!(actual, Some(expected));
    }

    #[test]
    fn clean_eof_is_not_a_truncated_frame() {
        let actual = read_frame::<ClientMessage>(&mut [].as_slice()).expect("read EOF");
        assert_eq!(actual, None);
    }
}
