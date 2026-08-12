//! Versioned local wire messages shared by `lawos`, `lawosd`, and workers.
//!
//! Messages use length-prefixed JSON for the first lifecycle milestone. The
//! framing functions isolate that temporary encoding choice so protobuf can
//! replace it without changing scheduler or domain APIs.

use std::io::{self, Read, Write};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

/// Current wire-contract version.
pub const PROTOCOL_VERSION: u16 = 7;

const MAX_FRAME_BYTES: usize = 8 * 1024 * 1024;

/// One evidence item compiled inside the daemon before inference.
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
    /// Exact escaped evidence body rendered into the model prompt when it differs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_text: Option<String>,
}

/// What the submitted evidence package is allowed to establish.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceCoverage {
    /// Targeted retrieval can support a positive answer, but never absence.
    #[default]
    Focused,
    /// Every in-scope provision was examined, so absence may be supportable.
    Exhaustive,
    /// Retrieval did not produce enough evidence to answer.
    Insufficient,
}

/// Safety metadata attached to the evidence compiled for one request.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub struct EvidenceContext {
    /// What claims the retrieval coverage licenses.
    pub coverage: EvidenceCoverage,
    /// Whether omitted qualifiers or another retrieval condition require review.
    pub requires_review: bool,
    /// Evidence indices whose meaning may change because a linked qualifier was
    /// omitted. Review applies only when an answer cites one of these excerpts.
    #[serde(default)]
    pub qualifier_review_indices: Vec<usize>,
}

/// What a structured answer asserts about the submitted evidence.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AnswerStatus {
    /// The evidence answers the question and every citation was verified.
    Answered,
    /// The submitted evidence does not settle the question.
    InsufficientEvidence,
    /// The answer is absent from an exhaustively covered document.
    NotPresent,
}

/// One structured citation returned by the model.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Citation {
    /// Legal address exactly as it appeared in the evidence event.
    pub section: String,
    /// Supporting text quoted from that evidence item.
    pub quote: String,
}

/// Stable identity of immutable source bytes.
#[derive(Clone, Debug, Default, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct DocumentId(pub String);

/// A durable navigation target for one verified citation.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct CitationSource {
    /// Content-derived identity of the original source bytes.
    pub document_id: DocumentId,
    /// Stable identity of the parsed node within that source revision.
    pub node_id: String,
    /// Stable identity of this source span.
    pub span_id: String,
    /// Start byte in the original source.
    pub raw_start: usize,
    /// End byte in the original source.
    pub raw_end: usize,
    /// One-based PDF page when the mounted source retained pagination.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page: Option<u32>,
    /// PDF rectangle `[x, y, width, height]` when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pdf_rect: Option<[u32; 4]>,
}

/// Structured model output after schema validation.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StructuredAnswer {
    /// What this answer asserts.
    pub status: AnswerStatus,
    /// Concise evidence-grounded text returned to the user for an answered result.
    pub answer: Option<String>,
    /// Citations, present only for an answered result.
    pub citations: Vec<Citation>,
}

/// Result of checking one citation against the exact emitted evidence.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum CitationVerdict {
    /// The address uniquely identified an item and its text contained the quote.
    Supported {
        /// Position in the evidence event, for deterministic traceability.
        evidence_index: usize,
    },
    /// No emitted evidence item had the cited address.
    UnknownSection,
    /// More than one emitted item had the address, so resolution was unsafe.
    AmbiguousSection,
    /// The address was shown, but its text did not contain the claimed quote.
    QuoteNotFound,
}

impl CitationVerdict {
    /// Whether this citation is safe to expose as supporting evidence.
    #[must_use]
    pub const fn is_supported(&self) -> bool {
        matches!(self, Self::Supported { .. })
    }
}

/// A citation paired with the daemon's verification verdict.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct CitationVerification {
    /// Citation emitted by the model.
    pub citation: Citation,
    /// Result of checking it against the evidence event.
    pub verdict: CitationVerdict,
    /// Daemon-issued source locator, present only for supported citations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<CitationSource>,
}

/// Why a worker stopped generating.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GenerationFinishReason {
    /// The model emitted its end-of-generation marker.
    EndOfGeneration,
    /// The configured output token limit was reached.
    MaxTokens,
    /// The worker observed cooperative cancellation.
    Cancelled,
}

/// A schema-valid, policy-valid, citation-verified answer.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct AnswerResult {
    /// Structured answer returned by the model.
    pub answer: StructuredAnswer,
    /// One verdict for every citation, in model output order.
    pub verification: Vec<CitationVerification>,
    /// Why generation ended.
    pub finish_reason: GenerationFinishReason,
}

/// Daemon-owned document retrieval and prompt-preparation timings.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub struct PreparationMetrics {
    /// Reading the source document.
    pub document_load_micros: Option<u64>,
    /// Cleaning, parsing, graph construction, indexing, and tokenizer setup.
    pub document_prepare_micros: Option<u64>,
    /// Question classification.
    pub route_micros: Option<u64>,
    /// Candidate provision lookup.
    pub retrieval_micros: Option<u64>,
    /// Evidence graph traversal.
    pub expansion_micros: Option<u64>,
    /// Evidence packaging and canonical prompt compilation.
    pub prompt_compilation_micros: Option<u64>,
    /// Total trusted preparation work before scheduler admission.
    pub total_before_submit_micros: Option<u64>,
}

/// Measurements owned by an inference backend.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub struct InferenceMetrics {
    /// One-time model load duration for the mounted worker.
    pub model_load_micros: Option<u64>,
    /// Canonical prompt token count received by the worker.
    pub prompt_tokens: Option<u64>,
    /// Prompt tokens whose KV state was reused from a previous request.
    pub prompt_tokens_reused: Option<u64>,
    /// Prompt tokens actually evaluated after prefix reuse.
    pub prompt_tokens_evaluated: Option<u64>,
    /// Whether any prompt KV state was reused.
    pub prompt_cache_hit: Option<bool>,
    /// Whether this document already had a resident cache session.
    pub prompt_cache_session_hit: Option<bool>,
    /// Whether cross-request prompt caching was enabled for this invocation.
    pub prompt_cache_enabled: Option<bool>,
    /// Document cache sessions evicted while admitting this prompt.
    pub prompt_cache_evictions: Option<u64>,
    /// Document cache sessions resident after this invocation.
    pub prompt_cache_resident_sessions: Option<u64>,
    /// Stable non-control tokens generated by the worker.
    pub generated_tokens: Option<u64>,
    /// Prompt evaluation duration.
    pub prefill_micros: Option<u64>,
    /// Worker invocation to first generated token.
    pub ttft_micros: Option<u64>,
    /// Generation loop duration after prefill.
    pub decode_micros: Option<u64>,
    /// Process resident memory sampled after execution.
    pub resident_memory_bytes: Option<u64>,
}

impl InferenceMetrics {
    /// Derived generation throughput when both inputs are available and nonzero.
    #[must_use]
    pub fn decode_tokens_per_second(self) -> Option<f64> {
        let tokens = u32::try_from(self.generated_tokens?).ok()?;
        let micros = u32::try_from(self.decode_micros?).ok()?;
        if micros == 0 {
            return None;
        }
        Some(f64::from(tokens) * 1_000_000.0 / f64::from(micros))
    }
}

/// End-to-end measurements attached to every terminal job event.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub struct JobMetrics {
    /// Timings measured by the daemon's trusted request compiler.
    #[serde(alias = "client")]
    pub preparation: PreparationMetrics,
    /// Time spent waiting between queue admission and worker start.
    pub queue_wait_micros: Option<u64>,
    /// Daemon transition to `Running` until the first stable token event.
    pub daemon_ttft_micros: Option<u64>,
    /// Total worker call duration, including backend integration overhead.
    pub worker_micros: Option<u64>,
    /// Structured parsing and citation verification duration.
    pub verification_micros: Option<u64>,
    /// Daemon acceptance through the winning terminal transition.
    pub daemon_total_micros: Option<u64>,
    /// Trusted preparation work plus scheduler time.
    pub pipeline_total_micros: Option<u64>,
    /// Backend-owned counters and durations.
    pub inference: InferenceMetrics,
}

/// Opaque authority granted to a local client by the daemon configuration.
#[derive(Clone, Debug, Default, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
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

/// Opaque handle for one immutable document compiled by the daemon.
#[derive(Clone, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct DocumentHandle(pub String);

impl DocumentHandle {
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

/// Durable client-chosen identity for one logical inference submission.
#[derive(Clone, Debug, Default, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct IdempotencyKey(pub String);

impl IdempotencyKey {
    /// Creates a key from its wire representation.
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

/// Client-supplied lifecycle limits for one logical inference submission.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub struct SubmissionControl {
    /// Stable key reused after disconnects; the same key may not name different work.
    pub idempotency_key: IdempotencyKey,
    /// Absolute Unix-millisecond deadline by which execution must begin.
    pub queue_deadline_unix_ms: Option<u64>,
    /// Absolute Unix-millisecond deadline by which execution must finish.
    pub execution_deadline_unix_ms: Option<u64>,
    /// Maximum generated tokens reserved during admission.
    pub max_output_tokens: u32,
}

/// Daemon-owned resource estimate committed with an admitted request.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub struct AdmissionEstimate {
    /// Exact canonical prompt token count.
    pub prompt_tokens: u64,
    /// Reserved maximum generated token count.
    pub output_tokens: u64,
    /// Conservative request-owned memory estimate.
    pub memory_bytes: u64,
}

/// Immutable authorization facts captured when a request is admitted.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct AuthorizationSnapshot {
    /// Capability that authorized the selected execution artifacts.
    pub capability: CapabilityHandle,
    /// Stable digest of the validated registry used for authorization.
    pub registry_revision: String,
    /// Unix millisecond at which authorization was evaluated.
    pub authorized_unix_ms: u64,
    /// Capability expiration, when the registry grant is time limited.
    pub expires_unix_ms: Option<u64>,
}

/// Worker features negotiated before requests are dispatched.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct WorkerCapabilities {
    /// Exact model revision served by the worker.
    pub model: SelectedModel,
    /// Maximum prompt plus generation context supported by the worker.
    pub context_capacity: u64,
    /// Semantic tokenizer ABI hash used by the worker.
    pub tokenizer_abi: String,
    /// Whether cooperative cancellation is implemented.
    pub cancellation: bool,
    /// Whether runtime adapters are implemented.
    pub adapters: bool,
    /// Telemetry field names produced by this worker revision.
    pub telemetry: Vec<String>,
    /// Sanitized durable load failure; a failed worker does not prevent daemon startup.
    pub load_failure: Option<String>,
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
    /// Upload UTF-8 source bytes and compile an immutable daemon document.
    #[serde(rename = "document.compile")]
    DocumentCompile {
        /// Optional display name; it is not part of document identity.
        source_name: Option<String>,
        /// Original UTF-8 source text.
        source_text: String,
    },
    /// Compile an immutable document from a path visible to the daemon.
    #[serde(rename = "document.mount")]
    DocumentMount {
        /// Source path in the daemon's filesystem namespace.
        path: String,
    },
    /// Submit one evidence-grounded answer job.
    #[serde(rename = "infer.submit")]
    InferSubmit {
        /// Daemon-issued immutable document handle.
        document_handle: DocumentHandle,
        /// User question.
        question: String,
        /// Model/adapter routing request subject to daemon authorization.
        #[serde(default = "ExecutionIntent::local_contract_qa")]
        execution_intent: ExecutionIntent,
        /// Durable idempotency and deadline controls.
        #[serde(default)]
        control: SubmissionControl,
    },
    /// Inspect the capabilities negotiated with the supervised worker.
    Capabilities,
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

/// Stable machine-readable reason a request was rejected before ownership.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RejectionCode {
    /// Bounded queue, token, or memory capacity is exhausted.
    Overloaded,
    /// The idempotency key names different work.
    IdempotencyConflict,
    /// Deadline fields are expired or inconsistent.
    InvalidDeadline,
    /// Capability, model, or adapter authorization failed.
    Unauthorized,
    /// Worker load or capability negotiation failed.
    WorkerUnavailable,
    /// Another submission invariant was invalid.
    InvalidRequest,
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
    /// Returns the immutable identity allocated by document compilation.
    #[serde(rename = "document.ready")]
    DocumentReady {
        /// Opaque handle accepted by `infer.submit`.
        document_handle: DocumentHandle,
        /// Content-derived source identity used in citations.
        document_id: DocumentId,
        /// Parsed addressable node count, excluding the synthetic root.
        node_count: usize,
    },
    /// Confirms daemon ownership of a newly assigned ID.
    Accepted {
        /// Daemon-assigned job identifier.
        job_id: u64,
        /// Exact authorized model and optional adapter selected for execution.
        selection: ExecutionSelection,
        /// True when the idempotency key resolved to an existing durable job.
        reused: bool,
        /// Resource reservation committed for the job.
        admission: AdmissionEstimate,
        /// Authorization facts frozen at original admission time.
        authorization: AuthorizationSnapshot,
    },
    /// Reports the current worker negotiation result, including durable load failure.
    Capabilities {
        /// Negotiated worker contract.
        capabilities: WorkerCapabilities,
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
        /// Coverage and review constraints governing answer verification.
        context: EvidenceContext,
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
        /// Verified structured answer, present only for completed jobs.
        answer: Option<AnswerResult>,
        /// Available timing and resource measurements for this terminal outcome.
        metrics: Box<JobMetrics>,
    },
    /// Confirms the result of a separate cancellation request.
    CancellationResult {
        /// Target job.
        job_id: u64,
        /// State after processing cancellation.
        state: JobState,
    },
    /// Explicitly rejects a request before daemon job ownership begins.
    Rejected {
        /// Stable rejection class.
        code: RejectionCode,
        /// Whether retrying later with the same logical request may succeed.
        retryable: bool,
        /// Sanitized human-readable diagnostic.
        message: String,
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
    use super::{
        ClientMessage, ClientRequest, DocumentHandle, ExecutionIntent, IdempotencyKey,
        InferenceMetrics, SubmissionControl, read_frame, write_frame,
    };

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

    #[test]
    fn inference_submission_contains_no_client_prompt_or_evidence() {
        let message = ClientMessage::current(ClientRequest::InferSubmit {
            document_handle: DocumentHandle::new("doc_abc"),
            question: "What requires consent?".to_owned(),
            execution_intent: ExecutionIntent::local_contract_qa(),
            control: SubmissionControl {
                idempotency_key: IdempotencyKey::new("test-request"),
                queue_deadline_unix_ms: None,
                execution_deadline_unix_ms: None,
                max_output_tokens: 256,
            },
        });
        let json = serde_json::to_value(message).expect("serialize submission");
        let request = &json["request"];
        assert_eq!(request["type"], "infer.submit");
        assert!(request.get("prompt_ids").is_none());
        assert!(request.get("evidence").is_none());
        assert!(request.get("evidence_context").is_none());
    }

    #[test]
    fn decode_rate_requires_a_nonzero_measured_interval() {
        let measured = InferenceMetrics {
            generated_tokens: Some(20),
            decode_micros: Some(500_000),
            ..InferenceMetrics::default()
        };
        assert_eq!(measured.decode_tokens_per_second(), Some(40.0));

        let zero_time = InferenceMetrics {
            generated_tokens: Some(1),
            decode_micros: Some(0),
            ..InferenceMetrics::default()
        };
        assert_eq!(zero_time.decode_tokens_per_second(), None);
    }
}
