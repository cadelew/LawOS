//! Unix-stream integration tests for daemon submission and event framing.

use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use lawos_protocol::{
    ClientMessage, ClientRequest, ExecutionIntent, IdempotencyKey, ServerEvent, ServerMessage,
    SubmissionControl, read_frame, write_frame,
};
use lawosd::audit::MemoryAuditLog;
use lawosd::documents::DocumentService;
use lawosd::scheduler::{MockWorker, MockWorkerConfig, Scheduler};
use lawosd::server::{DaemonServer, handle_client};

const CHALLENGE_PACKAGE: &str =
    include_str!("../../../artifacts/evals/sources/federated-services-package.txt");

fn documents() -> DocumentService {
    DocumentService::load(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../artifacts/tokenizer/qwen3-8b/tokenizer.json"),
    )
    .expect("document service")
}

#[test]
fn filesystem_mounting_requires_an_explicit_root() {
    let error = documents()
        .mount(std::path::Path::new("Cargo.toml"))
        .expect_err("mount should be disabled by default");
    assert!(error.to_string().contains("--document-root"));
}

#[test]
#[allow(clippy::too_many_lines)]
fn submit_over_a_unix_stream_returns_one_ordered_terminal_stream() {
    let audit = Arc::new(MemoryAuditLog::default());
    let worker = Arc::new(MockWorker::new(MockWorkerConfig {
        token_delay: Duration::ZERO,
        ..MockWorkerConfig::default()
    }));
    let scheduler = Scheduler::start(worker, audit).expect("start scheduler");
    let documents = documents();
    let compile_documents = documents.clone();
    let compile_scheduler = scheduler.clone();
    let (mut compile_client, compile_server) = UnixStream::pair().expect("compile stream pair");
    let compile_thread = thread::spawn(move || {
        handle_client(compile_server, &compile_scheduler, &compile_documents)
    });
    write_frame(
        &mut compile_client,
        &ClientMessage::current(ClientRequest::DocumentCompile {
            source_name: Some("agreement.txt".to_owned()),
            source_text: "4. Consent\nPrior consent is required.".to_owned(),
        }),
    )
    .expect("write document");
    let (document_handle, document_id) = match read_frame::<ServerMessage>(&mut compile_client)
        .expect("read document response")
        .expect("document response")
        .event
    {
        ServerEvent::DocumentReady {
            document_handle,
            document_id,
            ..
        } => (document_handle, document_id),
        event => panic!("unexpected document response: {event:?}"),
    };
    compile_thread
        .join()
        .expect("compile thread")
        .expect("compile request");
    let repeated = documents
        .compile(
            "4. Consent\nPrior consent is required.".to_owned(),
            Some("renamed-copy.txt".to_owned()),
        )
        .expect("recompile identical source");
    assert_eq!(repeated.handle, document_handle);
    assert_eq!(repeated.document_id, document_id);
    let server_scheduler = scheduler.clone();
    let server_documents = documents.clone();
    let (mut client, server) = UnixStream::pair().expect("Unix stream pair");
    let server_thread =
        thread::spawn(move || handle_client(server, &server_scheduler, &server_documents));

    write_frame(
        &mut client,
        &ClientMessage::current(ClientRequest::InferSubmit {
            document_handle,
            question: "What does the clause require?".to_owned(),
            execution_intent: ExecutionIntent::local_contract_qa(),
            control: SubmissionControl {
                idempotency_key: IdempotencyKey::new("protocol-submit-1"),
                queue_deadline_unix_ms: None,
                execution_deadline_unix_ms: None,
                max_output_tokens: 256,
            },
        }),
    )
    .expect("write submission");

    let mut events = Vec::new();
    loop {
        let message = read_frame::<ServerMessage>(&mut client)
            .expect("read server frame")
            .expect("server event");
        let terminal = matches!(message.event, ServerEvent::Completion { .. });
        events.push(message.event);
        if terminal {
            break;
        }
    }

    assert!(matches!(
        events.first(),
        Some(ServerEvent::Accepted {
            job_id: 1,
            selection,
            ..
        }) if selection.model.model_id == "mock-contract-base"
            && selection.adapter.is_none()
    ));
    let evidence = events
        .iter()
        .position(|event| matches!(event, ServerEvent::Evidence { .. }))
        .expect("evidence event");
    let token = events
        .iter()
        .position(|event| matches!(event, ServerEvent::Token { .. }))
        .expect("token event");
    assert!(evidence < token);
    assert!(matches!(
        events.last(),
        Some(ServerEvent::Completion {
            state: lawos_protocol::JobState::Completed,
            ..
        })
    ));

    server_thread
        .join()
        .expect("server thread")
        .expect("serve request");
    scheduler.shutdown().expect("shutdown scheduler");
}

#[test]
fn old_submission_shape_receives_an_explicit_version_error() {
    let audit = Arc::new(MemoryAuditLog::default());
    let scheduler = Scheduler::start(Arc::new(MockWorker::default()), audit).expect("scheduler");
    let documents = documents();
    let server_scheduler = scheduler.clone();
    let server_documents = documents.clone();
    let (mut client, server) = UnixStream::pair().expect("Unix stream pair");
    let server_thread =
        thread::spawn(move || handle_client(server, &server_scheduler, &server_documents));

    let old_message = serde_json::json!({
        "protocol_version": 1,
        "request": {
            "type": "infer.submit",
            "document_handle": "doc_old",
            "question": "old client",
            "execution_intent": {
                "capability": "local-contract-reader",
                "workflow": "contract_qa",
                "model": null,
                "adapter": { "mode": "auto" }
            }
        }
    });
    write_frame(&mut client, &old_message).expect("write old submission");

    let response = read_frame::<ServerMessage>(&mut client)
        .expect("read response")
        .expect("server response");
    assert!(matches!(
        response.event,
        ServerEvent::Error { job_id: None, message }
            if message.contains("unsupported protocol version 1")
    ));

    server_thread
        .join()
        .expect("server thread")
        .expect("serve request");
    scheduler.shutdown().expect("shutdown scheduler");
}

#[test]
#[ignore = "requires host Unix-socket bind; run explicitly outside the sandbox"]
fn run_until_streams_a_large_evidence_frame_without_truncation() {
    let audit = Arc::new(MemoryAuditLog::default());
    let scheduler = Scheduler::start(Arc::new(MockWorker::default()), audit).expect("scheduler");
    let documents = documents();
    let receipt = documents
        .compile(
            CHALLENGE_PACKAGE.to_owned(),
            Some("challenge-package".to_owned()),
        )
        .expect("compile package");
    let socket = std::path::PathBuf::from(format!(
        "/tmp/lawos-large-frame-{}.sock",
        std::process::id()
    ));
    let server = DaemonServer::bind(&socket, scheduler, documents).expect("bind server");
    let shutdown = Arc::new(AtomicBool::new(false));
    let server_shutdown = Arc::clone(&shutdown);
    let server_thread = thread::spawn(move || server.run_until(&server_shutdown));

    let mut client = loop {
        match UnixStream::connect(&socket) {
            Ok(client) => break client,
            Err(_) => thread::sleep(Duration::from_millis(5)),
        }
    };
    write_frame(
        &mut client,
        &ClientMessage::current(ClientRequest::InferSubmit {
            document_handle: receipt.handle,
            question: "What are the effective dates of the original Services Agreement, the first Amendment, and the Second Amendment?".to_owned(),
            execution_intent: ExecutionIntent::local_contract_qa(),
            control: SubmissionControl {
                idempotency_key: IdempotencyKey::new("large-evidence-frame"),
                queue_deadline_unix_ms: None,
                execution_deadline_unix_ms: None,
                max_output_tokens: 256,
            },
        }),
    )
    .expect("submit package question");

    let mut evidence_bytes = 0_usize;
    loop {
        let message = read_frame::<ServerMessage>(&mut client)
            .expect("large frame must not truncate")
            .expect("server event");
        if let ServerEvent::Evidence { items, .. } = &message.event {
            evidence_bytes = items
                .iter()
                .map(|item| item.text.len() + item.prompt_text.as_ref().map_or(0, String::len))
                .sum();
        }
        if matches!(message.event, ServerEvent::Completion { .. }) {
            break;
        }
    }
    assert!(
        evidence_bytes > 8_192,
        "fixture did not exercise a large frame"
    );
    shutdown.store(true, Ordering::Release);
    server_thread
        .join()
        .expect("server thread")
        .expect("server shutdown");
}
