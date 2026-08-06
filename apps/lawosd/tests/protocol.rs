//! Unix-stream integration tests for daemon submission and event framing.

use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use lawos_protocol::{
    ClientMessage, ClientMetrics, ClientRequest, EvidenceContext, EvidenceItem, ExecutionIntent,
    ServerEvent, ServerMessage, read_frame, write_frame,
};
use lawosd::audit::MemoryAuditLog;
use lawosd::scheduler::{MockWorker, MockWorkerConfig, Scheduler};
use lawosd::server::handle_client;

#[test]
fn submit_over_a_unix_stream_returns_one_ordered_terminal_stream() {
    let audit = Arc::new(MemoryAuditLog::default());
    let worker = Arc::new(MockWorker::new(MockWorkerConfig {
        token_delay: Duration::ZERO,
        ..MockWorkerConfig::default()
    }));
    let scheduler = Scheduler::start(worker, audit).expect("start scheduler");
    let server_scheduler = scheduler.clone();
    let (mut client, server) = UnixStream::pair().expect("Unix stream pair");
    let server_thread = thread::spawn(move || handle_client(server, &server_scheduler));

    write_frame(
        &mut client,
        &ClientMessage::current(ClientRequest::Submit {
            question: "What does the clause require?".to_owned(),
            prompt_ids: vec![100, 200, 300],
            evidence: vec![EvidenceItem {
                address: "§ 4".to_owned(),
                heading: Some("Consent".to_owned()),
                raw_start: 10,
                raw_end: 30,
                text: "Prior consent is required.".to_owned(),
                prompt_text: None,
            }],
            evidence_context: EvidenceContext::default(),
            client_metrics: Box::new(ClientMetrics::default()),
            intent: ExecutionIntent::local_contract_qa(),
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
            selection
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
    let server_scheduler = scheduler.clone();
    let (mut client, server) = UnixStream::pair().expect("Unix stream pair");
    let server_thread = thread::spawn(move || handle_client(server, &server_scheduler));

    let old_message = serde_json::json!({
        "protocol_version": 1,
        "request": {
            "type": "submit",
            "question": "old client",
            "prompt_ids": [1, 2],
            "evidence": []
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
