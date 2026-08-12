# Request lifecycle

This is the implementation plan for LawOS's first complete answer workload. It
keeps lifecycle authority in Rust while allowing the inference backend to change
from a deterministic mock to `lawrt-mac` without changing client behavior.

## Runtime path

```text
lawos ask
  document.compile(source) -> DocumentHandle
       |
       v
lawosd Unix socket
       |
       v
daemon document service
  parse -> index -> retrieve -> compile -> tokenize
       |
       v
bounded macro scheduler --> SQLite/WAL audit + idempotency claim
       |
       v
supervised worker process
  mock or lawrt-mac
       |
       v
evidence event -> provisional token events -> schema + citation verifier
                                           |
                                           v
                              audited terminal completion
```

`lawos-core` owns only the deterministic state machine. `lawosd` owns document
handles, parsing, retrieval, prompt compilation, tokenization, job IDs, queueing,
cancellation races, worker execution, clocks, audit, and transport.
`lawos-protocol` owns versioned client/daemon messages and framing. Only the
daemon-produced evidence and canonical IDs cross the worker boundary; neither
can be supplied through `infer.submit`.

## State machine

| Current | Event | Next |
|---|---|---|
| Created | Queue | Queued |
| Queued | Start | Running |
| Queued | Cancel | Cancelled |
| Running | Complete | Completed |
| Running | Cancel | Cancelled |
| Running | Fail | Failed |

`Completed`, `Cancelled`, and `Failed` are terminal. All other combinations are
rejected without mutation. Cancellation and completion acquire the same
scheduler state lock, so exactly one wins their race and exactly one terminal
completion is emitted.

Every accepted transition is written to the audit sink before the new state is
made visible. Job creation is also recorded with no prior state. The daemon's
authoritative sink is a SQLite/WAL journal that commits each job-state update and
its audit event in one transaction.

## Delivery sequence

### 1. Mock lifecycle — complete

- Pure job state machine and invalid-transition tests.
- Daemon-assigned IDs and a single-worker FIFO macro scheduler.
- Evidence-before-token event ordering.
- Queued and running cancellation.
- Clean worker-failure terminal state.
- Versioned, length-prefixed local protocol over a Unix socket.
- Append-only transition audit.
- CLI submission plus a separate `lawos cancel` operation.

The current wire encoding is length-prefixed JSON. Framing and domain types are
isolated in `lawos-protocol`; replace the encoding with the technical plan's
protobuf contract before the full Phase 1 exit gate, without changing scheduler
or worker APIs.

### 2. Durable control plane — in progress

- [x] Move job state and audit sequencing to SQLite/WAL.
- [x] Continue job IDs and audit sequences across daemon generations.
- [x] Replay queued jobs from the exact authorized request after restart.
- [x] Fail orphaned `Running` jobs explicitly during restart reconciliation.
- [x] Make idempotency keys and request admission durable and atomic with creation.
- [x] Add bounded queue/token/memory admission and explicit overload rejection.
- [x] Add queued/running deadlines and immutable authorization snapshots/expiry.
- [x] Add graceful signal-driven daemon shutdown and drain active streams.
- [x] Execute inference in a negotiated, supervised process with crash/hang tests.
- [ ] Promote the length-prefixed payload from JSON to protobuf.

### 3. `lawrt-mac` adapter — in progress

- [x] Implement the scheduler's worker contract around the existing `MacWorker`.
- [x] Pass the submitted canonical prompt IDs unchanged.
- [x] Stream generated token bytes safely across UTF-8 token boundaries and
  verify the final text with the canonical tokenizer.
- [x] Keep model loading outside per-job execution and expose backend selection
  explicitly at daemon startup.
- [x] Negotiate model identity, context capacity, tokenizer ABI, cancellation,
  adapters, and telemetry at startup.
- [x] Persist model-load failures as explicit worker capability status instead of
  failing daemon startup.
- [x] Capture synchronized prefill, TTFT, decode, token counts, model-load time,
  and process resident-memory telemetry on real requests.

### 4. Structured cited answers — initial path complete

- [x] Require the existing strict JSON answer schema in the online prompt.
- [x] Stream provisional text while accumulating the exact generated result.
- [x] Verify every citation against the exact ordered evidence event, including
  the escaped evidence representation the model actually saw.
- [x] Reject empty quotes, unknown addresses, duplicate ambiguous addresses,
  changed quotations, unknown JSON fields, and token-limit truncation.
- [x] License `not_present` only under exhaustive, review-free coverage; retain
  `insufficient_evidence` as a successful structured outcome.
- [x] Carry the verified answer, per-citation verdicts, and finish reason in the
  versioned protocol and persist generation text, parsing, verdicts, and
  rejection in the SQLite terminal transition. Structured results arrived in
  v3; v4 added terminal metrics and v5 adds document handles and source locators.
- [x] Add source-span identifiers to citation results so clients can navigate
  directly to the supporting raw document range.
- [x] Move prompt compilation into the daemon trust boundary so evidence,
  rendered prompt bytes, and canonical IDs cannot be supplied inconsistently by
  a custom local client.

### 5. Measurements — baseline complete

Record timestamps and counters at the component that owns them, then join them
by job ID in the terminal audit record:

| Metric | Owner |
|---|---|
| Retrieval and prompt compilation | lawosd document service |
| Queue wait | lawosd scheduler |
| Model load | worker supervisor |
| Prefill | inference worker |
| Time to first token | lawosd from `Running` to first stable token event |
| Decode speed | worker token count divided by decode wall time |
| Peak/resident memory | worker supervisor/platform telemetry |
| Verification | answer verifier |
| Total latency | daemon acceptance to terminal completion, plus pre-submit work when reported |

Protocol v7 carries concise answer text for objective quality scoring in addition
to the v6 integer microsecond durations and raw token/memory counters;
derived decode speed is computed by clients. Optional fields distinguish an
unavailable measurement from zero work. Queued and running cancellations persist
the measurements known at the winning terminal transition, while fields owned by
the still-returning worker remain absent. Recovered jobs omit process-local queue
and total durations rather than combining clocks from separate daemon generations.

All terminal metrics are stored atomically with their transition in the
SQLite/WAL journal. Durations use monotonic clocks; wall time is used only for
durable audit timestamps. The Metal path explicitly synchronizes requested
logits at prefill and final-decode boundaries so GPU command submission latency
is not mistaken for completed inference work.
