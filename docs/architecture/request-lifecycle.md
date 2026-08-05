# Request lifecycle

This is the implementation plan for LawOS's first complete answer workload. It
keeps lifecycle authority in Rust while allowing the inference backend to change
from a deterministic mock to `lawrt-mac` without changing client behavior.

## Runtime path

```text
lawos ask
  compile evidence + canonical prompt IDs
       |
       v
lawosd Unix socket
       |
       v
FIFO macro scheduler ----> append-only audit sink
       |
       v
InferenceWorker
  mock first; lawrt-mac next
       |
       v
evidence event -> token events -> terminal completion
```

`lawos-core` owns only the deterministic state machine. `lawosd` owns IDs,
queueing, cancellation races, worker execution, clocks, audit, and transport.
`lawos-protocol` owns versioned client/daemon messages and framing. Evidence and
canonical prompt IDs cross the socket together; a backend must never rebuild or
retokenize the prompt.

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
made visible. Job creation is also recorded with no prior state. The initial
file sink is append-only JSON Lines and flushes each record.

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

The first wire encoding is length-prefixed JSON. Framing and domain types are
isolated in `lawos-protocol`; replace the encoding with the technical plan's
protobuf contract before the full Phase 1 exit gate, without changing scheduler
or worker APIs.

### 2. Durable control plane — next

- Move job state and audit sequencing to SQLite/WAL.
- Recover terminal jobs and fail or reconcile orphaned `Running` jobs on daemon
  restart.
- Add idempotency keys, bounded queue/backpressure, deadlines, and authorization.
- Add daemon shutdown and worker-crash supervision tests.
- Promote the length-prefixed payload from JSON to protobuf.

### 3. `lawrt-mac` adapter

- Implement the scheduler's worker contract around the existing `MacWorker`.
- Pass the submitted canonical prompt IDs unchanged.
- Stream generated token IDs through the canonical incremental decoder.
- Negotiate model identity, context capacity, cancellation, and capabilities at
  startup.
- Keep model loading outside per-job execution and report load failures as
  explicit capability or worker failures.

### 4. Structured cited answers

- Define a versioned answer schema containing claims, source addresses, source
  spans, and finish reason.
- Stream provisional text while accumulating the structured result.
- Run `lawevidence::verify` before committing a successful answer.
- Complete as `Failed` or `requires_review` when citations cannot be resolved;
  never silently promote unverified prose.

### 5. Measurements

Record timestamps and counters at the component that owns them, then join them
by job ID in the terminal audit record:

| Metric | Owner |
|---|---|
| Retrieval and prompt compilation | CLI/request compiler, submitted as trace metadata |
| Queue wait | lawosd scheduler |
| Model load | worker supervisor |
| Prefill | inference worker |
| Time to first token | lawosd from `Running` to first stable token event |
| Decode speed | worker token count divided by decode wall time |
| Peak/resident memory | worker supervisor/platform telemetry |
| Verification | answer verifier |
| Total latency | client submit to terminal completion, plus retrieval when reported |

Use a monotonic clock for durations and wall time only for durable audit
timestamps. Store raw timestamps/counters as well as derived rates so reports can
be recomputed after metric definitions evolve.
