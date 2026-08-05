# ADR 0001: Begin as a Modular Monolith

- Status: accepted
- Date: 2026-07-31

## Context

The long-term architecture calls for a Rust daemon, isolated inference workers,
document compilation workers, versioned IPC, and several hardware backends. The
first milestone needs to validate job semantics and failure behavior without
making process management, serialization, or model execution prerequisites for
learning the domain.

## Decision

Begin with one executable and a pure domain library. Represent future process
boundaries through modules and traits. Keep the initial mock worker in process.
Introduce Unix sockets and protobuf when the worker contract has working callers
and process isolation becomes an acceptance requirement.

The pure domain crate may not depend on Tokio, protobuf, SQLite, filesystem APIs,
or inference runtimes.

## Consequences

- Domain behavior can be learned and tested without infrastructure noise.
- Refactoring is cheaper while interfaces are still changing.
- The executable is not yet a realistic crash-isolation test bed.
- Extracting the worker later will require a transport adapter, but not a rewrite
  of domain transitions or application policy.

