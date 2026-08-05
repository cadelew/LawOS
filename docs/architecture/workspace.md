# Workspace Architecture

LawOS starts as a modular monolith. Runtime boundaries are expressed in Rust
modules and traits before they become operating-system process boundaries. This
keeps the first implementation easy to test while preserving a path to isolated
workers and language-neutral IPC.

## Dependency direction

Dependencies point inward:

```text
external systems
      |
apps and workers       composition, process lifecycle, transport
      |
application services   use cases, ports, scheduling orchestration
      |
lawos-core             domain vocabulary, invariants, transitions
```

`lawos-core` must never depend on an application, worker, database, transport,
UI, async runtime, or inference backend. Infrastructure types are translated at
the boundary instead of leaking into the domain model.

## Current boundaries

### `crates/lawos-core`

Owns stable business meaning:

- typed identifiers;
- job lifecycle and cancellation state;
- legal state transitions and terminal outcomes;
- domain errors and invariants.

Core logic should be synchronous and deterministic. Prefer pure transition
functions and exhaustive enums. Unit tests live beside the behavior they prove.

### `apps/lawosd`

Acts as the composition root for the control plane. It will eventually assemble
authorization, scheduling, repositories, audit sinks, worker gateways, clocks,
telemetry, and transport adapters. It may depend on infrastructure libraries;
domain code may not depend on it.

The first mock worker can live inside this application while the worker contract
is being discovered. Extract it into its own process only when crash isolation or
protocol testing becomes part of the milestone.

### `crates/lawos-protocol`

Owns versioned messages and framing shared by the CLI and daemon. The first
exercised contract uses length-prefixed JSON; the crate isolates that encoding
so protobuf can replace it without pulling transport concerns into
`lawos-core` or changing scheduler behavior.

## Growth rules

Add a crate when at least one of these is true:

1. It requires a dependency that should not spread across the workspace.
2. It must compile for a different platform or language boundary.
3. It represents an independently testable protocol or artifact format.
4. It becomes a separately deployed process.
5. Its build time or ownership justifies an explicit compilation boundary.

Do not add a crate solely to hold a few related files. Start with a module, then
extract it after the boundary is supported by real call sites.

Likely future top-level areas are:

- `apps/lawos-cli` for the command-line client;
- `crates/lawos-storage` for SQLite and artifact persistence;
- `workers/lawrt-mock` and `workers/lawrt-mac` for isolated runtimes;
- `crates/lawdoc-*` for document IR, compilation, and retrieval once those
  interfaces are proven.

These paths are guidance, not commitments.

## Test placement

- Pure invariants: unit tests beside their domain module.
- Cross-module use cases: integration tests in the owning crate's `tests/`.
- Process and protocol behavior: workspace-level tests once multiple binaries
  exist.
- Large legal documents and binary fixtures: dedicated versioned fixture
  directories, never inline in source files.

## Naming

- Rust package names use the `lawos-` prefix.
- Process binaries use operational names such as `lawosd` and `lawrt-mock`.
- Avoid generic crates named `common`, `utils`, or `shared`; place behavior with
  the domain that owns it.
