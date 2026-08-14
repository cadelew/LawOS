# LawOS

LawOS is a local execution and evidence system for narrow legal workflows. The
repository is beginning with the control-plane fundamentals: explicit job
lifecycles, authorization boundaries, scheduling, worker supervision, and
auditable state transitions.

## Current milestone

The request lifecycle now closes the daemon trust boundary. `lawos ask` uploads
source text to `document.compile`, receives an immutable `DocumentHandle`, and
submits only that handle, a question, and execution intent to `infer.submit`.
`lawosd` owns parsing, retrieval, evidence selection, prompt rendering,
tokenization, queueing, citation verification, and durable job state. A custom
client can no longer pair one evidence package with another prompt's token IDs.
Supported citations carry stable document, node, and span identities plus raw
source byte bounds; the locator schema also reserves PDF page rectangles.
`document.mount` is disabled unless `lawosd` is started with one or more
explicit `--document-root` allowlists.

The current measurement does **not** yet clear the phase gate: against a
budget-matched fixed-chunk baseline over 526 CUAD questions, complete-evidence
recall is 0.691 against 0.667 at 8% more prefill. Per-category results and the
reasoning are in [the learning log](docs/learning-log.md).

## Workspace organization

```text
apps/
  lawos-bench/        Frozen end-to-end target-model tournament
  lawos-cli/          Ask one question, or measure retrieval against CUAD
  lawosd/             Daemon binary and dependency-composition root
crates/
  lawos-core/         Pure domain types, invariants, and state transitions
  lawos-protocol/     Versioned local client/daemon messages and framing
  lawtoken/           Canonical tokenizer execution and the prompt ABI
  lawprompt/          Prompt rendering and control-token isolation
  lawrt-mac/          llama.cpp inference worker on Apple Metal
  lawdoc/             Contract structure recovery, document IR, legal graph
  lawsearch/          Legal analyzer, BM25, positional phrase search
  lawevidence/        Query routing, graph expansion, evidence packages
  laweval/            Labelled-corpus measurement and baselines
  scratch/            Throwaway exploration; nothing here is promoted code
lawtrain/             Offline supervised fine-tuning; never on the serving path
docs/
  architecture/       Current architectural boundaries and conventions
  decisions/          Immutable architecture decision records (ADRs)
  learning-log.md     What was tried, what broke, what was learned
```

Only create a new crate when it establishes a real compilation or dependency
boundary. Proposed future areas should not become crates until their interfaces
are exercised by working code.

## Development commands

```sh
cargo build --workspace
cargo test --workspace --no-fail-fast
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
```

`--no-fail-fast` matters: cargo stops after the first failing test *binary*, so a
red integration test silently prevents every later suite from running at all.

## Trying it

`ask` and `eval` need the pinned tokenizer (`scripts/fetch-tokenizer.sh`). Start
the daemon before `ask`; `eval` also needs CUAD labels, which are derived rather
than vendored:

```sh
./.venv/bin/python scripts/prep-cuad.py --limit 60

cargo run -p lawosd -- --state-db /tmp/lawos-state.sqlite3

# Opt into the evaluated BGE-base-Q dense-only path. The first compile builds a
# content-addressed vector sidecar; later daemon restarts validate and mount it.
cargo run --release -p lawosd -- \
  --state-db /tmp/lawos-state.sqlite3 \
  --semantic-retrieval

cargo run -p lawos-cli -- ask \
  --doc artifacts/corpus/extracted/armstrong-ip.txt \
  --question "May Arizona assign the Assigned Copyrights without consent?"

# From another terminal while a job is queued or running:
cargo run -p lawos-cli -- cancel --job 1

cargo run --release -p lawos-cli -- eval --limit 40

# Add the default local BGE-small one-vector and BM25+dense hybrid baselines.
# The first run downloads the ONNX model into artifacts/models/embeddings.
cargo run --release -p lawos-cli -- eval --limit 40 --semantic

# Compare another pinned one-vector encoder on the identical evaluation path.
# Choices: bge-small, bge-base-q, gte-base-q, and mxbai-large-q.
cargo run --release -p lawos-cli -- eval --limit 40 \
  --semantic --semantic-model bge-base-q

# Run the frozen 3x3 lexical-weight x consensus-bonus fusion grid. This implies
# --semantic and keeps lexical-only, dense-only, and legacy hybrid controls.
cargo run --release -p lawos-cli -- eval --limit 20 \
  --semantic-model bge-base-q --fusion-sweep

# Add the native BGE-M3 ColBERT-style MaxSim arms. This implies --semantic so
# the cheaper one-vector control is always present in the same run.
cargo run --release -p lawos-cli -- eval --limit 40 --colbert
```

The mock remains the default. To exercise the same lifecycle with the small
real-model test artifact, fetch it with `scripts/fetch-model.sh` and mount it
explicitly:

```sh
cargo run -p lawosd -- \
  --backend lawrt-mac \
  --registry config/lawos-runtime.qwen3-0.6b-q8_0.json \
  --model artifacts/models/qwen3-0.6b.gguf \
  --tokenizer artifacts/tokenizer/qwen3-8b/tokenizer.json \
  --model-handle model/qwen3-0.6b-q8_0@9465e63a22ad \
  --state-db /tmp/lawos-real-state.sqlite3
```

`lawos ask` uses the same handle-based request path for either backend: registry
policy selects the mounted model, the daemon emits its compiled evidence before provisional model
tokens, then parses the strict structured-answer JSON and verifies every
citation before committing `Completed`. Malformed output, unsupported citations,
unsafe absence claims, and token-limit truncation terminate as audited failures;
`insufficient_evidence` is a valid completed answer.

`lawosd --semantic-retrieval` mounts the exact benchmarked BGE-base-Q snapshot
and uses dense-only ranking through the existing evidence router. Direct section
and definition queries remain deterministic, while exhaustive plans retain their
coverage rules. Dense vectors are stored under `artifacts/indexes/dense` by
default in a checksummed `.lawdense` sidecar bound to the source-derived document
ID, parsed document revision, complete encoder identity, dimensions, and ordered
node IDs. A missing or invalid derived artifact is rebuilt atomically; a valid
artifact avoids document re-encoding after restart. The model and index cache
paths can be overridden with `--semantic-model-cache` and `--dense-index-cache`.

`eval` also prints the measured prefill distribution and the operating points to
pass to the runtime profiler's `--prompt-lengths`. Its defaults are round numbers
that step over the range the pipeline actually produces, and a kernel gated on a
shape the product never emits is gated on nothing. With `--semantic`, it reports
the dense-only and BM25+dense RRF paths separately, including per-query time to
first evidence, dense-index build time, and uncompressed vector bytes.
`--semantic-model` selects a pinned FastEmbed encoder without changing the rest
of the evaluation path. The models are local ONNX at query time; after each
initial artifact download they reuse the project cache. `--colbert` additionally
reports exact token-level MaxSim and its BM25 RRF hybrid, including contextual
token-vector count and index footprint. It is an experimental comparison arm,
not the daemon's production retriever. `--fusion-sweep` runs the predeclared
lexical weights `{0.25, 0.5, 1.0}` crossed with consensus bonuses
`{0, 0.005, 0.01}` at semantic weight `1.0`, then prints the complete category
report for the highest-recall arm.

## Target-model tournament

`lawos-bench` validates and executes the pinned 4B/8B × Q4_K_M/Q5_K_M/Q6_K ×
4K/8K/16K tournament through the production daemon path. It separates cold
loads, warm quality runs, and sustained thermal runs; preserves every failure in
the denominator; and writes exact artifact hashes, hardware metadata, raw runs,
quality slices, runtime distributions, and clustered bootstrap intervals.

Start with [the tournament guide](benchmarks/tournament/README.md). The quality
suite is not considered frozen until its source spans and exact number/negation
assertions have been independently annotated under
[the annotation protocol](benchmarks/evals/ANNOTATION.md).

## Training

`export-sft` runs the pipeline over the labelled corpus and writes supervised
targets, in Rust, so the training prompt is byte-identical to the served one:

```sh
cargo run --release -p lawos-cli -- export-sft --limit 1000
```

Every citation it writes is checked by the production verifier first, so the set
cannot teach the model to cite a section it was not shown. See
[lawtrain](lawtrain/README.md) for the recipe and for why supervised fine-tuning
comes before domain-adaptive pretraining.

See [the workspace architecture](docs/architecture/workspace.md) before adding
a crate or introducing an infrastructure dependency. The staged lifecycle,
`lawrt-mac`, structured-answer, and metrics plan is in
[request lifecycle](docs/architecture/request-lifecycle.md).
