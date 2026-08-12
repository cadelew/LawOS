# LawOS target-model tournament

`lawos-bench` runs candidates through the real `lawosd` document, retrieval,
prompt, supervised-worker, structured-output, and citation-verification path.
It writes an append-only `runs.jsonl`, a non-secret hardware manifest, exact
manifest/suite digests, daemon logs, and a summary with clustered bootstrap
intervals.

## Prepare the evaluation suite

Create a deterministic draft from the already verified CUAD offsets:

```sh
./scripts/build-eval-suite.py \
  --out artifacts/evals/lawos-quality-v1.draft.json

./scripts/add-eval-challenges.py \
  --suite artifacts/evals/lawos-quality-v1.draft.json \
  --out artifacts/evals/lawos-quality-v1.draft.json \
  --key-out artifacts/evals/lawos-quality-v1.provisional-key.json
```

Then annotate and adjudicate it under
[`benchmarks/evals/ANNOTATION.md`](../evals/ANNOTATION.md). The draft deliberately
declares zero annotators and no assertions, so a full validation cannot mistake
unreviewed CUAD spans for a finished legal-quality benchmark. The challenge step
adds an original-agreement/two-amendment package, real OCR defects, and
raw-offset late-evidence tags. It also removes component cases that would leak
the package into another split. Keep the provisional key away from both
independent annotators; it is only an adjudication aid.

### Silver path without external annotators

For engineering down-selection, build an explicitly provisional silver suite:

```sh
./scripts/build-silver-eval-suite.py \
  --draft artifacts/evals/lawos-quality-v1.draft.json \
  --challenge-key artifacts/evals/lawos-quality-v1.provisional-key.json \
  --out artifacts/evals/lawos-quality-silver-v1.json \
  --review-out artifacts/evals/silver-owner-review-v1.json
```

Silver keeps CUAD's lawyer-labelled status and spans, adds deterministic
machine assertions, and never claims independent adjudication. Its manifest
uses `evaluation_tier: silver`; changing that field to `gold` restores the
two-annotator gate. Review the 48-case non-test owner packet under
[`benchmarks/evals/SILVER.md`](../evals/SILVER.md), but do not inspect held-out
test labels or outputs while tuning.

Freeze and validate the complete silver matrix with:

```sh
cargo build --release -p lawosd -p lawos-bench

./scripts/freeze-tournament-manifest.py \
  --template benchmarks/tournament/qwen3-4b-8b.template.json \
  --suite artifacts/evals/lawos-quality-silver-v1.json \
  --evaluation-tier silver \
  --out artifacts/benchmarks/tournament/silver-manifest.json

target/release/lawos-bench validate \
  --manifest artifacts/benchmarks/tournament/silver-manifest.json
```

Create two independently ordered, label-free annotation packets:

```sh
./scripts/eval-annotation-workflow.py prepare \
  --suite artifacts/evals/lawos-quality-v1.draft.json \
  --out-dir artifacts/evals/annotation-v1
```

Annotators can validate an in-progress packet without requiring every case to be
finished, and can turn an exact source quote into checked UTF-8 byte offsets:

```sh
./scripts/eval-annotation-workflow.py check \
  --packet artifacts/evals/annotation-v1/annotator-a.json

./scripts/eval-annotation-workflow.py locate \
  --packet artifacts/evals/annotation-v1/annotator-a.json \
  --case-id CASE_ID \
  --quote "verbatim source text"
```

Do not give annotators the draft suite just to run this check: it retains the
source dataset's provisional labels. The adjudication coordinator can add
`--suite artifacts/evals/lawos-quality-v1.draft.json` for the stricter hidden
lineage check after receiving a completed packet.

After two legally literate annotators complete their packets, create the manual
adjudication packet and then freeze the resolved suite:

```sh
./scripts/eval-annotation-workflow.py adjudicate \
  --suite artifacts/evals/lawos-quality-v1.draft.json \
  --annotation-a artifacts/evals/annotation-v1/annotator-a.json \
  --annotation-b artifacts/evals/annotation-v1/annotator-b.json \
  --out artifacts/evals/annotation-v1/adjudication.json

./scripts/eval-annotation-workflow.py finalize \
  --suite artifacts/evals/lawos-quality-v1.draft.json \
  --adjudication artifacts/evals/annotation-v1/adjudication.json \
  --out artifacts/evals/lawos-quality-v1.json \
  --suite-id lawos-quality-v1 \
  --adjudicator "reviewer-id"
```

The workflow verifies source hashes, completeness, status/span/assertion shape,
number and negation assertion coverage, packet lineage, and recorded resolution
notes. The final `lawos-bench validate` command applies the stricter tournament
gates.

## Acquire candidates

The official feasibility matrix is 4B and 8B at Q4_K_M, Q5_K_M, and Q6_K:

```sh
./scripts/fetch-tournament-models.sh
```

This downloads about 21 GiB. Individual keys can be supplied for staged
downloads, for example `4b-q4_k_m 8b-q4_k_m`. These official conversions establish
the model-size/quantization feasibility baseline. A later legal-imatrix round
must quantize every challenged level from the same canonical weights with the
same frozen calibration corpus; it must not compare one custom Q4 against an
unrelated upstream Q5.

## Build and freeze

```sh
cargo build --release -p lawosd -p lawos-bench

./scripts/freeze-tournament-manifest.py \
  --template benchmarks/tournament/qwen3-4b-8b.template.json \
  --evaluation-tier gold \
  --out artifacts/benchmarks/tournament/manifest.json

target/release/lawos-bench validate \
  --manifest artifacts/benchmarks/tournament/manifest.json
```

The freezer hashes the exact benchmark and daemon binaries, tokenizer, suite,
and model files. The runner verifies its own executable against the manifest;
changing code or rebuilding therefore requires a deliberate new manifest.

Before human adjudication is complete, freeze a deliberately reduced manifest
against the draft suite to exercise the real pipeline without treating its
scores as product evidence:

```sh
./scripts/freeze-tournament-manifest.py \
  --template benchmarks/tournament/qwen3-4b-8b.template.json \
  --suite artifacts/evals/lawos-quality-v1.draft.json \
  --candidate qwen3-4b-q4-k-m \
  --context 4096 \
  --smoke-profile \
  --out artifacts/benchmarks/tournament/smoke-manifest.json

target/release/lawos-bench validate \
  --manifest artifacts/benchmarks/tournament/smoke-manifest.json \
  --smoke
```

## Execute

Use development for a one-case harness check and validation for tuning:

```sh
target/release/lawos-bench run \
  --manifest artifacts/benchmarks/tournament/manifest.json \
  --split development \
  --smoke \
  --output artifacts/benchmarks/tournament/smoke-001

target/release/lawos-bench run \
  --manifest artifacts/benchmarks/tournament/manifest.json \
  --split validation \
  --output artifacts/benchmarks/tournament/validation-001
```

After committing the manifest and selection rule, unlock the held-out run once:

```sh
target/release/lawos-bench run \
  --manifest artifacts/benchmarks/tournament/manifest.json \
  --split test \
  --allow-test \
  --output artifacts/benchmarks/tournament/test-001
```

Output directories must be new. Rejected and truncated requests remain scored
as failures. Cold phases restart `lawosd`; quality and sustained-thermal phases
reuse the loaded worker. Each matrix cell receives the same deterministic case
order. The evidence budget scales with the context cell (3,600 at 4K, 7,200 at
8K, and 14,400 at 16K), while always reserving the frozen 384-token answer
budget. This makes the context comparison a real evidence-prefill workload, not
just a larger unused KV cache. Greedy decoding makes a second quality repetition
identical, so the frozen template uses one repetition and derives uncertainty by
bootstrapping cases rather than wasting inference on duplicate outputs.

For official performance and thermal runs, use AC power with Low Power Mode off,
close resource-heavy applications, begin each cell from a comparable cool idle
state, and record ambient temperature. Process-cold model loading is reported
separately from the operating system's filesystem cache state.

## Context diagnostic after a screening failure

When 8K produces coverage failures, compare exactly two screened candidates at
one larger context before spending time on the full matrix. This remains a
validation-only diagnostic, not a baseline freeze:

```sh
./scripts/freeze-tournament-manifest.py \
  --template benchmarks/tournament/qwen3-4b-8b.template.json \
  --suite artifacts/evals/lawos-quality-silver-v1.json \
  --evaluation-tier silver \
  --candidate qwen3-4b-q5-k-m \
  --candidate qwen3-4b-q6-k \
  --context 16384 \
  --context-diagnostic-profile \
  --out artifacts/benchmarks/tournament/silver-16k-diagnostic-manifest.json

target/release/lawos-bench run \
  --manifest artifacts/benchmarks/tournament/silver-16k-diagnostic-manifest.json \
  --split validation \
  --output artifacts/benchmarks/tournament/silver-16k-diagnostic-001
```

After a prompt, output-schema, or citation-path change, isolate the higher
precision control while retaining the exact frozen 16-case selection:

```sh
target/release/lawos-bench run \
  --manifest artifacts/benchmarks/tournament/silver-16k-diagnostic-manifest.json \
  --split validation \
  --candidate-id qwen3-4b-q6-k \
  --output artifacts/benchmarks/tournament/q6-16k-recovery-001
```

The bundle's `integrity.json` records the candidate filter so a recovery run
cannot be mistaken for the complete two-candidate context diagnostic.

Prompt revision `lawos-structured-answer-v5-hardened` repeats the trusted
coverage/status and exact-citation reminder after the evidence frames. This is
intentional for long contexts: the question remains last, but the small model
does not have to recover its output policy from the beginning of a 16K prompt.
The online parser may discard citations attached to a refusal because that
repair can only remove claims; evidence verification still decides whether
every citation on an answered result is actually supported.
