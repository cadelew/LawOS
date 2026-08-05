# Evolutionary Q4_K kernel coding with OpenEvolve

OpenEvolve 0.3.2 is the preferred outer search engine. It owns MAP-Elites,
islands, parent/inspiration selection, mutation history, artifacts, checkpoints,
and traces. LawOS owns the parts that determine whether a kernel is real:
generated-source validation, compilation, exact-token verification, paired
measurement, conservative scoring, and promotion policy.

```mermaid
flowchart LR
    A[OpenEvolve islands and MAP-Elites] --> B[Codex CLI mutation]
    B --> C[Static Metal boundary]
    C --> D[Compile and exact tokens]
    D --> E[Four-pair smoke]
    E -->|reward >= 0| F[Ten-pair confirmation]
    E -->|reward < 0| A
    F --> A
```

Install the pinned dependency:

```bash
.venv/bin/pip install -r \
  experiments/kernels/q4_k_gemv/requirements-openevolve.txt
```

Verify paths, configuration, seed extraction, and model discovery without an
LLM request or GPU work:

```bash
.venv/bin/python3 experiments/kernels/q4_k_gemv/run_openevolve.py \
  --model artifacts/models/qwen3-8b-q4_k_m.gguf \
  --iterations 20 --plan-only --skip-model-hash
```

Verify the complete OpenEvolve orchestration with a deterministic offline
mutation. This still compiles and benchmarks on Metal:

```bash
caffeinate -i .venv/bin/python3 \
  experiments/kernels/q4_k_gemv/run_openevolve.py \
  --model artifacts/models/qwen3-8b-q4_k_m.gguf \
  --iterations 1 --fixture-generator \
  --output /private/tmp/lawos-openevolve-offline \
  --skip-model-hash
```

## Live Codex campaign and data boundary

The live campaign sends the selected helper source, benchmark metrics, and
failure artifacts to the Codex service. It reuses the authenticated Codex CLI
session and deliberately removes `OPENAI_API_KEY` and `CODEX_API_KEY` from the
child environment to avoid silently switching an otherwise ChatGPT-authenticated
run to API-key billing. It refuses non-ChatGPT authentication unless
`--allow-api-auth` is explicitly supplied. ChatGPT authentication consumes the
account's Codex allowance and remains subject to its rate limits.

After explicitly accepting that source-egress boundary, run:

```bash
caffeinate -i .venv/bin/python3 \
  experiments/kernels/q4_k_gemv/run_openevolve.py \
  --model artifacts/models/qwen3-8b-q4_k_m.gguf \
  --iterations 20 \
  --prompt-tokens 64 --decode-tokens 16 \
  --verification-tokens 8 \
  --skip-model-hash
```

OpenEvolve writes a checkpoint every iteration. Resume from an explicit saved
checkpoint:

```bash
caffeinate -i .venv/bin/python3 \
  experiments/kernels/q4_k_gemv/run_openevolve.py \
  --model artifacts/models/qwen3-8b-q4_k_m.gguf \
  --iterations 20 \
  --checkpoint artifacts/benchmarks/q4-k-gemv/openevolve/checkpoints/checkpoint_10 \
  --skip-model-hash
```

Primary artifacts are under
`artifacts/benchmarks/q4-k-gemv/openevolve/`: the OpenEvolve database,
checkpoints, prompt logs, evolution trace, `best.metal`, and `best.json`.
Hash-keyed evaluator results are cached under its `cache/` directory. Only
completed exact-token benchmark results are cached; environmental Metal/build
failures are retried.

Run confirmation-quality campaigns while the Mac is otherwise idle. Browser or
editor use is fine for exploratory smoke trials, but concurrent AI coding tools
and foreground work can inflate drift and make the conservative reward sharply
negative.

## Reference controller

`evolve.py` is an open-ended, budgeted program-search loop. Unlike the fixed
architecture graph, a code model proposes a new Metal helper in every episode.
The model is only a mutation/crossover operator; it cannot edit the repository,
evaluator, benchmark, reward, or promotion policy.

```mermaid
flowchart LR
    A[Elite and diverse parents] --> B[Read-only code generator]
    B --> C[Structured Metal helper]
    C --> D[Static boundary and source hash]
    D --> E[Compile]
    E --> F[Exact-token verification]
    F --> G[Paired AB/BA smoke]
    G --> H[Fitness plus novelty]
    H --> A
    G --> I[Positive survivors]
    I --> J[Ten-pair confirmation]
    J --> K[Manual promotion evidence]
```

## Fitness and selection

The archive keeps every valid unique implementation and its lineage. The active
population is the highest-ranked set under:

```text
fitness = conservative benchmark reward + 0.25 * source novelty
```

The primary parent comes from that elite population. A secondary parent is the
most source-diverse remaining elite, allowing optional crossover. Comments and
whitespace are removed before hashing, so cosmetic rewrites are duplicates.
Source novelty is five-token-shingle Jaccard distance from the archive.

The performance reward is unchanged: exact mismatch is `-1000`, compile/runtime
failure is `-100`, and correct candidates use the bootstrap lower bound, both
AB/BA order strata, drift penalty, and representation penalty. Only nonnegative
smoke candidates enter confirmation. Promotion still requires the paired 3%
gate, a 3% bootstrap lower bound, no more than 5% drift, and later human/Xcode
review.

## Generated-code boundary

Codex runs with `--sandbox read-only`, `--ephemeral`, a JSON output schema, and
no permission to edit files. The controller accepts only one hash-bound helper
inside `artifacts/build/q4-k-gemv/evolution`. It rejects changed signatures, host
entry points, preprocessor directives, external symbols, assembly, atomics,
barriers, unbounded control flow, changed output addressing, changed output
bounds, path escapes, oversized source, duplicate semantic hashes, and source
hash mismatches before compilation.

Generated code can still fail compilation, correctness, Metal execution, or
performance. That is expected and is recorded as evolutionary evidence. No
generated candidate is merged automatically.

## Reference controller: external Codex mode

This mode sends the selected parent Metal helper and structured benchmark/profile
context to the Codex service. It reuses the local `codex login` session; a
separate API key is not required when the CLI is already logged in with ChatGPT.
Account usage limits still apply.

Start with a maximum of 20 proposed children, a four-member elite population,
and a twelve-episode plateau stop:

```bash
caffeinate -i python3 experiments/kernels/q4_k_gemv/evolve.py \
  --model artifacts/models/qwen3-8b-q4_k_m.gguf \
  --generations 5 --children-per-generation 4 --population-size 4 \
  --confirm-top 1 --plateau-episodes 12 --minimum-improvement 0.25 \
  --prompt-tokens 64 --decode-tokens 16 \
  --smoke-warmups 1 --smoke-pairs 4 \
  --confirm-warmups 2 --confirm-pairs 10 \
  --skip-model-hash
```

Rerun the identical command after interruption. The SQLite database resumes
completed generations, retries abandoned generation/evaluation records, and
evaluates any child that was generated immediately before interruption.

## Reference controller: fully local generation

To avoid source egress, configure Ollama or LM Studio with a code-capable local
model, then add the appropriate Codex model ID:

```bash
caffeinate -i python3 experiments/kernels/q4_k_gemv/evolve.py \
  --model artifacts/models/qwen3-8b-q4_k_m.gguf \
  --oss --local-provider ollama --codex-model YOUR_LOCAL_CODE_MODEL \
  --generations 5 --children-per-generation 4 --population-size 4 \
  --confirm-top 1 --plateau-episodes 12 \
  --skip-model-hash
```

The local code model is separate from the Qwen GGUF being benchmarked. The
benchmark model is not expected to generate Metal code.

## Artifacts and stopping

- Database: `artifacts/benchmarks/q4-k-gemv/evolution.sqlite3`
- Lineage: `artifacts/benchmarks/q4-k-gemv/evolution-lineage.md`
- Candidates: `artifacts/build/q4-k-gemv/evolution/candidates/`
- Prompts, contexts, proposals, and logs:
  `artifacts/build/q4-k-gemv/evolution/attempts/`

The loop stops at the first promotion candidate, the generation budget, or the
configured number of episodes without a material fitness improvement. “Optimal”
therefore means best found under the declared hardware, workload, generator, and
budget—not proof that every possible Metal program was tested.

RAG is unnecessary. Every generation receives the exact parent source, profiler
evidence, fixed-search failures, and recent evolutionary history in a structured
context file.
