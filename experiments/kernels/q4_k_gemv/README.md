# Q4_K batch-one GEMV autotuning

This experiment tunes the exact llama.cpp Metal path used by `lawrt-mac`.
It does not claim that a standalone toy GEMV transfers to the application.

An Xcode capture of Qwen3-8B Q4_K_M batch-one decode selected this target:

| Metal shader | Main-encoder shader cost |
| --- | ---: |
| `kernel_mul_mv_q4_K_f32` | 71.67% |
| `kernel_mul_mv_q6_K_f32` | 19.42% |
| `kernel_flash_attn_ext_vec_f16_dk128_dv128` | 2.19% |
| `kernel_rms_norm_mul_f32_4` | 0.71% |

The first search changes llama.cpp's `N_R0_Q4_K` (output rows per SIMD group)
and `N_SG_Q4_K` (SIMD groups per threadgroup). The arithmetic and Q4_K layout
stay identical. This isolates occupancy, register pressure, and grid shape
before attempting a more invasive dequantization rewrite.

The runner copies the Cargo-locked `llama-cpp-sys-2` source into ignored
`artifacts/build/`, applies one compile-time variant at a time, and supplies the
copy through Cargo's patch mechanism in a generated standalone workspace. It
never edits the Cargo registry, project lockfile, or workspace manifest. Each
resulting executable is saved with its variant name.

For decisions, paired mode embeds both Metal entry points in one library and
switches them through a process-local atomic between fully synchronized profile
passes. The model is loaded once. Even pairs run baseline then candidate; odd
pairs reverse the order. Reports contain raw pair deltas, separate medians for
both order strata, drift across the run, and the correctness fingerprint.

## Run

```bash
python3 experiments/kernels/q4_k_gemv/autotune.py \
  --model artifacts/models/qwen3-8b-q4_k_m.gguf
```

Defaults use a 64-token prompt, one warmup, five measured rounds, and 32 forced
decode tokens. The short prompt makes the search practical; rerun the winning
candidate and baseline at the LawOS 2K, 8K, and 16K context buckets before
promotion.

Every build also runs eight-token greedy generation from a fixed, nondegenerate
legal-text prompt. A candidate is eligible only if its generated token IDs
exactly match the pinned `(2, 2)` baseline.
Timing output and a sweep summary are written below
`artifacts/benchmarks/q4-k-gemv/`.

Use paired mode for any speedup claim:

```bash
python3 experiments/kernels/q4_k_gemv/autotune.py \
  --model artifacts/models/qwen3-8b-q4_k_m.gguf \
  --paired-candidate q4_contiguous_aligned \
  --prompt-tokens 64 --decode-tokens 64 \
  --warmups 3 --pairs 10 \
  --run-name aligned-confirm
```

In paired mode, `--warmups` counts excluded AB/BA pairs and `--pairs` counts
measured pairs. `--rounds` remains the per-process setting for the legacy sweep.

## Resumable optimizer loop

`optimize.py` wraps paired mode in a constrained contextual-bandit loop. It
fingerprints candidate semantics, imports existing `paired-*.json` reports as
prior observations, and records every episode in
`artifacts/benchmarks/q4-k-gemv/optimizer.sqlite3`. Re-running the command resumes
the same search and skips terminal trials.

Inspect the learned state and next actions without compiling or using the GPU:

```bash
python3 experiments/kernels/q4_k_gemv/optimize.py \
  --model artifacts/models/qwen3-8b-q4_k_m.gguf \
  --plan-only --skip-model-hash
```

Run four new smoke episodes and confirm the best positive-reward survivor:

```bash
python3 experiments/kernels/q4_k_gemv/optimize.py \
  --model artifacts/models/qwen3-8b-q4_k_m.gguf \
  --max-smoke-trials 4 --confirm-top 1 \
  --prompt-tokens 64 --decode-tokens 16 \
  --smoke-warmups 1 --smoke-pairs 4 \
  --confirm-warmups 2 --confirm-pairs 10 \
  --skip-model-hash
```

The initial action space has 17 audited candidates: all safe combinations of
one, two, or four output rows and SIMD groups for the occupancy and vector-unpack
templates, excluding the unchanged `(2,2)` baseline. After each episode, ridge
linear UCB refits on candidate features and conservative rewards before selecting
the next action. Arbitrary shader text is not accepted by the candidate-spec
boundary.

Reward uses the minimum of a deterministic bootstrapped median lower bound and
the two AB/BA order-stratum medians, then penalizes drift and added representation
bytes. Compile failure receives `-100`, token mismatch receives `-1000`, smoke
uses four pairs, and confirmation defaults to ten. Promotion additionally
requires the harness's 3% gate, a 3% bootstrap lower bound, and at most 5% drift.

The first live controller episode selected `bandit_occ_r4_s1`. All four smoke
pairs were positive: +2.95% median, +2.77% baseline-first, and +3.82%
candidate-first, producing a +2.36 conservative reward. The queued ten-pair
confirmation remained consistently positive but settled below policy: +2.30%
overall, +2.24% baseline-first, +2.35% candidate-first, and +2.07% bootstrap
lower bound with 2.05% maximum drift. Tokens matched exactly. The controller
therefore recorded the observation but did not promote `(4,1)`.

### Full campaign and custom-kernel handoff

While the Mac is in normal use, exhaust every remaining bounded architecture as
smoke evidence only. Each result refits the bandit before it chooses the next
action, and an interrupted process is retryable on the next invocation:

```bash
caffeinate -i nice -n 10 python3 experiments/kernels/q4_k_gemv/optimize.py \
  --model artifacts/models/qwen3-8b-q4_k_m.gguf \
  --until-exhausted \
  --prompt-tokens 64 --decode-tokens 16 \
  --smoke-warmups 1 --smoke-pairs 4 \
  --skip-model-hash
```

When the Mac can remain idle, confirm every exact-match candidate whose smoke
reward was nonnegative:

```bash
caffeinate -i python3 experiments/kernels/q4_k_gemv/optimize.py \
  --model artifacts/models/qwen3-8b-q4_k_m.gguf \
  --max-smoke-trials 0 --confirm-all-positive \
  --prompt-tokens 64 --decode-tokens 16 \
  --confirm-warmups 2 --confirm-pairs 10 \
  --skip-model-hash
```

Every invocation refreshes
`artifacts/benchmarks/q4-k-gemv/kernel-generation-context.json`. This is the
handoff for the next custom-kernel phase: it contains the measured bottleneck,
ranked history, remaining actions, immutable evaluator contract, failed mutation
families, and a proposal derived from the best confirmed geometry. It deliberately
does not contain arbitrary generated shader text.

The deterministic architecture campaign needs no model API. A fully unattended
loop that asks a model to author novel Metal patches would need either API
credentials/credits or a local code model. Keep that optional generator in this
repository and feed it the structured context file plus the current source; a
RAG/vector database is unnecessary for this small, exact, rapidly changing code
surface. The paired harness, reward, correctness checks, and promotion policy must
remain outside the generator's editable surface.

The complete phase ordering, evidence contract, and stopping rules are in
[`KERNEL_GENERATION_PROTOCOL.md`](KERNEL_GENERATION_PROTOCOL.md).

The first Phase B candidate is now audited as
`custom_packed_scalar_r4_s1`. It keeps the best confirmed `(4,1)` launch
geometry, loads each packed Q4_K word as two bytes, converts the low and high
nibbles directly, and removes the corresponding `1/256` and `1/16` post-scales.
This isolated instruction-reduction hypothesis preserved exact tokens but lost
3.33% median in smoke. Three of four pairs were consistently 3.31% to 3.91%
slower; the remaining outlier coincided with 26% baseline drift. Do not confirm
or retry this mutation.

The custom phase is now a dependency graph rather than a one-candidate handoff.
Its roots test forced row unrolling, explicit packed-word load reuse, and direct
scale/min extraction. Two children compose row unrolling with each independent
instruction-reduction mutation after their parents have terminal evidence. All
nodes preserve `(4,1)`, the native weight layout, and the immutable evaluator.

Run every remaining graph node and automatically confirm every positive survivor
with one idle-machine command:

```bash
caffeinate -i python3 experiments/kernels/q4_k_gemv/optimize.py \
  --model artifacts/models/qwen3-8b-q4_k_m.gguf \
  --until-exhausted --confirm-all-positive \
  --prompt-tokens 64 --decode-tokens 16 \
  --smoke-warmups 1 --smoke-pairs 4 \
  --confirm-warmups 2 --confirm-pairs 10 \
  --skip-model-hash
```

The controller refreshes
`artifacts/benchmarks/q4-k-gemv/kernel-search-graph.md` after every episode. The
Mermaid graph shows blocked, pending, running, rejected, smoke-survivor,
confirmed, and promoted states. If interrupted, rerun the identical command; abandoned trials
are recovered and completed graph nodes are skipped.

## Open-ended evolutionary coding

The fixed graph establishes evidence for known mutation families. Open-ended
search now uses OpenEvolve 0.3.2 for MAP-Elites, islands, parent selection,
artifact feedback, checkpoints, and lineage. `run_openevolve.py` injects a local
Codex CLI provider that reuses `codex login`; no OpenAI API key is required when
Codex is authenticated with ChatGPT. Our immutable evaluator remains outside
OpenEvolve and enforces static validation, compilation, exact-token equality,
four-pair smoke scoring, and ten-pair confirmation for nonnegative survivors.

Install and inspect without generating or benchmarking:

```bash
.venv/bin/pip install -r experiments/kernels/q4_k_gemv/requirements-openevolve.txt

.venv/bin/python3 experiments/kernels/q4_k_gemv/run_openevolve.py \
  --model artifacts/models/qwen3-8b-q4_k_m.gguf \
  --iterations 20 --plan-only --skip-model-hash
```

The live command sends the selected Metal parent, metrics, and failure artifacts
to the Codex service and consumes the signed-in account's Codex allowance. Read
[`EVOLUTION.md`](EVOLUTION.md) before opting in. `evolve.py` is retained as the
smaller reference controller and offline regression fixture, not the preferred
campaign driver.

Useful narrower runs:

```bash
# Verify source discovery and print the proposed work without building.
python3 experiments/kernels/q4_k_gemv/autotune.py \
  --model artifacts/models/qwen3-8b-q4_k_m.gguf --dry-run

# Legacy process-level rebuild of two occupancy variants. Useful for build and
# correctness checks, but not for a speedup claim.
python3 experiments/kernels/q4_k_gemv/autotune.py \
  --model artifacts/models/qwen3-8b-q4_k_m.gguf \
  --variants baseline,q4_r1_s4

# Same-process confirmation of the old occupancy candidate.
python3 experiments/kernels/q4_k_gemv/autotune.py \
  --model artifacts/models/qwen3-8b-q4_k_m.gguf \
  --paired-candidate q4_r4_s2 \
  --decode-tokens 64 --pairs 10 --run-name occupancy-control
```

## Promotion gate

A candidate must:

1. build through the pinned runtime;
2. generate exactly the baseline token IDs;
3. improve the median paired complete-decode latency by at least 3% overall and
   in both baseline-first and candidate-first strata;
4. retain the improvement at 2K, 8K, and 16K active context;
5. show no Metal validation errors or register spilling in a new Xcode trace.

The counter-profiled M4 trace reports 152 registers and zero spills for Q4_K.
The main encoder's instruction-throughput limiter was 88.07%, compared with
15.57% for MMU and 22.95% for last-level cache. Q4_K held 69.38% of shader cost.
This selects instruction/unpack reduction over extra memory staging as the next
optimization direction.

## Initial result

The first five-candidate sweep made `(N_R0_Q4_K=4, N_SG_Q4_K=2)` look 15.1%
faster than baseline at median complete decode latency. A required reverse-order
run did not reproduce it: the candidate was 6.7% slower, and its five rounds
ranged from 117.5 to 194.2 ms/token. All candidates generated the same eight
greedy token IDs as baseline.

The same-process harness confirmed the rejection. Across ten 64-token AB/BA
pairs, the machine drifted 3.47%, but `(4,2)` was 0.75% slower by the median
paired delta. It was slower in both order strata and matched the baseline's
eight generated token IDs.

The first instruction-reduction candidate held `(2,2)` fixed and replaced the
four-iteration scalar packed-weight loop with vector loads and `dot` reductions.
It also matched all eight verification tokens, but was 0.39% slower across ten
pairs and disagreed by order stratum. Do not promote `q4_vector_unpack`.

The `q4_repacked_scales` candidate implements the next structural test. On the
first candidate warmup, it lazily expands every used Q4_K block's 12 packed
scale/min bytes into the exact 16-byte access order consumed by the shader. The
baseline keeps reading the original mmap, while only the candidate binds the
sidecar. This removes the four 16-bit masks/shifts per row/block without changing
the GGUF or weight nibbles. The isolated harness uses 16 extra resident bytes per
144-byte block; a production single-stream 148-byte format would instead add
four bytes per block.

The CPU layout tests cover both halves of the expanded field, and the real Metal
build generated the same eight-token fingerprint as baseline. It nevertheless
lost all four smoke pairs: median paired speedup was **-8.20%**, with **-8.20%**
when baseline ran first and **-7.91%** when candidate ran first. Baseline drift
was only -0.71%, so a ten-pair confirmation is not warranted. The result is in
`paired-repacked-smoke-q4_repacked_scales.json`.

The true contiguous follow-up copied each source block to `d`, `dmin`, 16 direct
scale/min bytes, and 128 packed weight bytes: 148 bytes total in one Metal
buffer. After three excluded warmup pairs, it lost all ten confirmation pairs by
**8.26% median**. Both order strata lost by more than 8%, and all eight token IDs
still matched. The duplicate-model harness raised absolute latency for both
variants, but it cannot explain a stable paired loss in both directions.

Because a 148-byte stride shifts successive weight arrays by four bytes modulo
16, `q4_contiguous_aligned` tested an alignment-preserving group layout. Every
592-byte group contains four 20-byte metadata records followed by four aligned
128-byte packed-weight regions. It preserves exactly 148 bytes per block and a
single Metal buffer. After three warmup pairs, it lost all four smoke pairs by
**7.76% median**; the baseline-first and candidate-first medians were -7.76% and
-8.02%, while drift was only 0.31% and 1.04%.

**Decision: reject all expanded-scale layouts.** The aligned result rules out
weight-array misalignment as the main regression. The additional scale traffic,
address calculation, and weaker scale/weight locality cost more than the removed
scale masks and shifts. The profiling evidence still selects Q4_K GEMV, but the
next candidate must attack packed-weight arithmetic or reduction—not expand the
scale representation. Q6_K GEMV is the secondary target if no such Q4_K rewrite
survives the paired gate.
