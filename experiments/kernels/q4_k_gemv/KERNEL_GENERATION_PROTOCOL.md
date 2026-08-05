# Q4_K kernel search and generation protocol

## Meaning of optimal

The campaign may call a configuration *best measured* only for the pinned model,
machine, prompt/decode shape, and candidate space. It must not claim a global
Metal or Q4_K optimum. A production candidate still needs the long-context and
Xcode counter gates in `README.md`.

## Phase A: bounded architecture search

1. Import every paired report into the SQLite experiment database.
2. Recover rows owned by controller processes that no longer exist.
3. Fit ridge linear UCB to one conservative reward per candidate.
4. Select the highest-UCB untested occupancy/vector-unpack architecture.
5. Compile baseline and candidate entry points into the immutable paired harness.
6. Require exact generated-token equality.
7. Run four alternating AB/BA smoke pairs and record reward.
8. Refit before selecting the next action.
9. Stop when all 17 audited actions have terminal smoke or confirmation evidence.
10. On an idle machine, confirm every exact-match candidate with nonnegative
    smoke reward using ten measured pairs.

The winner of Phase A is the highest conservative confirmed reward, not the
largest isolated speedup measurement.

## Phase B: bottleneck-directed kernel generation

The input is `artifacts/benchmarks/q4-k-gemv/kernel-generation-context.json` plus
the current Q4_K Metal implementation. A vector database is not part of the
protocol; these sources and the SQLite-derived evidence are the complete context.

For each custom episode:

1. Choose the best confirmed exact-match candidate as the parent.
2. Choose one mutation from `recommended_custom_architecture.ordered_mutations`.
3. Produce one minimal, reviewable patch confined to the allowed edit surface.
4. Add a named audited `kernel_patch` transformation and a source-level test.
5. Run Python tests and compile the paired Rust/Metal harness.
6. Assign `-100` to compile/runtime failure and `-1000` to token mismatch.
7. For correct code, run four paired smoke measurements and compute the existing
   bootstrap/order/drift/memory reward without generator access to that code.
8. Archive the normalized patch hash, parent, mutation family, logs, token IDs,
   pair measurements, reward, and generated context version.
9. Confirm only nonnegative smoke candidates on an idle machine.
10. Make a patch eligible for human review only after every promotion gate passes.

The current deterministic mutation graph contains independent `(4,1)` roots for
full output-row unrolling, explicit reuse of each packed Q word, and direct named
scale/min extraction. Composed children combine row unrolling with Q-load reuse
or direct scales only after both parents have terminal evidence. The controller
refits between nodes, confirms positive survivors after graph exhaustion, and
writes the live Mermaid state to
`artifacts/benchmarks/q4-k-gemv/kernel-search-graph.md`.

The first custom family is `q4_r4_s1_packed_scalar_pipeline`: preserve the native
144-byte Q4_K representation and the best confirmed geometry while reducing
mask, conversion, loop-control, and address instructions. Do not repeat the
failed float-vector dot, expanded-scale, or contiguous-repack designs.

## Stopping rules

Stop a bounded campaign when no catalog actions remain. Stop a custom campaign
when one of these occurs:

- a candidate clears correctness, paired 3%, bootstrap 3%, drift, long-context,
  Metal validation, and no-spill gates;
- the explicit compute/episode budget is exhausted;
- twelve consecutive correct custom candidates fail to improve the best
  conservative confirmed reward by at least 0.25 percentage points.

Stopping does not automatically merge a kernel. Promotion produces an evidence
bundle and a patch for human review.

## Model/API boundary

Phase A and all evaluation are deterministic and need no generative-model API.
Phase B can be performed interactively by a coding agent using this repository,
or unattended through a model API. The unattended option needs provider
credentials/credits unless a local code model is used. In every mode, the model
may propose candidate code but may not edit the harness, correctness oracle,
reward, benchmark parameters, history, or promotion policy.
