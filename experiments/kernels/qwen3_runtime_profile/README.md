# Qwen3 Runtime Profile

This is the selection gate for the next native Metal kernel. It profiles the
actual `lawrt-mac` llama.cpp path instead of assuming that a fast standalone MLX
operator is material to Qwen3-8B inference.

The profiler separates:

- prompt prefill for LawOS evidence packages;
- batch-1 decode at the resulting active context;
- llama.cpp internal evaluation time from end-to-end Rust/FFI wall time.

Decode uses a fixed valid token and still requests logits on every step. This
keeps the LM head in the graph while eliminating sampling and early-EOS noise.
The prompt is synthetic and is intended for kernel selection, not legal-quality
evaluation.

## Run

Use the exact Qwen3-8B GGUF quant under consideration. Results from the small
tokenizer-test model are smoke tests only.

```bash
bash scripts/fetch-qwen3-8b-q4-k-m.sh
cargo run --release -p lawrt-mac --bin profile -- \
  --model artifacts/models/qwen3-8b-q4_k_m.gguf
```

The fetch script pins the official Qwen artifact at revision
`7c41481f57cb95916b40956ab2f0b139b296d974` and validates its byte count,
GGUF magic, and LFS SHA-256 before profiling.

The default sweep covers 2K, 6K, 8K, 12K, and 16K active prompts, with two
warmups and five measured rounds. For a quick plumbing test:

```bash
cargo run --release -p lawrt-mac --bin profile -- \
  --model artifacts/models/qwen3-0.6b.gguf \
  --quick --skip-model-hash \
  --output artifacts/benchmarks/qwen3-runtime/quick.json
```

The report includes the model hash and size, host/Metal device metadata,
first-run timings, raw warm measurements, medians, and p95 values. Artifacts are
ignored by Git.

## Capture one native graph

The pinned llama.cpp Metal backend supports a one-shot capture through
`GGML_METAL_CAPTURE_COMPUTE`. Keep the prompt at 512 tokens so it is encoded as
one graph. A value of `1` captures prefill:

```bash
MTL_CAPTURE_ENABLED=1 GGML_METAL_CAPTURE_COMPUTE=1 \
cargo run --release -p lawrt-mac --bin profile -- \
  --model artifacts/models/qwen3-8b-q4_k_m.gguf \
  --prompt-lengths 512 --decode-tokens 1 --capture-only \
  --skip-model-hash \
  --output artifacts/benchmarks/qwen3-runtime/capture-prefill.json
```

A value of `2` skips that prefill compute and captures the first batch-1 decode
graph:

```bash
MTL_CAPTURE_ENABLED=1 GGML_METAL_CAPTURE_COMPUTE=2 \
cargo run --release -p lawrt-mac --bin profile -- \
  --model artifacts/models/qwen3-8b-q4_k_m.gguf \
  --prompt-lengths 512 --decode-tokens 1 --capture-only \
  --skip-model-hash \
  --output artifacts/benchmarks/qwen3-runtime/capture-decode.json
```

llama.cpp writes the trace to `/tmp/perf-metal-<pid>.gputrace`. Open that file
in Xcode and inspect GPU time by kernel/function before selecting an operator.
Do not compare the capture run's timing with the normal sweep: capture forces
synchronization and adds instrumentation overhead.

## Selection rule

Capture the same shapes in Xcode after this sweep. Select a custom operator only
when the trace shows both a material share of end-to-end latency and plausible
headroom in bandwidth, occupancy, launch count, or intermediate traffic.

Expected candidates are:

1. Q4_K/Q6_K batch-1 matrix-vector multiplication for decode.
2. Quantized matrix multiplication for 2K--12K prefill.
3. GQA attention/KV reads at 8K--16K context.
4. Qwen3 Q/K head RMSNorm plus RoPE and K-cache write when launch overhead is
   visible.
5. Residual-add plus next RMSNorm only if its native ggml nodes are measurable.

No result from this harness is a kernel speedup claim by itself. The promoted
kernel must be compared against the same pinned llama.cpp graph and must improve
the complete LawOS workload.

## Qwen3-8B decode capture result

The inspected Qwen3-8B Q4_K_M batch-one decode trace contained 724 dispatches
across two compute encoders. The main encoder accounted for 91.75% of captured
GPU time. Its shader-cost breakdown was:

| Metal shader | Main-encoder shader cost |
| --- | ---: |
| `kernel_mul_mv_q4_K_f32` | 71.67% |
| `kernel_mul_mv_q6_K_f32` | 19.42% |
| `kernel_flash_attn_ext_vec_f16_dk128_dv128` | 2.19% |
| `kernel_rms_norm_mul_f32_4` | 0.71% |

Xcode reported 152 registers and zero spills for Q4_K, and 101 registers with
zero spills for Q6_K. The capture also confirmed that llama.cpp already fuses
RMSNorm with its following multiply. Capture time itself is not a throughput
number: Metal capture instrumentation inflated the graph substantially.

This selects Q4_K/Q6_K GEMV for experimentation and rejects residual/RMSNorm as
the next native integration target. The corresponding controlled occupancy
search lives in [`../q4_k_gemv/`](../q4_k_gemv/).

## NVIDIA and LoRA follow-on

CUDA profiling uses the same prompt-length and decode buckets, but its strong
baseline is TensorRT-LLM's built-in quantized linear and LoRA path, not raw
PyTorch. For one adapter, each adapted linear computes:

```text
y = quantized_linear(x, W) + scale * B(A(x))
```

The useful custom CUDA target is therefore not an isolated generic LoRA GEMM.
It is an exact-rank path that avoids materializing the full LoRA update and
accumulates `B(A(x))` into the base-linear output with as few launches as the
dependency permits. Separate variants are expected for:

- batch-1 decode, where small-rank GEMV and launch overhead dominate;
- multi-token speculative verification;
- evidence-package prefill, where tensor-core GEMM becomes appropriate.

Ranks and adapted modules must come from the frozen SFT artifact. Benchmark
ranks 8, 16, 32, and 64 only until that artifact exists; do not present all of
them as production support. If LawOS ultimately ships one permanent adapter,
merging it into the BF16 lineage and rebuilding the deployment quant is the
zero-runtime-overhead baseline that a dynamic LoRA kernel must also justify.
