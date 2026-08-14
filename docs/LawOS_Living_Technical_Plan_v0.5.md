# LawOS: Living Technical Plan

**A Local Legal Inference Operating System for Small, Domain-Specialized Models**  
**Version 0.5 — Build-Ready Runtime and Native Kernel Architecture**  
**Date:** July 31, 2026

## Document Purpose

This is the canonical, editable plan for LawOS. It is intentionally structured as a living technical design document rather than a fixed pitch. Every major decision includes a rationale, a validation gate, and an explicit rollback path. Future revisions should update the changelog, decision register, experiment results, and unresolved questions rather than silently replacing assumptions. Version 0.5 converts the audited architecture into a build-ready implementation contract. It preserves the retrieval, TTFT, scheduling, quantization, and training decisions from v0.4; removes Triton from the required kernel path; formalizes Metal Shading Language as the executable Apple-GPU research path and CUDA C++/CUTLASS/CuTe as the NVIDIA path; and corrects the NVIDIA runtime architecture for TensorRT-LLM 1.2, whose supported execution backend is now PyTorch rather than the removed TensorRT engine-build backend. The Rust daemon remains the portable control plane, while each inference worker is isolated behind the same versioned backend protocol.

The project is optimized for the following reality:

- The initial development machine is a 24 GB unified-memory MacBook Air.

- The project has effectively no cash budget.

- CUDA hardware will be accessed intermittently through free notebooks, university resources, startup credits, partners, or NVIDIA Inception after sufficient proof exists.

- The goal is not to build another legal chatbot.

- The goal is to demonstrate that a small, domain-specialized local system can outperform much larger general models on narrowly defined legal workflows while using materially less memory, latency, and energy.

## 1. Executive Summary

LawOS is a userspace inference operating system that compiles large legal documents into structured virtual context, schedules specialized local models and adapters, and selects the most efficient decoding path for each workload. The first proving ground is contract analysis, especially document-level natural language inference, clause extraction, evidence identification, and cited issue synthesis.

The central research claim is not that a 7–8B model is generally smarter than a 30–70B model. It is that a complete specialist system can win on a bounded workflow through five advantages:

1.  **Domain adaptation:** continued pretraining and supervised fine-tuning on legal text and contract tasks.

2.  **Virtual context:** exhaustive document compilation and evidence paging instead of naïve full-document prompting.

3.  **Specialized execution:** task-specific LoRAs, structured output constraints, and deterministic legal primitives.

4.  **Adaptive decoding:** normal decoding, n-gram speculation, or draft-target speculation selected by measured expected benefit.

5.  **Hardware-aware optimization:** quantization, cache reuse, custom CUDA kernels, and low-latency scheduling.

The first end-to-end target is:

Analyze a 100–500-page contract package locally, identify and cite material provisions, and outperform a larger zero-shot general model on a fixed legal benchmark while using substantially less memory and lower latency.

### 1.1 Primary proof goals

**Quality proof**

- Higher macro-F1 or span-F1 than a larger general model on a fixed, leakage-controlled contract benchmark.

- Evidence recall and citation validity high enough that the result can be audited.

- Clear ablations showing where gains come from: document compiler, retrieval, fine-tuning, LoRA, continued pretraining, and verification.

**Systems proof**

- Lower p50 and p95 latency.

- Lower peak memory.

- Lower time to first authoritative evidence.

- Lower time to first token.

- Fewer target-model prefill tokens for the same evidence completeness.

- Lower energy per analyzed document where measurable.

- Higher throughput for batch document analysis.

- A measurable custom-kernel improvement over the unmodified runtime on the target workload.

### 1.2 Initial thesis

The highest-leverage innovation is likely not a new foundation model. It is the combination of:

- A structured legal document intermediate representation.

- A virtual-context manager that exhaustively covers a document without holding it in model context.

- A retrieval cascade that uses deterministic addresses, exact lexical search, token-level semantic retrieval, and typed legal dependencies before invoking the generator.

- A model and adapter package format.

- A Rust scheduler and capability system.

- An isolated NVIDIA runtime worker backed by native CUDA/C++ custom operations.

- A Mac-compatible reference backend.

- A benchmark harness that measures both quality and systems performance.

## 2. Scope and Non-Goals

### 2.1 In scope for the first serious prototype

- Contract PDFs and text-heavy deal documents.

- 100–500-page single documents and small document packages.

- Clause extraction and classification.

- Contract-level entailment, contradiction, and “not mentioned” decisions.

- Evidence-span identification.

- Cross-reference and defined-term expansion.

- Local inference on Apple Silicon.

- NVIDIA runtime and CUDA kernel experiments when hardware becomes available.

- One selected target model, an optional draft model, and a small set of task adapters.

- Reproducible benchmark reports.

### 2.2 Explicit non-goals for the initial v0.x line

- General legal research across all case law.

- Autonomous legal advice.

- Replacing attorney judgment.

- Training a foundation model from random initialization.

- Building a bare-metal kernel or replacing Linux.

- Supporting every model architecture.

- Supporting every legal document type.

- Multi-tenant enterprise deployment.

- Production certification, SOC 2, or formal air-gap claims.

- Competing with full document-management systems.

- Multi-node distributed inference.

## 3. Product Definition

### 3.1 What the user sees

The product is GUI-first but remains fully scriptable. A Tauri desktop application with a React/TypeScript interface provides a matter dashboard, document viewer, evidence highlighting, workflow controls, progress, cancellation, and a system-performance panel. A Rust CLI exposes the same operations for development, automation, administration, and reproducible benchmarks.

Both interfaces call the same local Rust daemon. Neither interface directly loads models, opens document indexes, or invokes GPU/Metal work.

    GUI / CLI
        |
        v
    lawosd capability and scheduling API
        |
        +-- document compiler
        +-- Mac or NVIDIA inference worker
        +-- artifact and audit store

Example CLI flow:

    lawos document compile merger-agreement.pdf
    lawos document mount merger-agreement.lawdoc

    lawos infer \
      --matter demo-acquisition \
      --workflow assignment-and-change-of-control \
      --document merger-agreement.lawdoc \
      --question "Can the buyer transfer this agreement to an affiliate without consent?"

The GUI and CLI response contract contains:

- A typed result state such as answered, insufficient coverage, conflicting evidence, external law required, or system failure.

- A structured decision when the answer contract permits one.

- Exact evidence spans and graph paths.

- Page and section references.

- A coverage certificate describing which document nodes were examined.

- Calibrated uncertainty and escalation status.

- The model, adapter, tokenizer, prompt, document, and runtime revisions.

- Latency, cache, decoding, memory, and compilation-amortization metrics.

### 3.2 What the product actually is

LawOS is not primarily a chat UI. It is a local execution and memory system composed of:

1.  **Document compiler** — transforms PDFs into a structured intermediate representation.

2.  **Virtual Context Manager** — chooses the active evidence working set.

3.  **Policy and capability layer** — controls document, model, adapter, and cache access.

4.  **Inference scheduler** — assigns work, resources, cache, and decoding strategy.

5.  **Model runtime** — executes quantized models and LoRAs.

6.  **Verification layer** — validates evidence, schema, and output support.

7.  **Benchmark layer** — compares quality and performance against baselines.

## 4. Architecture Principles

### 4.1 Principle: the host kernel is platform-specific; LawOS is the inference OS

The first development host is macOS, while the hardened deployment target is Linux. LawOS therefore requires a platform-adapter boundary rather than assuming Linux facilities exist on the Mac. Scheduling, capabilities, artifact lifecycles, cache namespaces, and job state machines remain portable; cgroups, seccomp, namespaces, and NVIDIA device controls are Linux-specific implementations.

LawOS should be a userspace operating system rather than a bare-metal kernel. This still provides meaningful OS experience:

- Scheduling.

- Memory and cache management.

- Process supervision.

- IPC.

- Capabilities and namespaces.

- Artifact mounting.

- Resource accounting.

- Device-aware dispatch.

- Fault recovery.

The mapping is intentional:

- **Conventional OS concept:** Process; **LawOS concept:** Inference job

- **Conventional OS concept:** Executable; **LawOS concept:** Model engine package

- **Conventional OS concept:** Shared library; **LawOS concept:** LoRA adapter

- **Conventional OS concept:** Virtual address space; **LawOS concept:** Entire legal corpus

- **Conventional OS concept:** Physical page; **LawOS concept:** Active evidence chunk or KV block

- **Conventional OS concept:** Page table; **LawOS concept:** Document graph and source map

- **Conventional OS concept:** Page fault; **LawOS concept:** Retrieve or expand required evidence

- **Conventional OS concept:** Page cache; **LawOS concept:** Parsed sections, tokenized prefixes, KV cache

- **Conventional OS concept:** Scheduler; **LawOS concept:** Interactive and batch inference scheduler

- **Conventional OS concept:** Capability; **LawOS concept:** Authorized model/document/adapter handle

- **Conventional OS concept:** Filesystem mount; **LawOS concept:** Mounting .lawdoc or .lawpkg artifacts

- **Conventional OS concept:** Device driver; **LawOS concept:** MLX, llama.cpp, or TensorRT-LLM backend

### 4.2 Principle: Rust owns the control plane; inference workers may be backend-specific

The promoted Mac product path must not require a resident Python service. The NVIDIA research and cloud path may use an isolated Python worker when that is the current supported interface of the selected runtime. Python must never own authorization, scheduling policy, artifact identity, prompt construction, security domains, or durable job state.

- **Rust:** LawOS daemon, macro scheduler, policy, artifact registry, cache metadata, process supervision, prompt compilation, canonical token metadata, and backend protocol.

- **C++20:** llama.cpp worker integration, native helper libraries, standalone benchmark harnesses, CUDA host code, custom operator libraries, and optional native NVIDIA fallback backends.

- **CUDA C++ / CUTLASS / CuTe:** custom NVIDIA kernels and low-level optimization. Triton is not required.

- **Python/PyTorch:** DAPT, SFT, LoRA, distillation, evaluation, quantization/calibration, and the isolated TensorRT-LLM 1.2 worker because the current supported TensorRT-LLM execution backend is PyTorch.

- **Mac production backend:** llama.cpp through its C/C++ API and Metal backend.

- **Mac kernel research:** MLX custom Metal kernels or direct MSL prototypes; a promoted llama.cpp optimization should ultimately integrate into ggml/Metal or another non-Python native path.

- **NVIDIA optimized baseline:** SGLang, run as an external benchmark server with the same model, prompt, cache state, and workload.

- **NVIDIA LawOS backend:** a pinned TensorRT-LLM PyTorch worker initially, with custom CUDA operations loaded as versioned native extensions when integration is justified. llama.cpp CUDA remains a native C++ portability and failure-isolation baseline.

- **Sandboxed ingestion tools:** Python or other external parsers are permitted during document compilation when isolated, versioned, and excluded from the authorization and durable-control path.

A backend-specific Python process is not allowed to silently become the source of truth. It may execute an authorized request, but the exact model, adapter, prompt-token IDs, cache namespace, deadline, and output contract are supplied by `lawosd` and recorded independently.

### 4.3 Principle: Every optimization needs a baseline and a gate

No optimization ships because it is technically interesting. It must produce a measurable end-to-end benefit.

Examples of gates:

- Custom kernel: at least 20% operator improvement and at least 8–10% end-to-end improvement on a defined workload.

- Speculative decoding: positive latency improvement at unchanged output distribution or unchanged task quality.

- Continued pretraining: statistically meaningful benchmark improvement over SFT-only, without unacceptable general degradation.

- Additional model: enough quality or throughput gain to justify memory and operational complexity.

## 5. System Architecture

### 5.1 High-level architecture

                                  User / CLI / Local UI
                                            |
                                  Unix socket or local RPC
                                            |
    +--------------------------------------------------------------------+
    | lawosd — Rust userspace inference OS and macro scheduler           |
    |                                                                    |
    | Capability checks        Job scheduler          Artifact registry   |
    | Model lifecycle          Adapter lifecycle      Audit journal       |
    | Cache namespaces         Resource accounting    Worker supervision  |
    | Decode-policy engine     Fault handling         Metrics             |
    +----------------------+-----------------------------+---------------+
                           |                             |
                 Mac product backend             NVIDIA research/backend
                           |                             |
              native llama.cpp worker       isolated TensorRT-LLM worker
                           |                   (supported PyTorch backend)
                  ggml Metal kernels                    |
                           |                 CUDA custom-op shared library
          optional MLX/MSL research path                |
                           |                CUDA / CUTLASS / CuTe / Nsight
                           |                             |
    +----------------------v-----------------------------v---------------+
    | Models, adapters, document packages, indexes, benchmark artifacts   |
    +--------------------------------------------------------------------+

External optimized baseline on NVIDIA: SGLang. Native C++ portability baseline on NVIDIA: llama.cpp CUDA. Neither owns LawOS policy.

### 5.2 Process model

The initial system should use separate processes:

- lawos-ui: Tauri/React desktop client; never owns business logic.

- lawosd: persistent Rust daemon.

- lawdocd: document compilation worker, initially Rust plus existing parser tools.

- lawrt-mac: local Mac inference worker.

- lawrt-nvidia: isolated Python TensorRT-LLM worker using a pinned container and loading versioned C++/CUDA extensions where required.

- lawrt-nvidia-native: optional C++ llama.cpp CUDA worker used as a portability, native-runtime, and failure-isolation baseline.

- lawtrain: offline Python training package.

- laweval: offline Python benchmark package.

Separate processes provide:

- Crash containment.

- Independent backend replacement.

- Easier profiling.

- Cleaner ownership of GPU/Metal contexts.

- A real process-supervision problem for the OS layer.

### 5.3 IPC decision

**Initial choice:** Unix-domain sockets with length-prefixed protobuf messages.

Reasons:

- Works locally without network exposure.

- Strong schemas and versioning.

- Language-neutral across Rust, C++, and Python.

- Sufficient for the first benchmark scale.

**Future optimization:** shared-memory ring buffers for large token arrays or tensor metadata only after profiling shows IPC is material.

### 5.4 Protocol, lifecycle, and crash-consistency rules

- Every protobuf message includes protocol version, request ID, idempotency key, deadline, and capability handle.

- Unknown fields are ignored for forward compatibility; incompatible major versions fail before work begins.

- Large document or tensor payloads are never copied through protobuf. Content-addressed artifact references and read-only memory maps are the default. If Unix file-descriptor passing is introduced, it must use `SCM_RIGHTS` ancillary data alongside the protobuf envelope and have explicit lifetime/ownership tests.

- Streaming has explicit backpressure. A slow GUI cannot cause unbounded token or log buffering.

- Cancellation is cooperative and stateful: requested, acknowledged, safe-point reached, resources released.

- Every job is journaled through accepted -\> authorized -\> queued -\> running -\> committing -\> completed, with terminal failed and cancelled states.

- Artifact publication is transactional: write to a temporary content-addressed directory, fsync required files, write the manifest last, atomically rename, and fsync the parent directory so the rename itself survives power loss on supported filesystems.

- Power loss, worker death, or disk-full conditions must leave either the prior valid artifact or a detectable incomplete artifact, never a silently valid-looking partial package.

### 5.5 Host abstraction

    trait HostPlatform {
        fn memory_pressure(&self) -> MemoryPressure;
        fn thermal_state(&self) -> ThermalState;
        fn sandbox_worker(&self, spec: SandboxSpec) -> Result<WorkerHandle>;
        fn map_readonly(&self, artifact: &ArtifactRef) -> Result<MappedRegion>;
    }

Implementations:

- MacHost: unified-memory telemetry, process limits, Metal/llama.cpp worker supervision.

- LinuxHost: cgroups v2, seccomp, namespaces, GPU device assignment, and systemd-compatible supervision.

### 5.6 Scheduling boundary: policy scheduling versus token scheduling

LawOS uses three distinct schedulers and must not conflate them.

**Layer 1 — LawOS macro scheduler, implemented in Rust**

The custom `lawosd` scheduler owns product-specific policy:

- Authorization and security domain.
- Interactive, batch, compilation, benchmark, and warmup priority.
- Model, adapter, document, and index residency.
- Retrieval and decoding strategy.
- Cache affinity and reuse eligibility.
- Admission control from memory, context, and thermal budgets.
- Deadline, cancellation, retries, and audit state.
- Backend selection and whole-request dispatch.

**Layer 2 — Backend request/token scheduler**

- On Mac, llama.cpp owns slots, prompt processing, KV state, supported batching, and token execution.
- On NVIDIA, the pinned TensorRT-LLM PyTorch backend owns overlap/request scheduling, KV-cache allocation, attention execution, and token generation. LawOS treats that worker as an isolated device service rather than importing its Python state into the daemon.
- SGLang owns its own request/token scheduler only when used as an external benchmark baseline.
- The optional llama.cpp CUDA worker owns its own slots and CUDA execution when used as the native C++ baseline.
- LawOS submits a complete authorized request and consumes streaming responses and metrics. It does not reimplement continuous batching, paged attention, GPU warp scheduling, or per-token microbatch selection.

**Layer 3 — Host or cluster scheduler**

- macOS or Linux schedules processes and threads.
- Linux may add systemd, cgroups, namespaces, and whole-GPU assignment.
- Kubernetes is not part of the single-Mac or single-GPU MVP. It becomes relevant only for later replica placement, autoscaling, rolling deployment, and machine-level failure recovery.

Architecture rule:

> LawOS schedules work; the inference engine schedules tokens; the host or cluster schedules processes and machines.

The boundary is enforced by an `InferenceBackend` contract. A backend receives tokenized prompt data, generation configuration, adapter selection, cache hints, and deadlines; it returns stream events, backend statistics, and terminal state.

## 6. Model Strategy

### 6.1 Initial model topology

The model topology is selected by a measured Pareto tournament rather than assumed from parameter count. Candidate targets should include at least one model in the 3–4B range and one in the 7–8B range, each tested at practical quantizations and 4K, 8K, and 16K active contexts on the exact 24 GB Mac.

**Target model**

- The smallest candidate that meets the frozen quality threshold.

- 4-bit local inference format initially, with measured quantization ablations.

- Strong open tooling support and a base checkpoint available for adaptation.

- Stable tokenizer and chat-template behavior.

- No requirement that a separate draft model fit simultaneously.

**Draft model**

- Optional optimization, not part of the minimum viable architecture.

- Same tokenizer and vocabulary as the target.

- Added only after target-only and n-gram baselines exist.

- Must produce a net end-to-end gain after accounting for duplicate weights, duplicate KV state, unified-memory bandwidth contention, and target verification.

**Extraction model**

- Begin with deterministic extraction plus either the target model or a compact encoder/generative specialist.

- Run document extraction sequentially rather than keeping all models resident.

- Select a dedicated extractor only if it improves recall, compilation time, or memory enough to justify another artifact lifecycle.

### 6.2 Initial candidate family and checkpoint tracks

The first family remains Qwen3, but the plan must distinguish checkpoint role rather than referring to a generic “Qwen3 8B.”

**Product-first track**

- `Qwen/Qwen3-8B`, the post-trained instruction model, is the fastest MVP candidate.
- Apply legal SFT or a legal task LoRA without first rebuilding general assistant behavior.
- Pin the chat template, thinking-mode setting, tokenizer, stop tokens, and schema.

**Research track**

- `Qwen/Qwen3-8B-Base` is the canonical Base checkpoint for controlled DAPT and SFT experiments [R19].
- A Base checkpoint is not assumed to be a polished chat model; it requires an explicit completion or SFT prompt contract.
- Compare Base + SFT against Base + PEFT-DAPT + identical SFT before considering expensive full-parameter DAPT.

**Optional draft track**

- Qwen3 0.6B remains the first draft candidate because same-family tokenizer compatibility is favorable.
- It is optional and is accepted only after target-only and n-gram baselines.

At least one 3–4B target candidate remains in the local Pareto tournament. Qwen3.5 or another family may replace Qwen3 only if licensing, runtime support, tokenizer behavior, quality, and total engineering cost win the frozen gate.

### 6.3 Why not start at 1.7B

A 1–2B model remains valuable for extraction, classification, and draft generation, but it is too risky as the only reasoning model for nuanced contract interpretation. With 24 GB unified memory, a quantized 7–8B model is a better primary target while still leaving room for a small draft model and moderate context.

### 6.4 Model package format

Every deployable model is a complete artifact, not merely weights. Model capability, prompt behavior, quantization, engine compatibility, and adapter ABI are separately versioned:

    model_id: lawos-qwen3-8b-legal-v1
    architecture: qwen3
    lineage:
      source_repo: Qwen/Qwen3-8B-Base
      source_revision: <immutable revision>
      training_stage: base_plus_peft_dapt_plus_sft
      merged_checkpoint_hash: <sha256>
    tokenizer:
      repo_or_artifact: <pinned tokenizer artifact>
      revision: <immutable revision>
      tokenizer_json_hash: <sha256>
    prompt_contract:
      mode: completion_or_chat
      chat_template_hash: <hash-or-null>
      enable_thinking: false
      system_prompt_hash: <sha256>
      stop_token_ids: [...]
    license: apache-2.0

    context:
      model_native_context: 32768
      runtime_configured_context: 16384
      validated_operational_context: 8192

    runtime_artifacts:
      mac:
        backend: llama_cpp
        format: gguf
        quantization: q4_k_m
        quantizer_revision: <commit>
        imatrix_hash: <sha256>
      nvidia:
        backend: tensorrt_llm_pytorch
        runtime_container_digest: <immutable digest>
        runtime_commit: <commit>
        pytorch_cuda_abi: <versions>
        compute_capability: <target>
        quantization: <bf16-or-w4a16_awq-or-fp8>
        calibration_manifest_hash: <sha256-or-null>
        custom_op_manifest_hash: <sha256-or-null>

    resources:
      estimated_weight_memory: <measured>
      estimated_kv_per_1k_tokens: <measured-by-kv-dtype>
      runtime_workspace_memory: <measured>

    adapter_abi:
      base_checkpoint_hash: <sha256>
      allowed_adapter_count_v1: 1
      target_modules: [...]
      ranks: [...]
      adapter_dtype: bf16_or_fp16

    benchmarks:
      quality_report: reports/model-quality.json
      systems_report: reports/runtime.json
      quantization_report: reports/quantization.json

### 6.5 Model migration rule

Switching a prebuilt model package should be quick. Preparing a new package may require:

- New LoRAs.

- New quantization calibration.

- New runtime/container validation and custom-operation compilation.

- Kernel retuning.

- Full benchmark regression.

The OS abstraction should remain stable while the build pipeline handles model-specific work.

### 6.6 Canonical checkpoint and prompt parity

The canonical trainable lineage is an immutable BF16 Safetensors checkpoint. Quantized GGUF, MLX, AWQ, FP8, runtime caches, and compiled custom-operation artifacts are derivatives; no deployment quant is requantized into another deployment quant.

`lawprompt`, a Rust library, owns the canonical prompt contract:

- Rendered system/task/schema template.
- Thinking-mode setting.
- Tokenizer revision and special tokens.
- Stop-token IDs.
- Sampling configuration.
- Exact prompt bytes and token IDs recorded in benchmark manifests.

The NVIDIA worker consumes the exact input token IDs supplied by LawOS, so tokenization cannot remain an unspecified backend-specific Python preprocessing step. The initial implementation should load the pinned Hugging Face tokenizer artifact in Rust and render the pinned template. Every backend must pass tokenizer parity tests against Hugging Face and llama.cpp on a fixed adversarial corpus. A backend-native tokenizer may be used only when it produces identical IDs for the supported prompt contract.

### 6.7 Backend-specific quantization architecture

**Canonical training and merge format**

- BF16 Safetensors is the source of truth after merging any promoted backbone adapter.
- QLoRA may load a frozen 4-bit base during training, but its output is an adapter; promotion and deployment artifacts are rebuilt from the pinned high-precision lineage.
- Never requantize an already quantized GGUF, AWQ, FP8, or other deployment checkpoint because compounded error can be substantial [R15].

**Mac tournament**

- Production default candidate: GGUF `Q4_K_M` built from the canonical checkpoint with a representative legal importance matrix.
- Quality challenger: `Q5_K_M`.
- Near-high-precision control: `Q6_K` or BF16 where feasible.
- Optional size/latency candidate: an appropriate I-quant only if Qwen3 support and legal quality pass the same gate.
- The importance matrix is generated from training/calibration legal text, never held-out benchmark documents. llama.cpp's quantizer supports `Q4_K_M` and importance-matrix-guided quantization [R15].

**MLX tournament**

- Build an independent MLX 4-bit artifact from the canonical checkpoint.
- Do not claim equivalence between MLX affine 4-bit and GGUF `Q4_K_M`.
- MLX-LM remains an experimental Python path unless embedded through MLX's non-Python APIs [R17][R18].

**NVIDIA tournament**

- A100: compare BF16 against `W4A16_AWQ`; A100 is not a native FP8 Tensor Core target.
- L4/Ada and H100/Hopper or newer: compare BF16, `W4A16_AWQ`, and FP8 where the runtime reports supported compute capability. TensorRT-LLM's current quantization APIs include W4A16 AWQ and FP8, with FP8 gated by hardware capability [R14][R20].
- TensorRT-LLM 1.2 no longer uses the prior `trtllm-build` engine workflow. The portable source remains the pinned Hugging Face/Safetensors checkpoint; runtime manifests, compiled custom-op binaries, kernel/JIT caches, quantization metadata, container revision, GPU architecture, and runtime flags remain backend-specific and are never treated as generic portable weights.

**KV-cache quantization**

- Start with each backend's safe high-precision/default KV cache.
- Test llama.cpp `q8_0` before more aggressive K/V formats and test TensorRT-LLM FP8 or INT8 KV only after a measured memory/concurrency need.
- Promote only after exact-quote, number, negation, evidence-span, and long-context regressions pass.

**Promotion gate**

A quantization artifact must report quality, TTFT, prefill throughput, decode throughput, peak memory, load time, and sustained thermal behavior. It is promoted only when the memory or latency gain is meaningful and the frozen legal-quality loss remains within the preregistered threshold.

### 6.8 Adapter runtime policy

Although llama.cpp and TensorRT-LLM can support runtime LoRA mechanisms, the first cross-backend contract permits zero or one active task adapter per request [R13][R16].

- Merge DAPT and general legal SFT into a stable legal backbone when promoted.
- Keep one workflow-specific LoRA in BF16 or FP16 at runtime initially.
- Record the exact base hash, target modules, rank, alpha, dtype, and conversion revision.
- Adapter stacking and heterogeneous multi-LoRA batching are research features, not v1 assumptions.
- Multiple-adapter support is promoted only after Mac/NVIDIA output parity, memory accounting, and scheduling tests.

## 7. Training and Adaptation Plan

### 7.1 Training hierarchy

Always use the cheapest adaptation that achieves the target:

1.  Prompt and structured schema baseline.

2.  Retrieval and deterministic preprocessing.

3.  Supervised fine-tuning or task LoRA.

4.  Distillation from a stronger teacher.

5.  PEFT-DAPT pilot using LoRA or QLoRA to test whether domain adaptation has signal.

6.  Full-parameter DAPT only if the pilot and identical-SFT ablation justify its additional compute and forgetting risk.

7.  Full-parameter task tuning only if adapter-based methods fail and funding permits.

### 7.2 Stage A: baseline evaluation

Before training anything:

- Evaluate the unmodified target model.

- Evaluate a larger comparison model under zero-shot and few-shot settings.

- Freeze the test set.

- Record prompt templates and exact revisions.

### 7.3 Stage B: supervised task adaptation

Initial tasks:

- ContractNLI: entailment, contradiction, not mentioned, and evidence spans \[R8\].

- CUAD subset: assignment, change of control, governing law, termination, confidentiality, indemnification, exclusivity, and non-compete \[R7\].

Output should be structured:

    {
      "label": "contradiction",
      "evidence": [
        {"node_id": "sec_12_4", "start": 113, "end": 411}
      ],
      "confidence": 0.91
    }

### 7.4 Stage C: distillation

Use a stronger teacher to create:

- Hard negatives.

- Exception-heavy clauses.

- Cross-reference questions.

- Structured explanations.

- Adversarial wording variants.

- Draft-model alignment data.

Guardrails:

- Teacher outputs must not enter the held-out test set.

- Teacher labels should be filtered by deterministic consistency checks.

- Human-annotated public benchmark labels remain the primary quality measure.

### 7.5 Stage D: legal domain-adaptive pretraining

Data collection, cleaning, contamination controls, and a tiny pipeline smoke test may begin early. A promoted DAPT claim requires an SFT-only control and an identical downstream SFT recipe.

Use precise terminology:

- **PEFT-DAPT:** next-token domain training through LoRA or QLoRA while the base is frozen.
- **Full DAPT:** next-token domain training that updates the full model parameters.
- A merged PEFT adapter is a deployable derivative, but it must not be described as scientifically equivalent to full-parameter DAPT.

Start with a small, controlled token budget and ablate:

- Base model.
- Base + identical legal SFT.
- Base + PEFT-DAPT only.
- Base + PEFT-DAPT + identical legal SFT.
- Full DAPT + identical SFT only if the PEFT pilot justifies it.

The first corpus is contract-focused SEC EDGAR exhibits with benchmark-family exclusions. Court opinions, statutes, regulations, and drafting manuals are separate later corpus experiments rather than being mixed indiscriminately into v1.

Do not assume DAPT helps every task. It can cause catastrophic forgetting, shift assistant behavior, or fail to justify its compute cost.

### 7.6 Stage E: draft-model alignment

The draft model’s purpose is high target-token acceptance, not independent intelligence.

Train or distill it on:

- Target-model continuations.

- Legal structured outputs.

- Contract quotations.

- Common memo language.

- Exact JSON schemas.

Measure:

- Acceptance rate.

- Accepted tokens per target verification pass.

- Draft overhead.

- Net end-to-end decode speedup.

### 7.7 Data governance and training reproducibility

Every training example must have:

- Source identifier and immutable content hash.

- License or use-rights classification.

- Collection and transformation history.

- Train/validation/test membership.

- PII and confidential-data status.

- Teacher model, prompt, sampling configuration, and output hash for synthetic examples.

Rules:

- Do not train on private client material in the project prototype.

- Do not rely on hidden chain-of-thought data. Distillation targets should be final labels, structured explanations, evidence spans, logits where legitimately available, or concise auditable rationales.

- Deduplicate at document, paragraph, and near-duplicate semantic levels before splitting.

- Split by source document family, not by random clause, to prevent near-duplicate leakage.

- Run memorization and canary-extraction tests on every promoted adapter or checkpoint.

- Preserve a reproducible dataset manifest; no training run may reference an unversioned folder of files.

## 8. The 500-Page Document and Retrieval Architecture

### 8.1 Core rule

Never depend on placing the entire 500-page document into the generative model context.

The complete document is the **virtual address space**. The active evidence context is the **physical working set**. Retrieval is the page-fault handler: it resolves the smallest legally complete evidence package needed for the current query.

The target model should not be asked to act as the parser, search engine, amendment resolver, definition index, and answer generator simultaneously.

### 8.2 Document compilation pipeline

    PDF / DOCX / text bundle
              |
              v
    File validation and deduplication
              |
              v
    Text, layout, tables, OCR, page coordinates
              |
              v
    Section-first legal hierarchy
              |
              v
    Bounded subsection / paragraph leaves
              |
              v
    Direct maps + BM25 + semantic multi-vector index
              |
              v
    Typed legal graph: definitions, references, exceptions, amendments
              |
              v
    Optional exhaustive section-level specialist pass
              |
              v
    Compiled .lawdoc artifact

Compilation is allowed to be relatively expensive because it is amortized across repeated questions. Query-time work must be bounded, observable, and cancelable.

### 8.3 Legal document intermediate representation

    struct LawDocument {
        document_id: DocumentId,
        content_hash: [u8; 32],
        pages: Vec<PageRecord>,
        nodes: Vec<DocumentNode>,
        definitions: Vec<DefinitionEdge>,
        references: Vec<ReferenceEdge>,
        versions: Vec<VersionLink>,
        indexes: IndexManifest,
    }

    struct DocumentNode {
        node_id: NodeId,
        node_type: NodeType,
        address: LegalAddress,
        parent: Option<NodeId>,
        children: Vec<NodeId>,
        previous: Option<NodeId>,
        next: Option<NodeId>,
        page_start: u32,
        page_end: u32,
        source_spans: Vec<SourceSpan>,
        heading: Option<String>,
        text: String,
        token_count: u32,
        authority_status: AuthorityStatus,
    }

Node types:

- Title.

- Recital.

- Article.

- Section.

- Subsection.

- Clause or enumerated paragraph.

- Definition.

- Table.

- Exhibit.

- Schedule.

- Footnote.

- Signature block.

### 8.4 Section-first segmentation

The primary retrieval unit is the legal hierarchy, not an arbitrary fixed-token chunk.

Algorithm:

1. Detect articles, sections, subsections, enumerated paragraphs, headings, tables, exhibits, and schedules.

2. Build stable legal addresses such as `12.4(b)(ii)` and direct parent/child/sibling links.

3. Keep each natural legal node intact when it fits the model and index limits.

4. Split an oversized node only at lower-level legal boundaries, then paragraph or sentence boundaries.

5. Use a two-pointer or sliding-window utility only to enforce maximum token size after semantic boundaries are known.

6. Preserve the parent section and exact source coordinates for every leaf.

7. Store definitions and references as graph edges rather than blindly duplicating their full text into every chunk.

A direct question about Section 12.4 should resolve through the section map without neural retrieval.

### 8.5 Indexes produced at compilation

Every `.lawdoc` should contain parallel indexes with different strengths:

1. **Direct address maps**
   - Section number to node.
   - Defined term to definition node.
   - Exhibit, schedule, amendment, party, date, and citation maps.

2. **Exact phrase and positional index**
   - Normalized phrase to nodes and offsets.
   - Useful for quotations, citations, defined terms, amounts, deadlines, and repeated language.

3. **BM25 inverted index**
   - Term to postings list with node frequency, positions, and document statistics.
   - Optimized for rare legal terms and exact wording.

4. **ColBERT-style late-interaction index**
   - Compressed contextual vectors for tokens in each node.
   - Optimized for paraphrases and multi-concept semantic matching without collapsing an entire section into one vector [R10][R11].

5. **Optional single-vector dense index**
   - Cheaper semantic baseline and fallback.
   - Retained until ColBERT demonstrates sufficient recall-per-millisecond improvement.

6. **Typed legal graph**
   - Hierarchy, definitions, cross-references, exceptions, conditions, amendments, supersession, precedence, and neighboring context.

7. **Optional classifications and summaries**
   - Clause type, parties, dates, obligations, permissions, prohibitions, and compact factual summaries.

Avoid a network vector database for the local prototype. Indexes should be local, versioned, memory-mapped where practical, and tied to one immutable document revision.

### 8.6 TTFT and time-to-first-evidence contract

The retrieval architecture exists to reduce target-model prefill, not merely to make search academically interesting.

    time_to_first_evidence = query_route
                           + candidate_retrieval
                           + graph_expansion
                           + evidence_compilation

    time_to_first_token = time_to_first_evidence
                        + target_prefill
                        + first_decode_step

Initial warm-query engineering targets, to be validated on the specific Mac:

- Direct section, definition, or exact-address lookup: p95 at or below 25 ms.

- BM25-only retrieval and fusion: p95 at or below 50 ms.

- Hybrid BM25 plus semantic retrieval plus graph expansion: p95 at or below 200 ms for a mounted single-document package.

- Context compilation: p95 at or below 30 ms after candidate retrieval.

- Time to first authoritative evidence in the GUI: target below 250 ms for ordinary focused queries after compilation.

- Targeted active context: ordinarily 2K–6K tokens.

- Complex multi-hop active context: ordinarily 4K–12K tokens.

These are provisional engineering gates, not public claims. The benchmark must report hardware, cold/warm state, corpus size, and cache state.

The UI should stream evidence cards as soon as retrieval completes, before the answer model produces its first token.

### 8.7 Adaptive query router

Do not run the most expensive retrieval pipeline for every query.

The router classifies a request into one of the following paths:

- **Direct address:** explicit section, definition, exhibit, schedule, amendment, page, or quoted text.

- **Lexical:** exact legal phrase, party name, amount, deadline, citation, or defined term.

- **Semantic focused:** natural-language paraphrase of one likely issue.

- **Multi-hop:** question likely requiring definitions, cross-references, conditions, or amendments.

- **Exhaustive:** every instance, absence, inconsistency, survival obligation, or package-wide inventory.

- **Hierarchical synthesis:** article, document, or package summary.

Fast-path policy:

    explicit address  -> direct lookup -> graph dependencies -> context compiler
    exact phrase      -> phrase/BM25 -> graph dependencies -> context compiler
    ordinary question -> BM25 + semantic in parallel -> fusion -> graph expansion
    exhaustive query  -> document-wide scan + coverage tracking -> synthesis

Generative query rewriting is not on the default TTFT-critical path. A large cross-encoder is not run over the whole document.

### 8.8 BM25 lexical retrieval

BM25 finds nodes containing important query terms. It is especially strong for:

- Capitalized defined terms.

- Party names and roles.

- Section identifiers and citations.

- Dates, monetary values, notice periods, and percentages.

- Exact phrases such as `prior written consent`.

- Negation-sensitive legal wording such as `may not`, `unless`, and `except`.

The index should retain token positions so exact phrases and proximity can be scored. Legal tokenization must preserve meaningful punctuation and identifiers such as `12.4(b)(ii)`, `UCC-1`, and defined-term capitalization.

BM25 is a required baseline because it is fast, inspectable, and frequently stronger than semantic retrieval on exact contract language [R9].

### 8.9 ColBERT-style transformer retrieval

ColBERT is a semantic retriever based on late interaction. Instead of compressing a complete query and section into one vector, it retains contextual token vectors.

For each query token, retrieval finds the best-matching token representation in a candidate node, then combines those token-level matches:

    score(query, node) = sum over query tokens of
                         max similarity to any node token

This allows matches such as:

    transfer        <-> assign
    purchaser       <-> buyer
    related company <-> affiliate
    merger          <-> change of control

ColBERT should be used to recover semantically relevant nodes that BM25 misses, especially when a query contains several legal concepts or uses different wording from the agreement.

Design constraints:

- Document vectors are computed at compilation time.

- Query encoding happens once per semantic query.

- Index representations should be compressed and memory-mapped where possible.

- ColBERT must be benchmarked against a simpler one-vector dense retriever.

- It is optional on the direct and lexical fast paths.

- It is promoted only if its incremental complete-evidence recall justifies latency, memory, and index size.

- A Python ColBERT implementation is acceptable for offline evaluation, but a production fast path must use an exported ONNX/CoreML/TensorRT or native C++/Rust-compatible encoder and index scorer. The online architecture cannot silently depend on a resident Python retrieval service.

### 8.10 Candidate fusion

Direct lookup, BM25, and semantic scores are not on the same numerical scale. Begin with reciprocal-rank fusion rather than averaging raw scores:

    fused_score(node) = sum over retrievers of
                        1 / (constant + rank(node))

Rules:

- An exact section or definition match receives a deterministic priority bonus.

- Nodes found independently by several retrievers receive a consensus bonus.

- Current operative language outranks known superseded text.

- Candidate provenance is retained so the benchmark can identify which retriever contributed each evidence node.

- Fusion must be deterministic for pinned index and query revisions.

A learned fusion model may replace the initial rule only after enough labeled query-evidence pairs exist.

### 8.11 Deterministic legal graph expansion

Retrieval identifies likely starting nodes. Graph expansion retrieves the provisions that control, modify, or complete those nodes.

Required edge types:

- `PARENT_OF` and `CHILD_OF`.

- `PREVIOUS` and `NEXT`.

- `DEFINES` and `USES_DEFINITION`.

- `REFERENCES` and `REFERENCED_BY`.

- `GENERAL_RULE` and `EXCEPTION_TO`.

- `CONDITION_OF`.

- `AMENDS`, `SUPERSEDES`, and `RESTATES`.

- `HAS_PRECEDENCE_OVER`.

- `ATTACHED_AS_EXHIBIT` and `INCORPORATES`.

Expansion policy is rule-based:

1. Include the parent heading and enough parent text to interpret a matched leaf.

2. Resolve every defined term materially used by the candidate.

3. Follow explicit cross-references that can change the result.

4. Retrieve relevant exceptions, conditions, and provisos.

5. Replace superseded text with current operative language while retaining the version path for audit.

6. Include bounded neighboring context when a clause begins with anaphora such as `notwithstanding the foregoing`.

7. Stop at a configured depth, token budget, or convergence criterion.

8. Escalate when required edges are unresolved, cyclic, conflicting, or parser confidence is below threshold.

The graph traversal is deterministic even when an ingestion-time classifier produced an edge probabilistically. Every inferred edge must retain extraction method and confidence.

### 8.12 Context compiler

The context compiler converts fused candidates and graph dependencies into the smallest self-contained evidence package.

Responsibilities:

- Remove exact and semantic duplicates.

- Replace superseded nodes with operative versions.

- Preserve the general rule with every relevant exception and condition.

- Include only definitions actually needed by the question.

- Preserve source order unless a typed dependency order is clearer.

- Attach stable node IDs, page references, and source offsets.

- Reserve token budget for system instructions, question, schema, and output.

- Prefer complete legal units over arbitrary truncation.

- Return a reason when a required dependency cannot fit.

Example output package:

    EvidencePackage {
        primary_nodes: [sec_12_4],
        dependencies: [def_affiliate, sec_12_7, amendment_2_sec_4],
        omitted_candidates: [...],
        token_count: 3472,
        coverage_mode: Focused,
        graph_paths: [...],
    }

N-gram speculation may use only the active evidence package and generated output as its primary proposal pool. It must not silently draft from non-retrieved pages that were outside the model's evidence boundary.

### 8.13 Query plan types

**Targeted lookup**

- Resolve direct addresses first.

- Run BM25 and semantic retrieval only if needed.

- Expand definitions and references.

- Compile a 2K–6K evidence package.

- Run the target model once.

**Exhaustive issue search**

- Run lexical, semantic, and clause-classifier scans over every in-scope node.

- Track node-level coverage and parser failures.

- Expand dependencies for every retained candidate.

- Analyze candidates in batches.

- Deterministically combine findings.

**Whole-document summary**

- Clause summaries -> section summaries -> article summaries -> final synthesis.

- Preserve source links at every level.

**Multi-hop reasoning**

- Start from fused candidate nodes.

- Follow definitions, exceptions, conditions, amendments, and referenced sections.

- Stop at a bounded graph depth or convergence criterion.

- Escalate if evidence conflicts or graph expansion exceeds budget.

### 8.14 .lawdoc package

    agreement.lawdoc/
    ├── manifest.bin
    ├── original/
    ├── nodes.bin
    ├── source_map.bin
    ├── address_maps.bin
    ├── phrase_index.bin
    ├── bm25_index/
    ├── colbert_index/
    ├── dense_index.bin
    ├── legal_graph.bin
    ├── definitions.bin
    ├── references.bin
    ├── versions.bin
    ├── classifications.bin
    ├── summaries.bin
    └── compilation_report.json

Individual index files may be absent when a package is compiled in a reduced mode. The manifest records every component, model revision, tokenizer, parser, build configuration, and content hash.

The package must be content-addressed, versioned, and rebuildable.

### 8.15 Query safety contracts

The runtime must distinguish positive discovery from claims of absence.

- A targeted retrieval plan may return evidence that a provision exists.

- A targeted retrieval miss may only return `insufficient_coverage`; it may not conclude that a provision is absent.

- `not mentioned`, `no consent required`, `no conflicting clause`, and similar negative conclusions require an exhaustive plan over every in-scope node, including exhibits, schedules, amendments, OCR-failed pages, tables, and embedded attachments that were accepted into scope.

- Every exhaustive result includes a coverage certificate with node counts, skipped nodes, OCR failures, parser warnings, graph-expansion limits, and model/classifier versions.

- Any skipped material that could change the result forces a `review_required` or `insufficient_coverage` state.

### 8.16 Document-set and precedence semantics

The unit of analysis is a versioned document package, not necessarily one PDF. The graph must represent:

- Base agreements, amendments, joinders, side letters, schedules, exhibits, and incorporated documents.

- Effective dates and execution dates.

- Clause-level supersession and partial-sentence replacement.

- Explicit precedence clauses.

- Cross-document defined terms.

- Cycles and unresolved references.

Precedence resolution must be deterministic where the documents provide a rule and explicitly unresolved where they do not. The model may explain an unresolved conflict but may not silently choose a winner.

### 8.17 Incremental compilation and invalidation

- Re-adding an unchanged file is a no-op by content hash.

- Adding an amendment invalidates only affected graph nodes, summaries, classifications, retrieval entries, and caches.

- Parser, tokenizer, BM25 analyzer, embedding, ColBERT encoder, classifier, graph schema, or package-schema upgrades produce a new compilation revision rather than mutating the old package.

- A query is pinned to one immutable document-package revision from authorization through result commit.

- Index rebuilds use copy-on-write publication so a mounted query never observes a partially rebuilt index.

## 9. Inference and Decoding Architecture

### 9.1 Decode modes

    enum DecodeStrategy {
        Standard,
        NGram {
            min_match: u16,
            max_draft_tokens: u16,
        },
        DraftTarget {
            draft_model: ModelId,
            max_draft_tokens: u16,
        },
    }

### 9.2 When each mode applies

- **Workload:** Classification with \<100 output tokens; **Default strategy:** Standard

- **Workload:** Evidence quotation; **Default strategy:** N-gram speculation

- **Workload:** Structured extraction; **Default strategy:** Standard or n-gram

- **Workload:** 300–1,000 token explanation; **Default strategy:** Draft-target experiment

- **Workload:** Long memo generation; **Default strategy:** Draft-target if acceptance is high

- **Workload:** Severe memory pressure; **Default strategy:** Standard or n-gram

- **Workload:** Tokenizer mismatch; **Default strategy:** Standard

TensorRT-LLM supports multiple speculative methods, including n-gram and draft-target approaches \[R1\]. Its documentation specifically notes n-gram usefulness where output overlaps the prompt, such as document QA and summarization \[R1\]. llama.cpp also includes speculative decoding support for the local reference path \[R2\].

### 9.3 Adaptive speculation policy

The scheduler should predict net benefit using online measurements:

    expected_gain = saved_target_steps
                    - draft_compute_cost
                    - verification_overhead
                    - memory_pressure_penalty

Signals:

- Workflow type.

- Expected output length.

- Recent acceptance rate for this target/draft/adapter stack.

- Current memory pressure.

- Context length.

- Thermal state on Mac.

- Prompt n-gram overlap.

Disable speculation automatically when recent runs show regression.

### 9.4 Prefix and KV-cache policy

Cache keys must include:

- Model revision.

- Quantization revision.

- Adapter stack.

- System prompt version.

- Document package revision.

- Matter/security domain.

- Tokenizer revision.

Never reuse a cache entry across a security boundary.

### 9.5 Prefill and decode are separate optimization domains

Speculative decoding does not solve long-document ingestion or target prefill. Every benchmark and scheduler decision must separately report:

- Document compilation time.

- Retrieval and context-construction time.

- Target prefill time.

- Draft prefill time where applicable.

- Decode and verification time.

On a 24 GB unified-memory host, n-gram speculation should be tested before a second model because it adds less resident memory. Draft-target speculation is disabled by default until a workload-specific policy has enough observations to predict positive gain with confidence.

### 9.6 Runtime validation and SGLang baseline

SGLang is not a LawOS production dependency in the initial architecture. It is an optimized off-the-shelf NVIDIA serving and benchmarking baseline.

Use it to answer:

- How fast can the same model and quantization be served without LawOS's custom NVIDIA worker?
- Does TensorRT-LLM plus LawOS improve TTFT, TPOT, memory, or adapter behavior over another optimized runtime?
- Are reported gains merely improvements over unoptimized Transformers inference?

SGLang's benchmark tooling reports TTFT, inter-token latency, throughput, and speculative acceptance and can target both SGLang and TensorRT-LLM endpoints [R21]. The benchmark manifest must pin prompt construction, token IDs where supported, output length, concurrency, cache state, and quantization.

Transformers remains the training and reference-correctness implementation. SGLang is the optimized server baseline. TensorRT-LLM is the NVIDIA production and custom-kernel integration target.

## 10. LawOS Daemon Design

### 10.1 Rust daemon responsibilities

- Validate and authorize requests.

- Mount and unmount model packages.

- Mount and unmount document packages.

- Verify hashes and signatures.

- Schedule interactive and batch jobs.

- Select inference backend and decode strategy.

- Track memory and cache residency.

- Supervise worker processes.

- Maintain audit and benchmark events.

- Apply backpressure and cancellation.

### 10.2 Core types

    struct InferenceJob {
        id: JobId,
        security_domain: SecurityDomain,
        workflow: WorkflowId,
        model: ModelId,
        adapter: Option<AdapterId>, // v1: zero or one active runtime LoRA
        document: DocumentHandle,
        priority: Priority,
        deadline: Option<Instant>,
        token_budget: TokenBudget,
    }

    struct AuthorizedExecution {
        job: InferenceJob,
        allowed_nodes: NodeSet,
        allowed_adapters: AdapterSet,
        export_policy: ExportPolicy,
        capability_signature: Signature,
    }

The runtime accepts only AuthorizedExecution, never an unvalidated user request.

### 10.3 System-call-style API

    model.install(package)
    model.mount(model_id)
    model.unmount(model_id)

    adapter.install(package)
    adapter.mount(adapter_id)
    adapter.evict(adapter_id)

    document.compile(path)
    document.mount(document_id)
    document.unmount(document_id)

    context.create(security_domain)
    context.resolve(query_plan)
    context.snapshot()

    infer.submit(authorized_execution)
    infer.cancel(job_id)
    infer.wait(job_id)

    cache.inspect(scope)
    cache.evict(handle)
    benchmark.run(suite)

### 10.4 Rust macro scheduler

Scheduler classes:

- Interactive query.
- Exhaustive or hierarchical analysis.
- Batch compilation.
- Benchmark run.
- Adapter or model warmup.
- Background index rebuild.

The initial implementation is a custom Tokio-based scheduler with a durable SQLite/WAL job journal, priority queues, resource semaphores, worker event channels, and periodic telemetry. It is intentionally small but owns stable policy rather than being a throwaway FIFO daemon.

Effective dispatch score may include:

    class_priority
    + deadline_urgency
    + starvation_aging
    + model_residency_bonus
    + adapter_residency_bonus
    + document_or_prefix_cache_bonus
    - estimated_memory_pressure
    - thermal_penalty
    - backend_startup_cost

Scheduling policy:

1. Admission control estimates model weights, runtime workspace, adapter memory, prompt and maximum decode KV growth, retrieval working memory, and emergency headroom.
2. Deadline-aware interactive priority.
3. Cache- and model-affinity preference.
4. Compatible request coalescing only when the backend can exploit it.
5. Starvation prevention through aging.
6. Preemption only at safe request, compilation-stage, or backend-supported boundaries.
7. Once dispatched, llama.cpp or TensorRT-LLM owns token-level execution and continuous batching.

The scheduler may downshift by reducing active context, disabling a draft model, evicting a cold adapter/cache, or delaying batch work. It must reject explicitly before forcing severe swap or undefined GPU out-of-memory behavior.

### 10.5 Idempotency, retries, and terminal answer states

- Submitting the same idempotency key returns the existing job rather than creating duplicate work.

- Compilation and indexing steps are individually checkpointed and safe to retry.

- Inference retries are allowed only when they cannot create duplicate external effects; v0.x has no external action tools.

- A worker retry must preserve the authorized model, adapter, prompt, and document revisions.

- The daemon distinguishes infrastructure failure from an epistemic inability to answer.

Terminal answer states:

    enum AnswerState {
        Answered,
        AnsweredWithWarnings,
        InsufficientCoverage,
        ConflictingEvidence,
        ExternalLawRequired,
        UnsupportedDocument,
        Cancelled,
        SystemFailure,
    }

Only Answered and AnsweredWithWarnings may contain a legal conclusion. Other states return diagnostics and evidence collected so far without converting uncertainty into a conclusion.

## 11. MacBook Air Development Architecture

### 11.1 Hardware assumptions

- 24 GB unified memory.

- Fanless chassis.

- Apple Silicon and Metal, not CUDA.

- The exact chip generation should be recorded in benchmark metadata.

### 11.2 Initial local configuration

- Target: select between measured 3–4B and 7–8B candidates; 4-bit initially.

- Draft: optional ~0.6B model only after target-only and n-gram baselines.

- Active target context: 8K initially; test 16K later.

- Concurrency: one interactive target job.

- Document compilation: resumable background work.

- Backend: llama.cpp first. MLX-LM is an experimental Python comparison/training path; it is not the promoted daemon worker unless replaced by a non-Python MLX embedding.

- Document state: memory-mapped local artifacts and SQLite metadata.

### 11.3 Memory policy

Set explicit budgets:

    macOS and applications reserve       5–7 GB
    Target weights and runtime           measured hard limit
    Draft weights and runtime            measured hard limit
    Target + draft KV cache              bounded by context policy
    Document indexes                     memory-mapped where possible
    Emergency headroom                   at least 2 GB

The daemon should reject or downshift requests before macOS begins severe swap pressure.

### 11.4 Thermal policy

The MacBook Air can throttle under sustained load. Record:

- Cold-start benchmark.

- Warm sustained benchmark.

- Device temperature where available.

- Clock or throughput decay over time.

The scheduler can alternate compilation and inference or reduce batch size when sustained throughput falls.

## 12. Native GPU Runtime and Kernel Roadmap

### 12.1 Supported NVIDIA runtime architecture

TensorRT-LLM 1.2 removed the old TensorRT engine backend, `trtllm-build`, per-model checkpoint-conversion scripts, and the former engine-centric API. The supported path loads Hugging Face checkpoints through TensorRT-LLM's PyTorch backend. LawOS must not build new infrastructure around the removed engine workflow.

Initial `lawrt-nvidia` responsibilities:

- Run in a pinned NVIDIA/PyTorch/TensorRT-LLM container.
- Receive authorized, already-tokenized requests from `lawosd`.
- Load the exact Hugging Face checkpoint and optional single LoRA identified by immutable manifests.
- Own backend request scheduling, KV-cache allocation, quantized execution, and token generation.
- Emit streaming tokens and structured timing/cache metrics through the versioned LawOS protocol.
- Load versioned C++/CUDA custom operations only when their ABI and runtime compatibility are validated.
- Expose health, CUDA-device, memory, runtime-version, and capability reports before accepting work.

`lawosd` remains authoritative for security, model/document permissions, prompt-token identity, deadlines, job state, cache namespace, and audit events. The NVIDIA worker may be replaced without changing those contracts.

A native C++ `llama.cpp` CUDA worker is retained as:

- A portable fallback when TensorRT-LLM API churn blocks integration.
- A non-Python systems baseline.
- A way to test LawOS process, scheduling, prompt, and cache contracts independently of TensorRT-LLM.

### 12.2 NVIDIA benchmark matrix

Every NVIDIA claim must compare the same checkpoint, prompt tokens, cache state, output length, sampling mode, and concurrency across:

1. Transformers/PyTorch reference inference for correctness.
2. SGLang as the optimized external server baseline.
3. TensorRT-LLM's supported PyTorch backend.
4. Optional llama.cpp CUDA native C++ baseline.
5. TensorRT-LLM plus the LawOS custom CUDA operation, only after integration.

Do not report a systems win against only raw Transformers.

### 12.3 Direct-to-CUDA development progression

Triton is not part of the required path. The project goes directly from a mathematical reference to CUDA C++, adding CUTLASS/CuTe only when the operation is matrix-heavy enough to justify them.

**Before NVIDIA access, on the Mac:**

1. Write a CPU or PyTorch correctness reference.
2. Generate deterministic fixtures and randomized test specifications.
3. Prototype the same algorithm in MSL through MLX custom Metal kernels when useful for learning and early profiling.
4. Write CUDA headers, `.cu` source, CMake configuration, benchmark harnesses, and expected tolerances without claiming execution or performance.
5. Keep algorithmic contracts backend-neutral so MSL and CUDA implementations can share fixtures.

**On the NVIDIA machine:**

1. Environment smoke test: vector add, CUDA error handling, CMake, CUDA events, and Nsight capture.
2. First serious kernel: fused residual add plus RMSNorm.
3. LawOS-specific intermediate kernel: RoPE plus GQA-aware KV-cache write or another profile-supported cache movement operation.
4. LoRA residual path: low-rank `B(A(X))`, scaling, and accumulation without unnecessary temporaries.
5. Quantized-linear-plus-LoRA experiment after the preceding kernels and quantized layout tests are correct.
6. CUTLASS/CuTe implementation for GEMM/tensor-core-heavy paths when handwritten CUDA is no longer the right abstraction.
7. Compare with PyTorch-compiled, cuBLAS/cuBLASLt, CUTLASS, llama.cpp, SGLang, and TensorRT-LLM built-in paths as applicable.
8. Integrate through a pinned native extension or controlled side path only after standalone correctness and profiling pass.
9. Re-run complete legal workloads and retain the custom path only if end-to-end gates pass.

### 12.4 Kernel selection policy

CUDA work is mandatory, but the production operator is profile-selected. The initial learning sequence is fixed; the final promoted operator is not.

Candidate operations:

- Fused residual add plus RMSNorm.
- RoPE plus paged/GQA KV-cache write.
- KV-cache quantization, copy, or dequantized attention support.
- LoRA residual epilogue and small-rank GEMM.
- Fused quantized linear plus one LoRA update.
- Structured-output sampling or grammar-mask fusion.
- N-gram candidate verification.
- Long-prefill specializations.

Do not begin by rewriting full attention, FlashAttention, paged attention, continuous batching, or a complete transformer engine. Mature implementations are difficult to beat and would delay the legal-system proof.

### 12.5 Mandatory CUDA portfolio milestone versus production promotion

Two success levels are separate:

1. **CUDA research milestone — mandatory**
   - Implement at least one correct CUDA/CUTLASS/CuTe operator.
   - Include deterministic and randomized correctness tests, shape sweeps, CUDA-event microbenchmarks, roofline-relevant metrics, Nsight traces, and comparison with a strong existing implementation.
   - Preserve the operator as a reproducible artifact even when it is not promoted into the runtime.

2. **Production kernel promotion — conditional**
   - Integrate only when the operator remains a material bottleneck in the actual LawOS workload.
   - The implementation must remain compatible with the pinned runtime, supported CUDA-graph behavior, dynamic shapes, quantization, LoRA configuration, cancellation, and error recovery.
   - A microbenchmark win alone does not justify runtime complexity.

### 12.6 Kernel acceptance gates

- Numerical correctness within preregistered absolute and relative tolerances.
- Correctness for odd dimensions, tail elements, empty/small sequences, batch 1–4, required dtypes, and supported LoRA ranks.
- No benchmark-only shape specialization presented as general support.
- At least 20% operator-level improvement against a strong baseline.
- At least 8–10% end-to-end improvement on a frozen legal workload for production promotion.
- No legal-quality, exact-quote, number, negation, or evidence-span regression.
- Stable across repeated runs, warm and cold caches, clock states, and randomized inputs.
- No memory leak, out-of-bounds access, race, asynchronous error, or stale-output behavior after cancellation.
- Explicit compute-capability and CUDA/runtime compatibility manifest.

### 12.7 Apple Metal kernel track

MSL is the executable custom-kernel path on the Mac. It is a parallel learning and optimization track, not a substitute for the mandatory CUDA artifact.

Progression:

1. MLX custom Metal prototype for fast iteration.
2. Xcode/Metal profiling and correctness against the shared reference fixtures.
3. Port only worthwhile operations into ggml/Metal or another native non-Python worker path.
4. Measure tensor-copy, command-buffer, allocator, and synchronization overhead before claiming an inference improvement.
5. Maintain separate MSL and CUDA tuning; only the mathematical specification and tests are portable.

The first recommended MSL operation is fused residual add plus RMSNorm. RoPE plus KV-cache write is the second candidate. Quantized-linear-plus-LoRA is attempted only after simpler kernels and existing ggml Metal baselines are understood.

## 13. Retrieval, Verification, and Deterministic Components

### 13.1 Retrieval subsystem implementation

The local prototype uses a cascade rather than one universal retriever:

    QueryRouter
        +-- DirectLookupIndex
        +-- ExactPhraseIndex
        +-- BM25Retriever
        +-- DenseRetriever          // baseline and fallback
        +-- ColBERTRetriever        // optional high-recall semantic path
        +-- CandidateFusion
        +-- LegalGraphExpander
        +-- ContextCompiler

Recommended implementation choices:

- SQLite for metadata, manifests, job state, and audit references.

- Tantivy or another Rust-native Lucene-style engine for BM25 and positional phrase search.

- Flat exact semantic search for the first single-document prototype; HNSW or IVF only after measured corpus size requires approximate search.

- A small local query encoder. Document token vectors are generated during compilation and stored in the `.lawdoc` package.

- Memory-mapped index files and bounded page cache where practical.

- No required network vector database.

A cross-encoder may rerank the final 10–20 candidates in a maximum-quality mode, but it is not on the default fast path until its incremental evidence recall justifies its TTFT cost.

### 13.2 Retrieval result contract

Every candidate returned by retrieval must retain:

    struct RetrievalCandidate {
        node_id: NodeId,
        direct_match: bool,
        phrase_score: Option<f32>,
        bm25_rank: Option<u32>,
        semantic_rank: Option<u32>,
        fused_score: f32,
        matched_terms: Vec<TermMatch>,
        graph_origin: Option<GraphPath>,
        authority_status: AuthorityStatus,
    }

Every query trace records:

- Router decision.

- Retrievers invoked and skipped.

- Per-stage latency.

- Candidate count before and after fusion.

- Graph edges followed.

- Input token count before and after context compilation.

- Which retriever first surfaced each final evidence node.

This is required for both debugging and a defensible TTFT claim.

### 13.3 Evidence verification

Every final claim should map to one or more source spans.

Verification checks:

- Source node exists in the mounted document revision.

- Quoted text exactly matches or is marked as paraphrase.

- Evidence is authorized for this request.

- Cited section was not superseded by an amendment.

- Every materially used defined term or cross-reference is present or explicitly marked unresolved.

- The claim is supported by the evidence according to a verifier or deterministic rule.

- Structured output matches schema.

- A negative conclusion has an exhaustive coverage certificate.

### 13.4 Confidence and escalation

Return confidence components rather than a single opaque score:

    {
      "retrieval_coverage": 0.94,
      "dependency_completeness": 0.97,
      "evidence_support": 0.88,
      "model_confidence": 0.81,
      "cross_reference_complete": true,
      "conflict_detected": false,
      "decision": "return_with_review_flag"
    }

Escalate when:

- Relevant evidence may be missing.

- A required definition, cross-reference, or amendment cannot be resolved.

- Conflicting provisions exist.

- OCR quality is poor.

- Graph expansion reaches a limit.

- Model and verifier disagree.

- The question requires external law not in the package.

Confidence rules:

- Raw next-token probabilities or a self-reported confidence number are not treated as calibrated legal confidence.

- Coverage, retrieval, parser quality, dependency completeness, verifier agreement, and model correctness are calibrated separately on held-out data.

- A verifier that shares the same model family is treated as correlated evidence, not independent confirmation.

- Thresholds are selected on validation data for a defined loss function and frozen before test evaluation.

- The system must be allowed to abstain frequently during early versions.

## 14. Benchmark Design

### 14.1 Benchmark layers

**Layer 1: model-only quality**

Same evidence and prompt supplied to each model.

**Layer 2: system quality**

Each complete system may use its own retrieval, compilation, and verification pipeline.

**Layer 3: systems performance**

Measure identical workloads and output constraints.

### 14.2 Quality metrics

- Macro-F1.

- Per-class F1.

- Span precision, recall, and F1.

- Evidence exact match.

- Citation validity.

- Unsupported-claim rate.

- Material-clause recall.

- Retrieval recall@5 and recall@10.

- Complete-evidence recall, including required definitions, references, exceptions, and amendments.

- Dependency-resolution accuracy.

- Calibration error.

- Human-review acceptance for a small manually checked subset.

### 14.3 Systems metrics

- Time to first authoritative evidence.

- Time to first token.

- Query-router latency.

- Direct, lexical, semantic, fusion, graph-expansion, and context-compilation latency.

- Target prefill time and prefill input-token count.

- Decode tokens per second.

- Prefill tokens per second.

- p50, p95, and p99 latency.

- Peak resident memory.

- Peak unified memory or VRAM.

- Document compilation time.

- Query-after-compilation latency.

- Evidence-publication latency and percentage of queries where authoritative evidence appears before the first generated token.

- Context compression ratio: eligible document tokens divided by target prefill tokens.

- Cache-hit rate.

- Speculative acceptance rate.

- Energy per document or per 1,000 tokens where measurable.

- Thermal degradation over sustained runs.

### 14.4 Baseline matrix

**Retrieval and context baselines**

- **System:** Fixed 512-token chunks + one-vector dense retrieval; **Purpose:** Naive RAG baseline

- **System:** Section-only BM25; **Purpose:** Structural lexical baseline

- **System:** Section BM25 + one-vector dense retrieval; **Purpose:** Simple hybrid baseline

- **System:** Hierarchy + BM25 + deterministic legal graph; **Purpose:** Graph contribution

- **System:** Hierarchy + BM25 + ColBERT + legal graph; **Purpose:** Primary retrieval candidate

- **System:** Primary retrieval candidate + cross-encoder reranker; **Purpose:** Maximum-quality latency comparison

For retrieval-system comparisons, use the same target model, prompt contract, output limit, and evidence budget. Report both retrieval quality and final TTFT.

**Model and runtime baselines**

- **System:** Small target, zero-shot; **Purpose:** Raw small-model baseline

- **System:** Small target + retrieval; **Purpose:** Pipeline contribution

- **System:** Small target + SFT/LoRA; **Purpose:** Task adaptation contribution

- **System:** Small target + DAPT + SFT; **Purpose:** Continued-pretraining contribution

- **System:** Small target + full LawOS; **Purpose:** Complete specialist system

- **System:** Larger general model, zero-shot; **Purpose:** Primary external comparison

- **System:** Larger general model + same evidence; **Purpose:** Model-capability comparison

- **System:** Transformers reference inference; **Purpose:** Correctness and unoptimized development baseline

- **System:** SGLang on the same NVIDIA model/prompt; **Purpose:** Optimized serving baseline

- **System:** TensorRT-LLM BF16; **Purpose:** NVIDIA high-precision runtime baseline

- **System:** TensorRT-LLM backend-specific quant candidate; **Purpose:** Quantization contribution

- **System:** TensorRT-LLM built-in LoRA/plugin path; **Purpose:** Strong kernel/runtime baseline

- **System:** LawOS runtime with custom kernel; **Purpose:** Kernel contribution

### 14.5 Fairness and leakage controls

- Freeze model and dataset revisions.

- Hash train, validation, and test sets.

- Inspect likely pretraining contamination risk.

- Do not tune prompts on the test set.

- Report all excluded examples and reasons.

- Use identical output schemas where possible.

- Separate teacher-generated training data from evaluation data.

- Run multiple seeds for training-sensitive results.

- Publish failures, not only aggregate wins.

- Pre-register the baseline model list, parameter-size comparison, prompts, output limits, and primary metric before adaptation begins.

- Include a larger model with the same evidence, a larger model with the same complete LawOS retrieval pipeline, and an oracle-evidence upper bound. Do not compare a full specialist system only against a deliberately weak zero-shot prompt.

- Report bootstrap confidence intervals or another justified uncertainty estimate for quality deltas.

- Separate cold start, warm start, sustained thermal, and cache-warm runs.

- Report compilation cost separately and calculate the query count at which compilation amortizes.

- Clear or explicitly preserve caches according to the benchmark scenario; accidental cache warmth invalidates a run.

- Fix decoding parameters, seeds where supported, prompt templates, context limits, and output limits.

- Record nondeterminism and numerical tolerance rather than claiming bit-identical GPU output.

### 14.6 Long-package benchmark construction

Public clause datasets are not sufficient to prove 500-page behavior. Build a separate package-level evaluation set with permitted public agreements and amendments. It should include hidden material clauses, cross-document definitions, conflicting provisions, OCR-impaired pages, long schedules, and negative questions where the correct answer requires exhaustive coverage.

For each package, maintain:

- A manually verified inventory of material clauses and graph relationships.

- Positive and negative questions.

- Required evidence nodes.

- Known parser hazards.

- A package-level train/test isolation policy.

- A scoring rule that penalizes unsupported certainty more heavily than abstention.

### 14.7 Success criteria for the first public claim

A credible initial result requires all of:

1.  The small complete system beats at least one meaningfully larger open model on a fixed legal quality metric.

2.  The small system uses materially less memory.

3.  The result is reproducible from scripts and pinned revisions.

4.  The custom runtime optimization produces a measurable end-to-end speedup.

5.  The report clearly limits the claim to the tested task.

## 15. Security and Isolation Model

The project is not production-certified, but isolation should be part of the architecture from day one.

### 15.1 Security domains

A security domain represents a firm, matter, or benchmark namespace.

Every artifact and cache entry belongs to one domain:

- Document package.

- Retrieval index.

- Prompt cache.

- KV cache.

- Adapter.

- Audit log.

### 15.2 Capability rules

- Raw IDs are not sufficient to access resources.

- The daemon returns scoped handles after authorization.

- Workers cannot mount arbitrary files.

- Backend responses include the capability and revision IDs used.

- Cache reuse requires exact domain compatibility.

### 15.3 Prompt-injection defense

Documents are untrusted input. The compiler and runtime should:

- Separate document text from system instructions.

- Mark source text using structured fields.

- Reject document instructions that attempt to alter runtime policy.

- Constrain outputs to schemas.

- Avoid tools or external actions in the first version.

- Test adversarial clauses explicitly.

### 15.4 Parser, model, and update supply-chain security

- Treat PDF, DOCX, image, model, tokenizer, adapter, and index files as untrusted.

- Run complex parsers in restricted worker processes with CPU, memory, wall-clock, file-count, and output-size limits.

- Reject path traversal, symlink escapes, decompression bombs, recursive attachments, malformed object graphs, and unexpectedly huge images.

- Do not execute arbitrary model repository code in the runtime. trust_remote_code-style behavior is prohibited for promoted packages.

- Every promoted model and adapter package includes hashes, license metadata, dependency manifest or SBOM, compatible runtime versions, and a signature.

- Default network policy is no outbound access during document compilation and inference.

- Update bundles are staged, verified, benchmarked, and atomically activated with rollback.

### 15.5 Sensitive logging and local storage

- Audit logs contain identifiers and hashes by default, not full prompts, document text, or generated answers.

- Debug-content logging requires an explicit development flag and separate retention policy.

- Crash dumps and profiler traces are treated as potentially sensitive because they may contain token IDs or memory fragments.

- Temporary files are created with restrictive permissions and securely removed where the platform supports it.

- Encryption at rest is delegated to the host platform initially, but LawOS records whether the artifact store is on an encrypted volume.

## 16. Edge Cases and Required Behaviors

### 16.1 Document ingestion edge cases

- **Edge case:** Scanned PDF; **Required response:** OCR fallback and quality score

- **Edge case:** Mixed scanned and digital pages; **Required response:** Per-page extraction strategy

- **Edge case:** Broken reading order; **Required response:** Layout-aware parser or manual flag

- **Edge case:** Tables across pages; **Required response:** Preserve row/column continuity where possible

- **Edge case:** Rotated pages; **Required response:** Normalize before OCR

- **Edge case:** Duplicate pages; **Required response:** Detect hashes and record duplicates

- **Edge case:** Password-protected file; **Required response:** Fail clearly; never bypass protection

- **Edge case:** Corrupted PDF; **Required response:** Partial recovery with explicit missing-page report

- **Edge case:** Embedded attachments; **Required response:** List separately; do not silently ingest

- **Edge case:** Handwritten annotations; **Required response:** Mark unsupported or OCR separately

### 16.2 Legal-structure edge cases

- Defined term appears after first usage.

- Clause incorporates an exhibit by reference.

- Amendment supersedes only one sentence.

- Conflicting clauses in main agreement and schedule.

- “Notwithstanding” language reverses a general rule.

- Exceptions nested several levels deep.

- Assignment and change-of-control are treated differently.

- Multiple governing-law provisions for different schedules.

- Tables contain operative terms.

- Signature date differs from effective date.

### 16.3 Model edge cases

- Structured output is invalid.

- Model invents a section number.

- Evidence span is real but does not support the conclusion.

- Small model confidently misses an exception.

- LoRA degrades base behavior.

- Adapter was trained for a different base revision.

- Quantization causes task-specific quality loss.

- Model upgrade changes tokenizer behavior.

### 16.4 Runtime edge cases

- Draft model is slower than expected.

- Speculative acceptance collapses under a new LoRA.

- Both models fit but create memory-bandwidth contention.

- Target context causes swap pressure.

- Worker crashes mid-stream.

- User cancels while GPU work is in flight.

- Cache entry is stale after model or document update.

- Thermal throttling invalidates a benchmark.

- CUDA kernel works for one shape and fails for another.

- Engine compilation differs across GPU architectures.

- TensorRT-LLM runtime/API revision removes or changes an integration surface; pin the container, maintain protocol-level conformance tests, and keep the llama.cpp CUDA fallback.

- A Python NVIDIA worker starts successfully but imports a mismatched CUDA, PyTorch, or custom-op ABI; fail capability negotiation before loading a model.

- GPU quota or regional capacity is unavailable; all Mac milestones remain unblocked and NVIDIA experiments remain replayable from prepared manifests.

- Driver, container CUDA, and compiled extension versions are incompatible.

- CUDA context is lost after a driver reset, host event, or illegal memory access; mark all worker handles and backend KV handles invalid and restart the worker.

- CUDA launch reports an asynchronous error after the apparent call site; synchronize at test boundaries and preserve the first failing operation in diagnostics.

- A custom operation works eagerly but fails under CUDA graphs, `torch.compile`, dynamic shapes, mixed precision, or cancellation.

- MSL and CUDA implementations pass ordinary cases but diverge on tail shapes, NaNs, subnormals, accumulation order, or quantized scale layout.

- Kernel benchmarks accidentally include first-run compilation/JIT or exclude it inconsistently; report cold-start and steady-state results separately.

- Kernel benchmarks run at different thermal or clock states; record clocks/power and randomize comparison order.

- Model or adapter shape changes invalidate hard-coded kernel assumptions; capability checks must reject unsupported dimensions rather than corrupt memory.

- GPU OOM occurs after partial allocation; release all request-owned buffers and prove the next request succeeds without restarting when the backend permits recovery.

### 16.5 Additional document and legal edge cases

- DOCX tracked changes, comments, hidden text, fields, and unresolved revisions.

- A visually redacted PDF whose underlying text layer still contains the redacted content.

- Headers, footers, watermarks, and Bates stamps repeated on every page and mistaken for operative text.

- Unicode homoglyphs, zero-width characters, unusual ligatures, and OCR substitutions that change legal meaning.

- Multiple documents define the same term differently.

- Cross-reference cycles and references to missing sections.

- A schedule silently modifies a base-agreement representation.

- A side letter applies only to one party or one transaction stage.

- An amendment becomes effective only after a condition that may not have occurred.

- A table cell, image, footnote, or handwritten annotation contains the only operative exception.

- Near-duplicate agreements differ by one material word.

- The question itself is ambiguous about jurisdiction, party, effective date, or document version.

### 16.6 Storage, process, and UI edge cases

- Disk fills during OCR, model download, index build, or atomic commit.

- The machine sleeps, loses power, or reboots during compilation.

- A worker exits after producing output but before the daemon commits the result.

- The daemon restarts while a worker from the prior generation is still alive.

- A stale GUI reconnects and displays an obsolete job state.

- A user issues cancellation at the same moment a job completes.

- A capability expires while a queued job is waiting.

- An index schema is newer than the running daemon.

- A model package is valid but incompatible with the installed runtime, GPU architecture, tokenizer, chat template, RoPE configuration, or adapter shape.

- Memory pressure appears after admission because another process allocates unified memory.

- The draft and target fit in memory but reduce each other’s bandwidth enough to regress latency.

- A benchmark run accidentally reuses a prompt, KV, document, or OS file cache that the baseline did not receive.

### 16.7 Training and evaluation edge cases

- Near-duplicate clauses appear across train and test documents.

- The teacher model has seen the public benchmark or reproduces benchmark wording.

- Synthetic examples overwhelm the distribution of real examples.

- LoRA training improves aggregate F1 while destroying recall on rare but material exceptions.

- Quantization changes only one critical class enough to make the aggregate metric misleading.

- Adapter weights memorize sensitive or uniquely identifying strings.

- Prompt tuning happens informally after viewing test failures.

- A large baseline refuses or produces verbose prose while the specialist is constrained to JSON; scoring must normalize this fairly.

- An apparent speedup comes from shorter outputs rather than faster execution.

### 16.8 Required test strategy

Every listed edge case should become either a fixture, property, fuzz target, or fault-injection test.

Minimum suites:

- Golden document fixtures with expected hierarchy and source spans.

- Property-based tests for graph invariants, capability isolation, cache keys, and artifact round-trips.

- Fuzzing for PDF/DOCX ingestion boundaries, protobuf decoding, manifest parsing, and custom operators.

- Worker-chaos tests that kill processes at every lifecycle transition.

- Disk-full and partial-write simulation.

- Cross-domain cache-poisoning tests.

- Model/adapter/tokenizer incompatibility tests.

- Kernel randomized shape, dtype, alignment, and numerical-tolerance tests.

- Long-running thermal and memory-pressure tests.

- Deterministic replay tests from benchmark manifests.

### 16.9 Artifact schema migration

Every .lawdoc, model package, adapter package, and audit event has a schema version. Readers either migrate through explicit tested steps or reject the artifact. Silent best-effort interpretation is prohibited. Migrations are immutable transformations that create a new content hash and preserve the original artifact for rollback.

### 16.10 Required fallback hierarchy

    Optimized path fails
          |
          v
    Disable speculation
          |
          v
    Use standard runtime kernels
          |
          v
    Reduce context or batch size
          |
          v
    Use Mac/reference backend
          |
          v
    Return explicit unsupported or review-required result

The system must prefer a slower correct path over a fast silent failure.

## 17. Repository Structure

    lawos/
    ├── Cargo.toml
    ├── os/
    │   ├── daemon/
    │   ├── scheduler/
    │   ├── capabilities/
    │   ├── artifact_store/
    │   ├── cache_manager/
    │   ├── document_manager/
    │   ├── worker_supervisor/
    │   └── audit/
    │
    ├── runtime/
    │   ├── common/
    │   ├── mac/
    │   └── nvidia/
    │       ├── executor/
    │       ├── memory/
    │       ├── adapters/
    │       └── sampling/
    │
    ├── kernels/
    │   ├── reference/
    │   ├── metal/
    │   │   ├── mlx_prototypes/
    │   │   └── ggml_integration/
    │   ├── cuda/
    │   │   ├── smoke/
    │   │   ├── rmsnorm_residual/
    │   │   ├── rope_kv_write/
    │   │   ├── lora_residual/
    │   │   └── fused_quant_lora/
    │   ├── common_fixtures/
    │   ├── tests/
    │   └── benchmarks/
    │
    ├── document/
    │   ├── parser/
    │   ├── ir/
    │   ├── graph/
    │   ├── indexes/
    │   └── compiler/
    │
    ├── training/
    │   ├── datasets/
    │   ├── sft/
    │   ├── lora/
    │   ├── distillation/
    │   ├── continued_pretraining/
    │   └── quantization/
    │
    ├── evaluation/
    │   ├── quality/
    │   ├── systems/
    │   ├── reports/
    │   └── baselines/
    │
    ├── tests/
    │   ├── fixtures/
    │   ├── fuzz/
    │   ├── chaos/
    │   └── security/
    ├── proto/
    ├── cli/
    ├── ui/
    ├── docs/
    └── scripts/

## 18. Phased Build Plan

### Phase 0 — Research contract and benchmark freeze

**Goal:** define the exact claim before implementation expands.

Deliverables:

- One-page research hypothesis.

- Fixed CUAD subset and ContractNLI splits.

- Larger-model baselines selected.

- Exact quality and systems metrics.

- Reproducibility manifest.

- Versioned `InferenceBackend` protobuf contract with mock, llama.cpp, TensorRT-LLM, and benchmark-server capability fields.

- Architecture freeze stating: llama.cpp/Metal is the Mac product backend; MSL is the Mac kernel path; TensorRT-LLM PyTorch is the initial NVIDIA LawOS worker; SGLang is the external NVIDIA baseline; CUDA C++ is mandatory; Triton is excluded from the required path.

- Pinned repository toolchains, lockfiles, formatting, Linux CI, and artifact-directory conventions.

- A local feasibility spike that measures candidate target models at 4K, 8K, and 16K context, with and without n-gram speculation.

- A parser spike on at least one difficult 100+ page agreement.

Exit gate:

- Another person could read the protocol and know exactly what constitutes a win, and at least one target model plus parser configuration is demonstrably feasible on the 24 GB Mac.

### Phase 1 — Rust daemon and mock OS

**Goal:** prove the OS abstractions before model complexity.

Deliverables:

- lawosd daemon.

- Unix socket/protobuf protocol.

- Model, adapter, document, and job handles.

- Capability checks.

- Mock inference worker.

- Scheduling and cancellation tests.

- Explicit macro-scheduler/backend-token-scheduler contract tests.

- Audit event stream.

Exit gate:

- End-to-end requests pass through authorization, scheduling, worker execution, and audit without a real model.

### Phase 2 — Mac local target model

**Goal:** select and mount the smallest quantized target that meets the frozen quality and memory gate locally.

Deliverables:

- llama.cpp backend adapter.

- Model package installer.

- Streaming token responses.

- Memory and latency telemetry.

- Fixed 8K context baseline plus 4K/16K comparison; record why the selected target won the Pareto gate.

- GGUF quantization tournament: legal-imatrix Q4_K_M, Q5_K_M, and Q6_K/high-precision control.

Exit gate:

- Reproducible local inference with pinned model and quantization revision.

### Parallel Native Kernel Track A — Metal preparation and direct CUDA

**Goal:** make native GPU programming a central, early track while keeping the legal product build unblocked by NVIDIA quota.

**Mac deliverables before NVIDIA access:**

- Shared mathematical references and deterministic fixtures.
- MLX/MSL fused residual-plus-RMSNorm prototype.
- Optional RoPE-plus-KV-write MSL prototype after the first kernel is correct.
- CUDA CMake project, error utilities, benchmark utilities, kernel source scaffolding, and expected tolerance manifests.
- No NVIDIA performance claim from Mac-only work.

**NVIDIA deliverables when a temporary GPU is available:**

- Pinned CUDA/CMake/CUTLASS development container.
- Vector-add environment smoke test.
- GPU correctness harness with deterministic seeds and CPU/PyTorch references.
- NVTX instrumentation and Nsight Systems/Compute workflow.
- Fused residual-plus-RMSNorm CUDA kernel as the first serious operator.
- At least one LawOS-specific candidate: RoPE/KV write or LoRA residual.
- Shape sweeps matching the selected model dimensions, batch 1–4, and supported LoRA ranks.
- Roofline-oriented report separating memory bandwidth, launch overhead, occupancy, and arithmetic utilization.

Exit gate:

- Shared fixtures validate both the executable MSL prototype and at least one CUDA kernel when NVIDIA access exists.
- The CUDA kernel is correct across randomized shapes and has a reproducible comparison against a strong existing implementation. No production integration claim is required at this stage.

### Phase 3 — Document compiler and direct retrieval v1

**Goal:** compile contracts into `.lawdoc` artifacts with reliable legal addresses and fast deterministic retrieval.

Deliverables:

- PDF text, layout, page, and source-coordinate extraction.

- Article, section, subsection, clause, exhibit, schedule, and definition hierarchy.

- Stable legal addresses and direct section/definition maps.

- Positional exact-phrase and BM25 indexes.

- Typed graph edges for hierarchy, definitions, and explicit cross-references.

- Source maps and evidence viewer.

- Resumable compilation and copy-on-write package publication.

Exit gate:

- A 100+ page agreement compiles, remounts, resolves direct section and definition queries, and returns exact source spans.

- Warm direct and lexical query latency is recorded and meets the provisional p95 gate or has a documented bottleneck.

### Phase 4 — Hybrid retrieval, legal graph, and virtual context

**Goal:** answer targeted and exhaustive contract questions while minimizing prefill tokens and time to authoritative evidence.

Deliverables:

- Adaptive query router.

- BM25 and semantic retrieval running in parallel where needed.

- One-vector semantic baseline and ColBERT-style late-interaction candidate.

- Production-path decision for the semantic encoder; a Python-only ColBERT server cannot pass the phase gate.

- Versioned, checksummed, content-addressed persistence for promoted semantic node vectors; query-time service must not rebuild document embeddings after every restart.

- Reciprocal-rank fusion with retrieval provenance.

- Deterministic graph expansion for definitions, references, exceptions, conditions, amendments, and supersession.

- Token-budgeted context compiler.

- Immediate evidence streaming to GUI/CLI.

- Structured answers with citations, evidence verifier, and exhaustive coverage certificates.

- Retrieval benchmark comparing naive chunks, section BM25, hybrid dense, graph expansion, and ColBERT.

Exit gate:

- The system completes a ContractNLI-style request over a long document without sending the entire document to the model.

- The primary retrieval pipeline improves complete-evidence recall or final quality over section-only BM25 while remaining within its frozen TTFT budget.

- Time to first evidence, retrieval latency, graph latency, prefill tokens, and model TTFT are reported separately.

### Phase 5 — Specialist adaptation

**Goal:** beat the unmodified small-model baseline.

Deliverables:

- Training data pipeline.

- Task LoRA or SFT checkpoint.

- Quality report.

- Adapter package and compatibility checks.

Exit gate:

- Statistically meaningful gain over the frozen small-model baseline.

### Phase 6 — Draft model and adaptive speculation

**Goal:** accelerate long-form local generation without harming quality.

Deliverables:

- Qwen3 0.6B draft integration or equivalent.

- Standard, n-gram, and draft-target modes.

- Acceptance and latency telemetry.

- Automatic disable-on-regression policy.

Exit gate:

- Positive end-to-end speedup on at least one defined legal generation workload.

### Phase 7 — Continued pretraining experiment

**Goal:** determine whether legal-domain pretraining justifies its cost.

Deliverables:

- Clean legal corpus manifest.

- Small controlled PEFT-DAPT run, clearly labeled as LoRA/QLoRA DAPT rather than full-parameter DAPT.

- Four-way ablation.

- Catastrophic-forgetting checks.

Exit gate:

- Continue only if DAPT provides incremental value beyond SFT/retrieval.

### Phase 8 — NVIDIA runtime

**Goal:** reproduce the complete pipeline on an NVIDIA GPU using current supported runtime interfaces.

Deliverables:

- Isolated TensorRT-LLM PyTorch worker behind the LawOS backend protocol.
- Direct loading of the pinned Hugging Face checkpoint; no dependency on the removed `trtllm-build` engine workflow.
- SGLang benchmark baseline for the same model, prompt-token contract, cache state, and workload.
- Optional llama.cpp CUDA native C++ baseline.
- BF16 versus W4A16 AWQ tournament on A100; add FP8 only on natively supported hardware.
- Pinned container/runtime deployment manifest and custom-op ABI manifest.
- NVTX instrumentation and Nsight baseline report.
- Model, prompt, draft, adapter, output-schema, and quality parity with the Mac path within defined numerical expectations.
- Worker-crash, CUDA-context-loss, OOM, cancellation, and restart tests.

Exit gate:

- Same legal quality within expected numerical variation, complete systems metrics, successful capability negotiation, and reproducible cold/warm runs.

### Phase 9 — Profile-selected custom kernel

**Goal:** produce a mandatory, defensible CUDA systems artifact and determine through profiling whether it should replace a production runtime path.

Deliverables:

- Reference operator.

- Profile-selected kernel; fused quantized-LoRA remains the initial candidate.

- Randomized correctness suite.

- Operator and end-to-end benchmarks.

- Comparison against TensorRT-LLM's built-in plugin path.

- Runtime integration when the end-to-end gate passes; otherwise publish the kernel as an isolated research result with an honest non-promotion decision.

Exit gate:

- The CUDA research milestone is complete. Production promotion additionally meets the kernel acceptance gates defined in Section 12.4.

### Phase 10 — Public technical release

**Goal:** present a credible research and startup artifact.

Deliverables:

- Open-source core or reproducible benchmark package.

- Technical report.

- Two-minute demo.

- Benchmark dashboard.

- Architecture documentation.

- Security limitations.

- Startup landing page.

Exit gate:

- A technically sophisticated reviewer can reproduce the claim and understand its limits.

## 19. First 30 Days

### Week 1

- Freeze the initial target benchmark and baseline list.

- Run a model and memory feasibility tournament across at least two target sizes.

- Test one difficult contract through two parser candidates.

- Build the Rust workspace, protobuf protocol, and mock worker.

- Create a minimal Tauri/React shell that displays daemon health and job state.

- Record exact Mac hardware and baseline environment.

### Week 2

- Build the shared kernel-reference fixtures and an MLX/MSL fused residual-plus-RMSNorm prototype on the Mac.

- Prepare the pinned Google Cloud CUDA container and direct-CUDA CMake harness; run it only if credits/quota are available.

- Integrate the selected quantized llama.cpp target model through the native C/C++ worker.

- Add streaming, cancellation, and metrics.

- Benchmark memory at 4K, 8K, and 16K contexts.

- Select the practical local context limit.

### Week 3

- Build PDF extraction and source maps.

- Implement article, section, subsection, definition, exhibit, and schedule hierarchy.

- Compile a 100-page agreement.

- Add direct legal-address maps, exact phrase search, and BM25.

- Record warm direct-lookup and lexical-retrieval latency.

### Week 4

- Implement the adaptive query router, BM25 plus a simple semantic baseline, reciprocal-rank fusion, and deterministic definition/reference expansion.

- Implement the first token-budgeted context compiler and exhaustive-coverage answer contract.

- Stream evidence cards before generation and record time to first evidence separately from model TTFT.

- Run positive and negative ContractNLI-style examples.

- Kill the compiler and inference worker during test runs and verify recovery.

- Produce the first end-to-end retrieval, prefill, quality, coverage, and latency report.

- Add ColBERT only after the simple hybrid baseline exposes retrieval failures worth its latency and index cost.

## 20. Cost and Compute Strategy

### 20.1 Zero-cost work on the Mac

- Rust OS daemon.

- Document compiler.

- Retrieval and evidence graph.

- llama.cpp target inference.

- Benchmark harness.

- Small LoRA experiments where feasible.

- Model package and migration tooling.

- Speculative decoding experiments supported by local runtime.

### 20.2 Short external GPU sessions

Use free notebooks, university compute, hackathon credits, or startup credits for:

- LoRA training on larger checkpoints.

- DAPT pilots.

- TensorRT-LLM container/runtime bring-up, quantization, and custom-operation builds.

- CUDA development.

- Nsight profiling.

- Final NVIDIA benchmark runs.

### 20.3 Resource-request strategy

Do not request large GPU access with only an idea. First show:

- Working local system.

- Frozen benchmark.

- Baseline results.

- A precise GPU experiment plan.

- Estimated GPU-hours.

- Expected output artifact.

## 21. Startup and NVIDIA Inception Readiness

The Inception application should follow, not precede, technical proof.

Minimum readiness package:

- Incorporated company and working website as required by the program at application time.

- Local working demo.

- Reproducible benchmark.

- One NVIDIA runtime result.

- One custom-kernel experiment.

- Clear legal vertical and broader infrastructure thesis.

Positioning:

LawOS is a domain-specialized local inference operating system. It compiles massive private document sets into virtual context, serves quantized specialist models and adapters, and adaptively selects cache and speculative decoding strategies. Legal contract analysis is the first vertical proof.

Avoid positioning as only a legal chatbot or only a CUDA kernel project.

## 22. Major Risks and Mitigations

- **Risk:** Small model cannot beat larger model; **Mitigation:** Narrow the task, improve evidence pipeline, use distillation, and publish honest limits

- **Risk:** Public benchmark contamination; **Mitigation:** Add a newly assembled held-out set from permitted public documents

- **Risk:** Mac speculative decoding is slower; **Mitigation:** Make it adaptive and retain standard/n-gram fallbacks

- **Risk:** Continued pretraining is too expensive; **Mitigation:** Gate it behind SFT/retrieval ablations

- **Risk:** Custom kernel has no end-to-end value; **Mitigation:** Profile first and require an end-to-end gate

- **Risk:** PDF parsing dominates errors; **Mitigation:** Treat document compilation as a first-class benchmark

- **Risk:** Legal claims create liability; **Mitigation:** Frame as research and decision support; require evidence and review

- **Risk:** Model family becomes obsolete; **Mitigation:** Stable runtime interface and reproducible model package pipeline

- **Risk:** Too many technologies for one builder; **Mitigation:** Phase strictly and keep only one backend active at each milestone

- **Risk:** No NVIDIA access; **Mitigation:** Complete functional and quality proof locally; make CUDA work a later isolated track

- **Risk:** Negative answers are caused by retrieval misses; **Mitigation:** Require exhaustive plans and coverage certificates for absence claims

- **Risk:** Parser or model package is malicious; **Mitigation:** Sandbox parsers, prohibit arbitrary repository code, sign promoted artifacts

- **Risk:** Crash corrupts a document or model package; **Mitigation:** Transactional artifact commits, journals, checksums, and recovery tests

- **Risk:** Confidence score is misleading; **Mitigation:** Calibrate separate components and permit abstention

- **Risk:** Benchmark win is unfair or cherry-picked; **Mitigation:** Pre-register baselines, add same-pipeline large-model and oracle-evidence comparisons

- **Risk:** Two-model speculation exhausts memory bandwidth; **Mitigation:** Make draft optional and benchmark n-gram first

- **Risk:** GUI and CLI diverge; **Mitigation:** Keep all business logic in the daemon and use one versioned RPC contract

- **Risk:** A complex neural retrieval cascade improves recall but worsens TTFT; **Mitigation:** Adaptive routing, direct/BM25 fast paths, per-stage latency budgets, and promotion only on recall-per-millisecond gain

- **Risk:** Section-only retrieval misses controlling definitions, exceptions, or amendments; **Mitigation:** Mandatory typed graph expansion and dependency-completeness metrics

- **Risk:** ColBERT index size or query encoding pressures Mac memory; **Mitigation:** Compression, memory mapping, optional loading, one-vector fallback, and a benchmark-gated rollout

- **Risk:** The Rust scheduler duplicates backend token scheduling; **Mitigation:** Enforce the macro/request boundary and delegate batching, KV allocation, and token execution to llama.cpp or TensorRT-LLM

- **Risk:** “DAPT” results are overstated when only LoRA/QLoRA was trained; **Mitigation:** Label PEFT-DAPT and full DAPT separately in artifacts and reports

- **Risk:** MLX-LM silently introduces Python into the production path; **Mitigation:** Keep it experimental unless embedded through a non-Python MLX API

- **Risk:** Quantized artifacts drift across backends; **Mitigation:** Rebuild every artifact from one BF16 lineage and pin tokenizer, calibration, quantizer, runtime/container, custom-op ABI, and GPU-architecture revisions

- **Risk:** Custom fused LoRA kernel duplicates a mature TensorRT-LLM plugin and cannot win; **Mitigation:** Benchmark the built-in plugin first and preserve a mandatory educational CUDA milestone even if production promotion is rejected

- **Risk:** TensorRT-LLM API churn invalidates the planned integration; **Mitigation:** Pin the container, isolate it behind the backend protocol, avoid removed engine APIs, and retain llama.cpp CUDA plus SGLang baselines

- **Risk:** Python re-enters the control plane through the NVIDIA worker; **Mitigation:** Rust remains authoritative for prompt tokens, security, scheduling policy, manifests, and durable state; the Python worker receives only authorized execution requests

- **Risk:** MSL work consumes time without transferring directly to CUDA; **Mitigation:** share only mathematical specifications and fixtures, cap MSL integration work, and preserve CUDA as a separate mandatory artifact

- **Risk:** A custom CUDA op wins in isolation but loses after framework dispatch, copies, synchronization, or graph breaks; **Mitigation:** measure end-to-end and keep a controlled side-path benchmark before production integration

## 23. Decision Register

- **ID:** D-001; **Decision:** Userspace OS on Linux, not bare-metal; **Status:** Accepted; **Revisit trigger:** Only revisit for a separate educational kernel project

- **ID:** D-002; **Decision:** Rust owns the OS daemon; **Status:** Accepted; **Revisit trigger:** Profiling or ecosystem blocker

- **ID:** D-003; **Decision:** C++20/CUDA owns custom NVIDIA operators, host libraries, and native fallbacks; the supported TensorRT-LLM worker may be Python/PyTorch behind the LawOS protocol; **Status:** Accepted; **Revisit trigger:** A stable native runtime API becomes preferable

- **ID:** D-004; **Decision:** Python is excluded from the Rust control plane and promoted Mac product path; isolated backend-specific Python workers are permitted when they are the current supported runtime interface and satisfy protocol, packaging, latency, crash-recovery, and security gates; **Status:** Accepted; **Revisit trigger:** A native equivalent becomes operationally superior

- **ID:** D-005; **Decision:** llama.cpp is first Mac backend; **Status:** Accepted; **Revisit trigger:** MLX demonstrates materially better integration or performance

- **ID:** D-006; **Decision:** Qwen3 is the first family: 8B Instruct for product-first work, 8B Base for DAPT research, and 0.6B as an optional draft; **Status:** Provisional; **Revisit trigger:** Model-selection benchmark favors another family or tokenizer-compatible topology

- **ID:** D-007; **Decision:** 8K active context first; **Status:** Provisional; **Revisit trigger:** Memory tests justify 16K without material regression

- **ID:** D-008; **Decision:** Virtual context is mandatory; **Status:** Accepted; **Revisit trigger:** No current trigger

- **ID:** D-009; **Decision:** ContractNLI + CUAD subset are first benchmarks; **Status:** Accepted; **Revisit trigger:** Leakage or licensing issue

- **ID:** D-010; **Decision:** Fused quantized linear plus LoRA is the initial CUDA learning and profiling candidate, not a precommitted production replacement; **Status:** Provisional; **Revisit trigger:** Profiling or built-in TensorRT-LLM baselines favor another operator

- **ID:** D-011; **Decision:** Speculation is adaptive, never globally forced; **Status:** Accepted; **Revisit trigger:** No current trigger

- **ID:** D-012; **Decision:** DAPT is an experiment, not an assumption; **Status:** Accepted; **Revisit trigger:** Strong evidence from small pilot

- **ID:** D-013; **Decision:** GUI-first Tauri/React client plus Rust CLI; **Status:** Accepted; **Revisit trigger:** UI framework blocks local packaging or PDF evidence viewing

- **ID:** D-014; **Decision:** Mac and Linux use a host-platform abstraction; **Status:** Accepted; **Revisit trigger:** No current trigger

- **ID:** D-015; **Decision:** Draft model is optional; n-gram and target-only are required baselines; **Status:** Accepted; **Revisit trigger:** Draft shows consistent net gain without memory instability

- **ID:** D-016; **Decision:** Negative legal conclusions require exhaustive coverage; **Status:** Accepted; **Revisit trigger:** No current trigger

- **ID:** D-017; **Decision:** Jobs and artifact publication are transactional and resumable; **Status:** Accepted; **Revisit trigger:** No current trigger

- **ID:** D-018; **Decision:** No arbitrary remote model code in promoted runtime packages; **Status:** Accepted; **Revisit trigger:** No current trigger

- **ID:** D-019; **Decision:** First CUDA kernel is selected by profile; **Status:** Accepted; **Revisit trigger:** A pre-existing measured bottleneck justifies early specialization

- **ID:** D-020; **Decision:** Quality and systems claims are reported separately; **Status:** Accepted; **Revisit trigger:** No current trigger

- **ID:** D-021; **Decision:** Legal sections and subclauses are the primary retrieval units; fixed-token windows are only a bounded fallback inside oversized legal nodes; **Status:** Accepted; **Revisit trigger:** Parser failure rate makes structural segmentation unreliable

- **ID:** D-022; **Decision:** Direct address lookup, exact phrase search, and BM25 are mandatory fast-path baselines; **Status:** Accepted; **Revisit trigger:** No current trigger

- **ID:** D-023; **Decision:** ColBERT-style late interaction is a high-recall semantic candidate, but promotion is benchmark-gated against a simpler dense retriever; **Status:** Provisional — the native BGE-M3 INT8 exact-MaxSim candidate was not promoted on the 2026-08-13 20-contract control because BM25+MaxSim tied BM25+BGE-small at 0.719 complete-evidence recall while taking 137.2 ms versus 13.9 ms and 28.8 MiB versus 82 KiB of vectors per document; **Revisit trigger:** a materially different model or larger frozen split demonstrates incremental recall or final-quality value that justifies latency and memory

- **ID:** D-024; **Decision:** Definitions, cross-references, conditions, exceptions, amendments, and supersession are resolved through deterministic typed graph expansion; **Status:** Accepted; **Revisit trigger:** A learned graph policy materially improves quality without reducing auditability

- **ID:** D-025; **Decision:** Time to first authoritative evidence is a first-class product and benchmark metric alongside model TTFT; **Status:** Accepted; **Revisit trigger:** User research shows no perceived or workflow value

- **ID:** D-026; **Decision:** Generative query rewriting and large cross-encoder reranking are disabled on the ordinary fast path; **Status:** Accepted; **Revisit trigger:** A measured hard-query router can invoke them within a separate latency class

- **ID:** D-027; **Decision:** `lawosd` is a custom Rust macro scheduler; llama.cpp and TensorRT-LLM own backend token scheduling and batching; **Status:** Accepted; **Revisit trigger:** Backend lacks a required scheduling primitive that cannot be expressed through its request API

- **ID:** D-028; **Decision:** No cluster scheduler for the MVP; Kubernetes is a later machine/replica scheduler only; **Status:** Accepted; **Revisit trigger:** Multi-GPU or multi-replica deployment begins

- **ID:** D-029; **Decision:** BF16 Safetensors is the canonical checkpoint lineage; every backend quant is rebuilt independently; **Status:** Accepted; **Revisit trigger:** A future canonical format preserves training and conversion fidelity better

- **ID:** D-030; **Decision:** Mac default candidate is legal-imatrix GGUF Q4_K_M with Q5_K_M as quality challenger and Q6_K/high precision as control; **Status:** Provisional; **Revisit trigger:** Quantization tournament selects another format

- **ID:** D-031; **Decision:** A100 tournament is BF16 versus W4A16 AWQ; FP8 is tested only on native supported hardware such as Ada/Hopper or newer; **Status:** Accepted; **Revisit trigger:** Runtime or hardware capability changes

- **ID:** D-032; **Decision:** v1 permits zero or one runtime LoRA per request; promoted DAPT/general SFT are merged into a legal backbone; **Status:** Accepted; **Revisit trigger:** Cross-backend stacking parity and scheduling benchmarks pass

- **ID:** D-033; **Decision:** MLX-LM is experimental because it is Python-based; promoted MLX serving requires C++/C/Swift integration; **Status:** Accepted; **Revisit trigger:** A stable non-Python MLX worker is implemented

- **ID:** D-034; **Decision:** SGLang is an optimized NVIDIA serving baseline, not a production LawOS dependency; **Status:** Accepted; **Revisit trigger:** It becomes the clearest supported integration point for a required feature

- **ID:** D-035; **Decision:** A custom CUDA kernel artifact is mandatory, but production integration remains profile- and end-to-end-gated; **Status:** Accepted; **Revisit trigger:** None for the research milestone; production target may change after profiling

- **ID:** D-036; **Decision:** Product-first training begins from Qwen3-8B Instruct while controlled DAPT research begins from Qwen3-8B-Base; **Status:** Accepted; **Revisit trigger:** Model tournament selects another family

- **ID:** D-037; **Decision:** Triton is excluded from the required kernel path; NVIDIA kernel development proceeds directly through CUDA C++ and CUTLASS/CuTe where appropriate; **Status:** Accepted; **Revisit trigger:** Triton uniquely enables a research experiment without displacing the CUDA milestone

- **ID:** D-038; **Decision:** MSL is the executable Mac custom-kernel path, prototyped through MLX and ported into a native ggml/Metal path only when measured benefit justifies integration; **Status:** Accepted; **Revisit trigger:** Another native Apple-GPU interface becomes materially better supported

- **ID:** D-039; **Decision:** TensorRT-LLM 1.2 is integrated through its supported PyTorch backend in an isolated worker; the removed TensorRT engine-build workflow is not a new dependency; **Status:** Accepted; **Revisit trigger:** TensorRT-LLM restores a stable native C++ execution API or another backend wins the benchmark

- **ID:** D-040; **Decision:** llama.cpp CUDA is retained as a native C++ NVIDIA fallback and portability baseline; **Status:** Accepted; **Revisit trigger:** It cannot maintain model or feature parity at acceptable cost

- **ID:** D-041; **Decision:** BGE-small remains the inexpensive one-vector control while quantized BGE-base v1.5 dense-only is the leading semantic implementation candidate; direct lookup and BM25 remain separate fast paths rather than an always-on fused ranking; **Status:** Provisional — on the 2026-08-13 first-20-contract control BGE-base dense-only reached 0.731 complete-evidence recall with 2436 mean prefill and 164.1 KiB/document, while the best predeclared 3×3 weighted-RRF arm reached 0.729 with 2490 mean prefill and the legacy hybrid reached 0.719; **Revisit trigger:** a frozen held-out split, selective query router, or persisted-index and accelerated MXBAI evaluation demonstrates a better encoder/policy

- **ID:** D-042; **Decision:** `lawosd` may opt into the exact benchmarked BGE-base-Q snapshot and persist its node vectors as a content-addressed `.lawdense` sidecar; mounting requires checksum, schema, parsed-document revision, encoder identity, dimension, and ordered-node validation, and invalid derived caches rebuild atomically; **Status:** Accepted as the Phase 4 semantic implementation path — on the Cerence CUAD contract document compilation fell from 9,042.6 ms cold to 4.8 ms after daemon restart with a 231.8 KiB artifact; **Revisit trigger:** the full `.lawdoc` package subsumes the sidecar, a signed encoder package replaces the FastEmbed cache, or another encoder wins a frozen held-out gate

## 24. Open Questions

1.  Which exact Qwen3 quantization performs best on the specific Mac chip and 24 GB memory limit?

2.  Does Qwen3 0.6B provide enough draft acceptance after the 8B target is legally fine-tuned?

3.  Should the draft be aligned through full SFT, LoRA, or direct logit distillation?

4.  Is llama.cpp sufficient for the Mac reference backend, or is an MLX-native backend worth maintaining?

5.  Which PDF parser best preserves contract hierarchy and source coordinates on the chosen test corpus?

6.  Is an encoder classifier better than a generative small model for the exhaustive first pass?

7.  What is the smallest active evidence set that preserves ContractNLI accuracy?

8.  How should evidence coverage confidence be calibrated?

9.  Can n-gram speculation outperform a second draft model for quotation-heavy legal outputs?

10. Which NVIDIA GPU architecture should be the first optimization target?

11. Is fused quantized-LoRA actually the dominant operator after TensorRT-LLM's built-in quantized GEMM and LoRA plugin optimization?

12. What public long-contract set can supplement CUAD and ContractNLI without test contamination?

13. How should amendments and supersession be represented in the document graph?

14. What benchmark demonstrates value on a real 500-page package rather than only dataset snippets?

15. Which components should be open-source versus retained as startup IP?

16. What exact coverage certificate is sufficient to support a negative conclusion?

17. How should partial OCR or parser failure affect the loss function and abstention threshold?

18. Which model-size candidate is the actual quality-memory Pareto winner on the Mac?

19. Does a target-only 3–4B specialist outperform a target-plus-draft 7–8B system after total memory and latency are counted?

20. What is the authoritative precedence algorithm for amendments, schedules, and side letters?

21. Which parser components require sandboxing or language-process isolation?

22. How should compilation cost be amortized for one-off versus repeatedly queried matters?

23. What artifact schema and migration policy can remain stable across model and parser upgrades?

24. Which verifier architecture provides useful independence from the target model?

25. What should the GUI show when coverage is incomplete without overwhelming the lawyer?

26. Which legal-domain BM25 analyzer best preserves defined terms, section addresses, negation, and citation syntax?

27. Does ColBERT produce enough complete-evidence recall over a one-vector dense retriever to justify its index and query cost on a 24 GB Mac?

28. What compressed multi-vector format and dimensionality provide the best recall-memory-latency tradeoff?

29. What warm and cold time-to-first-evidence targets are revolutionary yet reproducible on the target Mac?

30. Which graph edges can be parsed deterministically, and which require learned extraction with confidence and human-review tooling?

31. How should the router predict when semantic retrieval, a cross-encoder, or exhaustive scanning is worth the added latency?

32. Which TensorRT-LLM version provides the most stable supported extension path for the selected custom operator?

33. Does the native llama.cpp CUDA baseline provide enough feature parity to serve as a practical fallback?

34. Which shared test-vector format best preserves dtype, layout, quantization scales, and expected tolerances across CPU, MSL, and CUDA?

35. Does RoPE-plus-KV-write or LoRA residual provide the strongest LawOS-specific first production candidate after profiling?

36. Can the NVIDIA Python worker satisfy startup, crash-recovery, packaging, and latency requirements without contaminating the Rust control-plane guarantees?

## 25. Revision Protocol

Every material revision should include:

- Version number and date.

- Decisions added, reversed, or made provisional.

- New benchmark evidence.

- New edge cases discovered.

- Changed phase gates.

- Risks added or closed.

### Changelog

- **Version:** 0.5; **Date:** July 31, 2026; **Summary:** Converted the plan into a build-ready implementation contract. Removed Triton from the required path; separated Mac MSL and NVIDIA CUDA work; added shared cross-backend kernel fixtures; corrected the NVIDIA architecture for TensorRT-LLM 1.2's supported PyTorch backend and removed reliance on the deprecated engine-build workflow; retained SGLang as the optimized external baseline and llama.cpp CUDA as a native C++ fallback; expanded GPU/runtime edge cases, risks, phase gates, and first-month tasks.

- **Version:** 0.4; **Date:** July 31, 2026; **Summary:** Completed a systems consistency audit. Formalized Rust macro scheduling versus backend token scheduling, removed Kubernetes from the MVP, separated Qwen3 Instruct and Base lineages, distinguished PEFT-DAPT from full DAPT, added canonical prompt/tokenizer ownership, defined Mac and NVIDIA quantization tournaments, limited v1 to one runtime LoRA, clarified MLX's Python status, added SGLang as an optimized baseline, and made a custom CUDA artifact mandatory while retaining profile-gated production integration.

- **Version:** 0.3; **Date:** July 31, 2026; **Summary:** Made retrieval and TTFT a first-class architecture. Added section-first segmentation, direct legal-address maps, exact phrase and BM25 search, ColBERT-style late interaction, reciprocal-rank fusion, deterministic legal-graph expansion, a token-minimizing context compiler, adaptive routing, time-to-first-evidence metrics, retrieval-specific baselines, and revised phase gates.

- **Version:** 0.2; **Date:** July 31, 2026; **Summary:** Added GUI architecture, host abstraction, model-selection tournament, query safety contracts, document-package precedence, transactional recovery, data governance, fairer benchmark baselines, supply-chain controls, extensive edge cases, fault injection, and profile-selected kernel policy.

- **Version:** 0.1; **Date:** July 30, 2026; **Summary:** Initial architecture integrating the 24 GB Mac target, virtual context, specialist legal training, adaptive speculative decoding, Rust OS layer, NVIDIA runtime, and custom-kernel roadmap.

## 26. Technical References

**R1.** NVIDIA TensorRT-LLM, “Speculative Sampling.”
https://nvidia.github.io/TensorRT-LLM/advanced/speculative-decoding.html

**R2.** llama.cpp, “Speculative Decoding.”
https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md

**R3.** vLLM, “Draft Models — Speculative Decoding.”
https://docs.vllm.ai/en/latest/features/speculative_decoding/draft_model/

**R4.** NVIDIA TensorRT-LLM, “Overview.”
https://nvidia.github.io/TensorRT-LLM/overview.html

**R5.** Qwen, “Qwen3-0.6B.”
https://huggingface.co/Qwen/Qwen3-0.6B

**R6.** Qwen, “Qwen3-8B.”
https://huggingface.co/Qwen/Qwen3-8B

**R7.** The Atticus Project, “Contract Understanding Atticus Dataset (CUAD).”
https://github.com/TheAtticusProject/cuad/

**R8.** Stanford NLP, “ContractNLI.”
https://stanfordnlp.github.io/contract-nli/

**R9.** Apache Lucene, “BM25Similarity.”
https://lucene.apache.org/core/

**R10.** Khattab and Zaharia, “ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT.”
https://arxiv.org/abs/2004.12832

**R11.** Santhanam et al., “ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction.”
https://arxiv.org/abs/2112.01488

**R12.** NVIDIA TensorRT-LLM, “KV Cache System.”
https://nvidia.github.io/TensorRT-LLM/features/kvcache.html

**R13.** NVIDIA TensorRT-LLM, “PyTorch Backend.”
https://nvidia.github.io/TensorRT-LLM/latest/legacy/torch.html

**R14.** NVIDIA TensorRT-LLM, “Quantization.”
https://nvidia.github.io/TensorRT-LLM/features/quantization.html

**R15.** llama.cpp, “Quantize.”
https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md

**R16.** llama.cpp, “LoRA Adapters.”
https://github.com/ggml-org/llama.cpp/blob/master/tools/completion/README.md

**R17.** Apple MLX-LM.
https://github.com/ml-explore/mlx-lm

**R18.** Apple MLX.
https://github.com/ml-explore/mlx

**R19.** Qwen, “Qwen3-8B-Base.”
https://huggingface.co/Qwen/Qwen3-8B-Base

**R20.** NVIDIA TensorRT-LLM, “Generation with Quantization.”
https://nvidia.github.io/TensorRT-LLM/examples/llm_quantization.html

**R21.** SGLang, “Bench Serving Guide.”
https://docs.sglang.ai/developer_guide/bench_serving

**R22.** NVIDIA TensorRT-LLM, LoRA plugin implementation and plugin configuration.
https://nvidia.github.io/TensorRT-LLM/python-api/tensorrt_llm.plugin.html

**R23.** NVIDIA TensorRT-LLM, “Release Notes — TensorRT-LLM 1.2.”
https://nvidia.github.io/TensorRT-LLM/latest/release-notes.html

**R24.** NVIDIA TensorRT-LLM, “Migration Guide: TensorRT Backend Removed.”
https://nvidia.github.io/TensorRT-LLM/latest/legacy/tensorrt-backend-removal.html

**R25.** MLX, “Custom Metal Kernels.”
https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html

**R26.** NVIDIA, “CUDA C++ Programming Guide.”
https://docs.nvidia.com/cuda/cuda-c-programming-guide/

## Appendix A — Experiment Record Template

### Experiment ID

EXP-YYYY-MM-DD-NNN

### Hypothesis

State one falsifiable claim.

### Fixed inputs

- Model and revision.

- Adapter and revision.

- Dataset and split hash.

- Runtime commit.

- Hardware.

- Driver/runtime versions.

- Prompt schema.

### Variables

- Independent variable.

- Controlled variables.

- Number of seeds or repetitions.

### Metrics

- Quality metrics.

- Systems metrics.

- Acceptance criteria.

### Result

Include raw output path and summary table.

### Decision

- Adopt.

- Reject.

- Retest.

- Inconclusive.

## Appendix B — Benchmark Run Manifest

    run_id: <uuid>
    timestamp_utc: <timestamp>
    git_commit: <commit>
    hardware:
      platform: macos_or_linux
      chip_or_gpu: <exact model>
      memory_gb: <number>
    software:
      os_version: <version>
      runtime: <version>
      compiler: <version>
    model:
      target: <id and revision>
      draft: <id and revision or null>
      adapter: <id and revision or null>
      quantization: <format>
    workload:
      dataset: <name>
      split_hash: <sha256>
      context_limit: <tokens>
      output_limit: <tokens>
    results:
      quality_report: <path>
      systems_report: <path>

## Appendix C — Definition of the First Credible Demo

The first credible demo is complete when it can:

1.  Compile a long contract into a .lawdoc package.

2.  Mount the selected quantized target model locally.

3.  Answer a ContractNLI-style question without placing the full contract in context.

4.  Cite exact pages and text spans.

5.  Show the retrieved graph path and active token working set.

6.  Compare standard and speculative decoding.

7.  Display memory, latency, and cache metrics.

8.  Reject a deliberately unauthorized cross-domain cache or document access.

9.  Reproduce the same result from a benchmark manifest.

10. State clearly where the system is uncertain or requires human review.


## Appendix D — Historical Technical Consistency Audit for v0.4

### Audit outcome

The architecture is technically coherent after the v0.4 corrections. No issue requires abandoning the project thesis. The highest-risk areas are implementation scope, cross-backend parity, retrieval-model deployment, and proving an end-to-end CUDA gain against mature runtimes.

### Mismatches found and resolved

1. **Scheduler ownership was underspecified.**
   - Previous risk: a custom Rust daemon could accidentally duplicate continuous batching and KV scheduling already implemented by llama.cpp or TensorRT-LLM.
   - Resolution: LawOS owns macro policy and whole-request dispatch; backend runtimes own token scheduling.

2. **The checkpoint name “Qwen3-8B” was ambiguous.**
   - Previous risk: DAPT plans implicitly required the Base checkpoint while MVP behavior assumed the post-trained checkpoint.
   - Resolution: separate product-first Instruct and controlled Base research tracks.

3. **DAPT terminology overstated PEFT experiments.**
   - Previous risk: QLoRA next-token training could be reported as equivalent to full-parameter continued pretraining.
   - Resolution: artifacts and benchmarks explicitly label PEFT-DAPT versus full DAPT.

4. **Model context limits were conflated.**
   - Previous risk: one `maximum_context` field mixed native model capacity, runtime configuration, and tested safe operation.
   - Resolution: package records native, configured, and validated operational context independently.

5. **Tokenizer and chat-template ownership was not defined.**
   - Previous risk: Transformers, llama.cpp, SGLang, and TensorRT-LLM could receive different token IDs or thinking-mode prompts.
   - Resolution: pinned Rust prompt/token contract plus backend parity tests.

6. **The Python hot-path rule conflicted with MLX-LM and possible ColBERT implementations.**
   - Previous risk: “Python offline only” was contradicted by a Python model or retrieval service.
   - Resolution: MLX-LM and Python ColBERT remain experimental; production promotion requires non-Python embedding or an explicit reversal of the rule.

7. **Adapter ABI was too rigid and runtime stacking was assumed too early.**
   - Previous risk: fixed ranks/modules in the model package conflicted with DAPT configurations, and multiple LoRA composition was not guaranteed to behave identically across runtimes.
   - Resolution: per-adapter ABI manifests and zero/one runtime adapter in v1.

8. **Quantization policy was vague and hardware-insensitive.**
   - Previous risk: `int4_or_fp8_by_hardware` did not specify calibration, A100's lack of native FP8, or engine portability.
   - Resolution: BF16 canonical lineage, Mac GGUF tournament, A100 BF16 versus W4A16 AWQ, and FP8 only on supported hardware.

9. **The custom kernel candidate could benchmark against a weak baseline.**
   - Previous risk: fused quantized LoRA might appear impressive only against PyTorch while TensorRT-LLM already has strong GEMM and LoRA plugin paths.
   - Resolution: built-in TensorRT-LLM path is the required baseline; CUDA research artifact remains mandatory even when production promotion fails.

10. **SGLang's role was absent despite earlier runtime analysis.**
    - Previous risk: the project could claim a serving win only against Transformers.
    - Resolution: SGLang is added as an optimized external baseline, while TensorRT-LLM remains the integration target.

11. **Unix descriptor passing and crash consistency were described too loosely.**
    - Previous risk: protobuf alone cannot carry file descriptors, and rename durability requires directory synchronization.
    - Resolution: explicit `SCM_RIGHTS` and parent-directory fsync requirements.

### Remaining technical uncertainties

- Whether Qwen3-8B is the best target after the exact Mac quantization tournament.
- Whether ColBERT provides enough incremental complete-evidence recall to justify its memory and query encoder.
- Whether n-gram or draft-target speculation improves the actual legal output distributions.
- Whether a custom quantized-LoRA kernel can beat the TensorRT-LLM plugin path end to end.
- Whether local prompt/tokenizer parity can be maintained without carrying a full Python tokenizer stack.
- Whether the first legal DAPT corpus produces gains beyond retrieval plus SFT.

### Audit recommendation

Proceed with the architecture, but freeze the following before large implementation work:

1. Prompt/tokenizer parity test suite.
2. Mac model and quantization tournament.
3. Retrieval baseline and TTFT budget.
4. SFT-only control for the DAPT experiment.
5. TensorRT-LLM/SGLang benchmark manifest.
6. CUDA kernel baseline definition against the built-in TensorRT-LLM plugin.


## Appendix E — Build-Readiness Audit for v0.5

### Audit outcome

The project is ready to begin implementation. The architecture no longer depends on NVIDIA access for the first product milestones, and the NVIDIA path is isolated behind a stable LawOS protocol. The principal current-version mismatch in v0.4—the assumption that new development should target TensorRT-LLM's removed engine-build/C++ Executor workflow—has been corrected.

### Frozen decisions for the first build

1. Rust `lawosd` owns authorization, macro scheduling, durable state, prompt/token identity, backend selection, and auditing.
2. llama.cpp through a native worker is the Mac product inference engine.
3. MSL through MLX custom kernels is the Mac research path; promotion requires native ggml/Metal integration or another non-Python worker.
4. TensorRT-LLM 1.2's supported PyTorch backend is the initial NVIDIA LawOS worker.
5. SGLang is the optimized NVIDIA benchmark baseline, not a product dependency.
6. llama.cpp CUDA is the native C++ NVIDIA fallback and portability baseline.
7. Triton is not required. CUDA C++ is the direct NVIDIA kernel path; CUTLASS/CuTe is used for matrix-heavy operations.
8. Fused residual-plus-RMSNorm is the first serious MSL and CUDA kernel. RoPE/KV write is the first LawOS-specific follow-on candidate.
9. BF16 Safetensors plus a PEFT adapter or merged checkpoint is the portable model source of truth.
10. The project starts with mock scheduling and local inference; NVIDIA integration is a later backend milestone, not a blocker.

### Stop conditions that prevent premature scope growth

- Do not add ColBERT before BM25 plus a simple semantic baseline has measured recall failures.
- Do not add a draft model before target-only and n-gram baselines exist.
- Do not run DAPT before retrieval and SFT controls are frozen.
- Do not integrate a CUDA kernel before its standalone correctness and strong-baseline microbenchmark pass.
- Do not build Kubernetes, multi-node inference, full attention, or a bare-metal kernel in the initial line.
- Do not maintain more than one production Mac backend until a benchmark justifies it.

### First implementation checkpoint

The first checkpoint is complete when one command starts `lawosd`, a mock worker accepts an authorized job, streams deterministic fake tokens, handles cancellation, persists the terminal state, restarts cleanly after a forced worker crash, and emits a versioned benchmark trace. No model, PDF parser, GUI polish, or GPU is required for that checkpoint.
