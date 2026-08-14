# Learning Log

One entry per session or per unit. Keep it short and honest — the useful entries
are the ones where something broke.

Format:

```
## YYYY-MM-DD — Unit N: <topic>

**Tried:** what I set out to do
**Broke:** what actually happened, including the error
**Learned:** the thing I now know that I didn't before
**Spec:** which section of the design docs this maps to, if any
```

Why bother: this is the raw material for the eventual technical writeup, and
re-reading it in three months is the cheapest way to find out whether a lesson
actually stuck.

---

## 2026-07-31 — Unit 0: setup

**Tried:** get the workspace into a shape where exploration is cheap.

**Learned:** Cargo lints are per-crate. `[workspace.lints]` is only a *shared
table*; a crate gets those rules only by opting in with `[lints] workspace =
true`. So `unsafe_code = "forbid"` at the workspace level does not actually
prevent an FFI crate from using `unsafe` — that crate just declares its own
`[lints]` table instead. Worth knowing before the llama.cpp worker lands, because
`forbid` genuinely cannot be relaxed from *inside* the crate that inherits it.

**Spec:** n/a

---

## 2026-07-31 — Unit 1: pinning the tokenizer artifact

**Tried:** verify the tokenizer spec's token IDs against the real Qwen3-8B files,
pinned at revision `b968826d9c46dd6066d109eabc6255188de91218`.

**Result:** all five claimed IDs are correct (`<|endoftext|>` 151643,
`<|im_start|>` 151644, `<|im_end|>` 151645, `<think>` 151667, `</think>` 151668).
Four other things were not what I'd have guessed:

1. **The embedding is bigger than the vocabulary.** `config.json` says
   `vocab_size = 151936`, but `tokenizer.json` holds 151,643 BPE entries plus 26
   added tokens = 151,669 real tokens. The remaining 267 rows are padding —
   151936 is 128 × 1187, rounded up for GPU tensor alignment. So there are valid
   embedding indices that decode to nothing. A bounds check against 151936 does
   not mean an ID is real.

2. **The BOS contradiction is real.** `config.json` declares
   `bos_token_id = 151643` while `tokenizer_config.json` sets `bos_token = None`
   and `add_bos_token = false`. Two files in the same repo disagree about whether
   this model has a beginning-of-sequence token. Resolution: the prompt contract
   decides, and it says no BOS. Hence the `does_not_auto_prepend_bos` test.

3. **There are two EOS ids, depending on which file you read.**
   `config.json` says `eos_token_id = 151645`; `generation_config.json` says
   `[151645, 151643]`. A stop-token *set*, not a stop token.

4. **`<think>` and `</think>` are NOT marked special.** 14 of the 26 added tokens
   are special; 12 are not, including both thinking markers and all the
   `<tool_call>` / `<|fim_*|>` / `<|repo_name|>` tokens. This means
   `skip_special_tokens = true` will *not* strip thinking markers from output —
   they will appear as ordinary text. Any output parser that relies on
   "skip specials and the rest is the answer" is broken before it starts.

Also: `max_position_embeddings = 40960` vs `model_max_length = 131072`. Neither is
a safe operating context on a 24GB Mac; both are metadata, not a promise.

**Learned:** the model repo is not one coherent config, it is four files that
disagree. Somebody has to decide which one wins, and that decision is the "prompt
ABI" the spec keeps talking about.

**Spec:** tokenizer spec §5.2, §5.4, §5.5, §18.1, §18.3

---

## 2026-07-31 — Unit 2: parity against the reference tokenizer

**Tried:** encode 36 adversarial fixtures with Python `tokenizers` 0.23.1 and
diff against the Rust `tokenizers` 0.22.2 that `lawtoken` uses.

**Result — IDs and pieces: 36/36 identical.** Version drift across a minor
release changed nothing. Worth keeping in perspective: the Python package is
bindings over the same Rust crate, so this catches drift, not an independent
reimplementation. llama.cpp's hand-written tokenizer is the real test.

**Broke #1 — offsets diverged on every non-ASCII fixture.** Python reports
offsets as indices into a `str`, which counts *characters*. Rust reports indices
into a UTF-8 `&str`, which counts *bytes*. Identical only while the input is
ASCII:

```
cjk  "契約の条項"   python [(0,1),(1,2),…]   rust [(0,3),(3,6),…]
```

This is not exotic. The `em_dash` fixture — ordinary contract typography —
diverges too. Building a source map from one convention and reading it in the
other silently mis-cites every non-ASCII document. Fixed by making the generator
emit byte offsets, since byte offsets are what LawOS actually consumes.

**Broke #2 — my prediction about which fixtures would be lossy was wrong.**
Guessed `soft_hyphen`, `ligature`, and `accent_nfd` would fail to round-trip.
Only `accent_nfd` does. The reason: **NFC is canonical-only.** It composes
decomposed sequences (`e` + U+0301 → `é`, destroying the original bytes) but
leaves *compatibility* characters alone. Soft hyphen and the `ﬃ` ligature would
be folded by NFKC — NFC does not touch them.

Good news for the evidence layer: contract typography survives a token round
trip. Only decomposed accents are unrecoverable, so exact-quote verification has
to compare through NFC rather than assume decode reproduces source bytes.

**Learned:** the two failures were both *coordinate system* problems rather than
tokenization problems — char vs byte, composed vs decomposed. Neither would have
raised an error anywhere. Both would have produced citations pointing at the
wrong text.

**Spec:** tokenizer spec §15.1 (three coordinate spaces), §15.2 (Unicode
normalization), §15.3 (byte vs character offsets), §19.2 (golden corpus)

---

## 2026-07-31 — Unit 3: prompt rendering and control-token injection

**Tried:** render the Qwen3 chat template in Rust, byte-exact against Jinja, then
make untrusted document text safe to put inside it.

**The template is the spec, and the prose is not.** Reading the actual Jinja out
of `tokenizer_config.json` settled two things no summary mentions:

1. Non-thinking mode emits an *empty* block, not nothing:
   `<|im_start|>assistant\n<think>\n\n</think>\n\n`
2. The branch is `enable_thinking is defined and enable_thinking is false`.
   **Omitting the argument and passing `False` produce different prompts.**
   Defaulting it in a wrapper would have silently produced the thinking-enabled
   layout while the code read as if thinking were off.

**Broke — my exhaustive injection test was vacuous, in the dangerous direction.**
It asserted `compiled.ids.contains(control_id)` was false after escaping. But the
renderer emits `<|im_start|>`, `<|im_end|>`, `<think>`, and `</think>` *itself*,
so that assertion could never hold for exactly the four tokens that matter most.
It failed loudly, which was luck: written the other way round it would have
passed forever while testing nothing.

Fixed by comparing against a **baseline control sequence** — render the same
request with benign text, then require that every payload produces an identical
sequence of control IDs. That states the property that actually matters:
untrusted text changes nothing about the prompt's structure.

**Learned:** "the malicious thing is absent" is usually the wrong assertion when
the same thing legitimately appears elsewhere. "The structure is unchanged from
baseline" is the one that holds.

**Design note — two independent layers.** Escaping is a string transform, and
string transforms have bugs. So `compile` re-checks the property on the finished
token sequence: every control ID must fall inside a byte range the renderer
emitted. A missed lexeme, a new added token in a future revision, or an
off-by-one in the escape loop all surface as a refusal rather than a prompt whose
role boundaries a document was allowed to move. There is a test that deliberately
bypasses escaping to prove that assertion actually fires.

**Design note — restoration by range, not by pattern.** Un-escaping searches for
recorded byte ranges rather than for the escape sequence. Pattern-matching would
be ambiguous if a document legitimately contains `<|im_end|>`, and would
compound if escaping ever ran twice. There is a fixture for exactly that string.

**Spec:** tokenizer spec §5.3 (template output beats prose), §7 (injection
defense), §7.4 (post-tokenization assertion), §6.2 (prompt layout)

---

## 2026-07-31 — Unit 5: contract structure recovery

**Tried:** parse contract text into an addressable tree, then prove the same
tree comes out of text that has been through a PDF extractor.

**Broke #1 — `from_roman("IV")` returned `None`.** Every subtractive numeral
failed. The accumulator was `u32` and `IV` subtracts 1 *before* it has added 5,
so the running total underflowed on the first step and `checked_sub` bailed.
Signed accumulation fixes it. Caught only because the test swept 1..=200 rather
than spot-checking; `I`, `II`, `III` all pass and `IV` is the first failure.

**Broke #2 — `SECTION 12.4` was unparseable.** The prefix list had `Section` and
`section` but not the all-caps form, which is exactly how headings are written in
real documents.

**Broke #3 — my test was wrong, not the code.** Asserted `mix` should be rejected
as a roman numeral. It should not: `MIX` genuinely is 1009 and round-trips
cleanly. The strictness check was doing its job and I gave it a bad example.
`did`, `civil`, `mild`, `dim` are correctly rejected because their canonical
renderings differ. Safety against `mix` becoming a heading comes from requiring
the literal `ARTICLE` keyword, not from the numeral parser.

**Broke #4 — preamble text was stranded on the root node.** Title blocks and
recitals were attached to the root, which `iter_nodes()` skips, so recitals were
invisible to anything walking the document. They now become a `Preamble` node and
the root stays a pure container.

**Broke #5 — `ARTICLE IV` with its title on the next line lost the title.**
Extremely common layout; the title became body text and the article was unnamed.
Now a following short, capitalized, non-terminated line is consumed as the
heading.

**The `(i)` ambiguity, resolved properly.** `(i)` is both the ninth letter and
the first roman numeral, and nothing in the token says which. The address parser
reports `i`/`v`/`x` as `Ambiguous` carrying both readings; the tree builder
decides using the preceding sibling. `(i)` after `(h)` continues letters; `(i)`
opening a level is roman. Guessing at parse time would be wrong about half the
time and wrong silently.

**Headline result:** `extracted_text_yields_the_same_structure_as_clean_text`
passes — identical addresses recovered from text carrying running headers, Bates
stamps, page numbers, and a word hyphenated across a page break.

**Learned:** the two heading-detection failure directions are both silent and not
symmetric. A missed heading merges a provision into its predecessor so citations
resolve to the wrong text; a false heading splits a sentence so retrieval returns
a fragment. Every rule in `classify_section` exists because of a specific way
real text lies — `1.5 million in damages` at line start looks exactly like
section 1.5.

**Spec:** plan §8.3 (document IR), §8.4 (section-first segmentation), §8.5
(direct address maps), D-021

---

## 2026-07-31 — Unit 4: llama.cpp, and a real tokenizer divergence

**Tried:** load a GGUF model through FFI, generate from canonical token IDs, and
diff llama.cpp's tokenizer against the canonical one.

**The finding this unit existed for — the two tokenizers genuinely disagree.**

```
input: "re\u{301}sume\u{301} of the guarantor"   (decomposed é)
canonical (HF): [42611, 1242, 963, 315, 279, 9352, 88167]          7 tokens
llama.cpp:      [265, 53839, 31323, 53839, 315, 279, 9352, 88167]  8 tokens
```

Cause: the Hugging Face artifact declares an **NFC normalizer**, so `e` + U+0301
is composed to `é` before BPE runs. llama.cpp's GGUF tokenizer applies no
normalizer and tokenizes the decomposed bytes as they are. Same vocabulary,
different pipeline, different IDs. This connects directly to the Unit 2 finding
about NFC being canonical-only — same normalizer, seen from the other side.

**Why this vindicates the architecture rather than breaking it.** Because the
daemon tokenizes once in Rust and ships *IDs*, the gap never reaches the backend.
`canonical_ids_are_immune_to_the_normalizer_gap` proves it: the backend
detokenizes the daemon's IDs to exactly what the canonical tokenizer produces.
Had the worker been handed text to tokenize itself — the obvious, convenient
design — every document containing decomposed Unicode would have reached the
model as a different prompt than the daemon believed it sent, silently. Nothing
would have reported it.

This is also why llama.cpp's tokenizer can never serve as a fallback, and why the
startup handshake has to check more than vocabulary size.

**Broke #1 — a ZWJ emoji lost its first character in detokenization.**
`"signed 👨‍⚖️ today"` came back as `"signed ⚖️ today"`. Decoding each token to a
`String` and concatenating asks UTF-8 to interpret a fragment; byte-level BPE
splits that emoji across several tokens, and the incomplete bytes were dropped
rather than held. Fixed by accumulating raw bytes and decoding once at the end.

**Broke #2 — the whole test binary aborted with SIGABRT after every test passed.**
`GGML_ASSERT([rsets->data count] == 0) failed` in `ggml_metal_device_free`. Cause:
the worker lived in a `OnceLock`, and `OnceLock` statics are never dropped, so
`llama_backend_free` never ran. At exit ggml's own destructor freed the Metal
device while the model still held residency sets. Fixed with a `Mutex` that
creates and drops a worker per test — which also serializes access to llama.cpp's
global backend flag.

**Broke #3 — control tokens failed to detokenize.** `token_to_piece_bytes` takes
a caller-supplied buffer size and reports the needed size as a *negative* length
when it does not fit. The 8-byte default covers ordinary text but not
`<|im_start|>`, which is 12 bytes. Needs an explicit retry; the deprecated
convenience wrapper had been doing it silently.

**Broke #4 — a truncated download passed my validation.** The fetch script
checked the `GGUF` magic bytes, which a partial file still has. The model loaded
far enough to look plausible and then failed with "tensor data is not within the
file bounds". Now the script checks the exact byte count and resumes with
`curl -C -`. Two different failure modes — a 404 body written to disk, and a
truncated transfer — needing two different checks.

**Learned:** the parity harness only became useful once it was pointed at an
implementation that shares no code. The Unit 2 test compared the Rust
`tokenizers` crate against Python bindings *over that same crate*, and passed
36/36 — it could only ever have caught version drift. One independent
implementation found a real divergence on the first run.

**Spec:** tokenizer spec §10.1 (llama.cpp handshake), §18.8 (cross-backend edge
cases), §19.1 (reference hierarchy), plan §12.1

---

## 2026-07-31 — Reality check: a real contract PDF

**Tried:** run the parser against genuine extractor output instead of my own
simulation of it. Source: CUAD (510 real SEC contract PDFs), extracted with
`PyMuPDF`. Target: a 40-page Armstrong Flooring IP agreement.

**The synthetic fixtures were worth much less than they looked.** 25 tests
passed against a "damaged" document I wrote myself, and the first real one broke
the parser in three ways — none of which I had thought to simulate. Writing your
own adversarial input tests only the failures you already imagined.

**All three came from one layout difference.** Real extraction puts the section
number alone on a line:

```
1.
DEFINITIONS AND INTERPRETATION
1.1
Certain Definitions. As used herein, capitalized terms have the meaning …
(a)
"Arizona Assigned Copyrights" means all Copyrights …
```

My fixture had `12.4 Assignment. Neither party may…` all on one line. Everything
downstream assumed that.

**Broke #1 — the furniture remover deleted the document's numbering.** With `(a)`
on its own line it occurs once per subsection, dozens of times in a definitions
article, so the repeat detector classified it as a running header and removed
every occurrence. `1.` was taken by the page-number rule outright. Definitions
`(a)` and `(b)` simply vanished. **Structure is never furniture** — a
`looks_structural` guard now runs before every removal rule.

**Broke #2 — then bare page numbers became sections.** Fixing #1 too generously
meant `2` and `3` (page markers) survived cleaning and were promoted to sections,
adopting every definition that followed. The document turned out to disambiguate
itself perfectly: **section numbers carry a trailing period** (`2.` followed by an
all-caps title), **page numbers are bare** (`2` followed by the footer). The same
digit `5` appears in both roles in the same document, six lines apart.

**Broke #3 — definition lists run past `(z)`.** The convention is doubling:
`(aa)`, `(bb)`, `(cc)`. `(cc)` is also a valid roman numeral for 200, so it
opened a spurious level at `1.1(z)(cc)`, while `(aa)` and `(bb)` — not numerals —
fell through to body text. `AddressPart::Alpha` now holds an ordinal rather than
a `char`, so 27 is `aa`.

**A consequence I did not anticipate.** Supporting doubling made `(ii)`, `(xx)`,
`(cc)`, `(mm)` newly ambiguous — each is simultaneously a roman numeral and a
doubled letter. That broke `by_address("12.4(b)(ii)")`: the address was in the
tree but parsing produced the other reading. The fix is the honest one — a
written address genuinely cannot settle this, so `parse_all` returns every
reading and `by_address` picks whichever the document contains. **The document is
exactly the context the written form lacks.**

**Result on the real 40-page agreement:** 149 nodes, 34 definitions recovered
including `(aa)` through `(hh)`, 96% of cleaned text attached to a node, page
furniture and the per-page footer removed.

**Learned:** this was the single highest-information hour of the project. Five
units of work rested on an assumption that one real document tested more harshly
than everything I had written to test it. The fixture is now committed as
`real_extraction.txt`, unedited, with a regression test per bug.

**Spec:** plan §8.2 (compilation pipeline), §16.1 (ingestion edge cases), D-021

---

## 2026-08-01 — Kernel track: fused residual add + RMSNorm

**Tried:** write the first executable Metal kernel from the roadmap: a fused
residual add plus RMSNorm for Qwen3-8B's 4,096-wide residual stream. The
experiment returns both the updated residual and normalized output, accumulates
in FP32, and compares against an independent NumPy FP64 reference, MLX's
unfused `add` plus `fast.rms_norm`, and the same MLX graph under `mx.compile`.

**Correctness:** all nine test groups pass for FP16 and FP32, including Qwen-sized
rows, leading dimensions, widths `1`, `31`, `32`, `127`, `128`, `4095`, `4096`,
and `4097`, five structured input patterns, and invalid inputs. The largest
observed FP16 normalized-output error in the benchmark was 0.00376 absolute and
0.00736 relative; every test remains inside the preregistered combined
`atol=0.002`, `rtol=0.002` check.

**Warm benchmark:** median synchronized milliseconds on the Apple M4. These
numbers include Python dispatch and a GPU synchronization after every call, and
the five rounds showed substantial variance.

| Rows × 4096 | Unfused | `mx.compile` | Custom fused | Fused / unfused speedup |
|---:|---:|---:|---:|---:|
| 1 | 0.310 | 0.422 | 0.537 | 0.58× |
| 4 | 0.507 | 1.494 | 0.522 | 0.97× |
| 16 | 0.508 | 0.506 | 0.620 | 0.82× |
| 128 | 1.076 | 1.053 | 0.657 | 1.64× |
| 512 | 2.101 | 4.340 | 2.672 | 0.79× |
| 1024 | 5.585 | 8.002 | 4.862 | 1.15× |

**Metal trace:** captured and replayed ten 512 × 4096 calls in Xcode. The trace
contained nine compute encoders and nine dispatches totaling 6.26 ms. Each
kernel invocation was one `{131072, 1, 1}` grid with `{256, 1, 1}` threads per
threadgroup. Xcode reported 28 allocated registers, no spills, roughly 52–59%
occupancy-manager target, only about 6% ALU utilization, and materially higher
last-level-cache pressure. The trace's roughly 0.7 ms per dispatch is far below
the synchronized harness's 2.67 ms median at this shape, so host dispatch,
synchronization, and run-to-run system state are obscuring the kernel cost.

**Broke #1 — the sandbox looked like a machine without a GPU.** MLX reported
`No Metal device available` until the suite ran with direct local Metal access.
That is an execution-environment limitation, not a kernel fallback condition.

**Broke #2 — the package has no `mlx.__version__`.** The reproducibility manifest
initially crashed after completing all timing work. Package metadata through
`importlib.metadata.version("mlx")` is the stable source instead.

**Learned:** fusion is not automatically faster. Decode-sized rows lose because
fixed dispatch and synchronization costs dominate. Larger prefill shapes show a
possible gain, but not consistently enough to claim one, and the counters say
the next experiment should reduce memory traffic rather than add arithmetic.
The current two-pass kernel writes and then rereads the residual because the
normalization scale is unavailable until the reduction finishes. At width 4096,
each thread owns 16 values; retaining those values in registers, followed by
half2/vectorized stores, is the concrete retuning hypothesis.

**Decision:** **Retune**, do not integrate. First separate queued-throughput from
synchronized-latency measurement, then test a width-4096 register-cached kernel.
Stop if that variant cannot beat MLX's unfused primitive consistently at rows
128, 512, and 1024 without regressing row 1 materially.

**Spec:** plan §12.3 (shared references and fixtures), §12.6 (kernel gates),
§12.7 (Apple Metal kernel track)

---

## 2026-08-01 — Native kernel-selection profiler

**Tried:** move kernel selection onto the actual `lawrt-mac` llama.cpp/Metal
path. Added deterministic forced-token profiling that separates prompt prefill
from batch-1 decode, keeps logits and the LM head active, chunks long prompts,
and records both Rust/FFI wall time and llama.cpp performance counters. The JSON
harness covers the planned 2K, 6K, 8K, 12K, and 16K evidence/context buckets.

**Broke — `decode()` is asynchronous.** The first harness timed only command
submission and produced zero-valued llama.cpp counters. Reading the requested
logits after prompt evaluation and every decode step is the required
synchronization boundary. Wall and internal timings then agreed within roughly
0.05 ms in the smoke run. A second subtlety is that llama.cpp classifies a
one-token call as decode; prompt chunks are rebalanced so a one-token remainder
cannot corrupt the prefill/decode split.

**Smoke result:** the existing Qwen3-0.6B Q8_0 model completed the quick sweep on
the Apple M4. At 64 prompt tokens it measured about 39.0 ms prefill and 15.75 ms
per decode token; at 256 tokens it measured about 136.6 ms prefill and 13.11 ms
per decode token. These numbers validate plumbing only: the model width, layer
count, GQA ratio, and Q8_0 kernels do not represent the target Qwen3-8B
Q4_K_M/Q6_K workload.

**Decision:** acquire the actual 8B tournament artifact and run the full sweep
plus Xcode captures before implementing a Q4_K/Q6_K or Q/K-postprocessing Metal
replacement. CUDA will reuse the workload buckets, but quantized-linear-plus-one-
LoRA must beat TensorRT-LLM's built-in path and a merged/requantized adapter
baseline.

**Spec:** plan §6.7 (Mac quantization tournament), §9.5 (prefill versus decode),
§12.4 (profile-selected operators), §12.7 (native Metal promotion)

---

## 2026-08-02 — Qwen3-8B Metal trace and Q4_K occupancy sweep

**Target:** official `Qwen/Qwen3-8B-GGUF` `Qwen3-8B-Q4_K_M.gguf`, pinned at
revision `7c41481f57cb95916b40956ab2f0b139b296d974`; 5,027,783,488 bytes and
SHA-256 `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`.

**The trace changed the kernel plan.** The inspected batch-one decode capture
had 724 dispatches and two compute encoders. In the main encoder, Q4_K GEMV was
71.67% of shader cost and Q6_K GEMV was 19.42%. Flash attention was 2.19%; the
already-fused RMSNorm/multiply was 0.71%. Q4_K used 152 registers with no spills;
Q6_K used 101 with no spills. A residual/RMSNorm replacement cannot materially
move this runtime, even if its standalone benchmark improves.

**Tried:** a reproducible tuner around the exact Cargo-locked llama.cpp Metal
kernel. It copies `llama-cpp-sys-2` 0.1.153 into ignored build artifacts, patches
only Q4_K's output-rows-per-SIMD-group and SIMD-groups-per-threadgroup constants,
and compiles each candidate through a standalone Cargo workspace. The project
manifest, lockfile, and Cargo registry remain untouched. Each build must also
match baseline's eight-token greedy continuation from a nondegenerate legal-text
prompt.

**The win did not reproduce.** In the first five-round sweep, `(4,2)` measured
162.74 ms/token against baseline's 187.32, apparently a 15.1% speedup. The
reverse-order sweep measured `(4,2)` at 145.82 and baseline at 136.67, making the
candidate 6.7% slower. Candidate rounds ranged from 117.5 to 194.2 ms/token.
Generated IDs matched exactly in both sweeps. Whole-process ordering and Apple
GPU power state are larger than the proposed effect, so the first result is not
a speedup claim.

**Decision:** **Stop the occupancy sweep; retune the experiment.** Keep Q4_K/Q6_K
GEMV as the profile-selected operator, but do not promote `(4,2)`. A next kernel
change needs a same-process A/B mechanism or direct GPU-counter evidence and a
specific unpack/memory-access hypothesis. Residual/RMSNorm native integration is
stopped. CUDA LoRA remains a later exact-rank experiment after SFT freezes ranks
and adapted modules; a permanently selected adapter must also beat merge plus
requantization, whose runtime LoRA cost is zero.

**Retune completed:** the new harness embeds baseline and candidate Metal entry
points in one library, loads the model once, and alternates ten synchronized
AB/BA pairs. It reports paired deltas, both order strata, and run drift instead
of comparing process medians. Drift still reached 3.47%, but `(4,2)` was 0.75%
slower by the paired median and lost in both order strata. The earlier apparent
win was a power-state artifact.

An Xcode counter replay made the next constraint concrete. Q4_K consumed 69.38%
of shader cost with 152 registers and no spills. The main encoder showed an
88.07% instruction-throughput limiter, versus 15.57% MMU and 22.95% last-level-
cache limiters. A `(2,2)` vector-load/`dot` rewrite preserved the eight-token
fingerprint but was 0.39% slower across ten pairs. The remaining plausible
trade is structural: pre-expand Q4_K's 12 packed scale/min bytes to 16 direct
6-bit values at model load while leaving weight nibbles packed. That adds about
2.8% Q4_K weight traffic to remove repeated integer unpack instructions. It is
the next experiment, not a production decision.

**Repack tested and rejected:** `q4_repacked_scales` lazily materializes a
candidate-only 16-byte scale/min sidecar for each Q4_K block, binds it as a
fourth Metal buffer, and removes the scale masks/shifts from the candidate
shader. The CPU layout tests passed, the patched upstream Metal library built,
and all eight greedy verification IDs matched baseline. Across four AB/BA smoke
pairs it was slower every time: median paired speedup -8.20%, with -8.20% in the
baseline-first stratum and -7.91% candidate-first. Baseline drift was -0.71%.
The isolated sidecar adds a second memory stream and 16 resident bytes per
144-byte source block, whereas a real contiguous replacement would grow the
block by only four bytes. Do not run a longer sidecar confirmation or promote
this path. Any follow-up must use a true contiguous 148-byte representation so
it measures the intended +2.8% traffic trade rather than auxiliary-buffer
locality.

**Contiguous repack also rejected:** the follow-up materialized complete
148-byte blocks in one candidate buffer (`d`, `dmin`, 16 direct scale/min bytes,
128 packed weight bytes). With three warmup pairs to settle the duplicate-model
working set, it lost every one of ten measured pairs: -8.26% median, -8.81%
baseline-first, and -8.22% candidate-first. Verification remained exact. The
naive 148-byte stride does lose 16-byte weight alignment, so a second layout
grouped four 20-byte metadata records ahead of four aligned 128-byte weight
regions. That group is 592 bytes—still 148 bytes per block—and every weight
address is 16-byte aligned. It also lost cleanly: -7.76% across four pairs, both
order strata near -8%, with only 0.31% baseline and 1.04% candidate drift.
Therefore alignment is not the main regression. Extra scale traffic, address
work, and weaker metadata/weight locality outweigh the original masks/shifts.
Stop expanded-scale work; any next Q4_K experiment must reduce packed-weight or
reduction instructions without growing or splitting the representation.

**Optimizer loop added:** the Q4_K harness now accepts validated JSON candidate
specs and has a resumable SQLite-backed contextual-bandit controller. It imports
the paired reports above as prior observations, fingerprints candidate semantics
to avoid duplicate builds, and refits ridge linear UCB after every episode. The
initial 17-action catalog is deliberately bounded to audited occupancy and
packed-weight vectorization templates. Four-pair smoke trials use a deterministic
bootstrap lower bound plus both order strata, drift, and memory penalties; only
positive conservative rewards can advance to ten-pair confirmation. Compile and
correctness failures receive hard negative rewards, and final promotion requires
the existing 3% paired gate, a 3% lower bound, and no more than 5% drift. This is
a noisy contextual bandit rather than PPO: kernel trials are too slow and sparse
for policy-gradient RL, while the bandit can reuse every measured candidate and
resume after interruption.

**First bandit episode completed end to end:** prior reports made `(rows=4,
simdgroups=1, occupancy)` the highest-UCB unseen action. Its four smoke pairs
were all positive (+2.95% median) and earned +2.36 conservative reward, so the
successive-halving stage queued confirmation. Ten confirmation pairs remained
positive in both order strata but settled at +2.30% overall; the deterministic
bootstrap lower bound was +2.07%, maximum drift 2.05%, and the eight-token
fingerprint remained exact. This is credible evidence of a small `(4,1)` gain,
but it does not clear the deliberately stricter 3% promotion threshold. The
database retained both episodes and the controller moved on rather than
overfitting the smoke result.

**Campaign hardening and generation boundary:** the controller can now exhaust
all remaining bounded actions while refitting after each result, then confirm
every nonnegative exact-match survivor during an idle run. It records the
controller PID and removes only abandoned `running` rows, making a killed
campaign retryable without treating the candidate as a permanent failure. Each
run also emits a structured kernel-generation context from the live database.
The proposed custom parent is the best confirmed geometry, currently `(4,1)`,
with native 144-byte weights and a packed scalar instruction pipeline. That
proposal follows the counter evidence: preserve activation amortization, reduce
mask/conversion/loop work, and do not repeat the failed float-vector dot or
expanded-metadata designs. No RAG or model API is needed for architecture search;
an API becomes optional only if novel Metal patch authorship is automated, while
the harness and reward remain immutable.

**Bounded search exhausted; first custom patch compiled:** all 17 occupancy and
vector-unpack actions reached terminal evidence. The only new positive smoke
outlier, `(4,4)`, reversed from +3.75% to -0.70% over ten idle confirmation
pairs; vector `(2,1)` settled at +0.04%. The best confirmed parent therefore
remains scalar `(4,1)` at +2.30%. The first custom mutation keeps that geometry
and the native Q4_K layout, reads each packed word as `uchar2`, accumulates direct
low/high nibble values, and removes the matching packed-word post-scales. Its
source transformation tests and the real pinned Metal release build pass; GPU
smoke rejected it at -3.33% median. Three pairs clustered between -3.31% and
-3.91%; a lone +11.54% outlier arrived with 26% baseline drift, so the
conservative reward correctly fell to -6.23. Exact tokens show the rewrite was
mathematically adequate, but explicit byte-to-float nibble conversion costs more
than the packed masks and post-scales it removed. The second custom mutation now
preserves the original arithmetic bit-for-bit and only applies clang full-unroll
to the templated four-row loop. Its source tests and pinned Metal build pass;
paired smoke is the next gate.

**Removed the manual custom-kernel handoff:** custom search is now a resumable
mutation graph. Alongside forced row unrolling, independent roots test explicit
packed-Q load reuse and direct named scale/min extraction; two child nodes compose
unrolling with each root after their parents finish. A single
`--until-exhausted --confirm-all-positive` invocation runs the graph, refits after
each episode, and confirms survivors. SQLite state drives a Mermaid artifact after
every node, so interruption recovery and experiment status are visible without
pasting output back into the implementation loop. All four new transformations
compile through the pinned Metal release toolchain before measurement.

**The fixed graph was not evolutionary coding:** after all six custom nodes
rejected, the graph had no mechanism to invent episode seven. Added a separate
steady-state evolutionary program search. A read-only structured code generator
proposes a complete candidate helper from an elite parent and a source-diverse
secondary parent; the controller owns static containment, semantic hashing,
novelty, compilation, token correctness, paired fitness, confirmation, plateau
stopping, SQLite resume, and Mermaid lineage. Fitness adds a small source-novelty
term to the unchanged conservative benchmark reward. Codex CLI can reuse saved
ChatGPT authentication, while `--oss` supports an explicitly local generator.
The offline fixture path completed generation, validation, deduplication,
registration, and lineage end to end. Live Codex generation remains explicit
opt-in because its context includes kernel source and benchmark evidence.

**Replaced the reference controller with OpenEvolve for campaigns:** OpenEvolve
0.3.2 now owns MAP-Elites, islands, inspiration selection, artifact feedback,
checkpoints, and traces. A process-serializable Codex CLI adapter invokes
`codex exec` from an empty temporary directory with an ephemeral read-only
sandbox and reuses `codex login`; shell API-key variables are removed to prevent
an accidental billing-mode switch. The LawOS evaluator remains independent and
uses a three-stage cascade: static source containment, four-pair exact-token
smoke, then ten-pair confirmation only for nonnegative smoke reward. A full
offline OpenEvolve episode selected the seed, applied a deterministic child
diff, compiled both programs, verified tokens, measured paired GPU performance,
updated two MAP-Elites cells, checkpointed, and wrote an evolution trace. The
fixture child was rejected. The first restricted run also exposed that Metal
command queues require host GPU access and that failure metrics must still
populate every configured feature dimension; environmental failures are no
longer cached. A live external Codex episode was not executed because transmitting
the private helper and benchmark context requires a separate explicit source-
egress approval.

**Spec:** plan §6.7 (Mac quantization tournament), §9.5 (prefill versus decode),
§12.4 (profile-selected operators), §12.6 (promotion gates), §12.7 (native Metal
kernel track)

---

## 2026-08-01 — Unit 6: lexical retrieval, and three coordinate systems again

**Tried:** hand-roll a BM25 and positional phrase index over the legal tree, then
diff it against tantivy the way Unit 4 diffed against llama.cpp.

**Broke #1 — before a line of retrieval code existed.** A posting has to carry the
byte range of its term, so I checked whether `node.text` is a slice of the cleaned
source. It is not. Node text is *rebuilt*: each line trimmed, then rejoined. 45 of
46 nodes on `real_extraction.txt` differ from their span's slice, and six were
worse than drift — `take_following_heading` consumes the line below a bare section
number and takes its body, but the node keeps the number line's span. Section 3.1
had a **three-byte span standing in for a 240-byte provision**. Every citation into
that document resolved to a section number.

**Broke #2 — one layer further down.** Fixing that exposed `CleanedText`, whose
doc comment claims "within a line the two coordinate systems advance together".
False when hyphenation repair runs: it splices bytes from the *next* raw line into
the middle of this one. `non-exclusive,` resolved to raw bytes reading
`non-\nexclusive`. Repairs now emit an interior checkpoint at the join.

**Broke #3 — my own test, in the direction that matters.** I asserted
`raw[start..start + word.len()] == word`. A word repaired across a line break
occupies *more* bytes in raw than in cleaned, so a length from one coordinate
system is meaningless in the other — the same mistake, one level up, as the one
the test was written to catch. Fixed by mapping both endpoints.

**The finding the unit existed to produce.** Definitions dominate lexical
retrieval and `b` is not the lever:

```
"Assigned Copyrights"   best definition rank 0 (4.14)   best clause rank 7 (1.74)
"Know-How"              best definition rank 0 (2.74)   best clause rank 7 (1.61)
```

Unchanged at `b = 0`, so it is not length normalization. A definitions article is
simply where a contract's vocabulary is densest. A weight tuned to flip it would
have to demote seven nodes and would be fitted to one document. Plan §8.13 already
answers it — definitions are an *expansion*, never a primary candidate — so they
are excluded rather than down-weighted.

**A quieter bug the same investigation surfaced.** `N` was 46 and `avgdl` 26.2,
computed over all nodes including the 34 definitions the scorer refuses to score.
The statistics described a corpus that was not being searched. `doc_freq` had it
too.

**The differential earned its keep — but not by passing.** 7 of 200 queries
disagreed with tantivy. Triaged: near-ties decided by length normalization
(`agreement`, 1.8465 vs 1.8417 — a 0.26% margin); query-side tokenization (`(5)`,
which tantivy splits); and one I nearly got wrong — query `14` matched a section
for tantivy because it shreds `10.14` **in the document text**. My first filter
checked the query and missed that entirely.

The last disagreement, `buyer` at 6.1%, I almost dismissed by widening a
threshold to fit. Instead I read `fieldnorm/code.rs`: tantivy stores field length
in one byte, exact to 40 and then bucketed — `280→312` is 11.4% wide, `440→472` is
7.3%. A 300-token node's length is *not representable* more finely than that, so
6.1% is unattributable. The tolerance now derives from that table, not from the
margins this fixture happens to produce.

**Learned:** "derive the threshold from the other implementation's encoding" is
the difference between a differential test and a test fitted to whatever it saw
first. And the harness's value was never the green check — it was being forced to
explain seven disagreements, two of which were my bugs.

**Spec:** plan §8.5 (indexes), §8.8 (BM25), §8.13 (definitions as expansion),
§8.17 (revision pinning), §13.2 (retrieval contract)

---

## 2026-08-01 — Unit 7: the graph, and the things a graph must be able to not know

**Tried:** typed edges over the tree, then a token-budgeted evidence package.

**The design decision the unit turned on.** `Target` has three variants, not one:
`Node`, `Unresolved`, and `Ambiguous`. Template drafting leaves citations to
sections that do not exist — `as set forth in Section 15.3` in an agreement ending
at 14 — and a graph that can only express "points there" has to drop them, turning
a hole in the evidence into silence. `Ambiguous` exists because Unit 5 proved `(i)`
is genuinely both the ninth letter and roman one; the *tree* can settle it from
sibling context, but a citation sitting in body text has no siblings.

**Testing `Ambiguous` required building a document by hand.** The tree builder is
specifically designed to prevent both readings existing under one parent, so no
fixture can produce it. The resolution logic still has to handle it. Constructing
`LawDocument` directly was the honest way to test a path real parsing cannot reach.

**The invariant worth more than the rest of the crate.** A rule delivered without
its exception tells the model the opposite of what the contract says, so expansion
follows exception edges in *both* directions — retrieval usually matches the broad
statement, since that is the text using the query's vocabulary, while the carve-out
that decides the answer shares almost no wording with it. When an exception cannot
be fitted in budget, the package records the node in `unqualified` and
`requires_review()` goes true rather than the package quietly shipping a rule
without its carve-out. Running the real agreement, seven nodes come back flagged —
the system reporting its own incompleteness instead of hiding it.

**Learned:** the useful part of a graph schema is what it can represent as
*unknown*. Resolved-or-nothing would have been simpler and would have silently
produced more confident, less correct packages.

**Spec:** plan §8.11 (graph expansion), §8.12 (context compiler), §8.15 (query
safety), §16.2 (legal-structure edge cases)

---

## 2026-08-01 — Unit 8: the measurement, and the win that wasn't

**Tried:** measure complete-evidence recall against CUAD's lawyer-marked spans,
compared with a naive fixed-chunk baseline.

**Broke #1 — the ground truth, before the pipeline got a chance.** CUAD's
`answer_start` is a *character* offset into a Python `str`. **529 of 1604 labels
land at a different byte offset**, the largest by 180 bytes. Reading them
unconverted would have misplaced a third of the ground truth and blamed the
pipeline for the miss. Third appearance of the Unit 2 bug, and the first time it
would have corrupted a *result* rather than a citation. `prep-cuad.py` converts
once at the boundary and verifies each label by slicing it back out; 0 rejected.

**Broke #2 — I reported a win that did not exist.** First run:

```
section-first + graph      recall 0.955   prefill 4747
fixed 512-token chunks     recall 0.364   prefill 1536
```

A 2.6× win, and entirely an artifact: I capped the baseline at three chunks while
the pipeline filled a 6000-token budget. Budget-matched — same per-question
budget, counted the same way by compiling a real prompt rather than estimating —
the baseline went from 0.364 to **0.909** on that subset. At 526 questions over 40
contracts:

```
section-first + graph      recall 0.691   prefill 4896
fixed 512-token chunks     recall 0.667   prefill 4517
```

788 vs 760 spans out of 1140, at 8% *more* prefill. **The phase gate is not met.**
It required beating the baseline on recall at lower prefill; this does neither
convincingly.

My own fairness test asserted the two see the same *bytes*. Same bytes, different
budget, is still a straw man — and it is the flattering direction, which is why it
survived until I looked at the prefill column.

**Where structure actually wins**, and it is legible:

```
Anti-Assignment             0.854 vs 0.292   +0.562
No-Solicit Of Customers     0.667 vs 0.333   +0.334
Affiliate License-Licensee  0.333 vs 0.800   -0.467
Most Favored Nation         0.000 vs 0.250   -0.250
```

Structure wins where the answer is one addressable provision with
cross-references. It loses where the answer is scattered prose a wide window
swallows whole. The aggregate hides both directions.

**Caveat on the questions.** They are generated as `"What does this agreement say
about {category}?"` — a category name, not a question anyone would ask. That
favours lexical overlap for both sides and probably understates a graph built for
multi-hop. The next honest step is real questions, not a better retriever.

**Learned:** a baseline is only a baseline once it has the same budget, and the
first number a pipeline produces about itself is the one to distrust most. The
harness found two of its own bugs before it found anything about the pipeline.

**Spec:** plan §14.2 (quality metrics), §14.5 (fairness and leakage controls),
§16.7 (evaluation edge cases), §18 Phase 4 exit gate

---

## 2026-08-01 — Unit 8, part two: measuring the measurement

**Tried:** ask the eval real questions instead of category names, expecting the
graph to look better.

**It looked worse, and the hypothesis was backwards.** CUAD ships the real
question inside its prompt boilerplate — "Is consent or notice required of a
party if the contract is assigned to a third party?" — after `Details:`. Swapping
those in dropped the pipeline from 0.691 to 0.621 while the baseline barely moved
(0.667 → 0.645). I had predicted the opposite: that category names, being bags of
the exact clause vocabulary, flattered lexical matching.

**Broke #1 — the metric punished precision.** `is_covered` required a *single*
retrieved range to contain a labelled span. The pipeline returns many small exact
nodes; the baseline returns one 512-token window. A 318-byte label fits inside one
window trivially and inside no single node. The categories it lost were exactly
the ones with long labels:

```
Change Of Control    median label 318 bytes    0.034
Document Name        median label  28 bytes    0.675
```

Fixed by testing the *union* of retrieved ranges. Gaps still fail — a hole is
where the proviso lives — but a seam does not, because both halves are in the
package and the model reads them. My own test had asserted the wrong thing
("two halves are not a whole") and asserted it confidently.

**Broke #2 — the graph was inert on the queries that needed it most.** Seeds all
sit at depth zero, and `Focused` used *every* candidate `search` returned. With
`max_nodes: 40`, forty seeds consume the entire budget and **not one edge is
followed**. A longer question matches more nodes, so the queries requiring
definitions and exceptions were precisely the ones that suppressed expansion.

**A table of contents parses as document structure.** Chasing the Change of
Control collapse turned up `2.1 Engagement; Grant of Rights. 8` — a contents line
read as a section whose body is the page number `8`. Worse, `LawDocument::new`
keeps the first node per address, so it permanently shadows the real §2.1.
2 of 60 CUAD contracts, silent and total on those two.

**The result worth keeping.** Sweeping the seed cap against a budget-matched
baseline:

```
seeds  pipeline  baseline  prefill  recall per 1k tokens
    4     0.546     0.512     3264                 1.673
    8     0.577     0.593     3863                 1.494
   16     0.614     0.646     4357                 1.409
   32     0.621     0.654     4534                 1.370
```

The curves **cross between 4 and 8**. Given budget to send half the contract,
chopping it into big windows works fine; structure earns its keep when the budget
is tight — which is the regime plan §8.6 specifies. Reported as a point estimate
this looks like a loss. Reported as a curve it is the architecture's actual claim,
and the claim holds on one side of it.

**Learned:** three of the four things that moved this number were bugs in the
*evaluation*, not the system — a coordinate conversion, an unmatched budget, and
a containment rule that penalised precision. A benchmark is software and deserves
the same suspicion. Also: I stated a hypothesis, tested it, and it was wrong in
the direction that would have flattered me. Writing it down beforehand is what
made that visible.

**Spec:** plan §8.6 (TTFT contract), §8.13 (query plans), §14.5 (fairness),
§16.1 (ingestion edge cases)

---

## 2026-08-13 — One-vector semantic baseline before ColBERT

**Tried:** implement the deliberately cheaper semantic control required by plan
§8.9 before spending complexity on late interaction. The baseline is BGE-small
v1.5 snapshot `ea104dacec62c0de699686887e3f920caeb4f3e3` through local
ONNX/FastEmbed, one normalized 384-dimensional vector per
non-definition legal node, exact cosine scan, and the model-card query
instruction. BM25 and dense results fuse by reciprocal rank; raw cosine and each
retriever's rank remain provenance rather than pretending their scores share a
scale. The existing router, graph traversal, prompt compiler, token budget, and
CUAD labels are unchanged across arms.

The first 20 prepared CUAD contracts produced 231 positive labelled questions in
release mode:

```text
retriever                     complete recall   mean prefill   mean time to evidence
section BM25 + graph                   0.633          2423                    9.0 ms
one-vector BGE-small + graph           0.668          2361                   12.6 ms
BM25 + BGE-small RRF + graph           0.719          2464                   13.2 ms
fixed 512-token chunks                 0.456          1964                       n/a
```

Hybrid adds 8.6 absolute recall points over the existing lexical path for 41
mean prompt tokens (+1.7%) and 4.2 ms of measured query-path latency. Dense-only
also beats lexical overall, but it is complementary rather than a replacement:
it rescued paraphrase-heavy categories such as Affiliate License-Licensee and
Price Restrictions while losing badly on Insurance and some exact legal
language. RRF retained the strengths of both and met the provisional 200 ms
hybrid query gate by a wide margin.

**The expensive number is compilation, not querying.** Dense indexes were rebuilt
for every document and averaged 8162.2 ms per document. The uncompressed vectors
averaged only 82.0 KiB per document, so exact scan is not yet the bottleneck and
adding ANN would solve the wrong problem. Persisting the vectors in the planned
`.lawdoc` package is the next productionization requirement.

**This is not yet a promotion claim.** The slice is the first 20 corpus entries,
not a frozen held-out split; the metric covers retrieval of positive CUAD spans,
not final answer correctness or human preference; and the model artifact is
cached rather than shipped in a signed package. It is enough to establish the
control ColBERT must beat. The late-interaction experiment should target the
remaining hybrid failures—especially Joint IP Ownership, Non-Transferable
License, and ROFR/ROFO/ROFN—and must improve complete-evidence recall enough to
pay for its larger index and query cost. No blind review is needed for that
retrieval gate; labeled spans and measured latency are the judge.

**Learned:** semantic retrieval earned a place in the candidate cascade, but the
one-vector result also narrowed the next question. ColBERT is no longer “add a
better retriever”; it is an ablation against 0.719 recall, 13.2 ms query-path
time, and 82.0 KiB/document on this exact slice.

**Spec:** plan §8.5 (compiled indexes), §8.6 (TTFT), §8.9 (ColBERT control),
§8.10 (RRF and provenance), §14.2 (complete-evidence recall), §18 Phase 4

---

## 2026-08-13 — BGE-M3 MaxSim does not beat the one-vector control

**Tried:** the next planned semantic candidate immediately after freezing the
one-vector result. FastEmbed 5.17.4 exposes native BGE-M3 multi-vector output, so
this required no Python service: quantized BGE-M3 snapshot
`2b34e84df040034d4b9eabb62383a87c18955822`, 512-token node truncation, one
normalized 1024-dimensional vector per encoder token, exact mean-MaxSim, and RRF
with the same BM25 results. Mean-MaxSim and summed MaxSim produce the same rank
for a fixed query; the mean keeps provenance scores comparable across query
lengths. BGE-M3's dense and learned-sparse outputs were intentionally discarded
so the late-interaction ablation changed only one retrieval component.

The identical first-20-contract, 231-question CUAD slice produced:

```text
retriever                         recall   prefill   time to evidence
BM25 + graph                       0.633      2423             10.1 ms
BGE-small one-vector + graph       0.668      2361             14.3 ms
BM25 + BGE-small RRF + graph       0.719      2464             13.9 ms
BGE-M3 MaxSim + graph              0.672      2280            137.4 ms
BM25 + BGE-M3 MaxSim RRF + graph   0.719      2474            137.2 ms
```

The quality result is a tie, not a promotion. MaxSim recovered Joint IP
Ownership (0.000 → 1.000), Irrevocable or Perpetual License (0.500 → 1.000), and
one Non-Transferable License span, but lost Covenant Not to Sue (0.600 → 0.200),
some Insurance, IP Ownership Assignment, License Grant, Termination for
Convenience, and Warranty Duration evidence. The complementary category changes
cancelled in aggregate.

The systems cost is unambiguous:

```text
                            BGE-small one-vector   BGE-M3 MaxSim
index build / document                 8.56 s             32.82 s
vector payload / document             82 KiB              28.8 MiB
query path                            13.9 ms             137.2 ms
observed process RSS                     n/a       approximately 6-8 GiB
```

MaxSim remains under the provisional 200 ms mounted-query gate, but it is about
10× slower per query and 360× larger on vector payload while adding no recall.
It therefore fails plan §8.9's recall-per-millisecond and memory promotion gate.
Compression or persisted indexes would reduce systems cost but cannot repair a
zero quality gain, so optimizing this exact candidate would be premature.

**Decision:** retain the generic exact late-interaction index and `--colbert`
benchmark arm for reproducibility, but do not wire BGE-M3 into `lawosd`. Keep
BM25+BGE-small RRF as the semantic candidate. Revisit late interaction only with
a materially different legal-domain model, a larger frozen evaluation split, or
evidence that a three-retriever ensemble improves final quality enough to pay for
the additional model and index.

**Learned:** ColBERT-style matching did recover multi-concept legal categories,
but “more expressive” was not “better overall.” Building the cheap control first
made the right decision obvious; without it, 0.719 would have looked like a win
over lexical retrieval instead of an expensive tie.

**Spec:** plan §8.6 (TTFT), §8.9 (late-interaction promotion gate), §8.10
(rank fusion), §14.5 (fair ablations), §18 Phase 4

---

## 2026-08-13 — One-vector encoder sweep favors BGE-base, but not current fusion

**Tried:** generalize the native ONNX one-vector evaluation arm so the encoder is
an explicit CLI choice and exact artifact identity remains in the report. Four
FastEmbed 5.17.4 choices now run through the same node representation, 512-token
limit, exact cosine scan, direct lookup, graph expansion, prompt compiler, and
token budget: BGE-small, quantized BGE-base v1.5, quantized GTE-base v1.5, and
quantized MXBAI-embed-large v1. The BGE and MXBAI model-card retrieval
instructions are applied only to queries; GTE receives no instruction.

The one-contract smoke gate (19 positive questions) rejected GTE and advanced
BGE-base and MXBAI:

```text
encoder              dense recall   BM25+dense recall   query path   vector payload
BGE-small                    0.609               0.717       ~11 ms          102 KiB
BGE-base-Q                   0.717               0.739       ~34 ms          204 KiB
GTE-base-Q                   0.652               0.609       ~13 ms          204 KiB
MXBAI-large-Q                0.804               0.717       ~26 ms          272 KiB
```

BGE-base then completed the identical first-20-contract, 231-question control:

```text
retriever                         recall   prefill   time to evidence
BM25 + graph                       0.633      2423             10.2 ms
BGE-base-Q one-vector + graph      0.731      2436             37.8 ms
BM25 + BGE-base-Q RRF + graph      0.719      2505             38.4 ms
```

Its cold index build averaged 8.21 seconds/document and 164.1 KiB/document of
uncompressed vectors. Dense-only BGE-base is therefore the best completed broad
one-vector arm so far: 1.2 absolute recall points above the established
BM25+BGE-small control, with a still-small index and sub-40 ms measured query
path. The gain is promising but too small, and the slice too exploratory, to
declare a production promotion by itself.

MXBAI's broad cold-build pass was interrupted after exceeding a 15-minute
development-time cutoff without completing. Its one-contract quality remains
interesting, but that result does not substitute for a comparable broad score;
the failed runtime budget is itself evidence against using it as the routine
iteration default. It remains selectable for a persisted-index or hardware-
accelerated follow-up rather than disappearing from the harness.

**Found:** equal-weight hybrid fusion reduced broad BGE-base recall from 0.731 to
0.719, just as it reduced MXBAI's smoke recall from 0.804 to 0.717. That is not
evidence that lexical retrieval is useless. It is evidence that the present
fusion rule needs its own ablation: each RRF contribution near the top is about
`1 / 60`, while the flat `0.1` consensus bonus can dominate rank evidence. The
next fair experiment is a frozen sweep of semantic/lexical weights and consensus
bonus, reporting dense-only and lexical-only controls throughout. Retuning on
these same 20 exploratory contracts and reporting only the winner would leak the
evaluation set into the policy.

**Decision:** keep BGE-small as the inexpensive named control, retain all four
encoder choices behind `--semantic-model`, and advance BGE-base-Q as the leading
dense-only challenger. Do not promote MXBAI or change the daemon retriever yet.
Resolve fusion on a frozen split, then compare the winning policy against both
BGE-small hybrid and BGE-base dense-only.

**Learned:** model choice and fusion choice are independent variables. A stronger
embedding can look worse when a heuristic consensus term overwhelms its rank,
so “hybrid” is not automatically an upgrade and must earn promotion like any
other retriever.

**Spec:** plan §8.6 (TTFT), §8.9 (one-vector control), §8.10 (rank fusion),
§14.5 (fair ablations), §18 Phase 4

---

## 2026-08-13 — Fusion sweep does not beat BGE-base dense-only

**Tried:** turn the fusion concern from the encoder sweep into a predeclared
ablation rather than tuning one value at a time against the score. The grid was
fixed before the broad result: lexical RRF weights `{0.25, 0.5, 1.0}` crossed
with consensus bonuses `{0, 0.005, 0.01}`, semantic weight fixed at `1.0`, RRF
constant fixed at `60`, and direct-match priority unchanged. The existing
equal-weight, `0.1`-consensus policy remained the legacy control. Lexical-only,
BGE-base dense-only, graph expansion, candidate count, prompt compiler, and
token budget were held constant on the same first-20-contract, 231-question
exploratory CUAD slice.

```text
lexical weight   consensus   recall   mean query path
0.25             0.000       0.727        46.2 ms
0.25             0.005       0.727        46.5 ms
0.25             0.010       0.727        46.2 ms
0.50             0.000       0.729        46.5 ms
0.50             0.005       0.729        46.3 ms
0.50             0.010       0.729        46.2 ms
1.00             0.000       0.719        45.7 ms
1.00             0.005       0.719        46.0 ms
1.00             0.010       0.719        46.9 ms

controls:
BGE-base dense-only                 0.731 recall, 2436 mean prefill
legacy equal-weight hybrid          0.719 recall, 2505 mean prefill
best swept hybrid (0.50 / 0.000)    0.729 recall, 2490 mean prefill
```

**Found:** reducing lexical influence repaired most of the legacy hybrid loss,
but no grid point beat the simpler dense-only policy. The best arm was 0.2
absolute recall points lower and spent 54 more mean prompt tokens. Consensus
bonus values in the tested range changed neither recall nor the winning policy;
the earlier suspicion that the `0.1` bonus was the primary cause was therefore
too strong. Equal lexical weight was the consequential variable on this slice.

The category trade is also not a hidden win. The best hybrid improved Document
Name (0.750 → 0.850), IP Ownership Assignment (0.467 → 0.533), Governing Law
(0.941 → 1.000), and Warranty Duration (0.500 → 0.583), but harmed
Post-Termination Services (0.542 → 0.250), Competitive Restriction Exception
(1.000 → 0.833), Expiration Date (0.824 → 0.765), and Non-Compete
(1.000 → 0.700). It still recalled none of Joint IP Ownership or
Non-Transferable License.

**Decision:** do not promote weighted hybrid RRF. Advance BGE-base dense-only as
the leading semantic policy and retain BM25/direct lookup as separate fast paths
and evaluation controls, not as an always-on fused ranking. Keep the parameterized
fusion API and `--fusion-sweep` harness for a later frozen held-out split or a
query router that can invoke lexical retrieval selectively. The current first-20
slice remains exploratory, so this selects the next implementation candidate; it
does not establish final production quality.

**Learned:** complementary retrievers do not imply that always-on rank fusion is
better. Here BM25 recovers several exact-language categories but displaces more
semantic evidence than it adds under the fixed seed and prompt budgets. Routing
is now a better hypothesis than further global weight tuning.

**Spec:** plan §8.6 (TTFT), §8.10 (candidate fusion), §8.13 (query plans),
§14.5 (fair ablations), §18 Phase 4

---

## 2026-08-13 — Persisted BGE-base vectors remove restart re-encoding

**Built:** the first daemon production path for the encoder selected by the
retrieval ablations. `lawosd --semantic-retrieval` loads quantized BGE-base v1.5
snapshot `738cad1c108e2f23649db9e44b2eab988626493b`, refuses an unapproved
revision, applies the retrieval instruction only to queries, and routes dense-
only candidates through the same `answer_with_retriever` boundary used by the
evaluation harness. Direct address and definition plans still resolve without
neural ranking; exhaustive plans retain their full-coverage or safe-positive
semantics.

The dense index now has a portable binary representation rather than being an
unrecoverable in-memory object. A `.lawdense` artifact contains:

- format magic and schema version;
- the full parsed-document revision;
- the full encoder/configuration identity;
- vector dimension and ordered `(NodeId, vector)` rows; and
- SHA-256 over the complete payload.

Mounting recomputes the document revision and eligible node sequence, checks the
model identity and dimensions, rejects non-finite or non-normalized vectors, and
verifies the checksum before returning an index. The daemon cache filename is
itself content-addressed over source-derived `DocumentId` plus encoder identity.
Missing or invalid derived data is rebuilt under the shared encoder lock and
published by write, `fsync`, atomic rename, and parent-directory `fsync`.
Another compilation thread rechecks the cache after acquiring the encoder lock
so it does not redundantly encode the same document.

**Measured:** release mode on the substantial Cerence CUAD IP agreement, with
the ONNX encoder already loaded in each daemon instance so the measurement
isolates document preparation:

```text
BGE-base-Q cold document compile        9,042.6 ms
restart parse + validated index mount       4.8 ms
persisted artifact                         231.8 KiB
```

The restart path was approximately 1,884× faster and an end-to-end daemon test
queried the mounted index for governing law and recovered the Delaware clause.
Deterministic injected-encoder tests also prove that a restart performs no
document encoding, query encoding still occurs, checksum corruption triggers
one rebuild, and the atomically replaced artifact survives the following
restart.

**Boundary:** this is a content-addressed derived sidecar, not yet the complete
plan §8.14 `.lawdoc` package. The source is still cleaned and parsed and the
legal graph and BM25 index are still rebuilt on restart. That remaining work is
small in this profile but must eventually move into the versioned document
package. The semantic path stays opt-in until the encoder is distributed as a
signed runtime artifact and the 20-contract exploratory result is confirmed on
a frozen held-out split.

**Learned:** exact scan was never the expensive part. Persisting 232 KiB of node
vectors turns an eleven-second document-encoder pass into a millisecond-scale
validated mount without weakening document/model identity checks. This is the
right optimization boundary; ANN would not have addressed restart cost.

**Spec:** plan §8.6 (time to evidence), §8.9 (one-vector control), §8.14
(compiled artifacts), §8.17 (revision pinning), §18 Phase 4
