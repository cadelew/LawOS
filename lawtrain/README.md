# lawtrain

Offline supervised fine-tuning for LawOS. Plan §5 puts this downstream of the
daemon as a Python package; nothing here is on the serving path.

## What it trains, and what it does not

Plan §7.1 orders adaptation cheapest-first. This is step 3 — **supervised task
adaptation** — and it comes before DAPT on purpose, not for convenience: §7.5
requires that any promoted DAPT claim be measured against an *SFT-only control
with an identical downstream recipe*. That control is this. DAPT cannot be
evaluated until it exists.

The target is the structured answer in `lawevidence::schema`: a status and a list
of citations. There is no prose, because CUAD supplies labelled spans and a span
is not an argument — inventing explanations would be fabricating the supervision.
Prose is a Stage C distillation question (§7.4) and needs a teacher.

So what this teaches is format and grounding discipline: emit valid schema, cite
only provisions that were shown, quote text that is actually in them, and refuse
when the evidence does not settle the question.

## Where the data comes from

Not synthetic. No model generated any of it.

| Layer | Source |
| --- | --- |
| Documents | CUAD v1 — 510 real commercial contracts filed as SEC EDGAR exhibits |
| Labels | CUAD's human annotations: 13,823 spans and 14,208 ground-truth absences |
| Questions | CUAD's own `Details:` clause per category |
| Prompts | The real retrieval pipeline, run per question |
| Targets | Derived from the human labels, then checked by the production verifier |

## The one rule this package follows

**It does not render prompts.** `lawos-cli export-sft` does, using the same
`lawprompt` code the daemon serves from. A chat template applied here would be a
second renderer, and the adapter would be tuned on a prompt that never reaches
inference — a failure that shows up nowhere in a loss curve.

The boundary is enforced rather than trusted. Every record carries the token count
`lawtoken` computed, and `data.check_parity` refuses to train if this tokenizer
disagrees. Measured over the current export: 400/400 exact.

## Running it

Generate the data (Rust, ~9 minutes over 510 contracts):

```bash
cargo run --release -p lawos-cli -- export-sft --limit 1000
```

Train locally on Apple Metal — verified working, ~9 GB peak on an M4:

```bash
./.venv/bin/python -m lawtrain.train_mlx --model Qwen/Qwen3-0.6B --iters 400
```

Pack for a remote GPU (313 MB → 12 MB, selection before compression):

```bash
./.venv/bin/python -m lawtrain.pack --refusal-ratio 0.5
```

Train Qwen3-8B on CUDA. **This path has not been run** — the development machine
has no CUDA device. Smoke-test it with `--limit 40 --iters 4` first:

```bash
python -m lawtrain.train_hf --model Qwen/Qwen3-8B --data cuad-sft-packed.jsonl.gz
```

## Two things that make 6K-token SFT fit

**The prompt is masked out of the loss.** With a ~3000-token evidence package and
a ~60-token answer, training on the whole sequence optimises almost entirely for
reproducing the contract; the part that matters contributes about 2% of the
signal.

**Only the logits the loss reads are computed.** A 6272-token sequence over a
151936-token vocabulary is a 1.9 GB logits tensor in half precision — larger than
the 4-bit model. Nearly all of it covers masked positions. `logits_to_keep` on the
CUDA path computes just the completion tail, which is what makes this feasible on
a 16 GB card.

## Class balance

The natural refusal rate is ~87%, because most clause categories are absent from
most contracts. That is the true prior and it is useless to train on: a model that
always refuses scores 87% and learns nothing about citing. `--refusal-ratio`
caps it — 0.5 by default — so the model learns the *distinction*. The operating
prior is an inference decision, not a loss decision.

Refusals are dropped deterministically from a stable ordering, never sampled, so
two runs over one file train on the same data.

## Splits

Assigned in the exporter by hashing the document family — the filing entity, which
is the segment before the first underscore in a CUAD filename — so every filing by
one company lands in one split. Plan §7.7 requires this: random splitting leaks a
test answer into training through near-duplicate contracts.

Current export: 459 families across 504 documents, **zero families spanning more
than one split**, asserted again at load time.

The family key is a proxy and does not catch two companies filing the same law
firm's template. Finding those needs content shingling.

## What has not been done yet

- **Stage A baseline (§7.2).** The untrained model has not been scored on the
  frozen test split. Until it is, no adapter result means anything.
- Merging to BF16, GGUF conversion, and the llama.cpp serving path.
- Memorization and canary-extraction tests, which §7.7 requires of any promoted
  adapter.
- A recorded license and source URL for CUAD in `artifacts/corpus/`, which §7.7's
  use-rights field requires.
