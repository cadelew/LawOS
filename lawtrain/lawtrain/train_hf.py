"""QLoRA supervised fine-tuning on CUDA, for Qwen3-8B.

Same data, same targets, same loss masking as ``train_mlx``. The only thing that
changes is the backend and the base model, which is the point: the recipe is
debugged locally on a model that trains in minutes, then pointed at the
deployment target on a GPU.

# Sequence length is the binding constraint, not model size

Qwen3-8B in NF4 is about 5.5 GB of weights, which fits a free-tier T4 with room
to spare. What does not fit is the logits tensor. A 6272-token sequence over a
151936-token vocabulary is 6272 x 151936 x 2 bytes = 1.9 GB in half precision,
and the cross-entropy upcast makes it several times that -- larger than the model.

Almost all of it is waste. The prompt is masked out of the loss, so logits for the
first ~6200 positions are computed and discarded. Passing ``logits_to_keep``
computes only the tail the loss actually reads, which is what makes 6K-token SFT
possible on a small card at all.

# Batch size is 1, deliberately

``logits_to_keep`` counts positions from the end of the sequence, so a padded
batch of unequal lengths would keep a different span for each row. Gradient
accumulation gets the same effective batch without that ambiguity, and at these
sequence lengths a real batch would not fit regardless.

# Untested on this machine

The MLX path in ``train_mlx`` has been run. This one has not: the development
machine has no CUDA device. Treat the first run as a smoke test -- use
``--limit`` and a handful of iterations before committing to a full run.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from . import data as lawdata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("cuad-sft-packed.jsonl.gz"))
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--adapter-path", type=Path, default=Path("qwen3-8b-cuad-sft"))

    parser.add_argument("--max-seq-len", type=int, default=6272)
    parser.add_argument("--refusal-ratio", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=None)

    parser.add_argument("--lora-layers", type=int, default=0, help="0 applies LoRA to every layer.")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--dropout", type=float, default=0.05)

    parser.add_argument("--iters", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--grad-accumulation-steps", type=int, default=8)
    parser.add_argument("--steps-per-report", type=int, default=10)
    parser.add_argument("--steps-per-eval", type=int, default=100)
    parser.add_argument("--val-batches", type=int, default=20)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-4bit", action="store_true", help="Load in bf16/fp16 instead of NF4.")
    return parser.parse_args()


def pick_dtype() -> tuple[torch.dtype, str]:
    """bf16 where the hardware has it, fp16 otherwise.

    A free-tier T4 is Turing (compute 7.5) and has no bfloat16 support. Silently
    requesting it there produces either an error or an emulated slow path, so the
    choice is made explicitly and printed.
    """
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device; this is the GPU path, use train_mlx locally")
    major, minor = torch.cuda.get_device_capability()
    name = torch.cuda.get_device_name()
    if major >= 8:
        return torch.bfloat16, f"{name} (sm_{major}{minor}, bf16)"
    return torch.float16, f"{name} (sm_{major}{minor}, no bf16 -- using fp16)"


def open_maybe_gzip(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def load_split(path: Path, tokenizer, split: str, args, eos_id: int):
    """Read one split. Mirrors ``lawtrain.data.load`` but over a gzip file."""
    import json as _json

    answered, refusals = [], []
    total = too_long = 0
    with open_maybe_gzip(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = _json.loads(line)
            if record["split"] != split:
                continue
            total += 1
            if args.limit is not None and total > args.limit:
                break
            tokens, offset = lawdata.encode(
                tokenizer, record["prompt"], record["completion"], eos_id=eos_id
            )
            lawdata.check_parity(record, offset)
            if len(tokens) > args.max_seq_len:
                too_long += 1
                continue
            item = (tokens, offset, record["status"], record["document_family"])
            (answered if record["status"] == lawdata.ANSWERED else refusals).append(item)

    ratio = None if args.refusal_ratio < 0 else args.refusal_ratio
    if ratio is not None and answered and ratio < 1:
        allowed = int(len(answered) * ratio / (1.0 - ratio))
        refusals = refusals[:allowed]
    kept = answered + refusals
    print(
        f"  {split:11} {len(kept)} of {total} | answered {len(answered)} "
        f"| refusals {len(refusals)} | {too_long} over {args.max_seq_len} tokens"
    )
    return kept


def batch_loss(model, tokens: list[int], offset: int, device) -> torch.Tensor:
    """Cross-entropy over the completion only.

    ``logits_to_keep=K`` returns logits for the final ``K`` positions. To predict
    tokens ``offset..L-1`` the loss needs logits at positions ``offset-1..L-2``,
    so ``K = L - offset + 1`` covers exactly that span plus the final position,
    which is then dropped by the shift.
    """
    length = len(tokens)
    keep = length - offset + 1
    ids = torch.tensor([tokens], dtype=torch.long, device=device)
    out = model(input_ids=ids, logits_to_keep=keep)
    # Positions offset-1 .. L-2 predict tokens offset .. L-1.
    logits = out.logits[:, :-1, :]
    targets = ids[:, offset:]
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1)
    )


@torch.no_grad()
def evaluate(model, dataset, device, batches: int) -> float:
    model.eval()
    losses = []
    for tokens, offset, _, _ in dataset[:batches]:
        losses.append(batch_loss(model, tokens, offset, device).item())
    model.train()
    return sum(losses) / max(len(losses), 1)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    dtype, description = pick_dtype()
    print(f"device   {description}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise SystemExit(f"{args.model} has no eos token; the model would never learn to stop")

    print(f"loading  {args.data}")
    # The parity check inside load_split is what pins the tokenizer. If this
    # tokenizer is not the one that rendered the prompts, the canonical token
    # counts will not reproduce and the run stops before it starts.
    train_set = load_split(args.data, tokenizer, "train", args, eos_id)
    val_set = load_split(args.data, tokenizer, "validation", args, eos_id)
    lawdata.assert_no_family_leakage(
        [lawdata.Example([], 0, s, "train", f) for _, _, s, f in train_set],
        [lawdata.Example([], 0, s, "validation", f) for _, _, s, f in val_set],
    )
    if not train_set:
        raise SystemExit("no training examples survived filtering")

    quantization = None
    if not args.no_4bit:
        # QLoRA loads a frozen 4-bit base; plan §6.7 permits that explicitly and
        # requires the promoted artifact be rebuilt from the BF16 lineage, so this
        # quantization is a training-time memory decision and nothing else.
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        quantization_config=quantization,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if quantization is not None:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    layers_to_transform = None
    if args.lora_layers > 0:
        depth = model.config.num_hidden_layers
        layers_to_transform = list(range(depth - args.lora_layers, depth))

    model = get_peft_model(
        model,
        LoraConfig(
            r=args.rank,
            lora_alpha=int(args.alpha),
            lora_dropout=args.dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            layers_to_transform=layers_to_transform,
        ),
    )
    model.print_trainable_parameters()
    model.train()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.learning_rate
    )
    total_steps = args.iters
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            (step + 1) / max(args.warmup_steps, 1)
            if step < args.warmup_steps
            else 0.5 * (1 + math.cos(math.pi * (step - args.warmup_steps) / max(total_steps - args.warmup_steps, 1)))
        ),
    )

    device = torch.device("cuda")
    started = time.time()
    cursor = 0
    running = []
    history = []
    for step in range(args.iters):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accumulation_steps):
            tokens, offset, _, _ = train_set[cursor % len(train_set)]
            cursor += 1
            loss = batch_loss(model, tokens, offset, device) / args.grad_accumulation_steps
            loss.backward()
            running.append(loss.item() * args.grad_accumulation_steps)
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        )
        optimizer.step()
        schedule.step()

        if (step + 1) % args.steps_per_report == 0:
            mean = sum(running) / len(running)
            peak = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"iter {step + 1:>5}  train loss {mean:.3f}  "
                f"lr {schedule.get_last_lr()[0]:.2e}  peak {peak:.1f} GB  "
                f"{(time.time() - started) / 60:.1f} min"
            )
            history.append({"step": step + 1, "train_loss": round(mean, 4)})
            running = []
        if (step + 1) % args.steps_per_eval == 0 or step + 1 == args.iters:
            val = evaluate(model, val_set, device, args.val_batches)
            print(f"iter {step + 1:>5}  val loss   {val:.3f}")
            history.append({"step": step + 1, "val_loss": round(val, 4)})

    args.adapter_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.adapter_path)
    tokenizer.save_pretrained(args.adapter_path)

    manifest = {
        "base_model": args.model,
        "adapter_kind": "qlora" if quantization is not None else "lora",
        "runtime": "transformers+peft",
        "torch": torch.__version__,
        "device": description,
        "compute_dtype": str(dtype),
        "data_file": args.data.name,
        "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "rank": args.rank,
        "alpha": args.alpha,
        "dropout": args.dropout,
        "lora_layers": args.lora_layers or "all",
        "target_modules": [
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
        ],
        "iters": args.iters,
        "grad_accumulation_steps": args.grad_accumulation_steps,
        "effective_batch": args.grad_accumulation_steps,
        "learning_rate": args.learning_rate,
        "max_seq_len": args.max_seq_len,
        "refusal_ratio": args.refusal_ratio,
        "train_examples": len(train_set),
        "validation_examples": len(val_set),
        "wall_seconds": round(time.time() - started, 1),
        "history": history,
        # No quality claim here. That comes from the frozen test split, scored
        # against the untrained control.
    }
    (args.adapter_path / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nadapter  {args.adapter_path}")
    print(f"took     {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
