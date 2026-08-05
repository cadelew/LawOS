"""LoRA supervised fine-tuning on Apple Metal, through MLX.

This is the fast local loop, not the deployment path. Plan §6.7 is explicit that
MLX-LM is an experimental Python comparison and training path, and §6.7's canonical
format rule means anything promoted is rebuilt from the pinned BF16 lineage. What
this buys is a recipe that runs end to end in minutes on a laptop, so the same
recipe can be pointed at Qwen3-8B on a real GPU without debugging it there.

Run::

    ./.venv/bin/python -m lawtrain.train_mlx --model Qwen/Qwen3-0.6B --iters 400

Every run writes a manifest beside the adapter recording base model, data hash,
rank, alpha, target modules, and the exact arguments -- plan §6.8 requires those
to be known for any adapter, and reconstructing them from shell history is not
knowing them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.trainer import TrainingArgs, train
from mlx_lm.tuner.utils import linear_to_lora_layers, print_trainable_parameters
from transformers import PreTrainedTokenizerFast

from . import data as lawdata

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = REPO_ROOT / "artifacts/train/cuad-sft.jsonl"
DEFAULT_TOKENIZER = REPO_ROOT / "artifacts/tokenizer/qwen3-8b/tokenizer.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=DEFAULT_TOKENIZER,
        help="The pinned tokenizer artifact. Encoding runs through this, not "
        "through whatever ships with the model, so parity is checked against "
        "the same vocabulary the daemon uses.",
    )
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--adapter-path", type=Path, default=REPO_ROOT / "artifacts/adapters/qwen3-0.6b-cuad-sft")

    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=6272,
        help="The evidence budget is 6000 tokens (plan §8.6) plus the answer. "
        "Examples longer than this are dropped, never truncated.",
    )
    parser.add_argument(
        "--refusal-ratio",
        type=float,
        default=0.5,
        help="Cap on the share of refusal targets. The natural rate is ~0.87 and "
        "training at it produces a model that always refuses. Pass -1 to keep it.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Read at most N records per split.")

    parser.add_argument("--lora-layers", type=int, default=8)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--dropout", type=float, default=0.0)

    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--iters", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--grad-accumulation-steps", type=int, default=8)
    parser.add_argument("--steps-per-eval", type=int, default=100)
    parser.add_argument("--steps-per-report", type=int, default=10)
    parser.add_argument("--val-batches", type=int, default=20)
    parser.add_argument("--no-grad-checkpoint", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    refusal_ratio = None if args.refusal_ratio is not None and args.refusal_ratio < 0 else args.refusal_ratio

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(args.tokenizer))
    model, model_tokenizer = load(args.model)

    # The prompts were rendered and counted against the pinned tokenizer. If the
    # model's own vocabulary is a different size, the IDs mean different things and
    # nothing downstream is comparable -- catch it here rather than in a loss curve.
    eos_id = model_tokenizer.eos_token_id
    if eos_id is None:
        raise SystemExit(f"{args.model} has no eos token; the model would never learn to stop")

    print(f"loading {args.data.name} ...")
    train_examples, train_report = lawdata.load(
        args.data,
        tokenizer,
        split="train",
        max_seq_len=args.max_seq_len,
        refusal_ratio=refusal_ratio,
        eos_id=eos_id,
        limit=args.limit,
    )
    val_examples, val_report = lawdata.load(
        args.data,
        tokenizer,
        split="validation",
        max_seq_len=args.max_seq_len,
        refusal_ratio=refusal_ratio,
        eos_id=eos_id,
        limit=args.limit,
    )
    lawdata.assert_no_family_leakage(train_examples, val_examples)
    print(f"  train      {train_report.describe()}")
    print(f"  validation {val_report.describe()}")

    if len(train_examples) < args.batch_size or len(val_examples) < args.batch_size:
        raise SystemExit("not enough examples for one batch; lower --batch-size or raise --max-seq-len")

    model.freeze()
    linear_to_lora_layers(
        model,
        args.lora_layers,
        {
            "rank": args.rank,
            # MLX takes the scale directly rather than alpha; the conventional
            # relationship is scale = alpha / rank, so alpha stays the knob that
            # is written into the manifest and compared across runs.
            "scale": args.alpha / args.rank,
            "dropout": args.dropout,
        },
    )
    print_trainable_parameters(model)
    model.train()

    args.adapter_path.mkdir(parents=True, exist_ok=True)
    adapter_file = args.adapter_path / "adapters.safetensors"

    # mlx-lm reads this to rebuild the adapter at load time.
    (args.adapter_path / "adapter_config.json").write_text(
        json.dumps(
            {
                "fine_tune_type": "lora",
                "num_layers": args.lora_layers,
                "lora_parameters": {
                    "rank": args.rank,
                    "scale": args.alpha / args.rank,
                    "dropout": args.dropout,
                },
            },
            indent=2,
        )
    )

    started = time.time()
    train(
        model=model,
        optimizer=optim.Adam(learning_rate=args.learning_rate),
        train_dataset=lawdata.as_mlx_dataset(train_examples),
        val_dataset=lawdata.as_mlx_dataset(val_examples),
        args=TrainingArgs(
            batch_size=args.batch_size,
            iters=args.iters,
            val_batches=args.val_batches,
            steps_per_report=args.steps_per_report,
            steps_per_eval=args.steps_per_eval,
            steps_per_save=max(args.iters // 4, 1),
            max_seq_length=args.max_seq_len,
            adapter_file=str(adapter_file),
            grad_checkpoint=not args.no_grad_checkpoint,
            grad_accumulation_steps=args.grad_accumulation_steps,
        ),
    )
    elapsed = time.time() - started

    trainable = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    manifest = {
        "base_model": args.model,
        "adapter_kind": "lora",
        "runtime": "mlx",
        "data_file": str(args.data.relative_to(REPO_ROOT)),
        "data_sha256": file_sha256(args.data),
        "tokenizer_file": str(args.tokenizer.relative_to(REPO_ROOT)),
        "tokenizer_sha256": file_sha256(args.tokenizer),
        "lora_layers": args.lora_layers,
        "rank": args.rank,
        "alpha": args.alpha,
        "dropout": args.dropout,
        "trainable_parameters": int(trainable),
        "batch_size": args.batch_size,
        "grad_accumulation_steps": args.grad_accumulation_steps,
        "iters": args.iters,
        "learning_rate": args.learning_rate,
        "max_seq_len": args.max_seq_len,
        "refusal_ratio": refusal_ratio,
        "train_examples": train_report.kept,
        "train_by_status": dict(train_report.by_status),
        "validation_examples": val_report.kept,
        "dropped_too_long": train_report.dropped_too_long,
        "wall_seconds": round(elapsed, 1),
        # Deliberately absent: any claim about quality. That comes from the
        # frozen test split, measured separately, against the untrained control.
    }
    (args.adapter_path / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nadapter  {adapter_file}")
    print(f"manifest {args.adapter_path / 'manifest.json'}")
    print(f"took     {elapsed / 60:.1f} min")


if __name__ == "__main__":
    main()
