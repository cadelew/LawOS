"""Pack the export into something you can actually get onto a remote GPU.

``cuad-sft.jsonl`` is ~313 MB because every record carries a full evidence
package. Most of that is never trained on: the natural refusal rate is ~87% and a
balanced run keeps a fraction of it. Selecting first and compressing after gets a
Colab-sized file without changing a single byte of any prompt or target.

The audit fields the full export carries -- label spans, document hashes,
coverage mode, review flags -- stay in the full file. This one keeps only what
training reads, plus the provenance needed to prove which export it came from and
to re-check the split boundary on the far side.

Run::

    ./.venv/bin/python -m lawtrain.pack --refusal-ratio 0.5

"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IN = REPO_ROOT / "artifacts/train/cuad-sft.jsonl"
DEFAULT_OUT = REPO_ROOT / "artifacts/train/cuad-sft-packed.jsonl.gz"

#: Fields the training loop reads, plus what is needed to verify provenance.
KEEP = (
    "schema_version",
    "split",
    "status",
    "document_family",
    "question",
    "prompt",
    "prompt_sha256",
    "prompt_tokens",
    "completion",
)

ANSWERED = "answered"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_IN)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--refusal-ratio",
        type=float,
        default=0.5,
        help="Share of refusal targets to keep per split. Pass -1 to keep all.",
    )
    parser.add_argument(
        "--max-prompt-tokens",
        type=int,
        default=6272,
        help="Drop examples whose prompt exceeds this. Uses the canonical count, "
        "so no tokenizer is needed here.",
    )
    parser.add_argument(
        "--splits",
        default="train,validation,test",
        help="The test split is included so the far side can score without a "
        "second transfer. It is never trained on; the trainer selects by name.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    wanted = {name.strip() for name in args.splits.split(",") if name.strip()}
    ratio = None if args.refusal_ratio < 0 else args.refusal_ratio

    buckets: dict[str, dict[str, list[dict]]] = {
        name: {"answered": [], "refusal": []} for name in wanted
    }
    total = too_long = 0

    with args.data.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record["split"] not in wanted:
                continue
            total += 1
            if record["prompt_tokens"] > args.max_prompt_tokens:
                too_long += 1
                continue
            slim = {key: record[key] for key in KEEP}
            kind = "answered" if record["status"] == ANSWERED else "refusal"
            buckets[record["split"]][kind].append(slim)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    written = Counter()
    with gzip.open(args.out, "wt", encoding="utf-8") as out:
        for split in sorted(wanted):
            answered = buckets[split]["answered"]
            refusals = buckets[split]["refusal"]
            if ratio is not None and answered and ratio < 1:
                allowed = int(len(answered) * ratio / (1.0 - ratio))
                refusals = refusals[:allowed]
            for record in answered + refusals:
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                written[f"{split}/{record['status']}"] += 1

    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    size_mb = args.out.stat().st_size / 1e6
    print(f"read    {total} records ({too_long} over {args.max_prompt_tokens} tokens)")
    for key in sorted(written):
        print(f"  {key:34} {written[key]}")
    print(f"wrote   {args.out}  ({size_mb:.1f} MB)")
    print(f"sha256  {digest}")


if __name__ == "__main__":
    main()
