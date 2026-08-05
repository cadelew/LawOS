"""Loading the exported SFT set, and refusing to train on it if it drifted.

The dataset is produced by ``lawos-cli export-sft``. Nothing here renders a
prompt, applies a chat template, or decides what an answer should be: all of that
lives in Rust, in the same code the daemon serves from, and duplicating any of it
here would produce a second renderer that silently disagrees with the first.

What this module does own is the boundary check. A JSONL record carries the
canonical token count that ``lawtoken`` computed. If this tokenizer disagrees,
every sequence length, every loss mask offset, and every claim about prefill cost
is wrong -- and nothing downstream would notice, because a model trains perfectly
happily on a prompt that is one token off from the one it will be served.

So parity is asserted, loudly, before a single step runs.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

SCHEMA_VERSION = 1

#: Statuses a target may carry. Mirrors ``lawevidence::schema::AnswerStatus``.
ANSWERED = "answered"
INSUFFICIENT = "insufficient_evidence"
NOT_PRESENT = "not_present"
REFUSALS = (INSUFFICIENT, NOT_PRESENT)


class ParityError(RuntimeError):
    """This tokenizer does not reproduce the canonical token count."""


@dataclass(frozen=True)
class Example:
    """One training example, tokenized.

    ``tokens`` is the full sequence and ``offset`` is where the completion
    starts. Everything before ``offset`` is masked out of the loss: with a ~3000
    token evidence package and a ~60 token answer, training on the whole sequence
    optimises almost entirely for reproducing the contract, and the part we
    actually want learned contributes about two percent of the signal.
    """

    tokens: list[int]
    offset: int
    status: str
    split: str
    document_family: str

    def __len__(self) -> int:
        return len(self.tokens)


@dataclass
class LoadReport:
    """What was read, and what was left out."""

    total: int = 0
    kept: int = 0
    dropped_too_long: int = 0
    dropped_by_balance: int = 0
    longest_kept: int = 0
    by_status: Counter = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.by_status is None:
            self.by_status = Counter()

    def describe(self) -> str:
        parts = [
            f"{self.kept} of {self.total} examples",
            f"longest {self.longest_kept} tokens",
            ", ".join(f"{name} {count}" for name, count in sorted(self.by_status.items())),
        ]
        if self.dropped_too_long:
            parts.append(f"{self.dropped_too_long} dropped as too long")
        if self.dropped_by_balance:
            parts.append(f"{self.dropped_by_balance} refusals dropped for balance")
        return " | ".join(parts)


def read_jsonl(path: Path) -> Iterable[dict]:
    """Stream records. The file is a few hundred megabytes; do not slurp it."""
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def encode(tokenizer, prompt: str, completion: str, *, eos_id: int | None) -> tuple[list[int], int]:
    """Tokenize a record into ``(tokens, completion_offset)``.

    ``add_special_tokens=False`` on both halves is not a detail. The prompt is
    already a complete rendering -- role markers, the ``<think>`` block, every
    control token -- produced by ``lawprompt`` against the pinned Qwen3 template.
    Letting the tokenizer prepend anything of its own would corrupt the very ABI
    the Rust side exists to pin, and would do it invisibly.
    """
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    completion_ids = tokenizer.encode(completion, add_special_tokens=False)
    if eos_id is not None:
        # Without a terminator the model never learns to stop, and generation runs
        # to the token limit repeating the last field of the JSON.
        completion_ids = completion_ids + [eos_id]
    return prompt_ids + completion_ids, len(prompt_ids)


def check_parity(record: dict, prompt_ids_len: int) -> None:
    """Assert this tokenizer agrees with the one that rendered the prompt."""
    canonical = record["prompt_tokens"]
    if prompt_ids_len != canonical:
        raise ParityError(
            "tokenizer disagrees with the canonical prompt ABI: "
            f"{prompt_ids_len} tokens here, {canonical} from lawtoken, "
            f"for {record['document']} / {record['category']}.\n"
            "The adapter would be trained on a prompt the daemon does not send. "
            "Check that the tokenizer matches artifacts/tokenizer/qwen3-8b/ and "
            "that add_special_tokens=False is in effect."
        )


def load(
    path: Path,
    tokenizer,
    *,
    split: str,
    max_seq_len: int,
    refusal_ratio: float | None = None,
    eos_id: int | None = None,
    parity_check: bool = True,
    limit: int | None = None,
) -> tuple[list[Example], LoadReport]:
    """Read one split, tokenized and length-filtered.

    ``refusal_ratio`` caps the share of refusal targets. The natural rate in CUAD
    is about 87%, because most clause categories are absent from most contracts.
    That is the true prior and it is also useless to train on: a model that always
    refuses scores 87% and learns nothing about citing. Capping it teaches the
    *distinction*; the operating prior is a decision for inference, not for the
    loss. Passing ``None`` keeps the natural rate.

    Refusals are dropped deterministically from the end of a stable ordering
    rather than sampled, so two runs over the same file train on the same data.
    """
    report = LoadReport()
    answered: list[Example] = []
    refusals: list[Example] = []

    for record in read_jsonl(path):
        if record.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                f"record schema_version {record.get('schema_version')} != {SCHEMA_VERSION}; "
                "re-run `lawos-cli export-sft`"
            )
        if record["split"] != split:
            continue
        report.total += 1
        if limit is not None and report.total > limit:
            break

        tokens, offset = encode(
            tokenizer, record["prompt"], record["completion"], eos_id=eos_id
        )
        if parity_check:
            check_parity(record, offset)

        if len(tokens) > max_seq_len:
            # Truncation is not an option: cutting the prompt removes evidence the
            # target cites, which turns a correct example into one that teaches
            # citing something not present.
            report.dropped_too_long += 1
            continue

        example = Example(
            tokens=tokens,
            offset=offset,
            status=record["status"],
            split=record["split"],
            document_family=record["document_family"],
        )
        (answered if record["status"] == ANSWERED else refusals).append(example)

    if refusal_ratio is not None and answered:
        # n refusals such that n / (n + answered) == ratio
        allowed = int(len(answered) * refusal_ratio / (1.0 - refusal_ratio)) if refusal_ratio < 1 else len(refusals)
        if allowed < len(refusals):
            report.dropped_by_balance = len(refusals) - allowed
            refusals = refusals[:allowed]

    kept = answered + refusals
    report.kept = len(kept)
    report.longest_kept = max((len(e) for e in kept), default=0)
    report.by_status = Counter(e.status for e in kept)
    return kept, report


def as_mlx_dataset(examples: Sequence[Example]) -> list[tuple[list[int], int]]:
    """The shape ``mlx_lm.tuner.trainer.iterate_batches`` consumes.

    It indexes the dataset directly and expects ``(tokens, offset)``, so a plain
    list of tuples is a complete implementation. Deliberately not
    ``CompletionsDataset``: that class runs ``apply_chat_template`` over the
    prompt, which would wrap this already-rendered canonical prompt in a *second*
    chat template -- the exact double-rendering the Rust exporter exists to
    prevent.
    """
    return [(e.tokens, e.offset) for e in examples]


def assert_no_family_leakage(*splits: Sequence[Example]) -> None:
    """No source document family may appear in two splits.

    Plan §7.7 requires splitting by family rather than at random, because CUAD
    contains many filings by one entity and near-duplicate contracts leak a test
    answer into training. The exporter assigns splits by hashing the family, so
    this should never fire -- which is why it is worth asserting: it is cheap, and
    a silent leak inflates every number produced afterwards.
    """
    seen: dict[str, int] = {}
    for index, split in enumerate(splits):
        for example in split:
            previous = seen.setdefault(example.document_family, index)
            if previous != index:
                raise ValueError(
                    f"family {example.document_family!r} appears in split "
                    f"{previous} and split {index}"
                )
