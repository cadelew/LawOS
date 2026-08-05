#!/usr/bin/env python3
"""Turn CUAD's annotations into a labelled evidence set LawOS can measure against.

CUAD ships 510 real SEC contracts with 41 clause categories annotated by lawyers.
Each annotation gives the answer text and an `answer_start`. That offset is the
one thing this script exists to get right.

**`answer_start` is a character offset.** It indexes a Python `str`, which counts
codepoints. Rust indexes `&str` by bytes. On any contract containing a curly
quote, an em dash, or an accented party name — which is most of them — the two
diverge, and every label after the first non-ASCII character lands in the wrong
place. Nothing errors; the recall number just comes out quietly too low, and the
pipeline gets blamed for it.

This is the Unit 2 bug arriving in the evaluation harness. The fix is the same:
convert once, at the boundary, and verify by slicing the span back out and
comparing it to the answer text CUAD also provides. Labels that fail that check
are *reported*, not dropped — silently discarding unmatched annotations inflates
recall by removing exactly the cases the pipeline is worst at.

`is_impossible` marks a category genuinely absent from a contract. Those are the
only ground-truth absences available, and they are the sole honest test of the
rule that a targeted miss may not become a claim of absence.

Usage:
    ./.venv/bin/python scripts/prep-cuad.py [--limit N] [--out PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZIP = ROOT / "artifacts/corpus/CUAD_v1.zip"
DEFAULT_OUT = ROOT / "artifacts/corpus/cuad-labels.json"
TEXT_DIR = ROOT / "artifacts/corpus/CUAD_v1/full_contract_txt"


def category_of(qa_id: str) -> str:
    """CUAD encodes the category after a double underscore in the question id."""
    return qa_id.split("__", 1)[1] if "__" in qa_id else qa_id


def question_of(question: str) -> str:
    """The natural-language question buried in CUAD's prompt boilerplate.

    Every CUAD question is wrapped in annotator instructions — "Highlight the
    parts (if any) of this contract related to X that should be reviewed by a
    lawyer. Details: ..." — and only the part after `Details:` is a question a
    user would actually ask:

        Anti-Assignment -> Is consent or notice required of a party if the
                           contract is assigned to a third party?

    Evaluating with the category name instead is a measurement error, not a
    simplification. A category name is a bag of the exact terms the clause uses,
    which flatters any lexical retriever and gives a graph built for multi-hop
    nothing to traverse.
    """
    if "Details:" in question:
        return question.split("Details:", 1)[1].strip()
    return question.strip()


def char_to_byte_map(text: str) -> list[int]:
    """Byte offset of every character position, plus the end.

    Built once per contract rather than per label: `len(text[:n].encode())` inside
    a loop is quadratic, and CUAD contracts run to 150k characters.
    """
    offsets = [0] * (len(text) + 1)
    total = 0
    for index, character in enumerate(text):
        offsets[index] = total
        total += len(character.encode("utf-8"))
    offsets[len(text)] = total
    return offsets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="contracts to emit")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    if not ZIP.exists():
        raise SystemExit(f"missing {ZIP}")

    with zipfile.ZipFile(ZIP) as archive:
        with archive.open("CUAD_v1/CUAD_v1.json") as handle:
            corpus = json.load(handle)
        # The .txt files are what the offsets index, so they are the copy of the
        # text to keep. Extract them alongside the labels.
        TEXT_DIR.mkdir(parents=True, exist_ok=True)
        members = [
            name
            for name in archive.namelist()
            if name.startswith("CUAD_v1/full_contract_txt/") and name.endswith(".txt")
        ]
        for name in members:
            target = TEXT_DIR / Path(name).name
            if not target.exists():
                target.write_bytes(archive.read(name))

    documents = []
    checked = 0
    mismatched = 0
    impossible = 0

    entries = corpus["data"]
    if args.limit:
        entries = entries[: args.limit]

    for entry in entries:
        title = entry["title"]
        paragraphs = entry.get("paragraphs", [])
        if not paragraphs:
            continue
        # CUAD puts the whole contract in one paragraph context.
        text = paragraphs[0]["context"]
        byte_of = char_to_byte_map(text)
        raw = text.encode("utf-8")

        categories = {}
        for qa in paragraphs[0].get("qas", []):
            name = category_of(qa["id"])
            record = categories.setdefault(
                name,
                {"impossible": False, "spans": [], "question": question_of(qa["question"])},
            )
            if qa.get("is_impossible"):
                record["impossible"] = True
                impossible += 1
                continue
            for answer in qa.get("answers", []):
                checked += 1
                start_char = answer["answer_start"]
                answer_text = answer["text"]
                end_char = start_char + len(answer_text)
                if end_char > len(text):
                    mismatched += 1
                    continue
                start = byte_of[start_char]
                end = byte_of[end_char]
                # The verification the whole script turns on: slice the span back
                # out and require it to be what CUAD says it is.
                if raw[start:end].decode("utf-8", errors="replace") != answer_text:
                    mismatched += 1
                    continue
                record["spans"].append([start, end])

        documents.append(
            {
                "title": title,
                "text_bytes": len(raw),
                "categories": {
                    name: value
                    for name, value in sorted(categories.items())
                    if value["spans"] or value["impossible"]
                },
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "documents": documents,
                "labels_checked": checked,
                "labels_mismatched": mismatched,
                "impossible_labels": impossible,
            },
            indent=1,
        )
    )

    rate = 100.0 * mismatched / checked if checked else 0.0
    print(
        f"[{len(documents)} contracts, {checked} labels, "
        f"{mismatched} rejected ({rate:.2f}%), {impossible} is_impossible]",
        file=sys.stderr,
    )
    print(f"[wrote {args.out}]", file=sys.stderr)


if __name__ == "__main__":
    main()
