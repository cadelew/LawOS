#!/usr/bin/env python3
"""Create a deterministic *draft* quality suite from verified CUAD offsets.

The result is intentionally not tournament-ready: human annotators must add
atomic accepted/forbidden answer assertions and update provenance before the
full `lawos-bench validate` gate accepts it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any


NEGATION = re.compile(r"\b(?:not|no|never|neither|nor|without|unless|except|prohibit(?:ed|s)?)\b", re.I)
NUMBER = re.compile(
    r"(?:\$\s?\d[\d,]*(?:\.\d+)?|\b\d+(?:\.\d+)?\s?(?:%|percent|days?|months?|years?|business days?)\b)",
    re.I,
)
WORD = re.compile(r"[a-z]+|\d+", re.I)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def family(title: str) -> str:
    prefix = re.split(r"_|\s+-\s+", title, maxsplit=1)[0]
    return re.sub(r"[^a-z0-9]", "", prefix.lower())


def split_for(cluster_key: str) -> str:
    bucket = hashlib.sha256(cluster_key.encode()).digest()[0] % 10
    return "test" if bucket == 0 else "validation" if bucket == 1 else "development"


def document_sketch(text: str, size: int = 128) -> frozenset[int]:
    tokens = ["<num>" if token.isdigit() else token.lower() for token in WORD.findall(text)]
    shingles = set()
    for index in range(max(0, len(tokens) - 4)):
        shingle = "\0".join(tokens[index : index + 5]).encode()
        shingles.add(int.from_bytes(hashlib.blake2b(shingle, digest_size=8).digest(), "big"))
    return frozenset(sorted(shingles)[:size])


def clustered_splits(documents: list[dict[str, Any]], text_dir: Path) -> tuple[dict[str, str], int]:
    """Keep company families and probable boilerplate clones in one split."""
    available: list[tuple[str, str, frozenset[int]]] = []
    for document in documents:
        title = document["title"]
        source = text_dir / f"{title}.txt"
        if source.exists():
            available.append((title, family(title), document_sketch(source.read_text())))

    parents = list(range(len(available)))

    def find(item: int) -> int:
        while parents[item] != item:
            parents[item] = parents[parents[item]]
            item = parents[item]
        return item

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    family_owner: dict[str, int] = {}
    for index, (_, company_family, _) in enumerate(available):
        if company_family in family_owner:
            union(index, family_owner[company_family])
        else:
            family_owner[company_family] = index

    # Bottom-k overlap is a deterministic, inexpensive near-duplicate screen.
    # The deliberately conservative threshold groups obvious template clones;
    # the annotation freeze checklist still requires manual cluster review.
    for left in range(len(available)):
        left_sketch = available[left][2]
        for right in range(left + 1, len(available)):
            right_sketch = available[right][2]
            denominator = min(len(left_sketch), len(right_sketch))
            if denominator and len(left_sketch & right_sketch) / denominator >= 0.60:
                union(left, right)

    clusters: dict[int, list[str]] = {}
    for index, (title, _, _) in enumerate(available):
        clusters.setdefault(find(index), []).append(title)
    splits = {}
    for titles in clusters.values():
        cluster_key = "\0".join(sorted(titles))
        split = split_for(cluster_key)
        for title in titles:
            splits[title] = split
    return splits, len(clusters)


def question_for(category: str, label: dict[str, Any]) -> str:
    question = str(label.get("question", "")).strip()
    return question or f"What does this agreement say about {category}?"


def tags_for(question: str, excerpts: list[str], impossible: bool) -> list[str]:
    joined = "\n".join([question, *excerpts])
    tags = {"cuad"}
    if impossible:
        tags.add("absence")
    if NUMBER.search(joined):
        tags.add("number")
    if NEGATION.search(joined):
        tags.add("negation")
    return sorted(tags)


def sampling_stratum(case: dict[str, Any]) -> str:
    """Assign a diagnostic stratum without looking at candidate outputs."""
    tags = set(case["tags"])
    if case["expected_status"] == "not_present":
        return "absence"
    if "number" in tags:
        return "number"
    if "negation" in tags:
        return "negation"
    return "general"


def stratified_sample(cases: list[dict[str, Any]], per_split: int) -> list[dict[str, Any]]:
    """Keep a deterministic, diagnostically balanced sample in every split.

    CUAD is dominated by impossible/absent labels. A plain random sample would
    mostly measure refusal behavior and provide very little power for numbers,
    polarity, retrieval, or answer completeness.
    """
    if per_split <= 0:
        return cases

    weights = {"absence": 0.25, "number": 0.20, "negation": 0.25, "general": 0.30}
    retained: list[dict[str, Any]] = []
    for split in ("development", "validation", "test"):
        split_cases = [case for case in cases if case["split"] == split]
        pools = {
            stratum: [case for case in split_cases if sampling_stratum(case) == stratum]
            for stratum in weights
        }
        selected_ids: set[str] = set()
        for stratum, weight in weights.items():
            target = round(per_split * weight)
            for case in pools[stratum][:target]:
                retained.append(case)
                selected_ids.add(case["id"])

        # Deterministically backfill if a source revision lacks a requested slice.
        for case in split_cases:
            if len(selected_ids) >= min(per_split, len(split_cases)):
                break
            if case["id"] not in selected_ids:
                retained.append(case)
                selected_ids.add(case["id"])

    return sorted(retained, key=lambda case: digest(case["id"].encode()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, default=Path("artifacts/corpus/cuad-labels.json"))
    parser.add_argument(
        "--text-dir",
        type=Path,
        default=Path("artifacts/corpus/CUAD_v1/full_contract_txt"),
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/evals/cuad-quality-draft.json"))
    parser.add_argument(
        "--cases-per-split",
        "--limit-per-split",
        dest="cases_per_split",
        type=int,
        default=120,
        help="deterministic diagnostic sample size per split; use 0 to retain all cases",
    )
    args = parser.parse_args()

    labels = json.loads(args.labels.read_text())
    document_splits, cluster_count = clustered_splits(labels["documents"], args.text_dir)
    cases: list[dict[str, Any]] = []
    for document in labels["documents"]:
        title = document["title"]
        source = args.text_dir / f"{title}.txt"
        if not source.exists():
            continue
        source_bytes = source.read_bytes()
        source_text = source_bytes.decode("utf-8")
        source_path = Path(os.path.relpath(source.resolve(), args.out.parent.resolve()))
        for category, label in document["categories"].items():
            spans = [span for span in label.get("spans", []) if len(span) == 2 and span[0] < span[1]]
            impossible = bool(label.get("impossible")) and not spans
            if not spans and not impossible:
                continue
            excerpts = [source_text[start:end] for start, end in spans]
            question = question_for(category, label)
            case_key = f"{title}\0{category}\0{question}".encode()
            cases.append(
                {
                    "id": f"cuad-{digest(case_key)[:16]}",
                    "split": document_splits[title],
                    "source_path": str(source_path),
                    "source_sha256": digest(source_bytes),
                    "question": question,
                    "expected_status": "not_present" if impossible else "answered",
                    "gold_spans": [{"start": start, "end": end} for start, end in spans],
                    "assertions": [],
                    "tags": tags_for(question, excerpts, impossible),
                }
            )

    cases.sort(key=lambda case: digest(case["id"].encode()))
    cases = stratified_sample(cases, args.cases_per_split)

    suite = {
        "schema_version": 1,
        "suite_id": "cuad-quality-draft-v1",
        "provenance": {
            "source": (
                "CUAD labels converted by scripts/prep-cuad.py; deterministic "
                f"25% absence / 20% number / 25% negation / 30% general draft sample; "
                f"{cluster_count} company-family and near-duplicate document clusters"
            ),
            "license": "Review CUAD and source filing terms before distribution",
            "annotation_protocol": "DRAFT: follow benchmarks/evals/ANNOTATION.md",
            "annotators_per_case": 0,
            "adjudication": "DRAFT: not yet independently adjudicated",
        },
        "cases": cases,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(suite, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {len(cases)} draft cases to {args.out}")
    print(f"sha256:{digest(args.out.read_bytes())}")
    print("This draft must be human-annotated and adjudicated before a full tournament.")


if __name__ == "__main__":
    main()
