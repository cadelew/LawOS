#!/usr/bin/env python3
"""Promote the deterministic draft into an explicitly provisional silver suite.

CUAD answer status and raw spans originated in its lawyer-labelled dataset. This
script adds conservative deterministic assertions, merges the separately sealed
challenge suggestions, and records that no independent human adjudication took
place. Silver is suitable for engineering down-selection, not product claims.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any


YES_NO_PREFIXES = (
    "are ", "can ", "could ", "did ", "do ", "does ", "has ", "have ", "is ",
    "may ", "must ", "should ", "was ", "were ", "will ", "would ",
)
NEGATION = re.compile(
    r"\b(?:not|no|never|neither|nor|without|unless|except|prohibit(?:ed|s)?|"
    r"irrevocable|non[- ]\w+)\b",
    re.I,
)
MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|"
    r"Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
NUMBER_PATTERNS = [
    re.compile(rf"\b{MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:\s*,)?\s+\d{{4}}\b", re.I),
    re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+day\s+of\s+{MONTH}(?:\s*,)?\s+\d{{4}}\b", re.I),
    re.compile(r"(?:US\s*)?\$\s?\d[\d,]*(?:\.\d+)?(?:\s+(?:per\s+\w+|million|thousand))?", re.I),
    re.compile(r"\b\d+(?:\.\d+)?\s?(?:%|percent)\b", re.I),
    re.compile(
        r"\b(?:\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|"
        r"twelve|fifteen|thirty|sixty|ninety)(?:\s+|-)(?:business(?:\s+|-))?"
        r"(?:days?|weeks?|months?|years?)\b",
        re.I,
    ),
    re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"),
]
WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’-]*")
STOPWORDS = {
    "a", "about", "after", "all", "an", "and", "any", "are", "as", "at", "be",
    "by", "can", "contract", "counterparty", "does", "for", "from", "have", "in",
    "is", "it", "of", "on", "or", "party", "the", "there", "this", "to", "under",
    "what", "when", "whether", "which", "who", "with",
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalized(text: str) -> str:
    return " ".join(text.split())


def source_for(case: dict[str, Any], suite_path: Path) -> tuple[Path, bytes, str]:
    source = Path(case["source_path"])
    if not source.is_absolute():
        source = (suite_path.parent / source).resolve()
    data = source.read_bytes()
    if digest(data) != str(case["source_sha256"]).removeprefix("sha256:"):
        raise SystemExit(f"{case['id']}: source digest mismatch")
    return source, data, data.decode("utf-8")


def excerpts(case: dict[str, Any], source_bytes: bytes) -> list[str]:
    values = []
    for span in case.get("gold_spans", []):
        try:
            value = source_bytes[span["start"] : span["end"]].decode("utf-8")
        except UnicodeDecodeError as error:
            raise SystemExit(f"{case['id']}: gold span breaks UTF-8") from error
        values.append(value)
    return values


def exact_anchor(question: str, values: list[str]) -> list[str]:
    question_terms = {
        word.lower()
        for word in WORD.findall(question)
        if len(word) >= 4 and word.lower() not in STOPWORDS
    }
    anchors = []
    for value in values:
        text = normalized(value)
        words = list(WORD.finditer(text))
        if not words:
            continue
        start = next(
            (index for index, word in enumerate(words) if word.group().lower() in question_terms),
            0,
        )
        start = max(0, start - 2)
        selected = words[start : start + 12]
        anchor = text[selected[0].start() : selected[-1].end()]
        if anchor and anchor not in anchors:
            anchors.append(anchor)
    return anchors[:3]


def negation_anchor(values: list[str]) -> str | None:
    for value in values:
        text = normalized(value)
        match = NEGATION.search(text)
        if not match:
            continue
        words = list(WORD.finditer(text))
        index = next(
            (position for position, word in enumerate(words) if word.start() <= match.start() < word.end()),
            0,
        )
        selected = words[max(0, index - 5) : index + 7]
        return text[selected[0].start() : selected[-1].end()]
    return None


def numeric_values(values: list[str]) -> list[str]:
    found = []
    for value in values:
        for pattern in NUMBER_PATTERNS:
            for match in pattern.finditer(value):
                candidate = normalized(match.group())
                key = candidate.casefold()
                if candidate and key not in {item.casefold() for item in found}:
                    found.append(candidate)
    return found[:4]


def generated_assertions(case: dict[str, Any], values: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    tags = set(case.get("tags", []))
    assertions: list[dict[str, Any]] = []
    yes_no = case["question"].strip().lower().startswith(YES_NO_PREFIXES)
    if yes_no:
        assertions.append(
            {
                "id": "answered-polarity",
                "kind": "negation" if "negation" in tags else "exact_text",
                "scope": "answer",
                "accepted": ["yes"],
                # A correct explanation may quote source language such as
                # "no Party may assign" after answering yes to whether a
                # restriction exists. Requiring an affirmative token is safer
                # than globally forbidding the word "no".
                "forbidden": [],
            }
        )

    anchors = exact_anchor(case["question"], values)
    if anchors:
        assertions.append(
            {
                "id": "source-anchor",
                "kind": "exact_text",
                "scope": "answer_or_citations",
                "accepted": anchors,
                "forbidden": [],
            }
        )

    # CUAD support spans are often whole clauses containing renewal periods,
    # notice periods, and unrelated amounts together. Requiring every number in
    # the raw span made a correct "four-year anniversary" answer fail because a
    # later sentence said "90 days." Exact anchors are the deterministic part
    # already selected for overlap with the question, so only derive numeric
    # labels from those question-relevant passages.
    numbers = numeric_values(anchors)
    if numbers:
        for index, value in enumerate(numbers, start=1):
            assertions.append(
                {
                    "id": f"number-{index}",
                    "kind": "number",
                    "scope": "answer",
                    "accepted": [value],
                    "forbidden": [],
                }
            )
        tags.add("number")
    else:
        tags.discard("number")

    if "negation" in tags and not any(item["kind"] == "negation" for item in assertions):
        # Apply the same relevance boundary to polarity. A broad support span's
        # unrelated exception is not automatically required answer content.
        anchor = negation_anchor(anchors)
        if anchor:
            assertions.append(
                {
                    "id": "negation-source-anchor",
                    "kind": "negation",
                    "scope": "answer_or_citations",
                    "accepted": [anchor],
                    "forbidden": [],
                }
            )
        else:
            tags.discard("negation")

    if not assertions:
        raise SystemExit(f"{case['id']}: could not derive a conservative silver assertion")
    return assertions, sorted(tags)


def review_sample(cases: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    eligible = [case for case in cases if case["split"] != "test"]
    strata = ("absence", "number", "negation", "late_evidence", "general")
    pools = {
        stratum: [
            case
            for case in eligible
            if (stratum in case["tags"] if stratum != "general" else not set(case["tags"]) & set(strata[:-1]))
        ]
        for stratum in strata
    }
    for pool in pools.values():
        pool.sort(key=lambda case: digest(f"silver-review\0{case['id']}".encode()))
    selected: list[dict[str, Any]] = []
    index = 0
    while len(selected) < min(count, len(eligible)):
        stratum = strata[index % len(strata)]
        pool = pools[stratum]
        while pool and pool[0] in selected:
            pool.pop(0)
        if pool:
            selected.append(pool.pop(0))
        elif all(not remaining for remaining in pools.values()):
            break
        index += 1
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--challenge-key", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--review-out", type=Path, required=True)
    parser.add_argument("--review-cases", type=int, default=48)
    args = parser.parse_args()

    draft = json.loads(args.draft.read_text())
    key = json.loads(args.challenge_key.read_text())
    if key.get("suite_sha256") != digest(args.draft.read_bytes()):
        raise SystemExit("challenge key belongs to a different draft suite")
    suggestions = {item["id"]: item for item in key.get("challenge_suggestions", [])}

    silver_cases = []
    source_cache: dict[str, tuple[Path, bytes, str]] = {}
    for original in draft["cases"]:
        case = dict(original)
        source_cache[case["id"]] = source_for(case, args.draft)
        _, source_bytes, _ = source_cache[case["id"]]
        if case["id"] in suggestions:
            suggestion = suggestions[case["id"]]
            case["expected_status"] = suggestion["expected_status"]
            case["gold_spans"] = suggestion["gold_spans"]
            case["assertions"] = suggestion["assertions"]
            case["tags"] = suggestion["tags"]
        elif case["expected_status"] == "answered":
            case_excerpts = excerpts(case, source_bytes)
            case["assertions"], case["tags"] = generated_assertions(case, case_excerpts)
            searchable_source = normalized("\n".join(case_excerpts)).casefold()
            for assertion in case["assertions"]:
                if assertion.get("scope") == "answer_or_citations" and not any(
                    normalized(accepted).casefold() in searchable_source
                    for accepted in assertion["accepted"]
                ):
                    raise SystemExit(
                        f"{case['id']}/{assertion['id']}: source anchor is not verbatim"
                    )
        else:
            case["assertions"] = []
        silver_cases.append(case)

    suite = {
        "schema_version": 1,
        "suite_id": "lawos-quality-silver-v1",
        "provenance": {
            "source": draft["provenance"]["source"] + "; SILVER provisional machine assertions",
            "license": draft["provenance"]["license"],
            "annotation_protocol": "benchmarks/evals/SILVER.md v1; provisional machine-labelled silver tier",
            "annotators_per_case": 0,
            "adjudication": "SILVER PROVISIONAL MACHINE conversion; no independent human adjudication",
        },
        "cases": silver_cases,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(suite, indent=2, ensure_ascii=False) + "\n")

    review_cases = []
    for case in review_sample(silver_cases, args.review_cases):
        source, source_bytes, _ = source_cache[case["id"]]
        review_cases.append(
            {
                "id": case["id"],
                "split": case["split"],
                "source_path": os.path.relpath(source, args.review_out.parent.resolve()),
                "source_sha256": case["source_sha256"],
                "question": case["question"],
                "proposal": {
                    "expected_status": case["expected_status"],
                    "support_excerpts": excerpts(case, source_bytes),
                    "assertions": case["assertions"],
                    "tags": case["tags"],
                },
                "owner_review": {"decision": None, "notes": ""},
            }
        )
    review = {
        "schema_version": 1,
        "packet_kind": "silver_owner_spot_check",
        "silver_suite_sha256": digest(args.out.read_bytes()),
        "instructions": "benchmarks/evals/SILVER.md",
        "cases": review_cases,
    }
    args.review_out.parent.mkdir(parents=True, exist_ok=True)
    args.review_out.write_text(json.dumps(review, indent=2, ensure_ascii=False) + "\n")

    answered = sum(case["expected_status"] == "answered" for case in silver_cases)
    print(f"wrote {len(silver_cases)} silver cases ({answered} answered) to {args.out}")
    print(f"sha256:{digest(args.out.read_bytes())}")
    print(f"wrote {len(review_cases)} non-test owner spot-check cases to {args.review_out}")


if __name__ == "__main__":
    main()
