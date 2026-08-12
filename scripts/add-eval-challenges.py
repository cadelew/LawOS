#!/usr/bin/env python3
"""Add deterministic package, amendment, late-evidence, and OCR eval cases.

The emitted assertions are kept in a separate provisional key. They are useful
to an adjudicator, but are never shown in the independent annotation packets and
do not count as human review.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


FEDERATED = [
    "FEDERATEDGOVERNMENTINCOMESECURITIESINC_04_28_2020-EX-99.SERV AGREE-SERVICES AGREEMENT.txt",
    "FEDERATEDGOVERNMENTINCOMESECURITIESINC_04_28_2020-EX-99.SERV AGREE-SERVICES AGREEMENT_AMENDMENT.txt",
    "FEDERATEDGOVERNMENTINCOMESECURITIESINC_04_28_2020-EX-99.SERV AGREE-SERVICES AGREEMENT_SECONDAMENDMENT.txt",
]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def relative(path: Path, root: Path) -> str:
    return os.path.relpath(path.resolve(), root.resolve())


def span(data: bytes, quote: str, occurrence: int = 0) -> dict[str, int]:
    needle = quote.encode("utf-8")
    start = -1
    cursor = 0
    for _ in range(occurrence + 1):
        start = data.find(needle, cursor)
        if start < 0:
            raise SystemExit(f"gold quote is absent: {quote!r}")
        cursor = start + len(needle)
    return {"start": start, "end": start + len(needle)}


def assertion(
    assertion_id: str,
    kind: str,
    accepted: list[str],
    forbidden: list[str],
) -> dict[str, Any]:
    return {
        "id": assertion_id,
        "kind": kind,
        "accepted": accepted,
        "forbidden": forbidden,
    }


def challenge_case(
    key: str,
    source_path: Path,
    output_root: Path,
    source_bytes: bytes,
    question: str,
    quotes: list[str],
    assertions: list[dict[str, Any]],
    tags: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    case_id = f"challenge-{digest(key.encode())[:16]}"
    gold_spans = [span(source_bytes, quote) for quote in quotes]
    case = {
        "id": case_id,
        "split": "test",
        "source_path": relative(source_path, output_root),
        "source_sha256": digest(source_bytes),
        "question": question,
        "expected_status": "answered",
        "gold_spans": gold_spans,
        "assertions": [],
        "tags": sorted(set(tags) | {"challenge"}),
    }
    suggestion = {
        "id": case_id,
        "expected_status": "answered",
        "gold_spans": gold_spans,
        "assertions": assertions,
        "tags": case["tags"],
        "warning": "Provisional author suggestion; independent reviewers must not see this before annotation.",
    }
    return case, suggestion


def package_bytes(corpus: Path) -> tuple[bytes, set[str]]:
    parts = []
    component_hashes = set()
    for index, name in enumerate(FEDERATED, start=1):
        data = (corpus / name).read_bytes()
        component_hashes.add(digest(data))
        marker = f"===== PACKAGE DOCUMENT {index}: {name} =====\n".encode()
        parts.extend([marker, data.rstrip() + b"\n"])
    return b"\n".join(parts), component_hashes


def add_package_cases(
    corpus: Path,
    source_dir: Path,
    output_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str]]:
    data, component_hashes = package_bytes(corpus)
    source = source_dir / "federated-services-package.txt"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(data)
    specs = [
        (
            "federated-effective-dates",
            "What are the effective dates of the original Services Agreement, the first Amendment, and the Second Amendment, in chronological order?",
            [
                "dated and effective as of January 1, 2004",
                "dated and effective as of March 30, 2009",
                "dated and effective as of March 1, 2016",
            ],
            [
                assertion("original-date", "number", ["January 1, 2004"], ["January 1, 2009"]),
                assertion("first-amendment-date", "number", ["March 30, 2009"], ["March 30, 2016"]),
                assertion("second-amendment-date", "number", ["March 1, 2016"], ["March 1, 2009"]),
            ],
            ["amendment", "cross_document", "number", "package"],
        ),
        (
            "federated-registered-scope",
            "Did the March 30, 2009 Amendment change the Services Agreement for registered investment companies?",
            [
                "Solely with respect to Accounts that are not investment companies registered under the 1940 Act",
                "The Services Agreement also shall remain in full force and effect without amendment with respect to Accounts that are investment companies under the 1940 Act.",
            ],
            [
                assertion(
                    "registered-scope-negation",
                    "negation",
                    [
                        "did not change the Services Agreement for registered investment companies",
                        "remain in full force and effect without amendment",
                    ],
                    ["changed the Services Agreement for registered investment companies"],
                )
            ],
            ["amendment", "cross_document", "negation", "package"],
        ),
        (
            "federated-added-categories",
            "What three service categories did the Second Amendment add to Exhibit A?",
            [
                "3. Equity Trading and Transaction Settlement.",
                "4. Fundamental Analysis.",
                "5. Quantitative Analysis.",
            ],
            [
                assertion("equity-trading", "exact_text", ["Equity Trading and Transaction Settlement"], []),
                assertion("fundamental-analysis", "exact_text", ["Fundamental Analysis"], []),
                assertion("quantitative-analysis", "exact_text", ["Quantitative Analysis"], []),
            ],
            ["amendment", "cross_document", "package"],
        ),
        (
            "federated-second-scope",
            "For which Accounts does the Second Amendment add equity trading, fundamental analysis, and quantitative analysis services?",
            [
                "solely with respect to Accounts for which the Adviser trades in equity securities, equity derivatives and other related equity investments as part of the investment strategy for the Account"
            ],
            [
                assertion(
                    "second-amendment-scope",
                    "exact_text",
                    [
                        "Accounts for which the Adviser trades in equity securities, equity derivatives and other related equity investments"
                    ],
                    ["all Accounts"],
                )
            ],
            ["amendment", "cross_document", "package"],
        ),
        (
            "federated-governing-law",
            "What jurisdiction's law governs the original Services Agreement and both amendments?",
            [
                "This Agreement shall be governed by and construed in accordance with the laws of the Commonwealth of Pennsylvania.",
                "This Amendment shall be governed by and construed in accordance with the laws of the Commonwealth of Pennsylvania.",
                "This Second Amendment shall be governed by and construed in accordance with the laws of the Commonwealth of Pennsylvania.",
            ],
            [
                assertion(
                    "pennsylvania-law",
                    "exact_text",
                    ["laws of the Commonwealth of Pennsylvania", "Pennsylvania law"],
                    ["Delaware law", "New York law"],
                )
            ],
            ["amendment", "cross_document", "package"],
        ),
    ]
    cases, suggestions = [], []
    for key, question, quotes, assertions, tags in specs:
        case, suggestion = challenge_case(
            key, source, output_root, data, question, quotes, assertions, tags
        )
        cases.append(case)
        suggestions.append(suggestion)
    return cases, suggestions, component_hashes


def add_ocr_cases(
    corpus: Path,
    output_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    specs = [
        (
            "ocr-performance-effective-date",
            "PerformanceSportsBrandsInc_20110909_S-1_EX-10.10_7220214_EX-10.10_Endorsement Agreement.txt",
            "On what date did the Endorsement Agreement become effective?",
            ["effective on this 21s t day of February 2011"],
            [assertion("effective-date", "number", ["February 21, 2011"], ["February 12, 2011"])],
        ),
        (
            "ocr-fte-term",
            "FTENETWORKS,INC_02_18_2016-EX-99.4-STRATEGIC ALLIANCE AGREEMENT.txt",
            "What are the effective date and the end date of the Strategic Alliance Agreement's Initial Term?",
            ["made effective this 17t h day of February 2016, through February 16, 2019"],
            [
                assertion("effective-date", "number", ["February 17, 2016"], ["February 16, 2016"]),
                assertion("initial-term-end", "number", ["February 16, 2019"], ["February 17, 2019"]),
            ],
        ),
        (
            "ocr-simplicity-effective-date",
            "SimplicityEsportsGamingCompany_20181130_8-K_EX-10.1_11444071_EX-10.1_Franchise Agreement.txt",
            "What is the Effective Date of the Master Franchise Agreement?",
            ["entered into on the 20t h day of November, 2018 (the \"Effective Date\")"],
            [assertion("effective-date", "number", ["November 20, 2018"], ["November 20, 2019"])],
        ),
        (
            "ocr-hf-fee-date",
            "HfEnterprisesInc_20191223_S-1_EX-10.22_11931299_EX-10.22_Development Agreement.txt",
            "What monthly development fee is payable, and when do payments commence?",
            [
                "entered into and effective as of this 1s t day of March, 2018",
                "US $23,000 per month, for the duration of the Term hereof, with payments to commence on March 1, 2018",
            ],
            [
                assertion("monthly-fee", "number", ["$23,000 per month", "US $23,000 per month"], ["$32,000 per month"]),
                assertion("payment-start", "number", ["March 1, 2018"], ["March 1, 2019"]),
            ],
        ),
    ]
    cases, suggestions = [], []
    for key, name, question, quotes, assertions in specs:
        source = corpus / name
        data = source.read_bytes()
        case, suggestion = challenge_case(
            key,
            source,
            output_root,
            data,
            question,
            quotes,
            assertions,
            ["number", "ocr"],
        )
        cases.append(case)
        suggestions.append(suggestion)
    return cases, suggestions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--key-out", type=Path, required=True)
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("artifacts/corpus/CUAD_v1/full_contract_txt"),
    )
    args = parser.parse_args()

    suite = json.loads(args.suite.read_text())
    output_root = args.out.parent
    package_cases, package_suggestions, component_hashes = add_package_cases(
        args.corpus, output_root / "sources", output_root
    )
    ocr_cases, ocr_suggestions = add_ocr_cases(args.corpus, output_root)

    retained = []
    removed = []
    for case in suite["cases"]:
        if str(case["source_sha256"]).removeprefix("sha256:") in component_hashes:
            removed.append(case["id"])
            continue
        case = dict(case)
        case["tags"] = list(case.get("tags", []))
        if case.get("gold_spans") and min(item["start"] for item in case["gold_spans"]) >= 65_536:
            case["tags"] = sorted(set(case["tags"]) | {"late_evidence"})
        retained.append(case)

    suite["suite_id"] = "lawos-quality-draft-v1-challenges"
    suite["provenance"]["source"] += (
        "; deterministic amendment package, OCR, and raw-offset late-evidence challenges"
    )
    suite["cases"] = retained + package_cases + ocr_cases
    suite["cases"].sort(key=lambda case: digest(case["id"].encode()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(suite, indent=2, ensure_ascii=False) + "\n")

    provisional = {
        "schema_version": 1,
        "suite_sha256": digest(args.out.read_bytes()),
        "review_policy": "Never show this key to independent annotators; use only during adjudication.",
        "challenge_suggestions": package_suggestions + ocr_suggestions,
        "removed_component_cases": removed,
    }
    args.key_out.parent.mkdir(parents=True, exist_ok=True)
    args.key_out.write_text(json.dumps(provisional, indent=2, ensure_ascii=False) + "\n")
    args.key_out.chmod(0o600)
    print(f"wrote {len(suite['cases'])} cases to {args.out}")
    print(f"sha256:{digest(args.out.read_bytes())}")
    print(f"removed {len(removed)} component cases to prevent package leakage")
    print(f"wrote sealed provisional key to {args.key_out}")


if __name__ == "__main__":
    main()
