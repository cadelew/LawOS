#!/usr/bin/env python3
"""Prepare, reconcile, and freeze independent LawOS eval annotations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


VALID_STATUSES = {"answered", "insufficient_evidence", "not_present"}
VALID_KINDS = {"exact_text", "number", "negation"}
BLINDED_CONSTRUCTION_TAGS = {"amendment", "cross_document", "late_evidence", "ocr", "package"}


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def blank_annotation() -> dict[str, Any]:
    return {
        "expected_status": None,
        "gold_spans": [],
        "assertions": [],
        "tags": [],
        "notes": "",
    }


def verify_sources(suite: dict[str, Any], suite_path: Path) -> None:
    for case in suite["cases"]:
        source = Path(case["source_path"])
        if not source.is_absolute():
            source = suite_path.parent / source
        actual = digest(source.read_bytes())
        expected = str(case["source_sha256"]).removeprefix("sha256:")
        if actual != expected:
            raise SystemExit(f"source digest mismatch for {case['id']}: {source}")


def prepare(args: argparse.Namespace) -> None:
    suite = load(args.suite)
    verify_sources(suite, args.suite)
    suite_sha = digest(args.suite.read_bytes())
    for annotator_id in ("annotator-a", "annotator-b"):
        cases = []
        for case in suite["cases"]:
            source = Path(case["source_path"])
            if not source.is_absolute():
                source = (args.suite.parent / source).resolve()
            cases.append(
                {
                    "id": case["id"],
                    "source_path": os.path.relpath(source, args.out_dir.resolve()),
                    "source_sha256": case["source_sha256"],
                    "question": case["question"],
                    "construction_tags": sorted(
                        BLINDED_CONSTRUCTION_TAGS.intersection(case.get("tags", []))
                    ),
                    "annotation": blank_annotation(),
                }
            )
        cases.sort(key=lambda case: digest(f"{annotator_id}\0{case['id']}".encode()))
        packet = {
            "schema_version": 1,
            "packet_kind": "independent_annotation",
            "draft_suite_sha256": suite_sha,
            "annotator_id": annotator_id,
            "instructions": "benchmarks/evals/ANNOTATION.md",
            "cases": cases,
        }
        write(args.out_dir / f"{annotator_id}.json", packet)
    print(f"prepared two independently ordered packets in {args.out_dir}")


def validate_annotation(
    annotation: dict[str, Any], case_id: str, source_bytes: bytes
) -> None:
    status = annotation.get("expected_status")
    if status not in VALID_STATUSES:
        raise SystemExit(f"{case_id}: invalid or missing expected_status")
    spans = annotation.get("gold_spans", [])
    assertions = annotation.get("assertions", [])
    if status == "answered" and (not spans or not assertions):
        raise SystemExit(f"{case_id}: answered annotation needs spans and assertions")
    if status != "answered" and assertions:
        raise SystemExit(f"{case_id}: non-answer annotation must not contain answer assertions")
    seen_spans = set()
    for span in spans:
        if set(span) != {"start", "end"} or not 0 <= span["start"] < span["end"]:
            raise SystemExit(f"{case_id}: invalid gold span")
        coordinates = (span["start"], span["end"])
        if coordinates in seen_spans:
            raise SystemExit(f"{case_id}: duplicate gold span {coordinates}")
        seen_spans.add(coordinates)
        if span["end"] > len(source_bytes):
            raise SystemExit(f"{case_id}: gold span exceeds source byte length")
        try:
            excerpt = source_bytes[span["start"] : span["end"]].decode("utf-8")
        except UnicodeDecodeError as error:
            raise SystemExit(f"{case_id}: gold span is not on UTF-8 boundaries") from error
        if not excerpt.strip():
            raise SystemExit(f"{case_id}: gold span contains no visible source text")
    seen = set()
    for assertion in assertions:
        assertion_id = str(assertion.get("id", "")).strip()
        if not assertion_id or assertion_id in seen:
            raise SystemExit(f"{case_id}: assertion ids must be nonempty and unique")
        seen.add(assertion_id)
        if assertion.get("kind") not in VALID_KINDS or not assertion.get("accepted"):
            raise SystemExit(f"{case_id}/{assertion_id}: invalid kind or no accepted phrasing")
        if any(not str(value).strip() for value in assertion.get("accepted", [])):
            raise SystemExit(f"{case_id}/{assertion_id}: accepted phrases must be nonempty")
        if any(not str(value).strip() for value in assertion.get("forbidden", [])):
            raise SystemExit(f"{case_id}/{assertion_id}: forbidden phrases must be nonempty")


def packet_cases(
    packet: dict[str, Any],
    packet_path: Path,
    expected_sha: str,
    drafts: dict[str, dict[str, Any]],
    allow_incomplete: bool = False,
) -> dict[str, dict[str, Any]]:
    if packet.get("packet_kind") != "independent_annotation":
        raise SystemExit(f"{packet_path}: not an independent annotation packet")
    if packet.get("draft_suite_sha256") != expected_sha:
        raise SystemExit("annotation packet was prepared from a different draft suite")
    indexed = {}
    for case in packet.get("cases", []):
        if case["id"] in indexed:
            raise SystemExit(f"duplicate annotation case {case['id']}")
        draft = drafts.get(case["id"])
        if draft is None:
            raise SystemExit(f"annotation packet contains unknown case {case['id']}")
        if case.get("question") != draft["question"]:
            raise SystemExit(f"{case['id']}: annotation packet question was changed")
        if case.get("source_sha256") != draft["source_sha256"]:
            raise SystemExit(f"{case['id']}: annotation packet source digest was changed")
        source = Path(case["source_path"])
        if not source.is_absolute():
            source = (packet_path.parent / source).resolve()
        source_bytes = source.read_bytes()
        if digest(source_bytes) != str(case["source_sha256"]).removeprefix("sha256:"):
            raise SystemExit(f"{case['id']}: annotation source digest mismatch")
        annotation = case["annotation"]
        if allow_incomplete and annotation.get("expected_status") is None:
            if annotation.get("gold_spans") or annotation.get("assertions"):
                raise SystemExit(
                    f"{case['id']}: incomplete case cannot already contain spans or assertions"
                )
        else:
            validate_annotation(annotation, case["id"], source_bytes)
        indexed[case["id"]] = case
    return indexed


def cohen_kappa(first: list[str], second: list[str]) -> float:
    if not first or len(first) != len(second):
        return 0.0
    observed = sum(left == right for left, right in zip(first, second, strict=True)) / len(first)
    expected = sum(
        (first.count(label) / len(first)) * (second.count(label) / len(second))
        for label in VALID_STATUSES
    )
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def check(args: argparse.Namespace) -> None:
    packet = load(args.packet)
    if args.suite:
        suite = load(args.suite)
        verify_sources(suite, args.suite)
        indexed = packet_cases(
            packet,
            args.packet,
            digest(args.suite.read_bytes()),
            {case["id"]: case for case in suite["cases"]},
            allow_incomplete=True,
        )
        expected_ids = {case["id"] for case in suite["cases"]}
        if set(indexed) != expected_ids:
            raise SystemExit("annotation packet must contain every draft case exactly once")
    else:
        if packet.get("packet_kind") != "independent_annotation":
            raise SystemExit("not an independent annotation packet")
        indexed = {}
        for case in packet.get("cases", []):
            case_id = case["id"]
            if case_id in indexed:
                raise SystemExit(f"duplicate annotation case {case_id}")
            source = Path(case["source_path"])
            if not source.is_absolute():
                source = (args.packet.parent / source).resolve()
            source_bytes = source.read_bytes()
            if digest(source_bytes) != str(case["source_sha256"]).removeprefix("sha256:"):
                raise SystemExit(f"{case_id}: annotation source digest mismatch")
            annotation = case["annotation"]
            if annotation.get("expected_status") is None:
                if annotation.get("gold_spans") or annotation.get("assertions"):
                    raise SystemExit(
                        f"{case_id}: incomplete case cannot already contain spans or assertions"
                    )
            else:
                validate_annotation(annotation, case_id, source_bytes)
            indexed[case_id] = case
    complete = sum(
        case["annotation"].get("expected_status") in VALID_STATUSES
        for case in indexed.values()
    )
    print(f"valid packet: {complete}/{len(indexed)} cases complete")


def locate(args: argparse.Namespace) -> None:
    packet = load(args.packet)
    matches = [case for case in packet.get("cases", []) if case.get("id") == args.case_id]
    if len(matches) != 1:
        raise SystemExit(f"expected exactly one packet case named {args.case_id}")
    case = matches[0]
    source = Path(case["source_path"])
    if not source.is_absolute():
        source = (args.packet.parent / source).resolve()
    source_bytes = source.read_bytes()
    if digest(source_bytes) != str(case["source_sha256"]).removeprefix("sha256:"):
        raise SystemExit(f"{args.case_id}: source digest mismatch")
    needle = args.quote.encode("utf-8")
    if not needle:
        raise SystemExit("quote must not be empty")
    spans = []
    cursor = 0
    while (start := source_bytes.find(needle, cursor)) >= 0:
        spans.append({"start": start, "end": start + len(needle)})
        cursor = start + len(needle)
    if not spans:
        raise SystemExit("exact quote was not found in the hashed source")
    print(json.dumps({"case_id": args.case_id, "matches": spans}, indent=2))


def adjudicate(args: argparse.Namespace) -> None:
    suite = load(args.suite)
    suite_sha = digest(args.suite.read_bytes())
    drafts = {case["id"]: case for case in suite["cases"]}
    first_packet = load(args.annotation_a)
    second_packet = load(args.annotation_b)
    if first_packet.get("annotator_id") == second_packet.get("annotator_id"):
        raise SystemExit("independent packets must identify different annotators")
    first = packet_cases(first_packet, args.annotation_a, suite_sha, drafts)
    second = packet_cases(second_packet, args.annotation_b, suite_sha, drafts)
    expected_ids = {case["id"] for case in suite["cases"]}
    if set(first) != expected_ids or set(second) != expected_ids:
        raise SystemExit("both annotation packets must contain every draft case exactly once")
    cases = []
    first_statuses = []
    second_statuses = []
    answered_pairs = 0
    span_agreements = 0
    for case in suite["cases"]:
        annotation_a = first[case["id"]]["annotation"]
        annotation_b = second[case["id"]]["annotation"]
        first_statuses.append(annotation_a["expected_status"])
        second_statuses.append(annotation_b["expected_status"])
        if annotation_a["expected_status"] == annotation_b["expected_status"] == "answered":
            answered_pairs += 1
            spans_a = sorted(
                (span["start"], span["end"]) for span in annotation_a["gold_spans"]
            )
            spans_b = sorted(
                (span["start"], span["end"]) for span in annotation_b["gold_spans"]
            )
            span_agreements += spans_a == spans_b
        cases.append(
            {
                "id": case["id"],
                "source_path": case["source_path"],
                "source_sha256": case["source_sha256"],
                "question": case["question"],
                "exact_agreement": annotation_a == annotation_b,
                "annotation_a": annotation_a,
                "annotation_b": annotation_b,
                "final": {**blank_annotation(), "adjudication_notes": ""},
            }
        )
    exact_agreements = sum(case["exact_agreement"] for case in cases)
    status_agreements = sum(
        left == right for left, right in zip(first_statuses, second_statuses, strict=True)
    )
    metrics = {
        "case_count": len(cases),
        "status_agreement_count": status_agreements,
        "status_agreement_rate": status_agreements / len(cases),
        "status_cohens_kappa": cohen_kappa(first_statuses, second_statuses),
        "both_answered_count": answered_pairs,
        "answered_span_exact_agreement_count": span_agreements,
        "answered_span_exact_agreement_rate": (
            span_agreements / answered_pairs if answered_pairs else None
        ),
        "full_annotation_exact_agreement_count": exact_agreements,
        "full_annotation_exact_agreement_rate": exact_agreements / len(cases),
    }
    packet = {
        "schema_version": 1,
        "packet_kind": "adjudication",
        "draft_suite_sha256": suite_sha,
        "agreement_metrics": metrics,
        "cases": cases,
    }
    write(args.out, packet)
    print(
        f"wrote adjudication packet to {args.out} "
        f"({status_agreements}/{len(cases)} status agreements; "
        f"kappa={metrics['status_cohens_kappa']:.3f})"
    )


def finalize(args: argparse.Namespace) -> None:
    if "draft" in args.suite_id.lower():
        raise SystemExit("the frozen suite id must not contain 'draft'")
    draft = load(args.suite)
    verify_sources(draft, args.suite)
    expected_sha = digest(args.suite.read_bytes())
    adjudication = load(args.adjudication)
    if adjudication.get("draft_suite_sha256") != expected_sha:
        raise SystemExit("adjudication packet was prepared from a different draft suite")
    finals = {case["id"]: case for case in adjudication.get("cases", [])}
    if set(finals) != {case["id"] for case in draft["cases"]}:
        raise SystemExit("adjudication packet must contain every draft case exactly once")

    cases = []
    for draft_case in draft["cases"]:
        adjudicated = finals[draft_case["id"]]
        final = dict(adjudicated["final"])
        final.pop("notes", None)
        notes = str(final.pop("adjudication_notes", "")).strip()
        if not notes:
            raise SystemExit(f"{draft_case['id']}: adjudicator must record a decision note")
        source = Path(draft_case["source_path"])
        if not source.is_absolute():
            source = (args.suite.parent / source).resolve()
        source_bytes = source.read_bytes()
        validate_annotation(final, draft_case["id"], source_bytes)
        tags = set(final.get("tags", []))
        tags.update(tag for tag in draft_case.get("tags", []) if tag != "absence")
        if final["expected_status"] == "not_present":
            tags.add("absence")
        if final["expected_status"] == "answered" and "number" in tags:
            if not any(item["kind"] == "number" for item in final["assertions"]):
                raise SystemExit(f"{draft_case['id']}: number tag needs a number assertion")
        if final["expected_status"] == "answered" and "negation" in tags:
            if not any(item["kind"] == "negation" for item in final["assertions"]):
                raise SystemExit(f"{draft_case['id']}: negation tag needs a negation assertion")
        cases.append(
            {
                "id": draft_case["id"],
                "split": draft_case["split"],
                "source_path": os.path.relpath(source, args.out.parent.resolve()),
                "source_sha256": draft_case["source_sha256"],
                "question": draft_case["question"],
                "expected_status": final["expected_status"],
                "gold_spans": final["gold_spans"],
                "assertions": final["assertions"],
                "tags": sorted(tags),
            }
        )

    result = {
        "schema_version": 1,
        "suite_id": args.suite_id,
        "provenance": {
            "source": draft["provenance"]["source"],
            "license": draft["provenance"]["license"],
            "annotation_protocol": "benchmarks/evals/ANNOTATION.md v1",
            "annotators_per_case": 2,
            "adjudication": f"Independently annotated twice; manually adjudicated by {args.adjudicator}",
        },
        "cases": cases,
    }
    write(args.out, result)
    print(f"wrote frozen suite candidate to {args.out}")
    print(f"sha256:{digest(args.out.read_bytes())}")


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)

    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--suite", type=Path, required=True)
    prepare_parser.add_argument("--out-dir", type=Path, required=True)
    prepare_parser.set_defaults(func=prepare)

    check_parser = commands.add_parser("check")
    check_parser.add_argument(
        "--suite",
        type=Path,
        help="coordinator-only lineage check; omit for blinded annotator use",
    )
    check_parser.add_argument("--packet", type=Path, required=True)
    check_parser.set_defaults(func=check)

    locate_parser = commands.add_parser("locate")
    locate_parser.add_argument("--packet", type=Path, required=True)
    locate_parser.add_argument("--case-id", required=True)
    locate_parser.add_argument("--quote", required=True)
    locate_parser.set_defaults(func=locate)

    adjudicate_parser = commands.add_parser("adjudicate")
    adjudicate_parser.add_argument("--suite", type=Path, required=True)
    adjudicate_parser.add_argument("--annotation-a", type=Path, required=True)
    adjudicate_parser.add_argument("--annotation-b", type=Path, required=True)
    adjudicate_parser.add_argument("--out", type=Path, required=True)
    adjudicate_parser.set_defaults(func=adjudicate)

    finalize_parser = commands.add_parser("finalize")
    finalize_parser.add_argument("--suite", type=Path, required=True)
    finalize_parser.add_argument("--adjudication", type=Path, required=True)
    finalize_parser.add_argument("--out", type=Path, required=True)
    finalize_parser.add_argument("--suite-id", required=True)
    finalize_parser.add_argument("--adjudicator", required=True)
    finalize_parser.set_defaults(func=finalize)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
