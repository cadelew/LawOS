#!/usr/bin/env python3
"""Validate progress in the small LawOS silver owner spot-check packet."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


DECISIONS = {"accept", "correct", "reject"}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()

    packet = json.loads(args.packet.read_text())
    if packet.get("packet_kind") != "silver_owner_spot_check":
        raise SystemExit("not a silver owner spot-check packet")
    seen = set()
    counts = {decision: 0 for decision in DECISIONS}
    incomplete = 0
    for case in packet.get("cases", []):
        case_id = case.get("id")
        if not case_id or case_id in seen:
            raise SystemExit(f"missing or duplicate case id: {case_id}")
        seen.add(case_id)
        if case.get("split") == "test":
            raise SystemExit(f"{case_id}: owner label check must not expose held-out test")
        source = Path(case["source_path"])
        if not source.is_absolute():
            source = (args.packet.parent / source).resolve()
        if digest(source.read_bytes()) != str(case["source_sha256"]).removeprefix("sha256:"):
            raise SystemExit(f"{case_id}: source digest mismatch")
        review = case.get("owner_review", {})
        decision = review.get("decision")
        notes = str(review.get("notes", "")).strip()
        if decision is None:
            incomplete += 1
            continue
        if decision not in DECISIONS:
            raise SystemExit(f"{case_id}: decision must be accept, correct, or reject")
        if decision != "accept" and not notes:
            raise SystemExit(f"{case_id}: {decision} requires an explanatory note")
        counts[decision] += 1

    if args.require_complete and incomplete:
        raise SystemExit(f"owner spot check is incomplete: {incomplete}/{len(seen)} remaining")
    print(
        f"valid owner packet: {len(seen) - incomplete}/{len(seen)} reviewed; "
        f"accept={counts['accept']} correct={counts['correct']} reject={counts['reject']}"
    )


if __name__ == "__main__":
    main()
