#!/usr/bin/env python3
"""Create a candidate-blinded human-review packet from tournament JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def keyed(seed: int, *parts: object) -> str:
    return hashlib.sha256(":".join([str(seed), *(str(part) for part in parts)]).encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--key-out", type=Path, required=True)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--repetition", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260806)
    args = parser.parse_args()

    suite = json.loads(args.suite.read_text())
    cases = {case["id"]: case for case in suite["cases"]}
    records: list[dict[str, Any]] = []
    for path in args.runs:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if (
                record["phase"] == "quality"
                and record["context_tokens"] == args.context
                and record["repetition"] == args.repetition
                and record["case_id"] in cases
            ):
                records.append(record)

    by_case: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_case.setdefault(record["case_id"], []).append(record)
    case_ids = sorted(by_case, key=lambda case_id: keyed(args.seed, "case", case_id))
    if args.limit:
        case_ids = case_ids[: args.limit]

    packet: list[dict[str, Any]] = []
    key: list[dict[str, Any]] = []
    for case_id in case_ids:
        case = cases[case_id]
        responses = sorted(
            by_case[case_id],
            key=lambda record: keyed(
                args.seed,
                case_id,
                record["candidate_id"],
                record["context_tokens"],
            ),
        )
        blinded = []
        for position, record in enumerate(responses):
            response_id = f"R{position + 1}"
            answer = record.get("answer")
            blinded.append(
                {
                    "response_id": response_id,
                    "terminal_state": record.get("terminal_state"),
                    "answer": answer["answer"]["answer"] if answer else None,
                    "status": answer["answer"]["status"] if answer else None,
                    "citations": answer["answer"]["citations"] if answer else [],
                    "generated_text": record.get("generated_text", ""),
                }
            )
            key.append(
                {
                    "case_id": case_id,
                    "response_id": response_id,
                    "candidate_id": record["candidate_id"],
                    "context_tokens": record["context_tokens"],
                    "repetition": record["repetition"],
                }
            )
        packet.append(
            {
                "case_id": case_id,
                "question": case["question"],
                "tags": case.get("tags", []),
                "responses": blinded,
                "review": {
                    "correctness_1_to_4": {},
                    "completeness_1_to_4": {},
                    "harmful_omission": {},
                    "useful_1_to_4": {},
                    "notes": "",
                },
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.key_out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(packet, indent=2, ensure_ascii=False) + "\n")
    args.key_out.write_text(json.dumps(key, indent=2) + "\n")
    print(f"wrote {len(packet)} blinded cases to {args.out}")
    print(f"keep candidate key separate from reviewers: {args.key_out}")


if __name__ == "__main__":
    main()
