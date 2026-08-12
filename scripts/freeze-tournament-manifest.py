#!/usr/bin/env python3
"""Resolve AUTO digests in a tournament template and verify pinned artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(8 * 1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def freeze_digest(owner: dict[str, Any], field: str, path: Path, label: str) -> None:
    if not path.is_file():
        raise SystemExit(f"missing {label}: {path}")
    actual = sha256(path)
    expected = str(owner.get(field, "AUTO")).removeprefix("sha256:")
    if expected not in {"", "AUTO"} and expected != actual:
        raise SystemExit(f"{label} digest mismatch: expected {expected}, found {actual}")
    owner[field] = actual


def screening_cases(suite_path: Path, seed: int, count: int = 16) -> list[str]:
    """Choose a stable, source-diverse validation subset with critical slices."""
    suite = json.loads(suite_path.read_text())
    cases = [case for case in suite["cases"] if case["split"] == "validation"]
    if len(cases) < count:
        raise SystemExit(f"screening needs {count} validation cases, suite has {len(cases)}")

    def rank(case: dict[str, Any]) -> str:
        return hashlib.sha256(f"{seed}:{case['id']}".encode()).hexdigest()

    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    selected_sources: set[str] = set()

    def add_one(candidates: list[dict[str, Any]]) -> None:
        available = [case for case in candidates if case["id"] not in selected_ids]
        if not available:
            raise SystemExit("could not satisfy screening slice selection")
        available.sort(key=lambda case: (case["source_sha256"] in selected_sources, rank(case)))
        chosen = available[0]
        selected.append(chosen)
        selected_ids.add(chosen["id"])
        selected_sources.add(chosen["source_sha256"])

    # Coverage is intentionally redundant: these are the legal failure modes
    # that must influence first-round model down-selection.
    for tag, minimum in (("absence", 4), ("number", 4), ("negation", 5), ("late_evidence", 2)):
        while sum(tag in case.get("tags", []) for case in selected) < minimum:
            add_one([case for case in cases if tag in case.get("tags", [])])
    while len(selected) < count:
        add_one(cases)
    return [case["id"] for case in selected]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--suite", type=Path, help="override the suite, normally for draft smoke runs")
    parser.add_argument("--candidate", action="append", help="retain only this candidate id; repeatable")
    parser.add_argument("--context", action="append", type=int, help="retain only this context; repeatable")
    parser.add_argument("--evaluation-tier", choices=("silver", "gold"))
    parser.add_argument(
        "--refresh-runtime-digests",
        action="store_true",
        help="refresh lawos-bench and lawosd digests after rebuilding local binaries",
    )
    parser.add_argument("--smoke-profile", action="store_true", help="minimize repetitions and thermal time")
    parser.add_argument(
        "--screening-profile",
        action="store_true",
        help="freeze the 8K, 16-case, six-candidate validation screening profile",
    )
    parser.add_argument(
        "--context-diagnostic-profile",
        action="store_true",
        help="freeze a 16-case, two-candidate, single-context validation diagnostic",
    )
    args = parser.parse_args()

    template = args.template.resolve()
    root = template.parent
    output_root = args.out.resolve().parent
    manifest = json.loads(template.read_text())
    if args.refresh_runtime_digests:
        manifest["benchmark_sha256"] = "AUTO"
        manifest["daemon_sha256"] = "AUTO"
    if args.evaluation_tier:
        manifest["evaluation_tier"] = args.evaluation_tier
        if args.evaluation_tier == "gold":
            manifest["tournament_id"] = manifest["tournament_id"].replace("-silver-", "-gold-")
    if args.suite:
        manifest["suite_path"] = str(args.suite.resolve())
        manifest["suite_sha256"] = "AUTO"
    if args.candidate:
        requested = set(args.candidate)
        manifest["candidates"] = [
            candidate for candidate in manifest["candidates"] if candidate["id"] in requested
        ]
        found = {candidate["id"] for candidate in manifest["candidates"]}
        if found != requested:
            raise SystemExit(f"unknown candidate ids: {sorted(requested - found)}")
    if args.context:
        requested_contexts = set(args.context)
        manifest["contexts"] = [
            context for context in manifest["contexts"] if context in requested_contexts
        ]
        if set(manifest["contexts"]) != requested_contexts:
            raise SystemExit("one or more requested contexts are absent from the template")
        budgets = manifest["evidence"]["token_budgets_by_context"]
        manifest["evidence"]["token_budgets_by_context"] = {
            str(context): budgets[str(context)] for context in manifest["contexts"]
        }
    if sum((args.smoke_profile, args.screening_profile, args.context_diagnostic_profile)) > 1:
        raise SystemExit("only one run profile may be selected")
    if args.smoke_profile:
        manifest["tournament_id"] += "-smoke"
        manifest["execution"]["warmup_cases"] = 0
        manifest["execution"]["repetitions"] = 1
        manifest["execution"]["cold_load_rounds"] = 1
        manifest["thermal"]["sustained_seconds"] = 1
        manifest["thermal"]["cooldown_seconds"] = 0
    if args.screening_profile:
        if args.context and set(args.context) != {8192}:
            raise SystemExit("screening profile requires --context 8192")
        manifest["tournament_id"] += "-screening"
        manifest["run_profile"] = "screening"
        manifest["contexts"] = [8192]
        budgets = manifest["evidence"]["token_budgets_by_context"]
        manifest["evidence"]["token_budgets_by_context"] = {"8192": budgets["8192"]}
        manifest["execution"]["warmup_cases"] = 1
        manifest["execution"]["repetitions"] = 1
        manifest["execution"]["cold_load_rounds"] = 1
        manifest["thermal"]["sustained_seconds"] = 120
        manifest["thermal"]["cooldown_seconds"] = 60
        suite_for_selection = resolve(root, manifest["suite_path"])
        manifest["execution"]["quality_case_ids"] = screening_cases(
            suite_for_selection,
            manifest["execution"]["deterministic_order_seed"],
        )
    if args.context_diagnostic_profile:
        if not args.context or len(set(args.context)) != 1:
            raise SystemExit("context diagnostic requires exactly one --context")
        if len(manifest["candidates"]) != 2:
            raise SystemExit("context diagnostic requires exactly two --candidate values")
        context = manifest["contexts"][0]
        manifest["tournament_id"] += f"-context-{context}"
        manifest["run_profile"] = "context_diagnostic"
        manifest["execution"]["warmup_cases"] = 1
        manifest["execution"]["repetitions"] = 1
        manifest["execution"]["cold_load_rounds"] = 1
        manifest["thermal"]["sustained_seconds"] = 120
        manifest["thermal"]["cooldown_seconds"] = 60
        suite_for_selection = resolve(root, manifest["suite_path"])
        manifest["execution"]["quality_case_ids"] = screening_cases(
            suite_for_selection,
            manifest["execution"]["deterministic_order_seed"],
        )
    daemon_path = resolve(root, manifest["daemon_binary"]).resolve()
    freeze_digest(
        manifest,
        "daemon_sha256",
        daemon_path,
        "lawosd binary",
    )
    manifest["daemon_binary"] = os.path.relpath(daemon_path, output_root)
    benchmark_path = resolve(root, manifest["benchmark_binary"]).resolve()
    freeze_digest(
        manifest,
        "benchmark_sha256",
        benchmark_path,
        "lawos-bench binary",
    )
    manifest["benchmark_binary"] = os.path.relpath(benchmark_path, output_root)
    suite_path = resolve(root, manifest["suite_path"]).resolve()
    freeze_digest(
        manifest,
        "suite_sha256",
        suite_path,
        "evaluation suite",
    )
    manifest["suite_path"] = os.path.relpath(suite_path, output_root)
    tokenizer_path = resolve(root, manifest["tokenizer"]["path"]).resolve()
    freeze_digest(
        manifest["tokenizer"],
        "sha256",
        tokenizer_path,
        "tokenizer",
    )
    manifest["tokenizer"]["path"] = os.path.relpath(tokenizer_path, output_root)
    for candidate in manifest["candidates"]:
        model_path = resolve(root, candidate["model_path"]).resolve()
        freeze_digest(
            candidate,
            "model_sha256",
            model_path,
            candidate["id"],
        )
        candidate["model_path"] = os.path.relpath(model_path, output_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote frozen manifest: {args.out}")
    print(f"sha256:{sha256(args.out)}")


if __name__ == "__main__":
    main()
