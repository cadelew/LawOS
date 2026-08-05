#!/usr/bin/env python3
"""Resumable evolutionary program search for the Q4_K Metal GEMV helper."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from autotune import (
    cargo_metadata,
    sys_source,
    validate_generated_impl,
)
from optimize import (
    Candidate,
    PROMOTION_SPEEDUP_PERCENT,
    process_is_alive,
    score_report,
)


DEFAULT_ROOT = Path("artifacts/build/q4-k-gemv/evolution")
DEFAULT_DB = Path("artifacts/benchmarks/q4-k-gemv/evolution.sqlite3")
DEFAULT_GRAPH = Path("artifacts/benchmarks/q4-k-gemv/evolution-lineage.md")
DEFAULT_SCHEMA = Path("experiments/kernels/q4_k_gemv/evolution_candidate.schema.json")
GENERATED_HELPER = "kernel_mul_mv_q4_K_f32_generated_impl"


@dataclass(frozen=True)
class Individual:
    fingerprint: str
    name: str
    generation: int
    parent_a: str | None
    parent_b: str | None
    mutation_family: str
    hypothesis: str
    impl_path: Path
    novelty: float
    reward: float
    stage: str
    metrics: dict[str, Any]

    @property
    def fitness(self) -> float:
        return self.reward + 0.25 * self.novelty


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--children-per-generation", type=int, default=4)
    parser.add_argument("--population-size", type=int, default=4)
    parser.add_argument("--confirm-top", type=int, default=1)
    parser.add_argument("--smoke-warmups", type=int, default=1)
    parser.add_argument("--smoke-pairs", type=int, default=4)
    parser.add_argument("--confirm-warmups", type=int, default=2)
    parser.add_argument("--confirm-pairs", type=int, default=10)
    parser.add_argument("--prompt-tokens", type=int, default=64)
    parser.add_argument("--decode-tokens", type=int, default=16)
    parser.add_argument("--verification-tokens", type=int, default=8)
    parser.add_argument("--plateau-episodes", type=int, default=12)
    parser.add_argument("--minimum-improvement", type=float, default=0.25)
    parser.add_argument("--max-drift-percent", type=float, default=5.0)
    parser.add_argument("--generator-timeout", type=int, default=900)
    parser.add_argument("--evaluation-timeout", type=int, default=1800)
    parser.add_argument("--codex-model")
    parser.add_argument(
        "--generator",
        choices=("codex", "fixture"),
        default="codex",
        help="fixture is an offline deterministic integration-test generator",
    )
    parser.add_argument("--oss", action="store_true")
    parser.add_argument("--local-provider", choices=("ollama", "lmstudio"))
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--graph-output", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--skip-model-hash", action="store_true")
    parser.add_argument(
        "--generate-only",
        action="store_true",
        help="generate and register one child without compiling or benchmarking it",
    )
    parser.add_argument("--plan-only", action="store_true")
    return parser.parse_args()


def resolve(repo: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (repo / path).resolve()


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    database = sqlite3.connect(path)
    database.row_factory = sqlite3.Row
    database.execute("PRAGMA foreign_keys=ON")
    database.execute("PRAGMA journal_mode=WAL")
    database.executescript(
        """
        CREATE TABLE IF NOT EXISTS attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            generation INTEGER NOT NULL,
            child_index INTEGER NOT NULL,
            status TEXT NOT NULL,
            primary_parent TEXT,
            secondary_parent TEXT,
            proposal_path TEXT,
            error TEXT,
            controller_pid INTEGER,
            started_unix INTEGER NOT NULL,
            completed_unix INTEGER,
            UNIQUE(generation, child_index)
        );
        CREATE TABLE IF NOT EXISTS individuals (
            fingerprint TEXT PRIMARY KEY,
            name TEXT UNIQUE NOT NULL,
            generation INTEGER NOT NULL,
            parent_a TEXT,
            parent_b TEXT,
            mutation_family TEXT NOT NULL,
            hypothesis TEXT NOT NULL,
            expected_effect TEXT NOT NULL,
            impl_path TEXT NOT NULL,
            impl_sha256 TEXT NOT NULL,
            novelty REAL NOT NULL,
            status TEXT NOT NULL,
            created_unix INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS evaluations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fingerprint TEXT NOT NULL REFERENCES individuals(fingerprint),
            stage TEXT NOT NULL,
            status TEXT NOT NULL,
            run_name TEXT NOT NULL,
            report_path TEXT UNIQUE,
            reward REAL,
            metrics_json TEXT,
            error TEXT,
            controller_pid INTEGER,
            started_unix INTEGER NOT NULL,
            completed_unix INTEGER
        );
        CREATE INDEX IF NOT EXISTS evolution_eval_candidate
            ON evaluations(fingerprint, stage, status);
        """
    )
    database.execute(
        "DELETE FROM evaluations WHERE fingerprint NOT IN (SELECT fingerprint FROM individuals)"
    )
    database.commit()
    return database


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", text)


def normalized_impl(text: str) -> str:
    tokens = re.findall(
        r"[A-Za-z_]\w*|0x[0-9A-Fa-f]+|\d+(?:\.\d+)?(?:[fF])?|==|!=|<=|>=|\+\+|--|&&|\|\||<<|>>|\S",
        strip_comments(text),
    )
    return " ".join(tokens)


def fingerprint_impl(text: str, rows: int = 4, groups: int = 1) -> str:
    payload = f"rows={rows};groups={groups};{normalized_impl(text)}"
    return hashlib.sha256(payload.encode()).hexdigest()[:20]


def shingles(text: str, width: int = 5) -> set[tuple[str, ...]]:
    tokens = re.findall(r"[A-Za-z_]\w*|0x[0-9A-Fa-f]+|\d+(?:\.\d+)?|\S", normalized_impl(text))
    if len(tokens) < width:
        return {tuple(tokens)}
    return {tuple(tokens[index : index + width]) for index in range(len(tokens) - width + 1)}


def source_distance(left: str, right: str) -> float:
    a = shingles(left)
    b = shingles(right)
    union = a | b
    return 1.0 if not union else 1.0 - len(a & b) / len(union)


def novelty_score(text: str, archive_sources: list[str]) -> float:
    if not archive_sources:
        return 1.0
    return min(source_distance(text, existing) for existing in archive_sources)


def extract_seed_impl(repo: Path) -> str:
    source = sys_source(cargo_metadata(repo))
    metal_path = source / "llama.cpp/ggml/src/ggml-metal/ggml-metal.metal"
    metal = metal_path.read_text(encoding="utf-8")
    pattern = re.compile(
        r"template<int nr0, typename args_t>\n"
        r"void kernel_mul_mv_q4_K_f32_impl\(.*?(?="
        r'\[\[host_name\("kernel_mul_mv_q4_K_f32"\)\]\])',
        re.DOTALL,
    )
    matches = pattern.findall(metal)
    if len(matches) != 1:
        raise ValueError(f"expected one Q4_K seed implementation, found {len(matches)}")
    generated = matches[0].replace(
        "kernel_mul_mv_q4_K_f32_impl(",
        f"{GENERATED_HELPER}(",
        1,
    ).rstrip() + "\n"
    validate_generated_impl(generated)
    return generated


def seed_metrics(repo: Path) -> tuple[float, dict[str, Any], str | None]:
    optimizer_db = repo / "artifacts/benchmarks/q4-k-gemv/optimizer.sqlite3"
    if not optimizer_db.is_file():
        return 0.0, {"exact_match": True}, None
    database = sqlite3.connect(optimizer_db)
    database.row_factory = sqlite3.Row
    row = database.execute(
        """
        SELECT t.reward, t.metrics_json, t.report_path
        FROM candidates c JOIN trials t USING(fingerprint)
        WHERE c.name = 'bandit_occ_r4_s1' AND t.stage = 'confirm'
          AND t.status = 'completed'
        ORDER BY t.completed_unix DESC LIMIT 1
        """
    ).fetchone()
    database.close()
    if row is None:
        return 0.0, {"exact_match": True}, None
    return float(row["reward"]), json.loads(row["metrics_json"]), row["report_path"]


def ensure_seed(database: sqlite3.Connection, repo: Path, root: Path) -> str:
    source = extract_seed_impl(repo)
    fingerprint = fingerprint_impl(source)
    path = root / "candidates" / f"{fingerprint}.metal"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    digest = hashlib.sha256(source.encode()).hexdigest()
    existing_seed = database.execute(
        "SELECT fingerprint, impl_path FROM individuals WHERE name = 'seed_bandit_occ_r4_s1'"
    ).fetchone()
    if existing_seed is not None:
        fingerprint = str(existing_seed["fingerprint"])
        path = Path(str(existing_seed["impl_path"]))
    else:
        database.execute(
            """
            INSERT INTO individuals(
                fingerprint, name, generation, mutation_family, hypothesis,
                expected_effect, impl_path, impl_sha256, novelty, status, created_unix
            ) VALUES (?, 'seed_bandit_occ_r4_s1', 0, 'seed', ?, ?, ?, ?, 0, 'seed', ?)
            """,
            (
                fingerprint,
                "Best confirmed scalar (4,1) architecture",
                "Preserve the confirmed +2.30% geometry as the evolutionary root",
                str(path),
                digest,
                int(time.time()),
            ),
        )
    reward, metrics, source_report_path = seed_metrics(repo)
    metrics = dict(metrics)
    metrics["source_report_path"] = source_report_path
    exists = database.execute(
        "SELECT 1 FROM evaluations WHERE fingerprint = ? AND stage = 'confirm'",
        (fingerprint,),
    ).fetchone()
    if exists is None:
        database.execute(
            """
            INSERT INTO evaluations(
                fingerprint, stage, status, run_name, report_path, reward,
                metrics_json, started_unix, completed_unix
            ) VALUES (?, 'confirm', 'completed', 'historical-seed', ?, ?, ?, ?, ?)
            """,
            (
                fingerprint,
                f"historical-seed:{fingerprint}",
                reward,
                json.dumps(metrics, sort_keys=True),
                int(time.time()),
                int(time.time()),
            ),
        )
    database.commit()
    return fingerprint


def archive(database: sqlite3.Connection) -> list[Individual]:
    rows = database.execute(
        """
        SELECT i.*, e.stage, e.reward, e.metrics_json, e.completed_unix
        FROM individuals i JOIN evaluations e USING(fingerprint)
        WHERE e.status = 'completed' AND e.reward IS NOT NULL
        ORDER BY i.fingerprint,
                 CASE e.stage WHEN 'confirm' THEN 0 ELSE 1 END,
                 e.completed_unix DESC
        """
    ).fetchall()
    selected: dict[str, Individual] = {}
    for row in rows:
        metrics = json.loads(row["metrics_json"]) if row["metrics_json"] else {}
        if not metrics.get("exact_match", False):
            continue
        selected.setdefault(
            str(row["fingerprint"]),
            Individual(
                fingerprint=str(row["fingerprint"]),
                name=str(row["name"]),
                generation=int(row["generation"]),
                parent_a=row["parent_a"],
                parent_b=row["parent_b"],
                mutation_family=str(row["mutation_family"]),
                hypothesis=str(row["hypothesis"]),
                impl_path=Path(str(row["impl_path"])),
                novelty=float(row["novelty"]),
                reward=float(row["reward"]),
                stage=str(row["stage"]),
                metrics=metrics,
            ),
        )
    return list(selected.values())


def select_parents(
    database: sqlite3.Connection,
    population_size: int,
    child_index: int,
    generator: random.Random,
) -> tuple[Individual, Individual | None]:
    candidates = sorted(archive(database), key=lambda item: (-item.fitness, item.fingerprint))
    population = candidates[: max(1, population_size)]
    primary = population[child_index % len(population)]
    alternatives = [item for item in population if item.fingerprint != primary.fingerprint]
    if not alternatives:
        return primary, None
    primary_source = primary.impl_path.read_text(encoding="utf-8")
    distances = [
        (source_distance(primary_source, item.impl_path.read_text(encoding="utf-8")), item)
        for item in alternatives
    ]
    max_distance = max(distance for distance, _ in distances)
    diverse = [item for distance, item in distances if distance == max_distance]
    return primary, generator.choice(diverse)


def history_summary(database: sqlite3.Connection, limit: int = 20) -> list[dict[str, Any]]:
    rows = database.execute(
        """
        SELECT i.name, i.mutation_family, i.hypothesis, e.stage, e.reward,
               e.metrics_json
        FROM individuals i JOIN evaluations e USING(fingerprint)
        WHERE e.status = 'completed'
        ORDER BY e.completed_unix DESC LIMIT ?
        """,
        (limit,),
    ).fetchall()
    summary = []
    for row in rows:
        metrics = json.loads(row["metrics_json"]) if row["metrics_json"] else {}
        summary.append(
            {
                "name": row["name"],
                "family": row["mutation_family"],
                "hypothesis": row["hypothesis"],
                "stage": row["stage"],
                "reward": row["reward"],
                "median_speedup_percent": metrics.get("overall_median_speedup_percent"),
                "bootstrap_lcb_percent": metrics.get("bootstrap_median_lcb_percent"),
                "drift_percent": metrics.get("max_abs_drift_percent"),
            }
        )
    return summary


def write_generation_context(
    database: sqlite3.Connection,
    repo: Path,
    root: Path,
    generation: int,
    child_index: int,
    primary: Individual,
    secondary: Individual | None,
) -> tuple[Path, Path]:
    attempt_dir = root / "attempts" / f"g{generation:03d}-c{child_index:03d}"
    attempt_dir.mkdir(parents=True, exist_ok=True)
    primary_copy = attempt_dir / "primary.metal"
    primary_copy.write_text(primary.impl_path.read_text(encoding="utf-8"), encoding="utf-8")
    secondary_copy: Path | None = None
    if secondary is not None:
        secondary_copy = attempt_dir / "secondary.metal"
        secondary_copy.write_text(
            secondary.impl_path.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    context_path = attempt_dir / "context.json"
    optimizer_context_path = (
        repo / "artifacts/benchmarks/q4-k-gemv/kernel-generation-context.json"
    )
    prior_search: dict[str, Any] = {}
    if optimizer_context_path.is_file():
        optimizer_context = json.loads(optimizer_context_path.read_text(encoding="utf-8"))
        prior_search = {
            "bottleneck_evidence": optimizer_context.get("bottleneck_evidence"),
            "best_confirmed_evidence": optimizer_context.get("best_confirmed_evidence"),
            "failed_directions": optimizer_context.get("failed_directions"),
        }
    payload = {
        "objective": "Beat the Q4_K baseline by a stable conservative 3% while preserving exact tokens.",
        "hardware_evidence": {
            "target": "Apple M4 Metal batch-one Q4_K GEMV",
            "q4_k_shader_share_percent": 69.38,
            "instruction_throughput_limiter_percent": 88.07,
            "registers": 152,
            "spills": 0,
        },
        "immutable_constraints": {
            "geometry": {"rows_per_simdgroup": 4, "simdgroups_per_threadgroup": 1},
            "weight_layout": "native 144-byte Q4_K",
            "helper_name": GENERATED_HELPER,
            "no_host_entry_points": True,
            "no_evaluator_edits": True,
        },
        "primary_parent": {
            "name": primary.name,
            "fingerprint": primary.fingerprint,
            "source_path": str(primary_copy),
            "reward": primary.reward,
            "metrics": primary.metrics,
        },
        "secondary_parent": (
            {
                "name": secondary.name,
                "fingerprint": secondary.fingerprint,
                "source_path": str(secondary_copy),
                "reward": secondary.reward,
                "metrics": secondary.metrics,
            }
            if secondary is not None
            else None
        ),
        "prior_fixed_search": prior_search,
        "recent_history": history_summary(database),
    }
    context_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    prompt_path = attempt_dir / "prompt.md"
    secondary_instruction = (
        f"A diverse secondary parent is at `{secondary_copy}`; crossover is optional."
        if secondary is not None
        else "There is no secondary parent for this episode."
    )
    prompt = f"""You are proposing one child in an evolutionary Metal-kernel search.

Read `{context_path}` and the primary parent source referenced inside it.
{secondary_instruction}

Return exactly the structured object required by the supplied JSON schema. The
`metal_impl` field must contain one complete helper named
`{GENERATED_HELPER}` with the exact signature used by the parent. Make one
substantive, reviewable mutation intended to reduce instruction count or improve
instruction scheduling on Apple M4. Preserve the native Q4_K representation,
the `(4,1)` geometry, output addressing, bounds, and float accumulation
correctness. Do not add a host entry point, preprocessor directive, external
symbol, inline assembly, unbounded loop, evaluator change, or comments-only
mutation. Do not repeat a mutation family that recent evidence rejected unless
the child materially changes why it failed. You may combine useful mechanisms
from the two parents. Output source only through the `metal_impl` JSON field;
do not edit files.
"""
    prompt_path.write_text(prompt, encoding="utf-8")
    return context_path, prompt_path


def codex_command(
    repo: Path,
    schema: Path,
    output: Path,
    prompt: Path,
    args: argparse.Namespace,
) -> list[str]:
    command = [
        "codex",
        "exec",
        "--ephemeral",
        "--sandbox",
        "read-only",
        "--ignore-user-config",
        "--ignore-rules",
        "--output-schema",
        str(schema),
        "--output-last-message",
        str(output),
        "--cd",
        str(prompt.parent),
        "--skip-git-repo-check",
    ]
    if args.codex_model:
        command.extend(("--model", args.codex_model))
    if args.oss:
        command.append("--oss")
        if args.local_provider:
            command.extend(("--local-provider", args.local_provider))
    command.append(prompt.read_text(encoding="utf-8"))
    return command


def generate_proposal(
    database: sqlite3.Connection,
    repo: Path,
    root: Path,
    schema: Path,
    generation: int,
    child_index: int,
    primary: Individual,
    secondary: Individual | None,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], Path]:
    _, prompt_path = write_generation_context(
        database,
        repo,
        root,
        generation,
        child_index,
        primary,
        secondary,
    )
    attempt_dir = prompt_path.parent
    output = attempt_dir / "proposal.json"
    log = attempt_dir / "codex.log"
    if args.generator == "fixture":
        parent_source = primary.impl_path.read_text(encoding="utf-8")
        old = "        for (short row = 0; row < nr0; row++) {\n"
        new = "        FOR_UNROLL (short row = 0; row < nr0; row++) {\n"
        if old not in parent_source:
            raise ValueError("fixture generator requires the seed output-row loop")
        proposal = {
            "mutation_family": "fixture-row-unroll",
            "hypothesis": "Force the compiler to unroll the four-row loop.",
            "expected_effect": "Remove loop control while preserving arithmetic.",
            "metal_impl": parent_source.replace(old, new, 1),
        }
        validate_generated_impl(proposal["metal_impl"])
        output.write_text(json.dumps(proposal, indent=2) + "\n", encoding="utf-8")
        log.write_text("offline fixture generator\n", encoding="utf-8")
        return proposal, output
    command = codex_command(repo, schema, output, prompt_path, args)
    completed = subprocess.run(
        command,
        cwd=prompt.parent,
        text=True,
        capture_output=True,
        timeout=args.generator_timeout,
        check=False,
    )
    log.write_text(
        completed.stdout + "\n--- stderr ---\n" + completed.stderr,
        encoding="utf-8",
    )
    if completed.returncode != 0:
        raise RuntimeError(f"Codex generator exited {completed.returncode}; see {log}")
    proposal = json.loads(output.read_text(encoding="utf-8"))
    expected = {"mutation_family", "hypothesis", "expected_effect", "metal_impl"}
    if set(proposal) != expected:
        raise ValueError("generator output did not match the candidate schema")
    validate_generated_impl(str(proposal["metal_impl"]))
    return proposal, output


def register_individual(
    database: sqlite3.Connection,
    root: Path,
    generation: int,
    child_index: int,
    primary: Individual,
    secondary: Individual | None,
    proposal: dict[str, Any],
) -> tuple[str, bool]:
    source = str(proposal["metal_impl"]).rstrip() + "\n"
    fingerprint = fingerprint_impl(source)
    existing = database.execute(
        "SELECT 1 FROM individuals WHERE fingerprint = ?", (fingerprint,)
    ).fetchone()
    if existing is not None:
        return fingerprint, False
    archive_sources = [
        Path(str(row["impl_path"])).read_text(encoding="utf-8")
        for row in database.execute("SELECT impl_path FROM individuals")
    ]
    novelty = novelty_score(source, archive_sources)
    name = f"evo_g{generation:03d}_c{child_index:03d}_{fingerprint[:8]}"
    path = root / "candidates" / f"{fingerprint}.metal"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    digest = hashlib.sha256(source.encode()).hexdigest()
    database.execute(
        """
        INSERT INTO individuals(
            fingerprint, name, generation, parent_a, parent_b, mutation_family,
            hypothesis, expected_effect, impl_path, impl_sha256, novelty,
            status, created_unix
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'generated', ?)
        """,
        (
            fingerprint,
            name,
            generation,
            primary.fingerprint,
            secondary.fingerprint if secondary else None,
            str(proposal["mutation_family"]),
            str(proposal["hypothesis"]),
            str(proposal["expected_effect"]),
            str(path),
            digest,
            novelty,
            int(time.time()),
        ),
    )
    database.commit()
    return fingerprint, True


def recover(database: sqlite3.Connection) -> int:
    recovered = 0
    for table in ("attempts", "evaluations"):
        rows = database.execute(
            f"SELECT id, controller_pid FROM {table} WHERE status = 'running'"
        ).fetchall()
        for row in rows:
            pid = int(row["controller_pid"]) if row["controller_pid"] else None
            if process_is_alive(pid):
                continue
            if table == "attempts":
                database.execute("DELETE FROM attempts WHERE id = ?", (row["id"],))
            else:
                database.execute("DELETE FROM evaluations WHERE id = ?", (row["id"],))
            recovered += 1
    database.commit()
    return recovered


def individual_row(database: sqlite3.Connection, fingerprint: str) -> sqlite3.Row:
    row = database.execute(
        "SELECT * FROM individuals WHERE fingerprint = ?", (fingerprint,)
    ).fetchone()
    if row is None:
        raise KeyError(fingerprint)
    return row


def has_evaluation(database: sqlite3.Connection, fingerprint: str, stage: str) -> bool:
    return database.execute(
        "SELECT 1 FROM evaluations WHERE fingerprint = ? AND stage = ? LIMIT 1",
        (fingerprint, stage),
    ).fetchone() is not None


def evaluate(
    database: sqlite3.Connection,
    repo: Path,
    model: Path,
    fingerprint: str,
    stage: str,
    warmups: int,
    pairs: int,
    args: argparse.Namespace,
) -> tuple[float, dict[str, Any]]:
    row = individual_row(database, fingerprint)
    name = str(row["name"])
    impl_path = Path(str(row["impl_path"])).resolve()
    run_name = f"evo-{stage}-{fingerprint[:10]}"
    spec_path = impl_path.with_suffix(f".{stage}.json")
    spec = {
        "name": name,
        "q4_rows_per_simdgroup": 4,
        "q4_simdgroups_per_threadgroup": 1,
        "kernel_patch": "generated",
        "metal_impl_path": str(impl_path),
        "metal_impl_sha256": str(row["impl_sha256"]),
    }
    spec_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_path = repo / "artifacts/benchmarks/q4-k-gemv" / f"paired-{run_name}-{name}.json"
    cursor = database.execute(
        """
        INSERT INTO evaluations(
            fingerprint, stage, status, run_name, report_path, controller_pid,
            started_unix
        ) VALUES (?, ?, 'running', ?, ?, ?, ?)
        """,
        (
            fingerprint,
            stage,
            run_name,
            str(report_path.resolve()),
            os.getpid(),
            int(time.time()),
        ),
    )
    evaluation_id = cursor.lastrowid
    database.commit()
    command = [
        sys.executable,
        str(repo / "experiments/kernels/q4_k_gemv/autotune.py"),
        "--model",
        str(model),
        "--paired-generated-candidate-spec",
        str(spec_path),
        "--prompt-tokens",
        str(args.prompt_tokens),
        "--decode-tokens",
        str(args.decode_tokens),
        "--warmups",
        str(warmups),
        "--pairs",
        str(pairs),
        "--verification-tokens",
        str(args.verification_tokens),
        "--run-name",
        run_name,
    ]
    if args.skip_model_hash:
        command.append("--skip-model-hash")
    print("+ " + " ".join(command), flush=True)
    try:
        subprocess.run(
            command,
            cwd=repo,
            check=True,
            timeout=args.evaluation_timeout,
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        reward, metrics = score_report(
            report,
            Candidate(name, 4, 1, "generated"),
        )
        database.execute(
            """
            UPDATE evaluations SET status = 'completed', reward = ?, metrics_json = ?,
                completed_unix = ? WHERE id = ?
            """,
            (reward, json.dumps(metrics, sort_keys=True), int(time.time()), evaluation_id),
        )
        status = "survivor" if stage == "smoke" and reward >= 0 else "rejected"
        if stage == "confirm":
            status = "confirmed" if reward >= 0 else "rejected"
        database.execute(
            "UPDATE individuals SET status = ? WHERE fingerprint = ?",
            (status, fingerprint),
        )
        database.commit()
        print(f"{name}: {stage} reward={reward:+.3f}", flush=True)
        return reward, metrics
    except (OSError, subprocess.SubprocessError, KeyError, ValueError, json.JSONDecodeError) as error:
        database.execute(
            """
            UPDATE evaluations SET status = 'failed', reward = -100, error = ?,
                completed_unix = ? WHERE id = ?
            """,
            (str(error), int(time.time()), evaluation_id),
        )
        database.execute(
            "UPDATE individuals SET status = 'failed' WHERE fingerprint = ?",
            (fingerprint,),
        )
        database.commit()
        print(f"{name}: evaluation failed: {error}", file=sys.stderr)
        return -100.0, {"exact_match": False, "reason": str(error)}


def promotable(metrics: dict[str, Any], max_drift: float) -> bool:
    return bool(
        metrics.get("harness_eligible")
        and metrics.get("bootstrap_median_lcb_percent", -math.inf)
        >= PROMOTION_SPEEDUP_PERCENT
        and metrics.get("max_abs_drift_percent", math.inf) <= max_drift
    )


def confirmation_queue(database: sqlite3.Connection) -> list[str]:
    rows = database.execute(
        """
        SELECT e.fingerprint, e.reward, e.metrics_json
        FROM evaluations e
        WHERE e.stage = 'smoke' AND e.status = 'completed' AND e.reward >= 0
          AND NOT EXISTS (
              SELECT 1 FROM evaluations c
              WHERE c.fingerprint = e.fingerprint AND c.stage = 'confirm'
          )
        ORDER BY e.reward DESC
        """
    ).fetchall()
    return [
        str(row["fingerprint"])
        for row in rows
        if json.loads(row["metrics_json"]).get("exact_match")
    ]


def plateau_count(database: sqlite3.Connection, minimum_improvement: float) -> int:
    rows = database.execute(
        """
        SELECT reward FROM evaluations
        WHERE status = 'completed' AND reward IS NOT NULL
        ORDER BY completed_unix, id
        """
    ).fetchall()
    best = -math.inf
    since = 0
    for row in rows:
        reward = float(row["reward"])
        if reward >= best + minimum_improvement:
            best = reward
            since = 0
        else:
            best = max(best, reward)
            since += 1
    return since


def pending_evaluations(database: sqlite3.Connection) -> list[str]:
    rows = database.execute(
        """
        SELECT fingerprint FROM individuals i
        WHERE i.generation > 0 AND i.status = 'generated'
          AND NOT EXISTS (
              SELECT 1 FROM evaluations e
              WHERE e.fingerprint = i.fingerprint AND e.stage = 'smoke'
          )
        ORDER BY i.generation, i.created_unix
        """
    ).fetchall()
    return [str(row["fingerprint"]) for row in rows]


def write_lineage(database: sqlite3.Connection, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = database.execute("SELECT * FROM individuals ORDER BY generation, created_unix").fetchall()
    evaluation_rows = database.execute(
        """
        SELECT fingerprint, stage, status, reward, metrics_json FROM evaluations
        ORDER BY CASE stage WHEN 'confirm' THEN 0 ELSE 1 END, completed_unix DESC
        """
    ).fetchall()
    evaluations: dict[str, sqlite3.Row] = {}
    for row in evaluation_rows:
        evaluations.setdefault(str(row["fingerprint"]), row)
    lines = [
        "# Evolutionary Q4_K lineage",
        "",
        "```mermaid",
        "flowchart TD",
    ]
    node_ids = {str(row["fingerprint"]): f"n{index}" for index, row in enumerate(rows)}
    for row in rows:
        fingerprint = str(row["fingerprint"])
        evaluation = evaluations.get(fingerprint)
        style = "pending"
        detail = str(row["status"])
        if evaluation is not None:
            reward = evaluation["reward"]
            detail = f"{evaluation['stage']} {float(reward):+.2f}" if reward is not None else str(evaluation["status"])
            if row["status"] == "promoted":
                style = "promoted"
            elif evaluation["status"] == "failed" or (reward is not None and float(reward) < 0):
                style = "rejected"
            elif evaluation["stage"] == "confirm":
                style = "confirmed"
            else:
                style = "survivor"
        label = f"{row['name']}<br/>{row['mutation_family']}<br/>{detail}"
        lines.append(f'  {node_ids[fingerprint]}["{label}"]:::{style}')
    for row in rows:
        child = node_ids[str(row["fingerprint"])]
        for parent_key in ("parent_a", "parent_b"):
            parent = row[parent_key]
            if parent and str(parent) in node_ids:
                lines.append(f"  {node_ids[str(parent)]} --> {child}")
    lines.extend(
        [
            "  classDef pending fill:#eeeeee,stroke:#777,color:#222",
            "  classDef survivor fill:#d8f3dc,stroke:#2d6a4f,color:#222",
            "  classDef confirmed fill:#bde0fe,stroke:#1d4e89,color:#222",
            "  classDef promoted fill:#80ed99,stroke:#006400,color:#111",
            "  classDef rejected fill:#ffd6d6,stroke:#a4161a,color:#222",
            "```",
            "",
        ]
    )
    output.write_text("\n".join(lines), encoding="utf-8")


def print_state(database: sqlite3.Connection) -> None:
    population = sorted(archive(database), key=lambda item: (-item.fitness, item.fingerprint))
    print("\nevolution archive:")
    for item in population[:10]:
        print(
            f"  fitness={item.fitness:+7.3f} reward={item.reward:+7.3f} "
            f"novelty={item.novelty:.3f} {item.stage:7s} {item.name}"
        )
    attempts = database.execute("SELECT status, count(*) n FROM attempts GROUP BY status").fetchall()
    print("attempts: " + ", ".join(f"{row['status']}={row['n']}" for row in attempts))


def main() -> int:
    args = parse_args()
    repo = Path(__file__).resolve().parents[3]
    model = resolve(repo, args.model)
    root = resolve(repo, args.root)
    db_path = resolve(repo, args.db)
    graph_path = resolve(repo, args.graph_output)
    schema = resolve(repo, DEFAULT_SCHEMA)
    if not model.is_file():
        raise FileNotFoundError(model)
    if min(args.generations, args.children_per_generation, args.population_size) <= 0:
        raise ValueError("generation and population budgets must be positive")
    if args.smoke_pairs < 4 or args.smoke_pairs % 2:
        raise ValueError("smoke pairs must be even and at least four")
    if args.confirm_pairs < 4 or args.confirm_pairs % 2:
        raise ValueError("confirmation pairs must be even and at least four")
    database = connect(db_path)
    recovered = recover(database)
    seed = ensure_seed(database, repo, root)
    write_lineage(database, graph_path)
    print(f"evolution database: {db_path}")
    print(f"lineage graph: {graph_path}")
    print(f"seed: {seed}")
    if recovered:
        print(f"recovered {recovered} interrupted records")
    print_state(database)
    if args.plan_only:
        return 0

    if args.generator == "codex" and not args.oss:
        status = subprocess.run(
            ["codex", "login", "status"],
            cwd=repo,
            text=True,
            capture_output=True,
            check=False,
        )
        if status.returncode != 0:
            raise RuntimeError("Codex is not authenticated; run `codex login`")

    if not args.generate_only:
        for fingerprint in pending_evaluations(database):
            evaluate(
                database,
                repo,
                model,
                fingerprint,
                "smoke",
                args.smoke_warmups,
                args.smoke_pairs,
                args,
            )
            write_lineage(database, graph_path)

    generator = random.Random(args.seed)
    promoted: list[str] = []
    for generation in range(1, args.generations + 1):
        completed_attempts = database.execute(
            "SELECT count(*) FROM attempts WHERE generation = ?",
            (generation,),
        ).fetchone()[0]
        for child_index in range(int(completed_attempts), args.children_per_generation):
            if plateau_count(database, args.minimum_improvement) >= args.plateau_episodes:
                print("plateau budget reached; stopping generation")
                break
            primary, secondary = select_parents(
                database,
                args.population_size,
                child_index,
                generator,
            )
            cursor = database.execute(
                """
                INSERT INTO attempts(
                    generation, child_index, status, primary_parent,
                    secondary_parent, controller_pid, started_unix
                ) VALUES (?, ?, 'running', ?, ?, ?, ?)
                """,
                (
                    generation,
                    child_index,
                    primary.fingerprint,
                    secondary.fingerprint if secondary else None,
                    os.getpid(),
                    int(time.time()),
                ),
            )
            attempt_id = cursor.lastrowid
            database.commit()
            try:
                proposal, proposal_path = generate_proposal(
                    database,
                    repo,
                    root,
                    schema,
                    generation,
                    child_index,
                    primary,
                    secondary,
                    args,
                )
                fingerprint, created = register_individual(
                    database,
                    root,
                    generation,
                    child_index,
                    primary,
                    secondary,
                    proposal,
                )
                status_name = "completed" if created else "duplicate"
                database.execute(
                    """
                    UPDATE attempts SET status = ?, proposal_path = ?,
                        completed_unix = ? WHERE id = ?
                    """,
                    (status_name, str(proposal_path), int(time.time()), attempt_id),
                )
                database.commit()
                if created:
                    if not args.generate_only:
                        evaluate(
                            database,
                            repo,
                            model,
                            fingerprint,
                            "smoke",
                            args.smoke_warmups,
                            args.smoke_pairs,
                            args,
                        )
                else:
                    print(f"generation {generation} child {child_index}: duplicate {fingerprint}")
            except (OSError, subprocess.SubprocessError, ValueError, RuntimeError, json.JSONDecodeError) as error:
                database.execute(
                    """
                    UPDATE attempts SET status = 'invalid', error = ?,
                        completed_unix = ? WHERE id = ?
                    """,
                    (str(error), int(time.time()), attempt_id),
                )
                database.commit()
                print(f"generation {generation} child {child_index}: invalid: {error}", file=sys.stderr)
            write_lineage(database, graph_path)
            if args.generate_only:
                print("generated one child without evaluation")
                print(f"lineage graph: {graph_path}")
                return 0

        for fingerprint in confirmation_queue(database)[: args.confirm_top]:
            _, metrics = evaluate(
                database,
                repo,
                model,
                fingerprint,
                "confirm",
                args.confirm_warmups,
                args.confirm_pairs,
                args,
            )
            if promotable(metrics, args.max_drift_percent):
                database.execute(
                    "UPDATE individuals SET status = 'promoted' WHERE fingerprint = ?",
                    (fingerprint,),
                )
                database.commit()
                promoted.append(fingerprint)
            write_lineage(database, graph_path)
        print_state(database)
        if promoted:
            break
        if plateau_count(database, args.minimum_improvement) >= args.plateau_episodes:
            break

    if promoted:
        print("promotion candidates: " + ", ".join(promoted))
    else:
        print("no evolutionary candidate cleared promotion")
    print(f"lineage graph: {graph_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, KeyError, RuntimeError, ValueError, sqlite3.Error) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1)
