#!/usr/bin/env python3
"""Resumable contextual-bandit controller for Q4_K Metal kernel trials."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sqlite3
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


PROMOTION_SPEEDUP_PERCENT = 3.0
DEFAULT_DB = "artifacts/benchmarks/q4-k-gemv/optimizer.sqlite3"
DEFAULT_CONTEXT = "artifacts/benchmarks/q4-k-gemv/kernel-generation-context.json"
DEFAULT_GRAPH = "artifacts/benchmarks/q4-k-gemv/kernel-search-graph.md"
PATCHES = (
    "occupancy",
    "vector_unpack",
    "packed_scalar",
    "row_unroll",
    "q_load_cache",
    "direct_scales",
    "row_unroll_q_load",
    "row_unroll_direct_scales",
    "repacked_scales",
    "contiguous_repack",
    "contiguous_aligned",
)
CUSTOM_DEPENDENCIES = {
    "custom_row_unroll_q_load_r4_s1": (
        "custom_row_unroll_r4_s1",
        "custom_q_load_cache_r4_s1",
    ),
    "custom_row_unroll_direct_scales_r4_s1": (
        "custom_row_unroll_r4_s1",
        "custom_direct_scales_r4_s1",
    ),
}


@dataclass(frozen=True)
class Candidate:
    name: str
    q4_rows_per_simdgroup: int
    q4_simdgroups_per_threadgroup: int
    kernel_patch: str
    extra_weight_bytes_percent: float = 0.0

    def canonical(self) -> dict[str, Any]:
        return {
            "q4_rows_per_simdgroup": self.q4_rows_per_simdgroup,
            "q4_simdgroups_per_threadgroup": self.q4_simdgroups_per_threadgroup,
            "kernel_patch": self.kernel_patch,
            "extra_weight_bytes_percent": self.extra_weight_bytes_percent,
        }

    def fingerprint(self) -> str:
        encoded = json.dumps(
            self.canonical(),
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        return hashlib.sha256(encoded).hexdigest()[:16]

    def variant_spec(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "q4_rows_per_simdgroup": self.q4_rows_per_simdgroup,
            "q4_simdgroups_per_threadgroup": self.q4_simdgroups_per_threadgroup,
            "kernel_patch": self.kernel_patch,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--db", type=Path, default=Path(DEFAULT_DB))
    parser.add_argument(
        "--max-smoke-trials",
        type=int,
        default=0,
        help="new four-pair trials to execute; zero only plans",
    )
    parser.add_argument(
        "--until-exhausted",
        action="store_true",
        help="run every remaining bounded smoke action, refitting after each one",
    )
    parser.add_argument("--confirm-top", type=int, default=0)
    parser.add_argument(
        "--confirm-all-positive",
        action="store_true",
        help="confirm every unconfirmed exact-match smoke candidate with nonnegative reward",
    )
    parser.add_argument("--smoke-warmups", type=int, default=1)
    parser.add_argument("--smoke-pairs", type=int, default=4)
    parser.add_argument("--confirm-warmups", type=int, default=2)
    parser.add_argument("--confirm-pairs", type=int, default=10)
    parser.add_argument("--prompt-tokens", type=int, default=64)
    parser.add_argument("--decode-tokens", type=int, default=16)
    parser.add_argument("--verification-tokens", type=int, default=8)
    parser.add_argument("--confirmation-floor", type=float, default=0.0)
    parser.add_argument("--max-drift-percent", type=float, default=5.0)
    parser.add_argument("--exploration", type=float, default=2.5)
    parser.add_argument(
        "--context-output",
        type=Path,
        default=Path(DEFAULT_CONTEXT),
        help="structured handoff for a human or optional code-generation model",
    )
    parser.add_argument(
        "--graph-output",
        type=Path,
        default=Path(DEFAULT_GRAPH),
        help="live Mermaid graph of the bounded and custom search",
    )
    parser.add_argument("--skip-model-hash", action="store_true")
    parser.add_argument("--ingest-only", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    return parser.parse_args()


def candidate_catalog() -> list[Candidate]:
    candidates: list[Candidate] = []
    for rows in (1, 2, 4):
        for simdgroups in (1, 2, 4):
            if (rows, simdgroups) != (2, 2):
                candidates.append(
                    Candidate(
                        f"bandit_occ_r{rows}_s{simdgroups}",
                        rows,
                        simdgroups,
                        "occupancy",
                    )
                )
            candidates.append(
                Candidate(
                    f"bandit_vec_r{rows}_s{simdgroups}",
                    rows,
                    simdgroups,
                    "vector_unpack",
                )
            )
    candidates.append(
        Candidate(
            "custom_packed_scalar_r4_s1",
            4,
            1,
            "packed_scalar",
        )
    )
    candidates.append(
        Candidate(
            "custom_row_unroll_r4_s1",
            4,
            1,
            "row_unroll",
        )
    )
    candidates.extend(
        (
            Candidate("custom_q_load_cache_r4_s1", 4, 1, "q_load_cache"),
            Candidate("custom_direct_scales_r4_s1", 4, 1, "direct_scales"),
            Candidate(
                "custom_row_unroll_q_load_r4_s1",
                4,
                1,
                "row_unroll_q_load",
            ),
            Candidate(
                "custom_row_unroll_direct_scales_r4_s1",
                4,
                1,
                "row_unroll_direct_scales",
            ),
        )
    )
    return candidates


def infer_candidate(report: dict[str, Any]) -> Candidate:
    name = str(report["candidate_name"])
    if "contiguous_aligned" in name:
        patch = "contiguous_aligned"
        extra = 2.78
    elif "contiguous_repack" in name:
        patch = "contiguous_repack"
        extra = 2.78
    elif "repacked_scales" in name:
        patch = "repacked_scales"
        extra = 11.11
    elif "packed_scalar" in name:
        patch = "packed_scalar"
        extra = 0.0
    elif "row_unroll" in name:
        if "direct_scales" in name:
            patch = "row_unroll_direct_scales"
        elif "q_load" in name:
            patch = "row_unroll_q_load"
        else:
            patch = "row_unroll"
        extra = 0.0
    elif "direct_scales" in name:
        patch = "direct_scales"
        extra = 0.0
    elif "q_load_cache" in name:
        patch = "q_load_cache"
        extra = 0.0
    elif "vector" in name or "bandit_vec" in name:
        patch = "vector_unpack"
        extra = 0.0
    else:
        patch = "occupancy"
        extra = 0.0
    return Candidate(
        name,
        int(report["candidate_rows_per_simdgroup"]),
        int(report["candidate_simdgroups_per_threadgroup"]),
        patch,
        extra,
    )


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    database = sqlite3.connect(path)
    database.row_factory = sqlite3.Row
    database.execute("PRAGMA journal_mode=WAL")
    database.executescript(
        """
        CREATE TABLE IF NOT EXISTS candidates (
            fingerprint TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            spec_json TEXT NOT NULL,
            source TEXT NOT NULL,
            created_unix INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS trials (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fingerprint TEXT NOT NULL REFERENCES candidates(fingerprint),
            stage TEXT NOT NULL CHECK(stage IN ('smoke', 'confirm')),
            run_name TEXT NOT NULL,
            report_path TEXT UNIQUE,
            status TEXT NOT NULL CHECK(status IN ('running', 'completed', 'failed')),
            reward REAL,
            metrics_json TEXT,
            error TEXT,
            started_unix INTEGER NOT NULL,
            completed_unix INTEGER
        );
        CREATE INDEX IF NOT EXISTS trials_candidate_stage
            ON trials(fingerprint, stage, status);
        """
    )
    columns = {
        str(row["name"])
        for row in database.execute("PRAGMA table_info(trials)").fetchall()
    }
    if "controller_pid" not in columns:
        database.execute("ALTER TABLE trials ADD COLUMN controller_pid INTEGER")
        database.commit()
    return database


def process_is_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def recover_interrupted_trials(database: sqlite3.Connection) -> int:
    """Remove abandoned running rows so their exact candidate can be retried."""
    recovered = 0
    rows = database.execute(
        "SELECT id, controller_pid FROM trials WHERE status = 'running'"
    ).fetchall()
    for row in rows:
        pid = row["controller_pid"]
        if process_is_alive(int(pid) if pid is not None else None):
            continue
        database.execute("DELETE FROM trials WHERE id = ?", (row["id"],))
        recovered += 1
    database.commit()
    return recovered


def register_candidate(
    database: sqlite3.Connection,
    candidate: Candidate,
    source: str,
) -> None:
    database.execute(
        """
        INSERT INTO candidates(fingerprint, name, spec_json, source, created_unix)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(fingerprint) DO UPDATE SET
            name = excluded.name,
            spec_json = excluded.spec_json
        """,
        (
            candidate.fingerprint(),
            candidate.name,
            json.dumps(asdict(candidate), sort_keys=True),
            source,
            int(time.time()),
        ),
    )
    database.commit()


def candidate_from_row(row: sqlite3.Row) -> Candidate:
    return Candidate(**json.loads(row["spec_json"]))


def percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        raise ValueError("cannot compute a percentile of no values")
    index = max(0, min(len(sorted_values) - 1, math.ceil(fraction * len(sorted_values)) - 1))
    return sorted_values[index]


def bootstrap_median_lcb(
    values: list[float],
    seed: str,
    *,
    samples: int = 2000,
    quantile: float = 0.10,
) -> float:
    if not values:
        raise ValueError("cannot bootstrap no paired values")
    generator = random.Random(int(hashlib.sha256(seed.encode()).hexdigest()[:16], 16))
    medians = []
    for _ in range(samples):
        draw = [values[generator.randrange(len(values))] for _ in values]
        medians.append(statistics.median(draw))
    medians.sort()
    return percentile(medians, quantile)


def score_report(
    report: dict[str, Any],
    candidate: Candidate,
) -> tuple[float, dict[str, Any]]:
    exact = bool(report["verification"]["exact_match"])
    if not exact:
        return -1000.0, {"exact_match": False, "reason": "token mismatch"}

    speedups = [float(pair["candidate_speedup_percent"]) for pair in report["pairs"]]
    summary = report["summary"]
    overall = float(summary["paired_candidate_speedup_percent"]["median"])
    baseline_first = float(summary["baseline_first_speedup_percent"]["median"])
    candidate_first = float(summary["candidate_first_speedup_percent"]["median"])
    drift = max(
        abs(float(summary["baseline_drift_percent"])),
        abs(float(summary["candidate_drift_percent"])),
    )
    lcb = bootstrap_median_lcb(speedups, candidate.fingerprint())
    conservative = min(lcb, baseline_first, candidate_first)
    drift_penalty = 0.10 * drift
    memory_penalty = 0.02 * candidate.extra_weight_bytes_percent
    reward = conservative - drift_penalty - memory_penalty
    return reward, {
        "exact_match": True,
        "overall_median_speedup_percent": overall,
        "baseline_first_median_speedup_percent": baseline_first,
        "candidate_first_median_speedup_percent": candidate_first,
        "bootstrap_median_lcb_percent": lcb,
        "max_abs_drift_percent": drift,
        "drift_penalty": drift_penalty,
        "memory_penalty": memory_penalty,
        "reward": reward,
        "harness_eligible": bool(summary["eligible"]),
    }


def record_report(
    database: sqlite3.Connection,
    report_path: Path,
    *,
    source: str,
) -> None:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    candidate = infer_candidate(report)
    register_candidate(database, candidate, source)
    stage = "confirm" if int(report["measured_pairs"]) >= 10 else "smoke"
    reward, metrics = score_report(report, candidate)
    database.execute(
        """
        INSERT INTO trials(
            fingerprint, stage, run_name, report_path, status, reward,
            metrics_json, started_unix, completed_unix
        ) VALUES (?, ?, ?, ?, 'completed', ?, ?, ?, ?)
        ON CONFLICT(report_path) DO UPDATE SET
            status = 'completed', reward = excluded.reward,
            metrics_json = excluded.metrics_json,
            completed_unix = excluded.completed_unix
        """,
        (
            candidate.fingerprint(),
            stage,
            report_path.stem,
            str(report_path.resolve()),
            reward,
            json.dumps(metrics, sort_keys=True),
            int(report.get("generated_unix_seconds", time.time())),
            int(time.time()),
        ),
    )
    database.commit()


def ingest_reports(database: sqlite3.Connection, result_dir: Path) -> int:
    count = 0
    for report_path in sorted(result_dir.glob("paired-*.json")):
        try:
            record_report(database, report_path, source="imported")
            count += 1
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            print(f"skip {report_path.name}: {error}", file=sys.stderr)
    return count


def feature_vector(candidate: Candidate) -> list[float]:
    log_rows = math.log2(candidate.q4_rows_per_simdgroup)
    log_groups = math.log2(candidate.q4_simdgroups_per_threadgroup)
    one_hot = [1.0 if candidate.kernel_patch == patch else 0.0 for patch in PATCHES]
    return [
        1.0,
        log_rows,
        log_groups,
        log_rows * log_groups,
        candidate.extra_weight_bytes_percent / 10.0,
        *one_hot,
    ]


def solve(matrix: list[list[float]], vector: list[float]) -> list[float]:
    size = len(vector)
    augmented = [matrix[row][:] + [vector[row]] for row in range(size)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        if abs(divisor) < 1e-12:
            raise ValueError("singular bandit matrix")
        augmented[column] = [value / divisor for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            augmented[row] = [
                left - factor * right
                for left, right in zip(augmented[row], augmented[column])
            ]
    return [augmented[row][-1] for row in range(size)]


def inverse(matrix: list[list[float]]) -> list[list[float]]:
    size = len(matrix)
    columns = []
    for column in range(size):
        unit = [1.0 if row == column else 0.0 for row in range(size)]
        columns.append(solve(matrix, unit))
    return [[columns[column][row] for column in range(size)] for row in range(size)]


def dot(left: Iterable[float], right: Iterable[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def observations(database: sqlite3.Connection) -> list[tuple[Candidate, float]]:
    rows = database.execute(
        """
        SELECT c.spec_json, t.stage, t.reward, t.completed_unix
        FROM candidates c JOIN trials t USING(fingerprint)
        WHERE t.status = 'completed' AND t.reward IS NOT NULL
        ORDER BY c.fingerprint, CASE t.stage WHEN 'confirm' THEN 0 ELSE 1 END,
                 t.completed_unix DESC
        """
    ).fetchall()
    selected: dict[str, tuple[Candidate, float]] = {}
    for row in rows:
        candidate = Candidate(**json.loads(row["spec_json"]))
        selected.setdefault(candidate.fingerprint(), (candidate, float(row["reward"])))
    return list(selected.values())


def acquisition_scores(
    database: sqlite3.Connection,
    candidates: list[Candidate],
    exploration: float,
) -> list[tuple[float, float, float, Candidate]]:
    data = observations(database)
    dimension = len(feature_vector(candidates[0]))
    ridge = 1.0
    matrix = [[ridge if row == column else 0.0 for column in range(dimension)] for row in range(dimension)]
    target = [0.0] * dimension
    for candidate, reward in data:
        features = feature_vector(candidate)
        for row in range(dimension):
            target[row] += features[row] * reward
            for column in range(dimension):
                matrix[row][column] += features[row] * features[column]
    weights = solve(matrix, target)
    covariance = inverse(matrix)
    scores = []
    for candidate in candidates:
        features = feature_vector(candidate)
        mean = dot(features, weights)
        transformed = [dot(row, features) for row in covariance]
        uncertainty = math.sqrt(max(0.0, dot(features, transformed)))
        score = mean + exploration * uncertainty
        scores.append((score, mean, uncertainty, candidate))
    return sorted(scores, key=lambda item: (-item[0], item[3].fingerprint()))


def has_trial(
    database: sqlite3.Connection,
    fingerprint: str,
    stage: str,
) -> bool:
    row = database.execute(
        """
        SELECT 1 FROM trials
        WHERE fingerprint = ? AND stage = ?
        LIMIT 1
        """,
        (fingerprint, stage),
    ).fetchone()
    return row is not None


def runnable_candidates(
    database: sqlite3.Connection,
    candidates: list[Candidate],
    catalog: list[Candidate],
) -> list[Candidate]:
    by_name = {candidate.name: candidate for candidate in catalog}
    runnable = []
    for candidate in candidates:
        dependencies = CUSTOM_DEPENDENCIES.get(candidate.name, ())
        if all(
            dependency in by_name
            and (
                has_trial(database, by_name[dependency].fingerprint(), "smoke")
                or has_trial(database, by_name[dependency].fingerprint(), "confirm")
            )
            for dependency in dependencies
        ):
            runnable.append(candidate)
    return runnable


def run_trial(
    database: sqlite3.Connection,
    repo: Path,
    model: Path,
    candidate: Candidate,
    *,
    stage: str,
    warmups: int,
    pairs: int,
    args: argparse.Namespace,
) -> None:
    fingerprint = candidate.fingerprint()
    run_name = f"bandit-{stage}-{fingerprint[:8]}"
    spec_dir = repo / "artifacts/build/q4-k-gemv/optimizer-specs"
    spec_dir.mkdir(parents=True, exist_ok=True)
    spec_path = spec_dir / f"{fingerprint}.json"
    spec_path.write_text(json.dumps(candidate.variant_spec(), indent=2) + "\n", encoding="utf-8")
    result_dir = repo / "artifacts/benchmarks/q4-k-gemv"
    report_path = result_dir / f"paired-{run_name}-{candidate.name}.json"
    started = int(time.time())
    cursor = database.execute(
        """
        INSERT INTO trials(
            fingerprint, stage, run_name, report_path, status, started_unix,
            controller_pid
        ) VALUES (?, ?, ?, ?, 'running', ?, ?)
        """,
        (
            fingerprint,
            stage,
            run_name,
            str(report_path.resolve()),
            started,
            os.getpid(),
        ),
    )
    trial_id = cursor.lastrowid
    database.commit()

    command = [
        sys.executable,
        str(repo / "experiments/kernels/q4_k_gemv/autotune.py"),
        "--model",
        str(model),
        "--paired-candidate-spec",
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
        subprocess.run(command, cwd=repo, check=True)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        reward, metrics = score_report(report, candidate)
        database.execute(
            """
            UPDATE trials SET status = 'completed', reward = ?, metrics_json = ?,
                completed_unix = ? WHERE id = ?
            """,
            (reward, json.dumps(metrics, sort_keys=True), int(time.time()), trial_id),
        )
        database.commit()
        print(
            f"{candidate.name}: reward={reward:.3f}, "
            f"median={metrics['overall_median_speedup_percent']:.3f}%"
        )
    except (OSError, subprocess.CalledProcessError, KeyError, ValueError) as error:
        database.execute(
            """
            UPDATE trials SET status = 'failed', reward = -100.0, error = ?,
                completed_unix = ? WHERE id = ?
            """,
            (str(error), int(time.time()), trial_id),
        )
        database.commit()
        print(f"{candidate.name}: failed: {error}", file=sys.stderr)


def confirmation_candidates(
    database: sqlite3.Connection,
    catalog: list[Candidate],
    floor: float,
) -> list[Candidate]:
    candidates = []
    for candidate in catalog:
        if has_trial(database, candidate.fingerprint(), "confirm"):
            continue
        row = database.execute(
            """
            SELECT reward, metrics_json FROM trials
            WHERE fingerprint = ? AND stage = 'smoke' AND status = 'completed'
            ORDER BY completed_unix DESC LIMIT 1
            """,
            (candidate.fingerprint(),),
        ).fetchone()
        if row is None or float(row["reward"]) < floor:
            continue
        metrics = json.loads(row["metrics_json"])
        if metrics.get("exact_match"):
            candidates.append((float(row["reward"]), candidate))
    return [candidate for _, candidate in sorted(candidates, key=lambda item: -item[0])]


def print_leaderboard(database: sqlite3.Connection, limit: int = 10) -> None:
    rows = database.execute(
        """
        SELECT c.name, t.stage, t.reward, t.metrics_json
        FROM candidates c JOIN trials t USING(fingerprint)
        WHERE t.status = 'completed'
        ORDER BY t.reward DESC LIMIT ?
        """,
        (limit,),
    ).fetchall()
    print("\nleaderboard (conservative reward):")
    if not rows:
        print("  no completed trials")
        return
    for row in rows:
        metrics = json.loads(row["metrics_json"])
        median = metrics.get("overall_median_speedup_percent", float("nan"))
        print(
            f"  {row['reward']:8.3f}  {median:8.3f}%  "
            f"{row['stage']:7s}  {row['name']}"
        )


def promotion_candidates(
    database: sqlite3.Connection,
    max_drift_percent: float,
) -> list[str]:
    promoted = []
    for row in database.execute(
        """
        SELECT c.name, t.metrics_json FROM candidates c JOIN trials t USING(fingerprint)
        WHERE t.stage = 'confirm' AND t.status = 'completed'
        """
    ):
        metrics = json.loads(row["metrics_json"])
        if (
            metrics.get("harness_eligible")
            and metrics.get("max_abs_drift_percent", math.inf) <= max_drift_percent
            and metrics.get("bootstrap_median_lcb_percent", -math.inf)
            >= PROMOTION_SPEEDUP_PERCENT
        ):
            promoted.append(str(row["name"]))
    return sorted(set(promoted))


def generation_context(
    database: sqlite3.Connection,
    catalog: list[Candidate],
    model: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    trial_rows = database.execute(
        """
        SELECT c.name, c.spec_json, t.stage, t.status, t.reward, t.metrics_json,
               t.report_path, t.completed_unix
        FROM candidates c JOIN trials t USING(fingerprint)
        WHERE t.status IN ('completed', 'failed')
        ORDER BY t.reward DESC, t.completed_unix DESC
        """
    ).fetchall()
    trials = []
    for row in trial_rows:
        metrics = json.loads(row["metrics_json"]) if row["metrics_json"] else {}
        trials.append(
            {
                "candidate": row["name"],
                "spec": json.loads(row["spec_json"]),
                "stage": row["stage"],
                "status": row["status"],
                "reward": row["reward"],
                "metrics": metrics,
                "report_path": row["report_path"],
            }
        )

    pending = [
        candidate
        for candidate in catalog
        if not has_trial(database, candidate.fingerprint(), "smoke")
        and not has_trial(database, candidate.fingerprint(), "confirm")
    ]
    bounded_catalog = [
        candidate
        for candidate in catalog
        if candidate.kernel_patch in {"occupancy", "vector_unpack"}
    ]
    pending_bounded = [
        candidate
        for candidate in pending
        if candidate.kernel_patch in {"occupancy", "vector_unpack"}
    ]
    runnable = runnable_candidates(database, pending, catalog)
    ranked = acquisition_scores(database, runnable, args.exploration) if runnable else []
    next_actions = [
        {
            "candidate": candidate.name,
            "spec": candidate.canonical(),
            "ucb": score,
            "predicted_reward": mean,
            "uncertainty": uncertainty,
        }
        for score, mean, uncertainty, candidate in ranked
    ]
    confirmed = [
        trial
        for trial in trials
        if trial["stage"] == "confirm"
        and trial["status"] == "completed"
        and trial["metrics"].get("exact_match")
    ]
    best_confirmed = max(
        confirmed,
        key=lambda trial: float(trial["reward"]),
        default=None,
    )
    if best_confirmed is None:
        parent_name = "baseline"
        parent_rows = 2
        parent_simdgroups = 2
        best_evidence: dict[str, Any] = {
            "candidate": None,
            "promoted": False,
            "inference": "Finish the bounded search before selecting a custom-kernel parent.",
        }
    else:
        parent_name = str(best_confirmed["candidate"])
        parent_rows = int(best_confirmed["spec"]["q4_rows_per_simdgroup"])
        parent_simdgroups = int(
            best_confirmed["spec"]["q4_simdgroups_per_threadgroup"]
        )
        best_metrics = best_confirmed["metrics"]
        best_evidence = {
            "candidate": parent_name,
            "architecture": (
                f"{parent_rows} output rows per SIMD group; "
                f"{parent_simdgroups} SIMD group(s) per threadgroup"
            ),
            "median_speedup_percent": best_metrics.get(
                "overall_median_speedup_percent"
            ),
            "bootstrap_lcb_percent": best_metrics.get(
                "bootstrap_median_lcb_percent"
            ),
            "conservative_reward": best_confirmed["reward"],
            "promoted": parent_name
            in promotion_candidates(database, args.max_drift_percent),
            "inference": (
                "Use the best confirmed geometry as the custom-kernel parent, then "
                "reduce scalar Q4_K decode instructions without adding weight traffic."
            ),
        }
    tested_patches = {
        str(trial["spec"]["kernel_patch"])
        for trial in trials
        if trial["status"] == "completed"
    }
    failed_directions = [
        {
            "family": "float-vector dot unpack",
            "evidence": "bandit_vec_r4_s1 smoke median -0.034%; reward -3.461",
        },
        {
            "family": "expanded or contiguous weight metadata",
            "evidence": "measured approximately 7.8% to 8.3% slower",
        },
    ]
    rejected_design_constraints = [
        "No permanent expanded-scale sidecar.",
        "No contiguous weight repack on the decode path.",
        "No float4 dot rewrite matching the failed vector-unpack experiment.",
    ]
    if "packed_scalar" in tested_patches:
        failed_directions.append(
            {
                "family": "byte/nibble scalar conversion",
                "evidence": (
                    "custom_packed_scalar_r4_s1 smoke median -3.330%; "
                    "first three pairs were all at least 3.31% slower"
                ),
            }
        )
        rejected_design_constraints.append(
            "No explicit uchar2-to-float nibble conversion matching the failed packed-scalar experiment."
        )
        custom_name = f"q4_r{parent_rows}_s{parent_simdgroups}_forced_row_unroll"
        custom_goal = (
            "Preserve the baseline packed-word arithmetic exactly and force full "
            "unrolling of the four-row inner loop to remove loop control and expose scheduling."
        )
        ordered_mutations = [
            "Apply clang full-unroll only to the templated output-row loop; preserve every mask, scale, and accumulation expression.",
            "If unrolling is neutral, replace the sc16 byte alias with direct named scale/min extraction while preserving operation order.",
            "Software-pipeline one quantization block ahead only after a counter-profile confirms register headroom.",
        ]
    else:
        custom_name = f"q4_r{parent_rows}_s{parent_simdgroups}_packed_scalar_pipeline"
        custom_goal = (
            "Retain scalar accumulation precision and the native 144-byte Q4_K layout, "
            "while reducing mask, conversion, and loop-control instructions in the inner block."
        )
        ordered_mutations = [
            "Replace repeated ushort mask expressions with byte-oriented packed loads and explicit scalar FMAs; do not materialize float4 dot operands.",
            "Unroll the two Q4_K half-blocks into a schedule that interleaves packed loads, scale extraction, and accumulation to expose instruction-level parallelism.",
            "Software-pipeline one quantization block ahead only if a counter-profile confirms no register spill or occupancy loss.",
            "Try compiler-visible constexpr helpers for scale extraction, checking generated instruction count after each isolated mutation.",
        ]
    return {
        "schema_version": 1,
        "generated_unix_seconds": int(time.time()),
        "objective": (
            "Minimize Q4_K batch-one decode milliseconds per token while preserving "
            "exact output and stable AB/BA performance."
        ),
        "scope": {
            "model": str(model),
            "hardware": "Apple Metal GPU; current evidence captured on M4",
            "prompt_tokens": args.prompt_tokens,
            "decode_tokens": args.decode_tokens,
            "catalog_candidates": len(catalog),
            "bounded_catalog_candidates": len(bounded_catalog),
            "custom_catalog_candidates": len(catalog) - len(bounded_catalog),
            "remaining_catalog_candidates": len(pending),
            "runnable_catalog_candidates": len(runnable),
            "blocked_catalog_candidates": len(pending) - len(runnable),
            "remaining_bounded_candidates": len(pending_bounded),
            "bounded_search_complete": not pending_bounded,
            "campaign_complete": not pending,
        },
        "bottleneck_evidence": {
            "q4_k_share_of_shader_cost_percent": 69.38,
            "instruction_throughput_limiter_percent": 88.07,
            "mmu_limiter_percent": 15.57,
            "last_level_cache_limiter_percent": 22.95,
            "registers": 152,
            "register_spills": 0,
            "interpretation": (
                "Prioritize fewer unpack, mask, conversion, and address instructions; "
                "avoid extra weight representations or staging traffic."
            ),
        },
        "best_confirmed_evidence": best_evidence,
        "failed_directions": failed_directions,
        "recommended_custom_architecture": {
            "name": custom_name,
            "parent": parent_name,
            "geometry": {
                "rows_per_simdgroup": parent_rows,
                "simdgroups_per_threadgroup": parent_simdgroups,
            },
            "goal": custom_goal,
            "ordered_mutations": ordered_mutations,
            "rejected_design_constraints": rejected_design_constraints,
        },
        "generation_contract": {
            "api_required": False,
            "rag_required": False,
            "allowed_edit_surface": [
                "experiments/kernels/q4_k_gemv/autotune.py candidate patch logic",
                "experiments/kernels/q4_k_gemv/test_autotune.py",
            ],
            "immutable_evaluator": [
                "experiments/kernels/q4_k_gemv/compare-kernel.rs",
                "experiments/kernels/q4_k_gemv/optimize.py reward and promotion logic",
            ],
            "requirements": [
                "One isolated mutation per candidate.",
                "Exact generated-token match before performance reward.",
                "Paired AB/BA smoke followed by ten-pair confirmation.",
                "Do not promote automatically; emit a reviewed patch and evidence bundle.",
            ],
        },
        "next_bounded_actions": next_actions,
        "trial_history": trials,
        "promotion_candidates": promotion_candidates(database, args.max_drift_percent),
    }


def write_generation_context(
    database: sqlite3.Connection,
    catalog: list[Candidate],
    model: Path,
    args: argparse.Namespace,
    repo: Path,
) -> Path:
    output = args.context_output
    if not output.is_absolute():
        output = repo / output
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = generation_context(database, catalog, model, args)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output


def write_search_graph(
    database: sqlite3.Connection,
    catalog: list[Candidate],
    args: argparse.Namespace,
    repo: Path,
) -> Path:
    output = args.graph_output
    if not output.is_absolute():
        output = repo / output
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    promoted = set(promotion_candidates(database, args.max_drift_percent))
    graph_names = ["bandit_occ_r4_s1"] + [
        candidate.name for candidate in catalog if candidate.kernel_patch not in {"occupancy", "vector_unpack"}
    ]
    by_name = {candidate.name: candidate for candidate in catalog}
    lines = [
        "# Q4_K kernel search graph",
        "",
        "Generated from `optimizer.sqlite3`; rewards are conservative percentage points.",
        "",
        "```mermaid",
        "flowchart TD",
    ]
    node_ids: dict[str, str] = {}
    for index, name in enumerate(graph_names):
        candidate = by_name[name]
        node_id = f"n{index}"
        node_ids[name] = node_id
        row = database.execute(
            """
            SELECT stage, status, reward, metrics_json FROM trials
            WHERE fingerprint = ?
            ORDER BY CASE stage WHEN 'confirm' THEN 0 ELSE 1 END,
                     completed_unix DESC
            LIMIT 1
            """,
            (candidate.fingerprint(),),
        ).fetchone()
        style = "pending"
        detail = "pending"
        if row is not None:
            status = str(row["status"])
            if status == "running":
                style = "running"
                detail = "running"
            elif status == "failed":
                style = "rejected"
                detail = "compile/runtime failure"
            else:
                metrics = json.loads(row["metrics_json"]) if row["metrics_json"] else {}
                reward = float(row["reward"])
                median = metrics.get("overall_median_speedup_percent")
                median_text = f", median {float(median):+.2f}%" if median is not None else ""
                detail = f"{row['stage']} reward {reward:+.2f}{median_text}"
                if name in promoted:
                    style = "promoted"
                elif row["stage"] == "confirm" and reward >= 0:
                    style = "confirmed"
                elif row["stage"] == "smoke" and reward >= 0:
                    style = "survivor"
                else:
                    style = "rejected"
        else:
            dependencies = CUSTOM_DEPENDENCIES.get(name, ())
            incomplete = [
                dependency
                for dependency in dependencies
                if not (
                    has_trial(database, by_name[dependency].fingerprint(), "smoke")
                    or has_trial(database, by_name[dependency].fingerprint(), "confirm")
                )
            ]
            if incomplete:
                style = "blocked"
                detail = "awaiting " + ", ".join(incomplete)
        label = name.replace("_", "_") + f"<br/>{detail}"
        lines.append(f'  {node_id}["{label}"]:::{style}')

    base = node_ids["bandit_occ_r4_s1"]
    root_custom = [
        name
        for name in graph_names[1:]
        if name not in CUSTOM_DEPENDENCIES
    ]
    for name in root_custom:
        lines.append(f"  {base} --> {node_ids[name]}")
    for child, parents in CUSTOM_DEPENDENCIES.items():
        for parent in parents:
            lines.append(f"  {node_ids[parent]} --> {node_ids[child]}")
    lines.extend(
        [
            "  classDef pending fill:#eeeeee,stroke:#777,color:#222",
            "  classDef blocked fill:#e6e6fa,stroke:#6a5acd,color:#222",
            "  classDef running fill:#fff2b2,stroke:#a67c00,color:#222",
            "  classDef survivor fill:#d8f3dc,stroke:#2d6a4f,color:#222",
            "  classDef confirmed fill:#bde0fe,stroke:#1d4e89,color:#222",
            "  classDef promoted fill:#80ed99,stroke:#006400,color:#111",
            "  classDef rejected fill:#ffd6d6,stroke:#a4161a,color:#222",
            "```",
            "",
        ]
    )
    output.write_text("\n".join(lines), encoding="utf-8")
    return output


def main() -> int:
    args = parse_args()
    repo = Path(__file__).resolve().parents[3]
    model = args.model if args.model.is_absolute() else repo / args.model
    model = model.resolve()
    if not model.is_file():
        raise FileNotFoundError(model)
    if args.max_smoke_trials < 0 or args.confirm_top < 0:
        raise ValueError("trial budgets cannot be negative")
    if args.smoke_pairs < 4 or args.smoke_pairs % 2 != 0:
        raise ValueError("smoke pairs must be even and at least four")
    if args.confirm_pairs < 4 or args.confirm_pairs % 2 != 0:
        raise ValueError("confirmation pairs must be even and at least four")

    db_path = args.db if args.db.is_absolute() else repo / args.db
    database = connect(db_path.resolve())
    result_dir = repo / "artifacts/benchmarks/q4-k-gemv"
    catalog = candidate_catalog()
    for candidate in catalog:
        register_candidate(database, candidate, "catalog")
    ingested = ingest_reports(database, result_dir)
    recovered = recover_interrupted_trials(database)
    print(f"database: {db_path.resolve()}")
    print(f"catalog: {len(catalog)} candidates; ingested {ingested} paired reports")
    if recovered:
        print(f"recovered {recovered} interrupted trial(s); their candidates are retryable")
    print_leaderboard(database)
    if args.ingest_only:
        context_path = write_generation_context(database, catalog, model, args, repo)
        graph_path = write_search_graph(database, catalog, args, repo)
        print(f"generation context: {context_path}")
        print(f"search graph: {graph_path}")
        return 0

    pending = [
        candidate
        for candidate in catalog
        if not has_trial(database, candidate.fingerprint(), "smoke")
        and not has_trial(database, candidate.fingerprint(), "confirm")
    ]
    runnable = runnable_candidates(database, pending, catalog)
    ranked = acquisition_scores(database, runnable, args.exploration) if runnable else []
    print("\nnext smoke candidates:")
    for score, mean, uncertainty, candidate in ranked[:10]:
        print(
            f"  ucb={score:7.3f} mean={mean:7.3f} uncertainty={uncertainty:5.3f}  "
            f"{candidate.name}"
        )
    if args.plan_only:
        context_path = write_generation_context(database, catalog, model, args, repo)
        graph_path = write_search_graph(database, catalog, args, repo)
        print(f"generation context: {context_path}")
        print(f"search graph: {graph_path}")
        return 0

    smoke_budget = len(pending) if args.until_exhausted else args.max_smoke_trials
    for _ in range(smoke_budget):
        pending = [
            candidate
            for candidate in catalog
            if not has_trial(database, candidate.fingerprint(), "smoke")
            and not has_trial(database, candidate.fingerprint(), "confirm")
        ]
        runnable = runnable_candidates(database, pending, catalog)
        if not runnable:
            break
        # Refit after every completed episode so each reward changes the next
        # action instead of committing an entire batch from a stale posterior.
        candidate = acquisition_scores(
            database,
            runnable,
            args.exploration,
        )[0][3]
        run_trial(
            database,
            repo,
            model,
            candidate,
            stage="smoke",
            warmups=args.smoke_warmups,
            pairs=args.smoke_pairs,
            args=args,
        )
        write_generation_context(database, catalog, model, args, repo)
        write_search_graph(database, catalog, args, repo)

    confirms = confirmation_candidates(database, catalog, args.confirmation_floor)
    confirm_budget = len(confirms) if args.confirm_all_positive else args.confirm_top
    for candidate in confirms[:confirm_budget]:
        run_trial(
            database,
            repo,
            model,
            candidate,
            stage="confirm",
            warmups=args.confirm_warmups,
            pairs=args.confirm_pairs,
            args=args,
        )
        write_generation_context(database, catalog, model, args, repo)
        write_search_graph(database, catalog, args, repo)

    print_leaderboard(database)
    promoted = promotion_candidates(database, args.max_drift_percent)
    if promoted:
        print("promotion candidates: " + ", ".join(promoted))
    else:
        print("no candidate cleared the conservative promotion gate")
    context_path = write_generation_context(database, catalog, model, args, repo)
    graph_path = write_search_graph(database, catalog, args, repo)
    print(f"generation context: {context_path}")
    print(f"search graph: {graph_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, sqlite3.Error) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1)
