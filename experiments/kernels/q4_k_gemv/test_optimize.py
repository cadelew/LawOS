import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from optimize import (
    Candidate,
    acquisition_scores,
    bootstrap_median_lcb,
    candidate_catalog,
    connect,
    generation_context,
    recover_interrupted_trials,
    register_candidate,
    runnable_candidates,
    score_report,
    write_search_graph,
)


def report(*, exact: bool = True) -> dict:
    speedups = [4.0, 5.0, 6.0, 5.0]
    return {
        "verification": {"exact_match": exact},
        "pairs": [
            {"candidate_speedup_percent": speedup} for speedup in speedups
        ],
        "summary": {
            "paired_candidate_speedup_percent": {"median": 5.0},
            "baseline_first_speedup_percent": {"median": 5.0},
            "candidate_first_speedup_percent": {"median": 5.0},
            "baseline_drift_percent": 1.0,
            "candidate_drift_percent": -0.5,
            "eligible": True,
        },
    }


class OptimizerTests(unittest.TestCase):
    def test_fingerprint_ignores_display_name(self) -> None:
        first = Candidate("first", 4, 1, "occupancy")
        second = Candidate("second", 4, 1, "occupancy")
        self.assertEqual(first.fingerprint(), second.fingerprint())

    def test_catalog_is_bounded_to_audited_templates(self) -> None:
        catalog = candidate_catalog()
        self.assertEqual(len(catalog), 23)
        self.assertEqual(
            {candidate.kernel_patch for candidate in catalog},
            {
                "occupancy",
                "vector_unpack",
                "packed_scalar",
                "row_unroll",
                "q_load_cache",
                "direct_scales",
                "row_unroll_q_load",
                "row_unroll_direct_scales",
            },
        )
        self.assertNotIn(
            (2, 2, "occupancy"),
            {
                (
                    candidate.q4_rows_per_simdgroup,
                    candidate.q4_simdgroups_per_threadgroup,
                    candidate.kernel_patch,
                )
                for candidate in catalog
            },
        )

    def test_reward_is_deterministic_and_correctness_gated(self) -> None:
        candidate = Candidate("candidate", 2, 2, "vector_unpack")
        first, metrics = score_report(report(), candidate)
        second, _ = score_report(report(), candidate)
        self.assertEqual(first, second)
        self.assertGreater(first, 3.0)
        self.assertEqual(metrics["max_abs_drift_percent"], 1.0)
        rejected, rejected_metrics = score_report(
            report(exact=False),
            candidate,
        )
        self.assertEqual(rejected, -1000.0)
        self.assertFalse(rejected_metrics["exact_match"])

    def test_bootstrap_lower_bound_is_conservative(self) -> None:
        values = [-2.0, 1.0, 4.0, 8.0]
        lower = bootstrap_median_lcb(values, "fixed-seed")
        self.assertLessEqual(lower, 2.5)
        self.assertEqual(lower, bootstrap_median_lcb(values, "fixed-seed"))

    def test_acquisition_returns_every_candidate_once(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            database = connect(Path(temporary) / "optimizer.sqlite3")
            catalog = candidate_catalog()[:4]
            for candidate in catalog:
                register_candidate(database, candidate, "test")
            scores = acquisition_scores(database, catalog, exploration=2.5)
            self.assertEqual(len(scores), len(catalog))
            self.assertEqual(
                {item[3].fingerprint() for item in scores},
                {candidate.fingerprint() for candidate in catalog},
            )
            for score, mean, uncertainty, _ in scores:
                self.assertGreater(score, 0.0)
                self.assertEqual(mean, 0.0)
                self.assertGreater(uncertainty, 0.0)

    def test_recovery_retries_dead_controller_but_preserves_live_one(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            database = connect(Path(temporary) / "optimizer.sqlite3")
            candidate = Candidate("candidate", 4, 1, "occupancy")
            register_candidate(database, candidate, "test")
            for run_name, pid in (("dead", 999_999_999), ("live", os.getpid())):
                database.execute(
                    """
                    INSERT INTO trials(
                        fingerprint, stage, run_name, report_path, status,
                        started_unix, controller_pid
                    ) VALUES (?, 'smoke', ?, ?, 'running', 1, ?)
                    """,
                    (
                        candidate.fingerprint(),
                        run_name,
                        str(Path(temporary) / f"{run_name}.json"),
                        pid,
                    ),
                )
            database.commit()
            self.assertEqual(recover_interrupted_trials(database), 1)
            remaining = database.execute(
                "SELECT run_name FROM trials WHERE status = 'running'"
            ).fetchall()
            self.assertEqual([row["run_name"] for row in remaining], ["live"])

    def test_generation_context_is_a_no_api_no_rag_handoff(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            database = connect(Path(temporary) / "optimizer.sqlite3")
            catalog = candidate_catalog()[:2]
            for candidate in catalog:
                register_candidate(database, candidate, "test")
            args = SimpleNamespace(
                exploration=2.5,
                prompt_tokens=64,
                decode_tokens=16,
                max_drift_percent=5.0,
            )
            context = generation_context(
                database,
                catalog,
                Path("model.gguf"),
                args,
            )
            self.assertFalse(context["generation_contract"]["api_required"])
            self.assertFalse(context["generation_contract"]["rag_required"])
            self.assertEqual(context["scope"]["remaining_catalog_candidates"], 2)
            self.assertEqual(context["scope"]["bounded_catalog_candidates"], 2)
            self.assertFalse(context["scope"]["bounded_search_complete"])
            self.assertEqual(
                context["recommended_custom_architecture"]["parent"],
                "baseline",
            )

    def test_custom_graph_waits_for_component_trials(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            database = connect(Path(temporary) / "optimizer.sqlite3")
            catalog = candidate_catalog()
            for candidate in catalog:
                register_candidate(database, candidate, "test")
            by_name = {candidate.name: candidate for candidate in catalog}
            child = by_name["custom_row_unroll_q_load_r4_s1"]
            roots = [
                by_name["custom_row_unroll_r4_s1"],
                by_name["custom_q_load_cache_r4_s1"],
            ]
            self.assertEqual(
                runnable_candidates(database, roots + [child], catalog),
                roots,
            )
            for index, parent in enumerate(roots):
                database.execute(
                    """
                    INSERT INTO trials(
                        fingerprint, stage, run_name, report_path, status,
                        reward, started_unix, completed_unix
                    ) VALUES (?, 'smoke', ?, ?, 'failed', -100, 1, 2)
                    """,
                    (
                        parent.fingerprint(),
                        f"parent-{index}",
                        str(Path(temporary) / f"parent-{index}.json"),
                    ),
                )
            database.commit()
            self.assertIn(child, runnable_candidates(database, [child], catalog))

    def test_search_graph_writes_mermaid_status_document(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            database = connect(Path(temporary) / "optimizer.sqlite3")
            catalog = candidate_catalog()
            for candidate in catalog:
                register_candidate(database, candidate, "test")
            output = Path(temporary) / "graph.md"
            args = SimpleNamespace(
                graph_output=output,
                max_drift_percent=5.0,
            )
            written = write_search_graph(
                database,
                catalog,
                args,
                Path(temporary),
            )
            graph = written.read_text(encoding="utf-8")
            self.assertIn("```mermaid", graph)
            self.assertIn("custom_row_unroll_q_load_r4_s1", graph)
            self.assertIn("classDef blocked", graph)
            self.assertIn("classDef promoted", graph)


if __name__ == "__main__":
    unittest.main()
