import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from evolve import (
    codex_command,
    connect,
    fingerprint_impl,
    novelty_score,
    normalized_impl,
    plateau_count,
    recover,
    select_parents,
    source_distance,
    write_lineage,
)


class EvolutionTests(unittest.TestCase):
    def insert_individual(
        self,
        database,
        root: Path,
        name: str,
        source: str,
        reward: float,
        novelty: float,
        completed: int,
    ) -> str:
        fingerprint = fingerprint_impl(source)
        path = root / f"{fingerprint}.metal"
        path.write_text(source, encoding="utf-8")
        database.execute(
            """
            INSERT INTO individuals(
                fingerprint, name, generation, mutation_family, hypothesis,
                expected_effect, impl_path, impl_sha256, novelty, status,
                created_unix
            ) VALUES (?, ?, 1, 'test', 'test', 'test', ?, ?, ?, 'survivor', ?)
            """,
            (
                fingerprint,
                name,
                str(path),
                "digest",
                novelty,
                completed,
            ),
        )
        database.execute(
            """
            INSERT INTO evaluations(
                fingerprint, stage, status, run_name, report_path, reward,
                metrics_json, started_unix, completed_unix
            ) VALUES (?, 'smoke', 'completed', ?, ?, ?, ?, ?, ?)
            """,
            (
                fingerprint,
                name,
                str(root / f"{name}.json"),
                reward,
                json.dumps({"exact_match": True}),
                completed,
                completed,
            ),
        )
        database.commit()
        return fingerprint

    def test_semantic_fingerprint_ignores_comments_and_whitespace(self) -> None:
        first = "float x = 1; // explanation\n x += 2;"
        second = "float   x=1;\nx+=2;"
        self.assertEqual(normalized_impl(first), normalized_impl(second))
        self.assertEqual(fingerprint_impl(first), fingerprint_impl(second))

    def test_novelty_and_distance_reward_structural_difference(self) -> None:
        parent = "float x = a + b; float y = x * c;"
        near = "float x=a+b; float y=x*c;"
        far = "ushort packed = q[i]; acc += value & 15;"
        self.assertEqual(source_distance(parent, near), 0.0)
        self.assertGreater(source_distance(parent, far), 0.5)
        self.assertEqual(novelty_score(parent, [near]), 0.0)

    def test_parent_selection_uses_fitness_and_diversity(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            database = connect(root / "evolution.sqlite3")
            best = self.insert_individual(
                database, root, "best", "float x = a + b;", 3.0, 0.1, 1
            )
            diverse = self.insert_individual(
                database, root, "diverse", "ushort y = q[i] & 15;", 2.0, 0.5, 2
            )
            primary, secondary = select_parents(
                database,
                population_size=2,
                child_index=0,
                generator=random.Random(1),
            )
            self.assertEqual(primary.fingerprint, best)
            self.assertEqual(secondary.fingerprint, diverse)

    def test_plateau_counts_episodes_since_material_improvement(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            database = connect(root / "evolution.sqlite3")
            self.insert_individual(database, root, "one", "a", 1.0, 0.0, 1)
            self.insert_individual(database, root, "two", "b", 1.1, 0.0, 2)
            self.insert_individual(database, root, "three", "c", 1.4, 0.0, 3)
            self.insert_individual(database, root, "four", "d", 1.45, 0.0, 4)
            self.assertEqual(plateau_count(database, 0.25), 1)

    def test_recovery_deletes_only_dead_running_records(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            database = connect(Path(temporary) / "evolution.sqlite3")
            for child, pid in ((0, 999_999_999), (1, os.getpid())):
                database.execute(
                    """
                    INSERT INTO attempts(
                        generation, child_index, status, controller_pid, started_unix
                    ) VALUES (1, ?, 'running', ?, 1)
                    """,
                    (child, pid),
                )
            database.commit()
            self.assertEqual(recover(database), 1)
            rows = database.execute("SELECT child_index FROM attempts").fetchall()
            self.assertEqual([row["child_index"] for row in rows], [1])

    def test_codex_generator_is_read_only_and_structured(self) -> None:
        args = SimpleNamespace(codex_model=None, oss=False, local_provider=None)
        command = codex_command(
            Path("/repo"),
            Path("/repo/schema.json"),
            Path("/repo/output.json"),
            Path(__file__),
            args,
        )
        self.assertIn("read-only", command)
        self.assertIn("--output-schema", command)
        self.assertIn("--ephemeral", command)
        self.assertNotIn("workspace-write", command)

    def test_lineage_graph_contains_parent_edge(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            database = connect(root / "evolution.sqlite3")
            parent = self.insert_individual(database, root, "parent", "a", 1.0, 0, 1)
            child = self.insert_individual(database, root, "child", "b", 2.0, 1, 2)
            database.execute(
                "UPDATE individuals SET parent_a = ? WHERE fingerprint = ?",
                (parent, child),
            )
            database.commit()
            output = root / "lineage.md"
            write_lineage(database, output)
            graph = output.read_text(encoding="utf-8")
            self.assertIn("```mermaid", graph)
            self.assertIn(" --> ", graph)


if __name__ == "__main__":
    unittest.main()
