import asyncio
import os
import pickle
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from evolve import extract_seed_impl
from openevolve_codex import (
    CodexCLILLM,
    FixtureLLM,
    init_codex_cli_client,
)
from openevolve_evaluator import _result_root, _source, evaluate_stage1
from run_openevolve import configure_provider


class OpenEvolveCodexTests(unittest.TestCase):
    def model_config(self, **overrides):
        return SimpleNamespace(
            name=overrides.get("name", "default"),
            timeout=overrides.get("timeout", 10),
            retries=overrides.get("retries", 0),
            retry_delay=overrides.get("retry_delay", 0),
        )

    @patch("openevolve_codex.shutil.which", return_value="/usr/local/bin/codex")
    @patch("openevolve_codex.subprocess.run")
    def test_codex_provider_is_ephemeral_read_only_and_uses_stdin(self, run, _which):
        run.return_value = MagicMock(returncode=0, stdout="mutation", stderr="")
        client = CodexCLILLM(self.model_config())
        with patch.dict(os.environ, {"OPENAI_API_KEY": "not-forwarded"}):
            result = asyncio.run(client.generate("request"))
        self.assertEqual(result, "mutation")
        command = run.call_args.args[0]
        self.assertIn("--ephemeral", command)
        self.assertIn("read-only", command)
        self.assertIn("--ignore-user-config", command)
        self.assertEqual(command[-1], "-")
        self.assertIn("request", run.call_args.kwargs["input"])
        self.assertNotIn("OPENAI_API_KEY", run.call_args.kwargs["env"])
        self.assertFalse(run.call_args.kwargs["shell"] if "shell" in run.call_args.kwargs else False)

    @patch("openevolve_codex.shutil.which", return_value="/usr/local/bin/codex")
    @patch("openevolve_codex.subprocess.run")
    def test_codex_provider_rejects_nonzero_exit(self, run, _which):
        run.return_value = MagicMock(returncode=1, stdout="", stderr="quota reached")
        client = CodexCLILLM(self.model_config())
        with self.assertRaises(RuntimeError):
            asyncio.run(client.generate("request"))

    def test_factory_is_process_serializable(self):
        restored = pickle.loads(pickle.dumps(init_codex_cli_client))
        self.assertIs(restored, init_codex_cli_client)

    def test_fixture_returns_valid_search_replace_block(self):
        response = asyncio.run(FixtureLLM().generate("ignored"))
        self.assertIn("<<<<<<< SEARCH", response)
        self.assertIn("FOR_UNROLL", response)

    def test_static_evaluator_accepts_seed_with_evolve_markers(self):
        repo = Path(__file__).resolve().parents[3]
        source = extract_seed_impl(repo)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "seed.metal"
            path.write_text(
                "# EVOLVE-BLOCK-START\n" + source + "# EVOLVE-BLOCK-END\n",
                encoding="utf-8",
            )
            result = evaluate_stage1(str(path))
            self.assertEqual(result.metrics["static_passed"], 1.0)
            self.assertNotIn("EVOLVE-BLOCK", _source(path))

    def test_evaluator_cache_root_can_be_isolated_per_campaign(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.dict(os.environ, {"LAWOS_Q4_RESULT_ROOT": temporary}):
                self.assertEqual(_result_root(), Path(temporary).resolve())


if __name__ == "__main__":
    unittest.main()
