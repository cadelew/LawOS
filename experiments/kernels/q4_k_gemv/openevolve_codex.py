#!/usr/bin/env python3
"""Codex CLI and offline-fixture LLM providers for OpenEvolve."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from openevolve.llm.base import LLMInterface


GENERATOR_PREAMBLE = """You are a stateless code-mutation backend for OpenEvolve.
Use only the source and evidence contained in this prompt. Do not inspect the
filesystem, run commands, edit files, or use network tools. Return only the
SEARCH/REPLACE blocks requested by OpenEvolve. Preserve all text outside the
declared EVOLVE-BLOCK and make one substantive, reviewable mutation.
"""


class CodexCLILLM(LLMInterface):
    """Generate OpenEvolve mutations through an authenticated ``codex exec``."""

    def __init__(self, model_cfg: Any = None):
        self.model = getattr(model_cfg, "name", None)
        self.timeout = int(getattr(model_cfg, "timeout", None) or 900)
        self.retries = int(getattr(model_cfg, "retries", None) or 2)
        self.retry_delay = float(getattr(model_cfg, "retry_delay", None) or 5)
        binary = os.environ.get("LAWOS_CODEX_BIN", "codex")
        resolved = shutil.which(binary)
        if resolved is None:
            raise RuntimeError(f"Codex CLI not found: {binary}")
        self.binary = resolved

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        return await self.generate_with_context(
            str(kwargs.pop("system_message", "") or ""),
            [{"role": "user", "content": prompt}],
            **kwargs,
        )

    async def generate_with_context(
        self,
        system_message: str,
        messages: list[dict[str, str]],
        **kwargs: Any,
    ) -> str:
        prompt = self._render_prompt(system_message, messages)
        timeout = int(kwargs.get("timeout", self.timeout))
        retries = int(kwargs.get("retries", self.retries))
        retry_delay = float(kwargs.get("retry_delay", self.retry_delay))
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            try:
                return await asyncio.to_thread(self._run_cli, prompt, timeout)
            except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                last_error = error
                if attempt == retries:
                    raise
                await asyncio.sleep(retry_delay)
        raise RuntimeError(f"Codex generation failed: {last_error}")

    @staticmethod
    def _render_prompt(system_message: str, messages: list[dict[str, str]]) -> str:
        sections = [GENERATOR_PREAMBLE.rstrip()]
        if system_message:
            sections.extend(("## OpenEvolve system instructions", system_message.strip()))
        sections.append("## Evolution request")
        for message in messages:
            role = str(message.get("role", "user")).upper()
            content = str(message.get("content", "")).strip()
            if content:
                sections.append(f"{role}:\n{content}")
        return "\n\n".join(sections).rstrip() + "\n"

    def _command(self, workdir: Path) -> list[str]:
        command = [
            self.binary,
            "exec",
            "--ephemeral",
            "--sandbox",
            "read-only",
            "--ignore-user-config",
            "--ignore-rules",
            "--cd",
            str(workdir),
            "--skip-git-repo-check",
        ]
        if self.model and self.model != "default":
            command.extend(("--model", str(self.model)))
        command.append("-")
        return command

    def _run_cli(self, prompt: str, timeout: int) -> str:
        # An empty working directory prevents accidental repository discovery.
        with tempfile.TemporaryDirectory(prefix="lawos-openevolve-codex-") as temporary:
            workdir = Path(temporary)
            environment = dict(os.environ)
            # Do not let an unrelated shell API key silently switch billing modes.
            environment.pop("OPENAI_API_KEY", None)
            environment.pop("CODEX_API_KEY", None)
            completed = subprocess.run(
                self._command(workdir),
                input=prompt,
                text=True,
                capture_output=True,
                timeout=timeout,
                check=False,
                env=environment,
            )
        if completed.returncode != 0:
            detail = completed.stderr.strip()[-2000:]
            raise RuntimeError(
                f"Codex CLI exited {completed.returncode}: {detail or 'no stderr'}"
            )
        output = completed.stdout.strip()
        if not output:
            raise RuntimeError("Codex CLI returned an empty mutation")
        return output


class FixtureLLM(LLMInterface):
    """Deterministic offline provider used to test OpenEvolve orchestration."""

    def __init__(self) -> None:
        # OpenEvolve's ensemble logger reads this from the instance dictionary.
        self.model = "offline-fixture"

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        return self._response()

    async def generate_with_context(
        self,
        system_message: str,
        messages: list[dict[str, str]],
        **kwargs: Any,
    ) -> str:
        return self._response()

    @staticmethod
    def _response() -> str:
        return """<<<<<<< SEARCH
        for (short row = 0; row < nr0; row++) {
=======
        FOR_UNROLL (short row = 0; row < nr0; row++) {
>>>>>>> REPLACE"""


def init_codex_cli_client(model_cfg: Any) -> CodexCLILLM:
    """OpenEvolve-compatible factory for the Codex CLI provider."""
    return CodexCLILLM(model_cfg)


def init_fixture_client(model_cfg: Any) -> FixtureLLM:
    """OpenEvolve-compatible factory for the offline test provider."""
    return FixtureLLM()
