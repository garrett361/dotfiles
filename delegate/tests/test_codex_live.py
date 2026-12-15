"""The Codex worker role against the real codex app-server, with the cheapest model."""

import asyncio
import os
import shutil
from pathlib import Path

import pytest
from test_codex_replay import SCENARIOS, ended, messages, run, spec

from delegate.harnesses.codex import CodexWorker, codex_home

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        shutil.which("codex") is None or not (codex_home() / "auth.json").exists(),
        reason="codex is not installed or not logged in",
    ),
]


def test_a_real_codex_worker_steers_a_turn_and_reports_its_usage(tmp_path: Path) -> None:
    env = {key: os.environ[key] for key in ("PATH", "HOME", "LANG") if key in os.environ}
    scenario = SCENARIOS["steer"]
    outcome = asyncio.run(run(CodexWorker(), scenario, spec(scenario, tmp_path, env)))
    turn = ended(outcome)
    assert turn.outcome == "completed"
    assert messages(outcome)[-1] == "STEERED"
    assert turn.usage is not None
    assert turn.usage.input_tokens >= turn.usage.cache_read_tokens
    assert turn.usage.output_tokens > 0
