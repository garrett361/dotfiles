"""The Codex worker role against the real codex app-server, with the cheapest model."""

import asyncio
import os
import shutil
from pathlib import Path

import pytest
from support import until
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


def test_schema_acceptance_and_terminal_cleanup(tmp_path: Path) -> None:
    import contextlib

    import psutil

    from delegate.types import TurnEnded

    async def check() -> None:
        home = tmp_path / "home"
        home.mkdir()
        for name in ("auth.json", "config.toml"):
            source = codex_home() / name
            if source.exists():
                (home / name).symlink_to(source)
        env = {key: os.environ[key] for key in ("PATH", "HOME", "LANG") if key in os.environ}
        env["CODEX_HOME"] = str(home)
        scenario = SCENARIOS["start"]
        pid_file = tmp_path / "sleeper.pid"
        schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
        sleeper = None
        try:
            async with CodexWorker().open(spec(scenario, tmp_path, env)) as session:
                async with asyncio.timeout(120):
                    await session.prompt("Return an object with answer set to yes.", schema)
                    async for event in session.events():
                        if isinstance(event, TurnEnded):
                            print(f"non_strict_schema_outcome={event.outcome}")
                            break
                    else:
                        pytest.fail("schema turn did not end")
                    await session.prompt(
                        f"Run exactly this shell command: sleep 600 & echo $! > {pid_file}; wait",
                        None,
                    )
                    await until(pid_file.exists, timeout_s=120)
                    sleeper = psutil.Process(int(pid_file.read_text()))
                    assert sleeper.is_running()
            await until(
                lambda: not sleeper.is_running() or sleeper.status() == psutil.STATUS_ZOMBIE
            )
        finally:
            if sleeper is not None:
                with contextlib.suppress(psutil.Error):
                    sleeper.kill()

    asyncio.run(check())
