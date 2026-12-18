import asyncio
import subprocess
import sys
import time

import pytest
from conftest import World

import delegate.tasks as operations
from delegate.tasks import own_build_id
from delegate.waiting import WaitResult, wait

SETUP_S = 0.3
TIMEOUT_S = 0.1


def slow_hash(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    finished = []
    real = operations.build_id

    def build() -> str:
        time.sleep(SETUP_S)
        value = real()
        finished.append(time.monotonic())
        return value

    own_build_id.cache_clear()
    monkeypatch.setattr(operations, "build_id", build)
    return finished


def test_wait_starts_its_deadline_after_the_first_build_hash(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DG_RUNTIME_DIR", str(world.runtime))
    owner = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    task_id = owner.delegate("@say done")
    world.settled(task_id)
    world.until(lambda: world.task(task_id).delivery == "pending")
    slow_hash(monkeypatch)
    try:
        result = asyncio.run(wait(world.store, (task_id,), any_=False, timeout_s=TIMEOUT_S))
    finally:
        own_build_id.cache_clear()
    assert isinstance(result, WaitResult)
    assert not result.timed_out
    assert [task.id for task in result.tasks] == [task_id]


def test_wait_keeps_its_contact_timeout_after_the_first_build_hash(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DG_RUNTIME_DIR", str(world.runtime))
    owner = world.orchestrator()
    task_id = owner.delegate("@gate")
    world.started(task_id)
    finished = slow_hash(monkeypatch)
    try:
        result = asyncio.run(wait(world.store, (task_id,), any_=False, timeout_s=TIMEOUT_S))
        elapsed = time.monotonic() - finished[0]
    finally:
        own_build_id.cache_clear()
    assert isinstance(result, WaitResult)
    assert result.timed_out
    assert TIMEOUT_S - 0.01 <= elapsed < TIMEOUT_S + 3.0


def test_help_never_builds_a_build_id() -> None:
    script = """
import contextlib
import io
import sys

import delegate.control

calls = []


def build_id(*args: object, **kwargs: object) -> str:
    calls.append(1)
    return "unused"


delegate.control.build_id = build_id

from delegate.cli import main

with contextlib.redirect_stdout(io.StringIO()), contextlib.suppress(SystemExit):
    main(["--help"])
sys.exit(0 if not calls else 1)
"""
    ran = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=30)
    assert ran.returncode == 0, ran.stderr
