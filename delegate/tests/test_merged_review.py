import io
import json
from pathlib import Path

import pytest
from conftest import World

from delegate.config import RouteConfig
from delegate.routes.pricing import route_prices


def test_newer_price_cache_is_refetched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fetch(*args: object, **kwargs: object) -> io.BytesIO:
        calls.append(1)
        return io.BytesIO(
            b'{"data": [{"id": "model", "pricing": '
            b'{"prompt": "0.000001", "completion": "0.000002"}}]}'
        )

    monkeypatch.setattr("urllib.request.urlopen", fetch)
    config = RouteConfig(
        name="priced", kind="direct", upstream="https://example.com", prices="upstream"
    )
    expected = route_prices(config, {}, tmp_path)
    path = next((tmp_path / "prices").glob("*.json"))
    record = json.loads(path.read_text())
    record["schema_version"] = 999
    path.write_text(json.dumps(record))
    assert route_prices(config, {}, tmp_path) == expected
    assert len(calls) == 2
    assert json.loads(path.read_text())["schema_version"] == 1
    assert route_prices(config, {}, tmp_path) == expected
    assert len(calls) == 2


def test_late_usage_is_owned_by_its_task() -> None:
    from dataclasses import replace

    from test_live_usage import report as usage_report
    from test_machine import CAPS, FOLLOW_UP, TURN

    from delegate.machine import SendCmd, step, usage_event
    from delegate.types import TurnEnded, TurnStarted, UsageUpdated

    report = usage_report(100)
    state, _ = step(TURN, UsageUpdated(turn_id="t1", usage=report), CAPS)
    state, _ = step(state, SendCmd(call=None, text="restart", mode="restart", now=2), CAPS)
    state, _ = step(state, TurnStarted(turn_id="t2"), CAPS)
    state, _ = step(state, TurnEnded(turn_id="t2", outcome="completed", usage=None), CAPS)
    first = state
    state, _ = step(
        state,
        SendCmd(call=None, text="next", mode="queue", now=3, new_task_id=FOLLOW_UP.id),
        CAPS,
    )
    state, _ = step(state, TurnStarted(turn_id="t3"), CAPS)
    before = state.task.usage
    late = TurnEnded(turn_id="t1", outcome="completed", usage=replace(report, input_tokens=90))
    state, _ = usage_event(state, late, CAPS)
    assert state.task.usage == before
    first, _ = usage_event(first, late, CAPS)
    assert first.task.usage.input_tokens == 90


def test_activity_does_not_write_every_event() -> None:
    from dataclasses import replace

    from test_machine import CAPS, TURN

    from delegate.machine import Record, step
    from delegate.types import Message

    state = TURN
    writes = 0
    for now in range(100):
        state, effects = step(
            state,
            Message(turn_id="t1", text="progress"),
            replace(CAPS, now=float(now), stall_s=600),
        )
        writes += sum(isinstance(effect, Record) for effect in effects)
    assert state.task.last_event_at == 99
    assert writes <= 10


@pytest.mark.parametrize("ending", ["deadline", "cancel", "crash"])
def test_unfinished_usage_is_incomplete_until_final(ending: str) -> None:
    from dataclasses import replace

    from test_live_usage import report
    from test_machine import CAPS, TURN

    from delegate.machine import CancelCmd, Deadline, step
    from delegate.types import HarnessFailed, TurnEnded, UsageUpdated

    usage = replace(report(100), status="complete")
    state, _ = step(TURN, UsageUpdated(turn_id="t1", usage=usage), CAPS)
    event = {
        "deadline": Deadline(),
        "cancel": CancelCmd(call=None),
        "crash": HarnessFailed(kind="crashed"),
    }[ending]
    state, _ = step(state, event, CAPS)
    assert state.task.usage.turns == 0
    assert state.task.usage.incomplete_turns == 1
    assert state.task.usage.cost_usd == 1
    state, _ = step(state, TurnEnded(turn_id="t1", outcome="completed", usage=usage), CAPS)
    assert state.task.usage.turns == 1
    assert state.task.usage.incomplete_turns == 0
    assert state.task.usage.input_tokens == 100
    assert state.task.usage.cost_usd == 1


@pytest.mark.parametrize("tool", ["task_status", "wait"])
def test_mcp_refuses_newer_state(world: "World", tool: str) -> None:
    import asyncio

    from test_failure_paths import in_process
    from test_mcp import connected, text

    store, _, task = in_process(world, "@say done", lambda: 1)
    path = store.task_dir(task.id) / "task.json"
    record = json.loads(path.read_text())
    record["schema_version"] = 999

    async def scenario() -> None:
        async with connected(world) as client:
            path.write_text(json.dumps(record))
            arguments = {"taskId": task.id} if tool == "task_status" else {"taskIds": [task.id]}
            response = await client.call_tool(tool, arguments)
            assert response.is_error
            assert "Upgrade dg to read it; keep the existing state folder." in text(response)
            assert "Traceback" not in text(response)

    try:
        asyncio.run(scenario())
    finally:
        record["schema_version"] = 1
        path.write_text(json.dumps(record))


def test_upstream_failures_are_cached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fetch(*args: object, **kwargs: object) -> io.BytesIO:
        calls.append(1)
        raise OSError("offline")

    monkeypatch.setattr("urllib.request.urlopen", fetch)
    config = RouteConfig(
        name="priced", kind="direct", upstream="https://example.com", prices="upstream"
    )
    assert route_prices(config, {}, tmp_path) == {}
    assert route_prices(config, {}, tmp_path) == {}
    assert len(calls) == 1


def test_price_fetch_does_not_block_shell_input(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import threading
    import time

    from test_failure_paths import in_process

    from delegate.machine import CancelCmd, initial_state
    from delegate.supervisor import Shell
    from delegate.types import CallId

    store, deps, task = in_process(world, "@say done", lambda: 1)
    started = threading.Event()
    release = threading.Event()

    def prices(self: Shell) -> dict:
        started.set()
        release.wait(0.5)
        return {}

    monkeypatch.setattr(Shell, "model_prices", prices)

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            before = time.monotonic()
            shell = Shell(store.thread(task.thread_id), deps, group, io.StringIO())
            shell.inputs.put_nowait(CancelCmd(call=CallId("ready")))
            shell.calls[CallId("ready")] = asyncio.get_running_loop().create_future()
            group.create_task(shell.run(initial_state(task)))
            try:
                await asyncio.wait_for(shell.calls[CallId("ready")], 0.2)
                assert time.monotonic() - before < 0.3
                assert started.is_set()
            finally:
                release.set()

    asyncio.run(scenario())


@pytest.mark.parametrize("corrupt", [False, True])
def test_usage_skips_unreadable_threads(world: World, corrupt: bool) -> None:
    owner = world.orchestrator()
    good = owner.delegate("@usage 100 50")
    broken = owner.delegate("@usage 200 50")
    for task_id in (good, broken):
        world.settled(task_id)
        owner.dg("close", task_id)
    thread_id = world.task(broken).thread_id
    path = world.store.thread_dir(thread_id) / "thread.json"
    saved = path.read_text()
    if corrupt:
        path.write_text("{")
    else:
        path.unlink()
    try:
        for command in (("usage", "--session"), ("usage",), ("ls",)):
            result = owner.dg(*command)
            assert result.code == 0, result.stderr
            assert broken in result.json["unreadable"]
            if command[0] == "usage":
                assert result.json["total"]["input_tokens"] == 100
    finally:
        path.write_text(saved)
