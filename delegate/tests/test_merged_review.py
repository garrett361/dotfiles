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
