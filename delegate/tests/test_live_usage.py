import asyncio
from pathlib import Path

import pytest
from conftest import World
from test_machine import CAPS, TURN

from delegate.machine import step
from delegate.types import TurnEnded, Usage


def report(tokens: int) -> Usage:
    return Usage(
        harness="fake",
        model="fake",
        billing="metered",
        status="partial",
        input_tokens=tokens,
        output_tokens=2,
        cache_read_tokens=0,
        cache_write_tokens=0,
        reasoning_tokens=None,
        reported_cost_usd=tokens / 100,
    )


def test_codex_emits_live_usage_before_turn_end(tmp_path: Path) -> None:
    from test_codex_replay import replayed

    events = replayed("start", tmp_path).outcome.events
    updates = [event for event in events if type(event).__name__ == "UsageUpdated"]
    assert updates
    assert updates[-1].usage.input_tokens > 0
    assert events.index(updates[-1]) < next(
        i for i, event in enumerate(events) if isinstance(event, TurnEnded)
    )


@pytest.mark.parametrize("harness", ["agy", "prime-agent"])
def test_acp_emits_live_usage_before_turn_end(tmp_path: Path, harness: str) -> None:
    from test_acp_replay import (
        AGY_MODEL,
        TRANSLATED,
        agy,
        prime_agent,
        prompt_texts,
        replay,
        spec_for,
    )

    worker = agy(tmp_path, "start") if harness == "agy" else prime_agent(tmp_path, "start")
    spec = spec_for(tmp_path, harness, AGY_MODEL if harness == "agy" else "<private>", TRANSLATED)
    events = asyncio.run(replay(tmp_path, worker, spec, prompt_texts(harness, "start")[0]))
    updates = [event for event in events if type(event).__name__ == "UsageUpdated"]
    assert updates
    assert updates[-1].usage.input_tokens > 0 or updates[-1].usage.reported_cost_usd is not None
    assert events.index(updates[-1]) < next(
        i for i, event in enumerate(events) if isinstance(event, TurnEnded)
    )


def test_live_snapshots_replace_and_settle_without_double_counting() -> None:
    from delegate.types import UsageUpdated

    state = TURN
    for tokens in (10, 10, 20):
        state, _effects = step(state, UsageUpdated(turn_id="t1", usage=report(tokens)), CAPS)
        assert state.task.usage.input_tokens == tokens
        assert state.task.usage.cost_usd == pytest.approx(tokens / 100)
        assert state.task.usage.turns == 0
    state, _ = step(state, TurnEnded(turn_id="t1", outcome="completed", usage=report(25)), CAPS)
    assert state.task.usage.input_tokens == 25
    assert state.task.usage.cost_usd == pytest.approx(0.25)
    assert state.task.usage.turns == 1


@pytest.mark.slow
def test_running_usage_visible_in_cli_and_mcp(world: World) -> None:
    from test_mcp import call, connected

    owner = world.orchestrator()
    task_id = owner.delegate("@usage 20 2 0.25 metered\n@burst 1\n@gate", "--group", "workers")
    world.until(
        lambda: any(
            event["type"] == "Message" for event in world.store.task_events(world.task(task_id))
        )
    )
    assert owner.dg("status", task_id, "--verbose").json["task"]["usage"]["input_tokens"] == 20
    assert owner.dg("ls", "--group", "workers").json["tasks"][0]["usage"]["input_tokens"] == 20

    async def check() -> None:
        async with connected(world) as client:
            result = await call(client, "status", task_id=task_id, verbose=True)
            assert result["usage"]["input_tokens"] == 20
            assert result["usage"]["output_tokens"] == 2

    asyncio.run(check())
    world.gate(task_id)
    world.settled(task_id)
    assert world.task(task_id).usage.input_tokens == 20
    assert world.task(task_id).usage.turns == 1


def test_cost_only_progress_uses_reported_cost_with_token_prices() -> None:
    from dataclasses import replace

    from delegate.types import UsageUpdated
    from delegate.usage import Price

    usage = replace(report(0), output_tokens=0, reported_cost_usd=0.25)
    caps = replace(CAPS, prices={"fake": Price(input=1, output=2)})
    state, _ = step(TURN, UsageUpdated(turn_id="t1", usage=usage), caps)
    assert state.task.usage.cost_usd == 0.25
    assert state.task.usage.input_tokens == 0
    assert state.task.usage.turns == 0
