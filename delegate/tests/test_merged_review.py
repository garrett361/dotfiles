import io
import json
from pathlib import Path
from typing import IO

import pytest
from conftest import World

from delegate.config import RouteConfig, load_config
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
    state, _ = step(state, TurnStarted(turn_id="t2"), CAPS)
    state, _ = step(state, TurnEnded(turn_id="t2", outcome="completed", usage=None), CAPS)
    first = state
    state, _ = step(
        state,
        SendCmd(
            call="send",
            task_id=state.task.id,
            text="next",
            delivery="queue",
            now=3,
            new_task_id=FOLLOW_UP.id,
        ),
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
        "cancel": CancelCmd(call="cancel", task_id=state.task.id),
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


def test_mtok_upstream_prices_and_translator_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.routes.gemini_translator import GeminiTranslatorRoute
    from delegate.routes.pricing import upstream_prices
    from delegate.usage import Price

    payload = {
        "data": [
            {
                "id": "provider/model-a",
                "pricing": {
                    "input_usd_per_mtok": 3,
                    "output_usd_per_mtok": 15,
                    "cache_read_usd_per_mtok": None,
                    "cache_write_usd_per_mtok": None,
                },
            }
        ]
    }
    assert upstream_prices(payload) == {"provider/model-a": Price(input=3.0, output=15.0)}
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda *a, **k: io.BytesIO(json.dumps(payload).encode())
    )
    path = tmp_path / "config.toml"
    path.write_text(
        "[routes.tr]\n"
        'kind = "gemini-translator"\n'
        'upstream = "https://example.com"\n'
        'prices = "upstream"\n'
        'models = { "model-a" = "provider/model-a" }\n'
    )
    prices = GeminiTranslatorRoute(load_config(path).routes["tr"], tmp_path).prices()
    assert prices["model-a"] == Price(input=3.0, output=15.0)
    assert prices["provider/model-a"] == Price(input=3.0, output=15.0)


def test_price_fetch_does_not_block_shell_input(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import threading
    import time

    from test_failure_paths import in_process

    from delegate.machine import CloseCmd, initial_state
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
            shell.inputs.put_nowait(CloseCmd(call=CallId("ready")))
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
def test_usage_skips_unreadable_threads(
    world: World, corrupt: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from test_failure_paths import in_process

    from delegate.cli import Context, Outcome, build_parser, context, ls_command, usage_command
    from delegate.usage import UsageTotals

    store, _, good = in_process(world, "done", lambda: 1.0)
    thread = store.thread(good.thread_id)
    owner = replace(thread.owner, session="session")
    store.save(replace(thread, owner=owner))
    store.save(replace(good, status="completed", usage=UsageTotals(input_tokens=100)))
    broken = replace(good, id=store.new_task_id(), thread_id=store.new_thread_id())
    store.save(replace(thread, id=broken.thread_id, owner=owner))
    store.save(replace(broken, status="completed", usage=UsageTotals(input_tokens=200)))
    path = store.thread_dir(broken.thread_id) / "thread.json"
    if corrupt:
        path.write_text("{")
    else:
        path.unlink()
    monkeypatch.setattr("delegate.cli.agent_owner", lambda _: owner)
    ctx = context(world.env)
    assert isinstance(ctx, Context)
    for command in (("usage", "--session"), ("usage",), ("ls",)):
        args = build_parser().parse_args(command)
        result = (usage_command if command[0] == "usage" else ls_command)(args, ctx)
        assert isinstance(result, Outcome)
        assert broken.id in result.envelope["unreadable"]
        if command[0] == "usage":
            assert result.envelope["total"]["input_tokens"] == 100


def test_ls_skips_terminal_event_history(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    from test_failure_paths import in_process

    from delegate.cli import Context, Outcome, build_parser, context, ls_command
    from delegate.store import Store

    store, _, task = in_process(world, "done", lambda: 1.0)
    store.save(replace(task, status="completed"))

    def unexpected(*args: object, **kwargs: object) -> list:
        pytest.fail("terminal history was read")

    monkeypatch.setattr(Store, "task_events", unexpected)
    ctx = context(world.env)
    assert isinstance(ctx, Context)
    result = ls_command(build_parser().parse_args(["ls", "--all", "--verbose"]), ctx)
    assert isinstance(result, Outcome)
    assert result.envelope["tasks"][0]["activity"] is None


def test_active_event_history_reads_only_tail(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_failure_paths import in_process

    store, _, task = in_process(world, "@say done", lambda: 1)
    path = store.thread_dir(task.thread_id) / "events.jsonl"
    entry = {
        "schema_version": 1,
        "type": "Message",
        "task_id": task.id,
        "text": "progress",
        "at": 1,
    }
    path.write_text((json.dumps(entry) + "\n") * 10000)
    original = Path.open
    sizes = []

    def tracked(self: Path, *args: object, **kwargs: object) -> IO:
        stream = original(self, *args, **kwargs)
        if self == path:
            read = stream.read

            def bounded(size: int = -1) -> bytes:
                sizes.append(size)
                return read(size)

            stream.read = bounded
        return stream

    monkeypatch.setattr(Path, "open", tracked)
    events = store.task_events(task, tail_bytes=65536)
    assert events[-1]["text"] == "progress"
    assert sizes and all(0 < size <= 65536 for size in sizes)
    assert len(events) < 1000


@pytest.mark.parametrize("value", ["0.0005", "0", "inf"])
@pytest.mark.parametrize("section", ["limits", "targets.worker"])
def test_stall_interval_accepts_every_positive_finite_value(
    tmp_path: Path, value: str, section: str
) -> None:
    from delegate.config import check_config

    path = tmp_path / "config.toml"
    target = 'harness = "fake"\nmodel = "scripted"\n' if section != "limits" else ""
    path.write_text(f"[{section}]\nstall_s = {value}\n{target}")
    config, issues = check_config(path, environ={})
    if value == "0.0005":
        assert config is not None
        assert not issues
    else:
        assert any(
            issue.where == f"{section}.stall_s" and value in issue.detail for issue in issues
        )


@pytest.mark.parametrize("limit", [1, 10])
def test_batch_limits_are_evaluated_once(
    world: World, monkeypatch: pytest.MonkeyPatch, limit: int
) -> None:
    import asyncio
    from dataclasses import replace
    from unittest.mock import Mock

    from test_failure_paths import in_process

    from delegate import delegate as operations
    from delegate.delegate import DelegateRequest, Services
    from delegate.types import Refusal

    store, deps, task = in_process(world, "@say done", lambda: 1)
    owner = store.thread(task.thread_id).owner
    services = Services(
        store=store,
        config=replace(deps.config, limits=replace(deps.config.limits, max_running=limit)),
        harnesses=deps.harnesses,
        routes=deps.routes,
        spawn=lambda _: False,
        environ=world.env,
    )
    counter = Mock(wraps=operations.over_budget)
    monkeypatch.setattr(operations, "over_budget", counter)
    requests = [DelegateRequest(brief="work", title="work", cwd=world.root, target="fake")] * 3
    result = asyncio.run(operations.delegate_many(requests, owner=owner, services=services))
    assert counter.call_count == 1
    if limit == 1:
        assert isinstance(result, Refusal) and result.kind == "running_limit"
    else:
        assert isinstance(result, tuple) and len(result) == 3


def test_route_model_mapping_preserves_frozen_usage(world: World) -> None:
    from dataclasses import replace

    from test_failure_paths import in_process

    from delegate.delegate import mapped_model, usage

    store, deps, task = in_process(world, "@say done", lambda: 1)
    thread = store.thread(task.thread_id)
    route = RouteConfig(
        name=thread.target.route, kind="direct", models={thread.target.model: "new"}
    )
    config = replace(deps.config, routes={route.name: route})
    assert mapped_model(thread.target, config) == "new"
    assert mapped_model(thread.target, None) == thread.target.model
    _, buckets = usage(store, None, config=config)
    assert buckets[0].model == thread.usage_model
    store.save(replace(thread, usage_model=None))
    _, buckets = usage(store, None, config=config)
    assert buckets[0].model == "new"


def test_drain_persists_final_usage(world: World) -> None:
    import asyncio
    from dataclasses import replace

    from test_failure_paths import in_process
    from test_live_usage import report
    from test_machine import CAPS

    from delegate.machine import Deadline, ThreadState, step
    from delegate.supervisor import Shell
    from delegate.types import TurnEnded, UsageUpdated

    store, deps, task = in_process(world, "@say done", lambda: 1)
    state = ThreadState(phase="running", task=replace(task, status="running"), turn_id="t1")
    usage = replace(report(100), status="complete")
    state, _ = step(state, UsageUpdated(turn_id="t1", usage=usage), CAPS)
    state, _ = step(state, Deadline(), CAPS)
    store.save(state.task)

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            shell = Shell(store.thread(task.thread_id), deps, group, io.StringIO())
            shell.inputs.put_nowait(TurnEnded(turn_id="t1", outcome="completed", usage=usage))
            await shell.drain(state)
        assert store.task(task.id).usage.turns == 1
        assert store.task(task.id).usage.incomplete_turns == 0

    asyncio.run(scenario())


def test_shell_routes_late_usage_to_the_finished_task(world: World) -> None:
    import asyncio
    from dataclasses import replace

    from test_failure_paths import in_process
    from test_live_usage import report
    from test_machine import CAPS

    from delegate.machine import CloseCmd, SendCmd, ThreadState, step
    from delegate.supervisor import Shell
    from delegate.types import TurnEnded, TurnStarted, UsageUpdated

    store, deps, task = in_process(world, "@say done", lambda: 1)
    state = ThreadState(phase="running", task=replace(task, status="running"), turn_id="t1")
    state, _ = step(state, UsageUpdated(turn_id="t1", usage=report(100)), CAPS)
    state, _ = step(state, TurnStarted(turn_id="t2"), CAPS)
    state, _ = step(state, TurnEnded(turn_id="t2", outcome="completed", usage=None), CAPS)
    store.save(state.task)
    store.append_event(task.thread_id, TurnStarted(turn_id="t1"), task.id)
    next_id = store.new_task_id()
    state, _ = step(
        state,
        SendCmd(
            call="send",
            task_id=state.task.id,
            text="next",
            delivery="queue",
            now=3,
            new_task_id=next_id,
        ),
        CAPS,
    )
    state, _ = step(state, TurnStarted(turn_id="t3"), CAPS)
    store.save(state.task)

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            shell = Shell(store.thread(task.thread_id), deps, group, io.StringIO())
            await shell.pricing
            shell.inputs.put_nowait(TurnEnded(turn_id="t1", outcome="completed", usage=report(90)))
            shell.inputs.put_nowait(CloseCmd(call="close"))
            await shell.run(state)
        assert store.task(task.id).usage.input_tokens == 90
        assert store.task(next_id).usage.input_tokens == 0
        assert store.task(next_id).usage.cost_usd == 0

    asyncio.run(scenario())
