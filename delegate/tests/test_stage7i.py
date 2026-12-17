from pathlib import Path

import pytest
from conftest import World

from delegate.config import Target
from delegate.harnesses.prime_agent import PrimeAgentWorker


def test_acp_accepts_environment_options() -> None:
    worker = PrimeAgentWorker("unused")
    target = Target(
        name="example",
        harness="prime-agent",
        model="example",
        options={"provider": "example", "key_env": "EXAMPLE_KEY", "team_env": "EXAMPLE_TEAM"},
    )
    assert all(worker.accepts_option(option) for option in target.options)
    assert not worker.accepts_option("typo")


def test_option_validation_is_shared(world: World) -> None:
    path = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    path.write_text(
        path.read_text()
        + '\n[targets.bad]\nharness = "fake"\nmodel = "scripted"\noptions = { typo = "x" }\n'
    )
    owner = world.orchestrator()
    checked = owner.dg("config", "check")
    assert checked.code == 5
    assert "targets.bad.options.typo" in str(checked.json)
    caps = owner.dg("capabilities")
    assert "targets.bad.options.typo" in str(caps.json)
    refused = owner.dg("delegate", "bad", input="@say unused")
    assert refused.code == 5
    assert str(path) in refused.json["error"]["message"]
    assert "targets.bad.options.typo" in refused.json["error"]["message"]
    assert world.store.tasks().tasks == ()


def test_capabilities_reports_questions(world: World) -> None:
    owner = world.orchestrator()
    assert owner.dg("capabilities", "--verbose").json["targets"][0]["asks_questions"] is True


def test_answer_without_request_points_to_send(world: World) -> None:
    owner = world.orchestrator()
    task = owner.delegate("@say done")
    world.settled(task)
    result = owner.dg("answer", task, "--option", "x")
    assert result.json["error"]["next"] == f"dg send {task}"


@pytest.mark.slow
def test_mcp_capabilities_reports_questions(world: World) -> None:
    import asyncio

    from tests.test_mcp import call, connected

    async def scenario() -> None:
        async with connected(world) as client:
            result = await call(client, "capabilities", fields=["asksQuestions"])
            assert result["targets"][0]["asksQuestions"] is True

    asyncio.run(scenario())


@pytest.mark.parametrize("feature", ["readme", "notes", "reload"])
@pytest.mark.slow
def test_mcp_reloads_config_and_reports_paths(world: World, feature: str) -> None:
    import asyncio

    from tests.test_mcp import call, connected

    path = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    readme = path.with_name("README.md")
    readme.write_text("Example guidance")

    async def scenario() -> None:
        async with connected(world) as client:
            before = await call(client, "capabilities")
            if feature == "readme":
                assert "configReadme" not in before
                return
            if feature == "notes":
                assert "notes" not in before["orchestrator"]
                return
            path.write_text(
                path.read_text() + '\n[targets.new]\nharness = "fake"\nmodel = "scripted"\n'
            )
            after = await call(client, "capabilities")
            assert "new" in {target["name"] for target in after["targets"]}

    asyncio.run(scenario())


@pytest.mark.parametrize("feature", ["annotations", "models", "usage", "digest", "refusal"])
def test_mcp_read_tools_and_refusal_hints(world: World, feature: str) -> None:
    import asyncio

    from tests.test_mcp import call, connected, text

    async def scenario() -> None:
        async with connected(world) as client:
            if feature == "annotations":
                tools = {tool.name: tool for tool in (await client.list_tools()).tools}
                assert tools["task_status"].annotations.read_only_hint is True
                return
            if feature == "models":
                assert (await call(client, "models"))["models"]
                return
            if feature == "usage":
                assert (await call(client, "usage"))["total"]["tasks"] == 0
                return
            task = await call(
                client,
                "delegate_task",
                target="fake",
                task="@say done",
                group="example",
            )
            await call(client, "wait", taskIds=[task["taskId"]])
            if feature == "digest":
                digest = await call(client, "group_digest", group="example")
                assert digest["tasks"][0]["taskId"] == task["taskId"]
                assert digest["tasks"][0]["summary"] == "done"
                return
            refused = await client.call_tool("answer", {"taskId": task["taskId"], "option": "x"})
            assert refused.is_error
            assert "thread_send" in text(refused)
            assert "dg " not in text(refused)

    asyncio.run(scenario())


def test_capabilities_waits_for_next_event(world: World) -> None:
    owner = world.orchestrator()
    assert owner.dg("capabilities", "--verbose").json["orchestrator"]["wait_command"] == ""


def test_finished_siblings_share_one_push(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    import io
    import time
    from dataclasses import replace

    from delegate.supervisor import Shell
    from tests.test_failure_paths import in_process

    store, deps, first = in_process(world, "@say first", time.time)
    _, _, second = in_process(world, "@say second", time.time)
    first = replace(first, status="completed", result="x" * 8000, delivery="pushed")
    second = replace(
        second, status="completed", result="y" * 8000, delivery="pending", supervisor=None
    )
    store.save(first)
    store.save(second)
    for task in (first, second):
        thread = store.thread(task.thread_id)
        store.save(replace(thread, limits=replace(thread.limits, result_budget_bytes=20000)))
    role = deps.harnesses["fake"].orchestrator
    monkeypatch.setattr(role, "batch_completions", True, raising=False)
    sent = []

    async def push(owner: object, text: str) -> None:
        sent.append(text)

    monkeypatch.setattr(role, "push", push)

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            a = Shell(store.thread(first.thread_id), deps, group, io.StringIO())
            b = Shell(store.thread(second.thread_id), deps, group, io.StringIO())
            group.create_task(a.push(first))
            group.create_task(b.push(second))

    asyncio.run(scenario())
    assert len(sent) == 1
    assert first.id in sent[0] and second.id in sent[0]
    assert len(sent[0].encode()) <= 16000
    assert store.task(second.id).delivery == "read"


def test_codex_defers_completion_until_idle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.harnesses.codex import CodexOrchestrator
    from tests.test_codex import owner

    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    folder = tmp_path / "sessions" / "2026" / "01" / "01"
    folder.mkdir(parents=True)
    log = folder / "rollout-example-t-1.jsonl"
    log.write_text('{"type":"event_msg","payload":{"type":"task_started"}}\n')
    role = CodexOrchestrator()
    assert not role.push_ready(owner("t-1"))
    log.write_text(log.read_text() + '{"type":"event_msg","payload":{"type":"task_complete"}}\n')
    assert role.push_ready(owner("t-1"))


@pytest.mark.parametrize("check", ["fields", "pairs", "config", "input", "phase", "host"])
@pytest.mark.slow
def test_small_cli_fixes(world: World, check: str) -> None:
    from delegate.store import hostname

    owner = world.orchestrator()
    if check == "fields":
        task = owner.dg("delegate", "fake", "--group", "g", input="@say done").json["task_id"]
        world.settled(task)
        assert owner.dg("ls", "--group", "g", "--fields", "typo").code == 2
    elif check == "pairs":
        result = owner.dg("delegate", "fake", "rigid", input="@say done")
        assert result.json["tasks"] == [
            {"target": target, "task_id": task, "depth": 1, "max_depth": 1}
            for target, task in zip(("fake", "rigid"), result.json["task_ids"], strict=True)
        ]
    elif check == "config":
        assert owner.dg("config").json["error"]["next"] == "dg config check"
    elif check == "input":
        result = owner.dg("send", "ffff", input="")
        assert "with dg delegate" not in result.json["error"]["message"]
    elif check == "phase":
        task = owner.delegate("@sleep 30")
        world.started(task)
        assert owner.dg("status", task).json["task"].get("thread_phase") != "closed"
    else:
        task = owner.delegate("@say done")
        world.settled(task)
        assert hostname() not in owner.dg("ls", json_output=False).stdout


def test_reducer_prompt_names_inputs(world: World) -> None:
    import asyncio
    import io
    import time
    from dataclasses import replace

    from delegate.machine import DependenciesReady
    from delegate.supervisor import Shell
    from tests.test_failure_paths import in_process

    store, deps, task = in_process(world, "@say reduce", time.time)
    source = replace(task, status="completed", result="input", delivery="read")
    store.save(source)
    task = replace(task, after=(source.id,))

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            shell = Shell(store.thread(task.thread_id), deps, group, io.StringIO())

            async def dependency(task_id: str) -> object:
                return source

            shell.dependency = dependency
            await shell.begin(task)
            event = await shell.inputs.get()
            assert isinstance(event, DependenciesReady)
            assert str(store.scratch(task.id) / "inputs") in event.text

    asyncio.run(scenario())


def test_prime_usage_is_metered() -> None:
    from delegate.routes.base import RouteEnv

    assert PrimeAgentWorker("unused").billing(RouteEnv()) == "metered"


def test_send_reads_dev_stdin(world: World) -> None:
    owner = world.orchestrator()
    task = owner.delegate("@say first")
    world.settled(task)
    result = owner.dg("send", task, "--brief-file", "/dev/stdin", input="@say followup")
    assert result.code == 0, result
    assert world.settled(result.json["task_id"]).result == "followup"


def test_claude_waits_for_background_shell(tmp_path: Path) -> None:
    import asyncio

    from delegate.types import TurnEnded
    from tests.test_claude import fed, result

    async def scenario() -> None:
        session, _ = fed(tmp_path)
        await session.prompt("run background work", None)
        turn = session.current()
        assert turn is not None
        await session.observe(
            {
                "type": "system",
                "subtype": "task_started",
                "task_id": "job",
                "task_type": "local_bash",
                "is_backgrounded": True,
            }
        )
        await session.observe(result(turn.id))
        events = []
        while not session.queue.empty():
            events.append(session.queue.get_nowait())
        assert not any(isinstance(event, TurnEnded) for event in events)
        await session.observe(
            {
                "type": "system",
                "subtype": "task_notification",
                "task_id": "job",
                "status": "completed",
            }
        )
        event = session.queue.get_nowait()
        assert isinstance(event, TurnEnded) and event.outcome == "completed"

    asyncio.run(scenario())


def test_mcp_notes_points_to_installed_harness_notes(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import time
    from dataclasses import replace

    from delegate.delegate import Services
    from delegate.mcp_server import Tools
    from tests.test_failure_paths import in_process

    store, deps, task = in_process(world, "@say unused", time.time)
    owner = replace(store.thread(task.thread_id).owner, harness="claude")
    services = Services(
        config=deps.config,
        store=store,
        harnesses=deps.harnesses,
        routes=deps.routes,
        spawn=lambda _: True,
        environ=world.env,
    )
    tools = Tools(services, owner)
    monkeypatch.setattr(tools, "caller", lambda _: owner)
    result = asyncio.run(tools.capabilities(None))
    assert result["orchestrator"]["notes"] == str(
        Path(__file__).resolve().parents[1] / "skills" / "delegate" / "claude" / "NOTES.md"
    )


@pytest.mark.parametrize("live", [False, True])
def test_translator_restart_preserves_clients(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live: bool
) -> None:
    from types import SimpleNamespace

    from delegate.config import RouteConfig
    from delegate.routes import gemini_translator as gt
    from delegate.routes.base import RouteDown

    route = gt.GeminiTranslatorRoute(RouteConfig(name="r", kind="gemini-translator"), tmp_path)
    previous = gt.Record(pid=123, port=32123, fingerprint="old")
    monkeypatch.setattr(route, "record", lambda: previous)
    monkeypatch.setattr(route, "running", lambda: previous)
    monkeypatch.setattr(route, "stop_locked", lambda: True)
    monkeypatch.setattr(route, "active_threads", lambda: ("abcd",) if live else (), raising=False)
    monkeypatch.setattr(
        gt.subprocess, "Popen", lambda *a, **k: SimpleNamespace(pid=456, poll=lambda: None)
    )
    monkeypatch.setattr(gt, "read_health", lambda _: {"pid": 456, "route": "r"})
    monkeypatch.setattr(gt, "free", lambda _: True)
    if live:
        with pytest.raises(RouteDown) as error:
            route.start()
        assert "abcd" in str(error.value)
    else:
        assert route.start().port == previous.port


def test_agy_inactivity_fails_unanswered_steer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from delegate.harnesses.agy import AgyWorker
    from delegate.harnesses.base import Session
    from delegate.types import Event, HarnessFailed, TurnEnded, TurnStarted
    from tests.test_acp_replay import AGY_MODEL, TRANSLATED, launcher, misses, replay, spec_for

    worker = AgyWorker(launcher(tmp_path, "agy", "inactivity"))
    monkeypatch.setattr(worker, "inactivity_timeout_s", 0.05, raising=False)

    async def scenario() -> list:
        async def steer(session: Session, event: Event) -> None:
            if isinstance(event, TurnStarted):
                await session.steering.steer_turn(event.turn_id, "continue")

        return await asyncio.wait_for(
            replay(
                tmp_path, worker, spec_for(tmp_path, "agy", AGY_MODEL, TRANSLATED), "work", steer
            ),
            5,
        )

    events = asyncio.run(scenario())
    assert any(isinstance(event, HarnessFailed) for event in events)
    assert any(isinstance(event, TurnEnded) and event.outcome == "failed" for event in events)
    assert not misses(tmp_path)


def test_agy_network_banner_fails_turn(tmp_path: Path) -> None:
    import asyncio

    from delegate.harnesses.agy import AgyWorker
    from delegate.types import HarnessFailed, TurnEnded
    from tests.test_acp_replay import AGY_MODEL, TRANSLATED, launcher, misses, replay, spec_for

    worker = AgyWorker(launcher(tmp_path, "agy", "network_failure"))
    events = asyncio.run(
        replay(tmp_path, worker, spec_for(tmp_path, "agy", AGY_MODEL, TRANSLATED), "work")
    )
    assert any(isinstance(event, HarnessFailed) for event in events)
    assert isinstance(events[-1], TurnEnded) and events[-1].outcome == "failed"
    assert not misses(tmp_path)


def test_codex_reports_recorded_command_start(tmp_path: Path) -> None:
    import asyncio
    import json
    from types import SimpleNamespace

    from delegate.harnesses.codex import CodexSession
    from delegate.routes.base import RouteEnv
    from delegate.types import NativeSessionId, ToolCall
    from tests.test_codex import session_spec

    fixture = Path(__file__).parent / "fixtures" / "codex" / "steer.json"
    frames = [entry.get("frame", {}) for entry in json.loads(fixture.read_text())["entries"]]
    started = next(
        frame
        for frame in frames
        if frame.get("method") == "item/started"
        and frame.get("params", {}).get("item", {}).get("type") == "commandExecution"
    )
    session = CodexSession(SimpleNamespace(pid=123), session_spec(RouteEnv(), tmp_path))
    session.native_id = NativeSessionId(started["params"]["threadId"])
    asyncio.run(session.dispatch(started))
    assert not session.queue.empty()
    event = session.queue.get_nowait()
    assert isinstance(event, ToolCall)
    assert event.summary == started["params"]["item"]["command"]


def test_agy_steer_final_usage_is_complete(tmp_path: Path) -> None:
    from delegate.harnesses.acp import Turn
    from tests.test_acp_lifecycle import session_for

    session = session_for(tmp_path)
    turn = Turn("turn", None)
    turn.reports = [
        {"stopReason": "end_turn"},
        {"stopReason": "end_turn", "usage": {"inputTokens": 10, "outputTokens": 2}},
    ]
    usage = session.usage(turn)
    assert usage is not None
    assert usage.status == "complete"
    assert (usage.input_tokens, usage.output_tokens) == (10, 2)


@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.slow
def test_reducer_consumes_source_delivery(world: World, closed: bool) -> None:
    owner = world.orchestrator()
    owner.inbox_path.mkdir()
    source = owner.dg("delegate", "fake", input="@say input").json["task_id"]
    world.settled(source)
    world.until(lambda: world.task(source).delivery == "pending")
    if closed:
        owner.dg("close", source)
    reducer = owner.dg("delegate", "fake", "--after", source, input="@say reduced").json["task_id"]
    world.settled(reducer)
    assert world.task(source).delivery == "read"
    assert source not in {row["task_id"] for row in owner.dg("ls", "--pending").json["tasks"]}
    result = owner.dg("wait", "--timeout", "0.1")
    assert {task["id"] for task in result.json["tasks"]} == {reducer}


def test_fanout_keeps_target_pairs(world: World) -> None:
    owner = world.orchestrator()
    result = owner.dg("delegate", "fake", "rigid", input="@say done")
    pairs = [(task["target"], task["task_id"]) for task in result.json["tasks"]]
    assert pairs == list(zip(("fake", "rigid"), result.json["task_ids"], strict=True))


def test_local_task_status_omits_hostname(world: World) -> None:
    from delegate.store import hostname

    owner = world.orchestrator()
    task = owner.delegate("@say done")
    world.settled(task)
    assert hostname() not in owner.dg("status", task).stdout
