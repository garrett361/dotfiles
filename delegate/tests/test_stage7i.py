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
    assert owner.dg("capabilities").json["targets"][0]["asks_questions"] is True


def test_answer_without_request_points_to_send(world: World) -> None:
    owner = world.orchestrator()
    task = owner.delegate("@say done")
    world.settled(task)
    result = owner.dg("answer", task, "--option", "x")
    assert result.json["error"]["next"] == f"dg send {task}"


def test_mcp_capabilities_reports_questions(world: World) -> None:
    import asyncio

    from tests.test_mcp import call, connected

    async def scenario() -> None:
        async with connected(world) as client:
            result = await call(client, "capabilities")
            assert result["targets"][0]["asksQuestions"] is True

    asyncio.run(scenario())


def test_mcp_reloads_config_and_reports_paths(world: World) -> None:
    import asyncio

    from tests.test_mcp import call, connected

    path = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    readme = path.with_name("README.md")
    readme.write_text("Example guidance")

    async def scenario() -> None:
        async with connected(world) as client:
            before = await call(client, "capabilities")
            assert before["configReadme"] == str(readme)
            assert "notes" in before["orchestrator"]
            path.write_text(
                path.read_text() + '\n[targets.new]\nharness = "fake"\nmodel = "scripted"\n'
            )
            after = await call(client, "capabilities")
            assert "new" in {target["name"] for target in after["targets"]}

    asyncio.run(scenario())


def test_mcp_read_tools_and_refusal_hints(world: World) -> None:
    import asyncio

    from tests.test_mcp import call, connected, text

    async def scenario() -> None:
        async with connected(world) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            assert tools["task_status"].annotations.read_only_hint is True
            assert (await call(client, "models"))["models"]
            assert (await call(client, "usage"))["total"]["tasks"] == 0
            task = await call(
                client,
                "delegate_task",
                target="fake",
                task="@say done",
                group="example",
                mode="wait",
            )
            digest = await call(client, "group_digest", group="example")
            assert digest["tasks"][0]["taskId"] == task["taskId"]
            assert digest["tasks"][0]["summary"] == "done"
            refused = await client.call_tool("answer", {"taskId": task["taskId"], "option": "x"})
            assert refused.is_error
            assert "thread_send" in text(refused)
            assert "dg " not in text(refused)

    asyncio.run(scenario())


def test_capabilities_waits_for_next_event(world: World) -> None:
    owner = world.orchestrator()
    assert owner.dg("capabilities").json["orchestrator"]["wait_command"].strip() == "dg wait"


def test_finished_siblings_share_one_push(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    import io
    import time
    from dataclasses import replace

    from delegate.supervisor import Shell
    from tests.test_failure_paths import in_process

    store, deps, first = in_process(world, "@say first", time.time)
    _, _, second = in_process(world, "@say second", time.time)
    first = replace(first, status="completed", result="first", delivery="pushed")
    second = replace(second, status="completed", result="second", delivery="pushed")
    store.save(first)
    store.save(second)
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
    assert len(sent[0].encode()) <= 16384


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
