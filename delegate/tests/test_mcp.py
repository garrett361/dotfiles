import asyncio
import contextlib
import json
import sys
from collections.abc import AsyncIterator
from dataclasses import replace

import pytest
from conftest import World, detached, exited
from mcp import Client
from mcp.client.stdio import StdioServerParameters
from mcp.types import CallToolResult, TextContent

from delegate.harnesses.fake import META_SESSION
from delegate.prompts.keys import TOOLS
from delegate.prompts.render import render_tool

FAKE = "delegate.harnesses.fake"
SESSION = "s-meta"
INBOX = "mcp-inbox.jsonl"


@contextlib.asynccontextmanager
async def connected(world: World) -> AsyncIterator[Client]:
    """dg mcp as the fake orchestrator's child, its stdio wired to this client."""
    server = [sys.executable, "-m", "delegate", "mcp"]
    orchestrator = [sys.executable, "-m", FAKE, "orchestrator", "--inbox", str(world.root / INBOX)]
    command, *args = detached([*orchestrator, "--mcp", *server], world.root / "mcp.pid")
    params = StdioServerParameters(command=command, args=args, env=world.env, cwd=world.root)
    async with Client(params, read_timeout_seconds=60) as client:
        yield client


def memory_client(world: World) -> Client:
    from test_failure_paths import in_process

    from delegate.delegate import Services
    from delegate.mcp_server import build

    store, deps, task = in_process(world, "unused", lambda: 1.0)
    services = Services(
        store=store,
        config=deps.config,
        harnesses=deps.harnesses,
        routes=deps.routes,
        spawn=lambda _: False,
        environ=world.env,
    )
    return Client(build(services, store.thread(task.thread_id).owner))


async def call(
    client: Client, tool: str, meta: dict[str, object] | None = None, **args: object
) -> dict:
    result = await client.call_tool(tool, args, meta=meta)
    assert not result.is_error, text(result)
    assert result.structured_content is not None
    return result.structured_content


async def completed(client: Client, task: str, meta: dict | None = None) -> dict:
    started = await call(client, "delegate", meta, brief=task, targets=["fake"])
    waited = await call(client, "wait", meta, task_ids=[started["task_id"]])
    [result] = waited["tasks"]
    assert result["status"] == "completed"
    return started


def text(result: CallToolResult) -> str:
    return "\n".join(block.text for block in result.content if isinstance(block, TextContent))


def inbox(world: World) -> list[dict]:
    path = world.root / INBOX
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_supervisor_start_failure_reaches_cli_and_mcp(world: World) -> None:
    from test_failure_paths import in_process

    from delegate.supervisor import supervise

    def broken() -> None:
        raise ValueError("private detail")

    _, deps, task = in_process(world, "unused", lambda: 1.0)
    with pytest.raises(ExceptionGroup):
        asyncio.run(supervise(task.thread_id, deps, broken))
    world.store.save(replace(world.task(task.id), supervisor=None))
    owner = world.orchestrator()
    for args in [("wait", task.id), ("status", task.id), ("status", task.id, "--messages=-3")]:
        shown = owner.dg(*args, json_output=False).stdout
        assert "supervisor_lost ValueError supervisor.py:" in shown
        assert "next: dg doctor fake" in shown
        assert "private detail" not in shown and "--messages" not in shown

    connection = memory_client(world)

    async def scenario() -> None:
        async with connection as client:
            status = await call(client, "status", task_id=task.id)
            waited = await call(client, "wait", task_ids=[task.id])
            for result in (status, waited["tasks"][0]):
                assert result["failure"] == "supervisor_lost"
                assert result["failure_detail"].startswith("ValueError supervisor.py:")
                assert result["next"] == "dg doctor fake"
            assert waited["next"] == "dg doctor fake"

    asyncio.run(scenario())


def test_each_tool_is_listed_with_its_description_from_prompts(world: World) -> None:
    connection = memory_client(world)

    async def scenario() -> dict[str, str]:
        async with connection as client:
            listed = await client.list_tools()
            tools = {tool.name: tool for tool in listed.tools}
            assert tools["close"].annotations.destructive_hint
            assert tools["send"].input_schema["properties"]["delivery"]["default"] == "queue"
            assert tools["wait"].input_schema["properties"]["all"]["default"] is False
            return {tool.name: tool.description or "" for tool in listed.tools}

    expected = {
        tool: render_tool(tool, audience_harness="fake", prompts_dir=None) for tool in TOOLS
    }
    assert asyncio.run(scenario()) == expected


@pytest.mark.slow
def test_capabilities_names_the_parent_as_orchestrator_with_the_meta_session(world: World) -> None:
    async def scenario() -> tuple[dict, dict]:
        async with connected(world) as client:
            plain = await call(client, "capabilities")
            refined = await call(client, "capabilities", meta={META_SESSION: SESSION})
            return plain, refined

    plain, refined = asyncio.run(scenario())
    assert plain["orchestrator"]["harness"] == "fake"
    assert plain["orchestrator"]["push"] is True
    assert plain["orchestrator"]["session"] not in (None, SESSION)
    assert refined["orchestrator"]["session"] == SESSION
    assert [target["name"] for target in plain["targets"]] == ["fake", "rigid"]
    for target in plain["targets"]:
        policy = target["permissions"]
        assert policy["effective"] == policy["ceiling"] == "full-access"
        assert policy["effective"] in policy["supported"]
        assert policy["bound_by"] == "orchestrator"


def pushed(world: World, text: str) -> list[dict]:
    return [line for line in inbox(world) if text in line.get("text", "")]


@pytest.mark.slow
def test_a_delegation_runs_to_its_result_and_pushes_to_the_meta_session(world: World) -> None:
    async def scenario() -> tuple[dict, dict, dict]:
        async with connected(world) as client:
            meta = {META_SESSION: SESSION}
            first = await completed(client, "@say done", meta)
            waited = await call(client, "status", meta, task_id=first["task_id"])
            started = await call(client, "delegate", meta, brief="@say later", targets=["fake"])
            world.until(lambda: pushed(world, "later"))
            read = await call(client, "wait", task_ids=[started["task_id"]])
            return waited, started, read

    waited, started, read = asyncio.run(scenario())
    assert (waited["status"], waited["summary"], waited.get("next")) == ("completed", "done", None)
    assert started["status"] in ("starting", "running")
    assert started["next"] and "wakes" in started["next"]
    assert [(task["status"], task.get("summary")) for task in read["tasks"]] == [
        ("completed", None)
    ]
    assert [line["session"] for line in pushed(world, "later")] == [SESSION]
    assert world.all_gone()


@pytest.mark.slow
def test_a_question_is_answered_through_the_answer_tool(world: World) -> None:
    async def scenario() -> tuple[dict, dict]:
        async with connected(world) as client:
            asked = await call(
                client, "delegate", brief="@ask Pick one | red | blue", targets=["fake"]
            )
            blocked = await call(client, "wait", task_ids=[asked["task_id"]])
            question = blocked["tasks"][0]["questions"][0]
            await call(
                client,
                "answer",
                task_id=asked["task_id"],
                request=question["request_id"],
                option="red",
            )
            settled = await call(client, "wait", task_ids=[asked["task_id"]])
            return blocked, settled

    blocked, settled = asyncio.run(scenario())
    task = blocked["tasks"][0]
    assert (task["status"], task["has_pending_question"]) == ("waiting", True)
    assert task["questions"][0]["choices"] == ["red", "blue"]
    assert settled["tasks"][0]["status"] == "completed"


@pytest.mark.slow
def test_a_send_starts_a_follow_up_task_and_status_reads_it(world: World) -> None:
    async def scenario() -> tuple[dict, dict]:
        async with connected(world) as client:
            first = await completed(client, "@say one")
            args = dict(task_id=first["task_id"], message="@say two", request_id="retry")
            sent = await call(client, "send", **args)
            assert (await call(client, "send", **args))["task_id"] == sent["task_id"]
            await call(client, "wait", task_ids=[sent["task_id"]])
            return sent, await call(client, "status", task_id=sent["task_id"])

    sent, read = asyncio.run(scenario())
    assert (sent["delivery"], sent["outcome"]) == ("queue", "started")
    assert (read["status"], read["summary"]) == ("completed", "two")


@pytest.mark.slow
def test_thread_send_takes_an_output_schema(world: World) -> None:
    schema = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}

    async def scenario() -> tuple[dict, dict]:
        async with connected(world) as client:
            first = await completed(client, "@say one")
            sent = await call(
                client,
                "send",
                task_id=first["task_id"],
                message='@json {"x": 3}',
                output_schema=schema,
            )
            read = await call(client, "wait", task_ids=[sent["task_id"]], fields=["x"])
            return sent, read

    sent, read = asyncio.run(scenario())
    assert (sent["delivery"], sent["outcome"]) == ("queue", "started")
    assert read["tasks"][0]["output"] == {"x": 3}


def test_thread_send_refuses_a_bad_schema_before_sending(world: World) -> None:
    connection = memory_client(world)

    async def scenario() -> CallToolResult:
        async with connection as client:
            return await client.call_tool(
                "send",
                {"task_id": "ffff", "message": "unused", "output_schema": {"type": "bad"}},
            )

    result = asyncio.run(scenario())
    assert result.is_error
    assert "bad_arguments" in text(result)


@pytest.mark.slow
def test_wait_with_fields_without_a_structured_result_has_no_output(world: World) -> None:
    async def scenario() -> dict:
        async with connected(world) as client:
            started = await call(client, "delegate", brief="@say plain", targets=["fake"])
            return await call(client, "wait", task_ids=[started["task_id"]], fields=["score"])

    read = asyncio.run(scenario())
    [task] = read["tasks"]
    assert (task["status"], task.get("summary"), task.get("output")) == ("completed", None, None)


@pytest.mark.slow
def test_cancel_stops_a_running_task(world: World) -> None:
    async def scenario() -> dict:
        async with connected(world) as client:
            running = await call(client, "delegate", brief="@sleep 60", targets=["fake"])
            return await call(client, "cancel", task_id=running["task_id"])

    assert asyncio.run(scenario())["status"] == "cancelled"


@pytest.mark.slow
def test_a_refusal_comes_back_as_a_tool_error_naming_its_kind(world: World) -> None:
    connection = memory_client(world)

    async def scenario() -> CallToolResult:
        async with connection as client:
            return await client.call_tool("status", {"task_id": "ffff"})

    result = asyncio.run(scenario())
    assert result.is_error
    assert "unknown_task: No task with id ffff exists" in text(result)


@pytest.mark.slow
def test_closing_the_pipe_tears_down_every_thread_the_owner_started(world: World) -> None:
    async def scenario() -> tuple[str, str]:
        async with connected(world) as client:
            running = await call(client, "delegate", brief="@child\n@sleep 60", targets=["fake"])
            idle = await completed(client, "@say idle")
            world.until(lambda: world.store.procs(world.task(running["task_id"]).thread_id))
            assert world.running()
            return running["task_id"], idle["task_id"]

    running, idle = asyncio.run(scenario())
    assert world.all_gone()
    assert world.task(running).status == "cancelled"
    assert world.task(idle).status == "completed"


@pytest.mark.slow
def test_a_send_resumes_a_thread_whose_supervisor_exited_while_the_server_runs(
    world: World,
) -> None:
    world.configure("idle_close_s = 1")

    async def scenario() -> dict:
        async with connected(world) as client:
            first = await completed(client, "@say one")
            supervisor = world.task(first["task_id"]).supervisor
            assert supervisor is not None
            world.until(lambda: exited(supervisor))
            sent = await call(client, "send", task_id=first["task_id"], message="@say two")
            return await call(client, "wait", task_ids=[sent["task_id"]])

    read = asyncio.run(scenario())
    assert [(task["status"], task["summary"]) for task in read["tasks"]] == [("completed", "two")]


@pytest.mark.slow
def test_only_close_stops_a_finished_tasks_follow_up(world: World) -> None:
    async def scenario() -> tuple[dict, dict, dict]:
        async with connected(world) as client:
            first = await completed(client, "@say first")
            sent = await call(client, "send", task_id=first["task_id"], message="@sleep 60")
            cancelled = await call(client, "cancel", task_id=first["task_id"])
            following = await call(client, "status", task_id=sent["task_id"])
            original = await call(client, "status", task_id=first["task_id"])
            assert following["status"] in ("starting", "running")
            await call(client, "close", task_id=first["task_id"])
            return cancelled, await call(client, "status", task_id=sent["task_id"]), original

    cancelled, following, original = asyncio.run(scenario())
    assert cancelled["task_id"] == original["task_id"]
    assert cancelled["status"] == "completed"
    assert original["summary"] == "first"
    assert following["status"] == "cancelled"


@pytest.mark.parametrize("brief", ["@ask Pick one | red | blue", "@approve write"])
@pytest.mark.slow
def test_waiting_for_two_tasks_returns_when_either_needs_input(world: World, brief: str) -> None:
    async def scenario() -> dict:
        async with connected(world) as client:
            running = await call(client, "delegate", brief="@sleep 60", targets=["fake"])
            asking = await call(client, "delegate", brief=brief, targets=["fake"])
            return await call(
                client,
                "wait",
                task_ids=[running["task_id"], asking["task_id"]],
                timeout="0.5s",
                all=True,
            )

    result = asyncio.run(scenario())
    assert result["timed_out"] is False
    assert result["tasks"][0]["status"] == "running"
    assert result["tasks"][1]["status"] == "waiting"


@pytest.mark.slow
def test_waiting_for_two_tasks_requires_both_to_finish(world: World) -> None:
    async def scenario() -> dict:
        async with connected(world) as client:
            first = await call(client, "delegate", brief="@say first", targets=["fake"])
            second = await call(
                client, "delegate", brief="@sleep 0.2\n@say second", targets=["fake"]
            )
            return await call(
                client, "wait", task_ids=[first["task_id"], second["task_id"]], all=True
            )

    result = asyncio.run(scenario())
    assert result["timed_out"] is False
    assert [task["status"] for task in result["tasks"]] == ["completed", "completed"]


def test_delegate_rejects_wait_timeout(world: World) -> None:
    connection = memory_client(world)

    async def scenario() -> CallToolResult:
        async with connection as client:
            return await client.call_tool(
                "delegate", {"brief": "work", "targets": ["fake"], "timeout": "-0.001s"}
            )

    assert asyncio.run(scenario()).is_error


@pytest.mark.slow
def test_status_slices_and_wait_without_ids(world: World) -> None:
    async def scenario() -> None:
        async with connected(world) as client:
            started = await call(
                client,
                "delegate",
                targets=["fake"],
                brief="@say first\n@say second\n@gate",
                title="slices",
            )
            task_id = started["task_id"]
            await asyncio.to_thread(
                world.until,
                lambda: '"text": "second"' in world.thread_file(task_id, "events.jsonl"),
            )
            result = await call(client, "status", task_id=task_id, messages="0")
            assert result["messages"] == ["first"]
            waiting = asyncio.create_task(call(client, "wait", timeout="3s"))
            await asyncio.to_thread(world.until, lambda: world.logged(task_id, "input=WaitCmd"))
            world.gate(task_id)
            result = await waiting
            assert result["tasks"][0]["task_id"] == task_id
            assert result["tasks"][0]["status"] == "completed"

    asyncio.run(scenario())


@pytest.mark.slow
def test_task_status_returns_the_earlier_report_notice_as_data(world: World) -> None:
    from dataclasses import replace

    async def scenario() -> tuple[dict, dict]:
        async with connected(world) as client:
            first = await completed(client, "@say one")
            plain = await call(client, "status", task_id=first["task_id"])
            world.store.save(replace(world.task(first["task_id"]), earlier_report=True))
            return plain, await call(client, "status", task_id=first["task_id"])

    plain, flagged = asyncio.run(scenario())
    assert plain.get("notice") is None
    assert "may be there" in flagged["notice"] and "-3:" in flagged["notice"]


@pytest.mark.slow
def test_wait_with_fields_returns_only_the_selected_output(world: World) -> None:
    async def scenario() -> dict:
        async with connected(world) as client:
            started = await call(
                client,
                "delegate",
                brief='@json {"score": 7, "report": "LONG_REPORT_TEXT"}',
                targets=["fake"],
                title="t",
                output_schema={"type": "object"},
            )
            return await call(client, "wait", task_ids=[started["task_id"]], fields=["score"])

    read = asyncio.run(scenario())
    [task] = read["tasks"]
    assert (task["status"], task["output"], task.get("summary")) == (
        "completed",
        {"score": 7},
        None,
    )
    assert "LONG_REPORT_TEXT" not in json.dumps(read)


@pytest.mark.slow
def test_group_wait_timeout_leaves_the_task_collectible(world: World) -> None:
    world.env["DG_FAKE_NO_PUSH"] = "1"

    async def scenario() -> None:
        async with connected(world) as client:
            start = await call(client, "delegate", brief="@gate", targets=["fake"], group="g")
            second = await call(client, "delegate", brief="@gate", targets=["fake"], group="g")
            assert (await call(client, "wait", group="g", timeout="0.001s"))["timed_out"]
            world.started(start["task_id"])
            world.gate(start["task_id"])
            result = await call(client, "wait", group="g", timeout="45s")
            assert [(t["task_id"], t["status"]) for t in result["tasks"]] == [
                (start["task_id"], "completed")
            ]
            assert (await call(client, "wait", group="g", timeout="1s"))["timed_out"]
            world.gate(second["task_id"])

    asyncio.run(scenario())


def test_unsupported_default_retains_the_permission_bound(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from delegate.harnesses.fake import FakeWorker

    connection = memory_client(world)
    caps = replace(FakeWorker().capabilities("1"), modes=("approval-required",))
    monkeypatch.setattr(FakeWorker, "capabilities", lambda self, version: caps)

    async def scenario() -> None:
        async with connection as client:
            [target] = (await call(client, "capabilities", target="fake"))["targets"]
            assert not target["ready"] and target["next"]
            assert "full-access" in target["reason"]
            assert target["permissions"]["ceiling"] == "full-access"
            assert target["permissions"]["supported"] == ["approval-required"]
            refused = await client.call_tool("delegate", {"targets": ["fake"], "brief": "work"})
            assert refused.is_error and "permissions_unsupported" in text(refused)

    asyncio.run(scenario())


def test_fanout_and_group_actions_match_cli(world: World) -> None:
    owner = world.orchestrator()
    cli = owner.dg(
        "delegate", "fake", "fake", "--group", "g", "--deadline", "2m", input="@gate"
    ).json

    async def scenario() -> None:
        async with connected(world) as client:
            batch = await call(
                client,
                "delegate",
                targets=["fake", "fake"],
                group="g",
                deadline="2m",
                brief="@gate",
            )
            for launch in (cli, batch):
                assert [row["target"] for row in launch["tasks"]] == ["fake", "fake"]
                assert [world.task(t).timeout_s for t in launch["task_ids"]] == [120, 120]
            ids = batch["task_ids"]
            listing = await call(client, "ls", group="g")
            assert {t["task_id"] for t in listing["tasks"]} == set(ids)
            projected = await call(client, "ls", fields=["target", "title"])
            assert projected["tasks"] == owner.dg("ls", "--fields", "target,title").json["tasks"]
            for verb in ("cancel", "close"):
                expected = owner.dg(verb, "--group", "g").json["tasks"]
                result = await call(client, verb, group="g")
                assert {t["task_id"] for t in result["tasks"]} == set(ids)
                assert [t["status"] for t in result["tasks"]] == [t["status"] for t in expected]
            expected = owner.dg("wait", *cli["task_ids"], "--all", "--timeout", "1m")
            result = await call(client, "wait", task_ids=ids, all=True, timeout="0.75m")
            assert (
                [t["status"] for t in result["tasks"]]
                == [t["status"] for t in expected.json["tasks"]]
                == ["cancelled", "cancelled"]
            )

    asyncio.run(scenario())


def test_retry_returns_the_original_task_on_both_surfaces(world: World) -> None:
    owner = world.orchestrator()

    async def scenario() -> None:
        async with connected(world) as client:
            for _ in range(2):
                cli = owner.dg("delegate", "fake", "--request-id", "retry", input="@gate")
                mcp = await call(
                    client, "delegate", targets=["fake"], request_id="retry", brief="@gate"
                )
            assert {t.id for t in world.store.tasks().tasks} == {
                cli.json["task_id"],
                mcp["task_id"],
            }
            assert cli.json["task_id"] != mcp["task_id"]

    asyncio.run(scenario())
