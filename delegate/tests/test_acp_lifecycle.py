import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from conftest import World

from delegate.harnesses import acp
from delegate.harnesses.agy import NATIVE_MODES, AgyWorker
from delegate.routes.base import RouteEnv
from delegate.types import (
    HarnessError,
    HarnessFailed,
    Message,
    NativeSessionId,
    RuntimeMode,
    TurnEnded,
)
from tests.test_acp_replay import (
    AGY_MODEL,
    SCRUBBED_MODEL,
    prompt_texts,
    replay,
    spec_for,
)
from tests.test_acp_replay import prime_agent as prime_agent_replay


def session_for(tmp_path: Path) -> acp.AcpSession:
    session = acp.AcpSession(
        AgyWorker(),
        spec_for(tmp_path, "agy", AGY_MODEL, RouteEnv()),
        SimpleNamespace(pid=123, returncode=None),
        SimpleNamespace(create_task=lambda _: None),
    )
    session.native_id = NativeSessionId("s")
    return session


def test_interrupt_timeout_never_submits_a_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        session = session_for(tmp_path)
        previous = acp.Turn("old", None)
        previous.interrupted = True
        session.turn = previous
        submitted = []
        monkeypatch.setattr(session, "send_prompt", lambda *args: submitted.append(args))
        monkeypatch.setattr(acp, "SETTLE_TIMEOUT_S", 0.001)
        with pytest.raises(HarnessError) as error:
            await session.prompt("replacement", None)
        assert error.value.kind == "protocol"
        assert submitted == []
        session.update(
            {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "late"}}
        )
        session.flush(previous)
        assert await session.queue.get() == Message(turn_id="old", text="late")
        assert await session.permission({}) == acp.CANCELLED

    asyncio.run(run())


def test_method_steering_preserves_a_crashed_connection(tmp_path: Path) -> None:
    async def run() -> None:
        session = session_for(tmp_path)
        session.turn = acp.Turn("t", None)
        session.conn = SimpleNamespace(send_request=AsyncMock(side_effect=ConnectionError))
        with pytest.raises(HarnessError) as error:
            await acp.MethodSteering(session, "steer", "injected").steer_turn("t", "next")
        assert error.value.kind == "crashed"

    asyncio.run(run())


@pytest.mark.parametrize("response", [None, [], {}, {"stopReason": "new_reason"}])
def test_malformed_prompt_results_fail_as_protocol_drift(tmp_path: Path, response: object) -> None:
    async def run() -> None:
        session = session_for(tmp_path)
        session.conn = SimpleNamespace(send_request=AsyncMock(return_value=response))
        turn = acp.Turn("t", None)
        turn.open = 1
        session.turn = turn
        await session.run_prompt(turn, "hello")
        events = []
        while not session.queue.empty():
            events.append(session.queue.get_nowait())
        assert HarnessFailed(kind="protocol_drift") in events
        assert not any(
            isinstance(event, TurnEnded) and event.outcome == "completed" for event in events
        )

    asyncio.run(run())


def test_recorder_failure_does_not_spawn_a_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawn = AsyncMock(side_effect=RuntimeError("spawned"))
    monkeypatch.setattr(acp, "spawn", spawn)

    def fail(*args: object) -> None:
        raise OSError("record")

    monkeypatch.setattr(acp, "recorder", fail)

    async def run() -> None:
        with pytest.raises(OSError):
            async with AgyWorker().open(spec_for(tmp_path, "agy", AGY_MODEL, RouteEnv())):
                pass
        spawn.assert_not_called()

    asyncio.run(run())


FIXTURE_LISTS = Path(__file__).parent / "fixtures" / "prime-agent"


def listed(name: str) -> dict:
    return json.loads((FIXTURE_LISTS / f"{name}.json").read_text())


def released_session(tmp_path: Path, native: str | None) -> acp.AcpSession:
    session = session_for(tmp_path)
    session.native_id = NativeSessionId(native) if native is not None else None
    return session


def test_prime_agent_release_stops_only_the_session_it_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.harnesses import prime_agent

    live = listed("livelist")["sessions"][0]
    draft = listed("draftlist")["sessions"][0]

    async def run() -> list[list[str]]:
        session = released_session(tmp_path, live["sessionId"])
        calls: list[list[str]] = []

        async def command(argv: list[str], env: object) -> tuple[int, str]:
            calls.append(argv)
            if argv[1] == "list":
                return 0, json.dumps({"sessions": [draft, live]})
            return 0, ""

        monkeypatch.setattr(prime_agent, "run_command", command)
        await prime_agent.PrimeAgentWorker().release(session)
        return calls

    calls = asyncio.run(run())
    assert [argv[2] for argv in calls if argv[1] == "stop"] == [live["id"]]


@pytest.mark.parametrize("native", [None, ""])
def test_prime_agent_release_never_touches_a_session_without_its_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native: str | None
) -> None:
    from delegate.harnesses import prime_agent

    draft = listed("draftlist")["sessions"][0]
    folder = tmp_path / "owned"
    stale = {**draft, "sessionFile": str(folder / "draft.jsonl")}

    async def run() -> None:
        session = released_session(tmp_path, native)
        session.spec = replace(
            session.spec,
            target=replace(session.spec.target, options={"session_dir": str(folder)}),
        )
        calls: list[list[str]] = []

        async def command(argv: list[str], env: object) -> tuple[int, str]:
            calls.append(argv)
            return 0, json.dumps({"sessions": [stale]})

        monkeypatch.setattr(prime_agent, "run_command", command)
        await prime_agent.PrimeAgentWorker().release(session)
        assert calls == []

    asyncio.run(run())


@pytest.mark.parametrize("output", [(1, ""), (0, "not json"), (0, "{}"), (0, '{"sessions": {}}')])
def test_prime_agent_release_reports_a_failed_or_malformed_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output: tuple[int, str]
) -> None:
    from delegate.harnesses import prime_agent

    live = listed("livelist")["sessions"][0]
    calls: list[list[str]] = []

    async def run() -> None:
        session = released_session(tmp_path, live["sessionId"])

        async def command(argv: list[str], env: object) -> tuple[int, str]:
            calls.append(argv)
            return output

        monkeypatch.setattr(prime_agent, "run_command", command)
        with pytest.raises(HarnessError) as error:
            await prime_agent.PrimeAgentWorker().release(session)
        assert error.value.kind == "protocol"

    asyncio.run(run())
    assert [argv[1] for argv in calls] == ["list"]


def test_prime_agent_configure_skips_a_listing_without_a_session_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.harnesses import prime_agent

    calls: list[list[str]] = []

    async def command(argv: list[str], env: object) -> tuple[int, str]:
        calls.append(argv)
        return 0, "{}"

    monkeypatch.setattr(prime_agent, "run_command", command)
    session = session_for(tmp_path)
    session.native_id = NativeSessionId("")
    session.started = {"configOptions": []}
    asyncio.run(prime_agent.PrimeAgentWorker().configure(session))
    assert calls == []


def test_prime_agent_release_reports_a_failed_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.harnesses import prime_agent

    live = listed("livelist")["sessions"][0]
    calls: list[list[str]] = []

    async def run() -> None:
        session = released_session(tmp_path, live["sessionId"])

        async def command(argv: list[str], env: object) -> tuple[int, str]:
            calls.append(argv)
            if argv[1] == "list":
                return 0, json.dumps({"sessions": [live]})
            return 1, ""

        monkeypatch.setattr(prime_agent, "run_command", command)
        with pytest.raises(HarnessError) as error:
            await prime_agent.PrimeAgentWorker().release(session)
        assert error.value.kind == "protocol"

    asyncio.run(run())
    assert [argv[2] for argv in calls if argv[1] == "stop"] == [live["id"]]


@pytest.mark.parametrize("state", [True, False])
def test_prime_agent_open_leaves_the_session_folder_to_the_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: bool
) -> None:
    from delegate.harnesses import acp as acp_module

    spec = spec_for(tmp_path, "prime-agent", SCRUBBED_MODEL, RouteEnv())
    if not state:
        spec = replace(
            spec, env={key: value for key, value in spec.env.items() if key != "DG_STATE_DIR"}
        )
    seen: dict[str, str] = {}
    original = acp_module.spawn

    async def spawn(argv: list[str], *, env: dict[str, str], cwd: Path) -> object:
        seen.update(env)
        return await original(argv, env=env, cwd=cwd)

    monkeypatch.setattr(acp_module, "spawn", spawn)
    text = prompt_texts("prime-agent", "start")[0]
    asyncio.run(replay(tmp_path, prime_agent_replay(tmp_path, "start"), spec, text))
    assert "PRIME_AGENT_SESSION_DIR" not in seen
    assert not (tmp_path / "prime-agent").exists()
    assert not (tmp_path / "state" / "prime-agent").exists()


def test_prime_agent_open_passes_an_explicit_session_folder_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.harnesses import acp as acp_module

    monkeypatch.setenv("HOME", str(tmp_path))
    spec = spec_for(tmp_path, "prime-agent", SCRUBBED_MODEL, RouteEnv())
    spec = replace(spec, target=replace(spec.target, options={"session_dir": "~/pa-sessions"}))
    seen: dict[str, str] = {}
    original = acp_module.spawn

    async def spawn(argv: list[str], *, env: dict[str, str], cwd: Path) -> object:
        seen.update(env)
        return await original(argv, env=env, cwd=cwd)

    monkeypatch.setattr(acp_module, "spawn", spawn)
    text = prompt_texts("prime-agent", "start")[0]
    asyncio.run(replay(tmp_path, prime_agent_replay(tmp_path, "start"), spec, text))
    assert seen["PRIME_AGENT_SESSION_DIR"] == str(tmp_path / "pa-sessions")
    assert not (tmp_path / "pa-sessions").exists()


def test_prime_agent_open_keeps_the_start_error_when_release_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = prime_agent_replay(tmp_path, "lostnew")

    async def failing_release(session: acp.AcpSession) -> None:
        raise HarnessError("protocol")

    monkeypatch.setattr(worker, "release", failing_release)
    spec = spec_for(tmp_path, "prime-agent", SCRUBBED_MODEL, RouteEnv())
    with pytest.raises(HarnessError) as error:
        asyncio.run(replay(tmp_path, worker, spec, "unused"))
    assert error.value.kind == "crashed"


def test_prime_agent_open_keeps_the_model_error_when_the_release_lookup_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.harnesses import prime_agent

    async def command(argv: list[str], env: object) -> tuple[int, str]:
        return 1, ""

    monkeypatch.setattr(prime_agent, "run_command", command)
    spec = spec_for(tmp_path, "prime-agent", "not-offered", RouteEnv())
    with pytest.raises(HarnessError) as error:
        asyncio.run(replay(tmp_path, prime_agent_replay(tmp_path, "start"), spec, "unused"))
    assert error.value.kind == "protocol"
    assert error.value.detail == "not-offered"


def test_prime_agent_open_timeout_touches_no_session_without_an_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.harnesses import acp as acp_module
    from delegate.harnesses import prime_agent

    calls: list[list[str]] = []

    async def command(argv: list[str], env: object) -> tuple[int, str]:
        calls.append(argv)
        return 0, json.dumps({"sessions": []})

    monkeypatch.setattr(prime_agent, "run_command", command)
    monkeypatch.setattr(acp_module, "START_TIMEOUT_S", 0.2)
    spec = spec_for(tmp_path, "prime-agent", SCRUBBED_MODEL, RouteEnv())
    with pytest.raises(HarnessError) as error:
        asyncio.run(replay(tmp_path, prime_agent_replay(tmp_path, "stalled"), spec, "unused"))
    assert error.value.kind == "protocol"
    assert error.value.detail == ""
    assert calls == []


def test_a_prime_agent_open_failure_names_its_draft_cleanup() -> None:
    from delegate.harnesses import agy as agy_module
    from delegate.harnesses.prime_agent import PrimeAgentWorker
    from delegate.supervisor import open_failure

    error = open_failure(PrimeAgentWorker(), "prime-agent", None, HarnessError("auth", "bad key"))
    assert isinstance(error, HarnessError)
    assert error.kind == "auth"
    assert error.detail.startswith("bad key")
    assert "draft" in error.detail
    assert "prime-agent list" in error.detail
    assert "prime-agent stop ID" in error.detail
    missing = HarnessError("not_installed")
    assert open_failure(PrimeAgentWorker(), "prime-agent", None, missing) is missing
    other = HarnessError("protocol", "session not found")
    assert open_failure(agy_module.AgyWorker(), "agy", None, other) is other


def add_prime_agent_target(world: World, model: str) -> None:
    from delegate.harnesses.prime_agent import NAME as PRIME_AGENT

    path = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    path.write_text(
        path.read_text()
        + f'\n[targets.pa]\nharness = "{PRIME_AGENT}"\nmodel = "{model}"\n'
        + 'permissions = "full-access"\n'
    )


def install_prime_agent_replay(world: World, tmp_path: Path, scenario: str) -> Path:
    from delegate.harnesses.prime_agent import NAME as PRIME_AGENT
    from tests.test_acp_replay import FIXTURES, REPLAY

    folder = tmp_path / "bin"
    folder.mkdir(exist_ok=True)
    log = tmp_path / f"{scenario}.log"
    shim = folder / PRIME_AGENT
    fixture = FIXTURES / PRIME_AGENT / f"{scenario}.jsonl"
    shim.write_text(
        "#!/bin/sh\n"
        f'export DG_REPLAY_LOG="{log}"\n'
        f'exec "{sys.executable}" "{REPLAY}" "{fixture}" "$@"\n'
    )
    shim.chmod(0o755)
    world.env["PATH"] = f"{folder}:{world.env['PATH']}"
    world.env["DG_FAKE"] = PRIME_AGENT
    return log


def test_a_failed_prime_agent_start_persists_the_draft_note(world: World, tmp_path: Path) -> None:
    log = install_prime_agent_replay(world, tmp_path, "lostnew")
    add_prime_agent_target(world, SCRUBBED_MODEL)
    orchestrator = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    task_id = orchestrator.delegate("say hi", target="pa")
    task = world.settled(task_id)
    assert (task.status, task.failure) == ("failed", "crashed")
    assert task.result is not None
    assert "prime-agent list" in task.result
    assert "prime-agent stop ID" in task.result
    assert "stop " not in (log.read_text() if log.exists() else "")
    waited = orchestrator.dg("wait", task_id, json_output=False)
    assert waited.code == 1
    assert "[failed]" in waited.stdout
    assert "prime-agent list" in waited.stdout
    assert "prime-agent stop ID" in waited.stdout


def test_a_prime_agent_start_failing_after_its_session_keeps_the_error_and_stops_it(
    world: World, tmp_path: Path
) -> None:
    log = install_prime_agent_replay(world, tmp_path, "start")
    add_prime_agent_target(world, "not-offered")
    orchestrator = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    task_id = orchestrator.delegate("say hi", target="pa")
    task = world.settled(task_id)
    assert task.failure == "protocol"
    assert task.result is not None and task.result.startswith("not-offered")
    assert "prime-agent list" in task.result
    assert "stop agent-1" in log.read_text()
    waited = orchestrator.dg("wait", task_id, json_output=False)
    assert waited.code == 1
    assert "not-offered" in waited.stdout
    assert "prime-agent list" in waited.stdout


@pytest.mark.parametrize("mode", ["approval-required", "auto-accept-edits", "auto", "full-access"])
@pytest.mark.parametrize(
    "kind, path", [("execute", None), ("edit", "inside"), ("edit", "outside"), ("read", None)]
)
def test_agy_default_mode_answers_permissions_from_the_live_runtime_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, kind: str, path: str | None
) -> None:
    from dataclasses import replace

    from delegate.types import Decision
    from tests.test_acp_replay import TRANSLATED

    async def run() -> None:
        session = session_for(tmp_path)
        session.spec = replace(session.spec, runtime_mode=mode, route=TRANSLATED)
        session.turn = acp.Turn("t", None)
        session.started = {
            "modes": {
                "currentModeId": "default",
                "availableModes": [{"id": "default"}, {"id": "plan"}],
            },
            "configOptions": [{"id": "model", "currentValue": AGY_MODEL}],
        }
        request = AsyncMock()
        monkeypatch.setattr(session, "request", request)
        await session.worker.configure(session)
        request.assert_not_called()
        asked = AsyncMock(return_value=Decision(request_id="r1", verdict="deny"))
        monkeypatch.setattr(session, "ask", asked)
        tool = {"kind": kind, "title": "action"}
        if path is not None:
            location = tmp_path / "file" if path == "inside" else tmp_path.parent / "outside"
            tool["locations"] = [{"path": str(location)}]
        result = await session.handle(
            "session/request_permission",
            {
                "toolCall": tool,
                "options": [
                    {"optionId": "yes", "kind": "allow_once"},
                    {"optionId": "no", "kind": "reject_once"},
                ],
            },
            False,
        )
        allows = (
            mode == "full-access"
            or (mode == "auto-accept-edits" and kind == "read")
            or (mode == "auto-accept-edits" and kind == "edit" and path == "inside")
        )
        assert asked.await_count == (0 if allows else 1)
        assert result == {"outcome": {"outcome": "selected", "optionId": "yes" if allows else "no"}}
        if not allows:
            assert asked.await_args.args[0].turn_id == "t"

    asyncio.run(run())


@pytest.mark.parametrize(
    "mode,native",
    [
        ("full-access", "yolo"),
        ("auto-accept-edits", "auto_edit"),
        ("auto", "auto"),
        ("approval-required", "default"),
    ],
)
def test_agy_advertised_native_modes_forward_permissions_except_full_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, native: str
) -> None:
    from dataclasses import replace

    from delegate.types import Decision
    from tests.test_acp_replay import TRANSLATED

    async def run() -> None:
        session = session_for(tmp_path)
        session.spec = replace(session.spec, runtime_mode=mode, route=TRANSLATED)
        session.turn = acp.Turn("t", None)
        session.started = {
            "modes": {
                "currentModeId": "default",
                "availableModes": [{"id": "default"}, {"id": native}],
            },
            "configOptions": [{"id": "model", "currentValue": AGY_MODEL}],
        }
        request = AsyncMock()
        monkeypatch.setattr(session, "request", request)
        await session.worker.configure(session)
        if native == "default":
            request.assert_not_called()
        else:
            request.assert_awaited_once_with(
                "session/set_mode", {"sessionId": "s", "modeId": native}
            )
        asked = AsyncMock(return_value=Decision(request_id="r1", verdict="deny"))
        monkeypatch.setattr(session, "ask", asked)
        result = await session.permission(
            {
                "toolCall": {
                    "kind": "edit",
                    "title": "edit",
                    "locations": [{"path": str(tmp_path / "file")}],
                },
                "options": [
                    {"optionId": "yes", "kind": "allow_once"},
                    {"optionId": "no", "kind": "reject_once"},
                ],
            }
        )
        allows = mode == "full-access"
        assert asked.await_count == (0 if allows else 1)
        assert result == {"outcome": {"outcome": "selected", "optionId": "yes" if allows else "no"}}
        if not allows:
            assert asked.await_args.args[0].turn_id == "t"

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["full-access", "approval-required", "auto-accept-edits", "auto"])
def test_agy_recorded_outside_read_permission_forwards_except_in_full_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: RuntimeMode
) -> None:
    import json
    from dataclasses import replace

    from delegate.types import Decision
    from tests.test_acp_replay import TRANSLATED

    recording = Path(__file__).parent / "fixtures/agy/permission_outside_read.jsonl"
    frames = [json.loads(line)["frame"] for line in recording.read_text().splitlines()[1:]]
    body = next(
        frame["params"] for frame in frames if frame.get("method") == "session/request_permission"
    )

    async def run() -> None:
        session = session_for(tmp_path)
        session.spec = replace(session.spec, runtime_mode=mode, route=TRANSLATED)
        session.turn = acp.Turn("t", None)
        session.started = {
            "modes": {
                "currentModeId": "default",
                "availableModes": [{"id": "default"}, {"id": NATIVE_MODES[mode]}],
            },
            "configOptions": [{"id": "model", "currentValue": AGY_MODEL}],
        }
        request = AsyncMock()
        monkeypatch.setattr(session, "request", request)
        await session.worker.configure(session)
        asked = AsyncMock(return_value=Decision(request_id="r1", verdict="deny"))
        monkeypatch.setattr(session, "ask", asked)
        result = await session.permission(body)
        allows = mode == "full-access"
        assert asked.await_count == (0 if allows else 1)
        expected = "allow" if allows else "deny"
        assert result == {"outcome": {"outcome": "selected", "optionId": expected}}
        if not allows:
            approval = asked.await_args.args[0]
            assert approval.turn_id == "t"
            assert approval.action == "File ../../../../../private/etc/hosts"

    asyncio.run(run())


def test_prime_background_turn_keeps_the_completion_answer(tmp_path: Path) -> None:
    from delegate.harnesses.prime_agent import PrimeAgentWorker

    async def run() -> None:
        group = asyncio.TaskGroup()
        await group.__aenter__()
        session = session_for(tmp_path)
        session.group = group
        session.worker = PrimeAgentWorker()
        session.conn = SimpleNamespace(
            send_request=AsyncMock(return_value={"stopReason": "end_turn"})
        )
        turn = acp.Turn("t", None)
        turn.open = 1
        session.turn = turn
        session.update(
            {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "shell",
                "status": "completed",
                "content": [
                    {
                        "type": "content",
                        "content": {
                            "type": "text",
                            "text": (
                                "The command continues running in the background: "
                                "do not await it again this turn; end the turn and wait "
                                "for the harness completion notice."
                            ),
                        },
                    }
                ],
            }
        )
        session.update(
            {
                "sessionUpdate": "agent_message_chunk",
                "messageId": "first",
                "content": {"type": "text", "text": "I will report once it finishes."},
            }
        )
        await session.run_prompt(turn, "run")
        assert not turn.done.is_set()
        session.update(
            {
                "sessionUpdate": "agent_message_chunk",
                "messageId": "second",
                "content": {"type": "text", "text": "The command finished: result 42."},
            }
        )
        session.update({"sessionUpdate": "usage_update"})
        await group.__aexit__(None, None, None)
        events = []
        while not session.queue.empty():
            events.append(session.queue.get_nowait())
        assert turn.done.is_set()
        assert [e.text for e in events if isinstance(e, Message)][
            -1
        ] == "The command finished: result 42."
        assert len([e for e in events if isinstance(e, TurnEnded)]) == 1

    asyncio.run(run())


def test_prime_shell_heartbeat_does_not_advance_activity(tmp_path: Path) -> None:
    from delegate.harnesses.prime_agent import PrimeAgentWorker

    session = session_for(tmp_path)
    session.worker = PrimeAgentWorker()
    session.turn = acp.Turn("t", None)
    session.turn.activity_at = 1.0
    import json

    recording = Path(__file__).parent / "fixtures/prime-agent/heartbeat.jsonl"
    updates = [
        json.loads(line)["frame"].get("params", {}).get("update", {})
        for line in recording.read_text().splitlines()[1:]
    ]
    heartbeat = next(
        update
        for update in updates
        if update.get("status") == "in_progress"
        and "bash: still running after" in json.dumps(update.get("content", []))
    )
    session.update(heartbeat)
    assert session.turn.activity_at == 1.0
    session.update(
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "shell",
            "status": "in_progress",
            "content": [
                {"type": "content", "content": {"type": "text", "text": "processed 10 records"}}
            ],
        }
    )
    assert session.turn.activity_at > 1.0


def test_agy_running_command_survives_prompt_response(tmp_path: Path) -> None:
    async def run() -> None:
        group = asyncio.TaskGroup()
        await group.__aenter__()
        session = session_for(tmp_path)
        session.group = group
        session.conn = SimpleNamespace(
            send_request=AsyncMock(return_value={"stopReason": "end_turn"})
        )
        turn = acp.Turn("t", None)
        turn.open = 1
        session.turn = turn
        session.update(
            {
                "sessionUpdate": "tool_call",
                "toolCallId": "shell",
                "kind": "execute",
                "status": "in_progress",
            }
        )
        await session.run_prompt(turn, "run")
        assert not turn.done.is_set()
        session.update(
            {"sessionUpdate": "tool_call_update", "toolCallId": "shell", "status": "completed"}
        )
        session.update(
            {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": "finished"},
            }
        )
        session.update({"sessionUpdate": "usage_update"})
        await group.__aexit__(None, None, None)
        assert turn.done.is_set()

    asyncio.run(run())


def test_interrupt_settles_a_held_background_turn(tmp_path: Path) -> None:
    async def run() -> None:
        session = session_for(tmp_path)
        session.conn = SimpleNamespace(send_notification=AsyncMock())
        turn = acp.Turn("t", None)
        session.turn = turn
        turn.background_pending = True
        await session.interrupt()
        assert turn.done.is_set()
        assert await session.queue.get() == TurnEnded(
            turn_id="t", outcome="interrupted", usage=None
        )

    asyncio.run(run())


def test_recorded_executor_error_fails_before_schema_correction(tmp_path: Path) -> None:
    import json

    from delegate.machine import Check, step
    from tests.test_machine import SCHEMA, TURN

    async def run() -> None:
        path = Path(__file__).parent / "fixtures/dogfood/executor-error.jsonl"
        for line in path.read_text().splitlines():
            session = session_for(tmp_path)
            turn = acp.Turn("t1", None)
            session.turn = turn
            turn.chunks.append(json.loads(line)["text"])
            session.finish(turn)
            state = TURN
            effects = []
            while not session.queue.empty():
                state, emitted = step(state, session.queue.get_nowait(), SCHEMA)
                effects.extend(emitted)
            assert state.task.status == "failed"
            assert state.task.failure == "protocol"
            assert not any(isinstance(effect, Check) for effect in effects)

    asyncio.run(run())


def test_stale_steering_never_writes_to_the_replacement_turn(tmp_path: Path) -> None:
    session = session_for(tmp_path)
    session.turn = acp.Turn("new", None)
    sent = AsyncMock()
    session.conn = SimpleNamespace(send_request=sent)
    for steering in (acp.PromptSteering(session), acp.MethodSteering(session, "steer", "injected")):
        with pytest.raises(HarnessError) as error:
            asyncio.run(steering.steer_turn("old", "next"))
        assert error.value.kind == "steer_rejected"
    assert session.turn.open == 0
    sent.assert_not_awaited()
