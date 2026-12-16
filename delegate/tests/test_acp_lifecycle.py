import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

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
from tests.test_acp_replay import AGY_MODEL, spec_for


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
            await acp.MethodSteering(session, "steer", "injected").steer("next")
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


@pytest.mark.parametrize("native", [None, "created"])
def test_prime_agent_cleans_up_drafts_and_failed_lookups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native: str | None
) -> None:
    import json
    from dataclasses import replace

    from delegate.harnesses import prime_agent

    async def run() -> None:
        session = session_for(tmp_path)
        session.native_id = native
        session.spec = replace(
            session.spec,
            target=replace(session.spec.target, options={"session_dir": str(tmp_path / "owned")}),
        )
        calls = []

        async def command(argv: list[str], env: object) -> tuple[int, str]:
            calls.append(argv)
            if argv[1] == "list":
                return 0, json.dumps(
                    {
                        "sessions": [
                            {"id": "draft", "sessionFile": str(tmp_path / "owned/draft.jsonl")},
                            {"id": "other", "sessionFile": str(tmp_path / "other/session.jsonl")},
                        ]
                    }
                )
            return 0, ""

        monkeypatch.setattr(prime_agent, "run_command", command)
        await prime_agent.PrimeAgentWorker().release(session)
        assert [argv[2] for argv in calls if argv[1] == "stop"] == ["draft"]

    asyncio.run(run())


def test_prime_agent_reports_a_failed_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from delegate.harnesses import prime_agent

    async def run() -> None:
        session = session_for(tmp_path)
        session.agent_id = "owned"
        session.native_id = NativeSessionId("s")
        command = AsyncMock(
            side_effect=[(0, '{"sessions":[{"id":"owned","sessionId":"s"}]}'), (1, "")]
        )
        monkeypatch.setattr(prime_agent, "run_command", command)
        with pytest.raises(HarnessError):
            await prime_agent.PrimeAgentWorker().release(session)

    asyncio.run(run())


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
