import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from delegate.harnesses import acp
from delegate.harnesses.agy import AgyWorker
from delegate.routes.base import RouteEnv
from delegate.types import HarnessError, HarnessFailed, Message, NativeSessionId, TurnEnded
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
def test_agy_advertised_native_modes_never_auto_answer_permissions(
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
        asked.assert_awaited_once()
        assert result == {"outcome": {"outcome": "selected", "optionId": "no"}}

    asyncio.run(run())
