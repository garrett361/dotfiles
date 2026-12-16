"""Regressions for Codex process and protocol boundaries."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from test_codex import session_spec

from delegate.harnesses.codex import CodexSession
from delegate.routes.base import RouteEnv
from delegate.types import HarnessError, HarnessFailed, NativeSessionId


@pytest.mark.parametrize(
    "failure", [ValueError(), RecursionError(), OSError(), HarnessError("crashed")]
)
def test_reader_failure_closes_future_requests(tmp_path: Path, failure: Exception) -> None:
    async def check() -> None:
        process = Mock()
        process.stdout.readline = AsyncMock(side_effect=failure)
        session = CodexSession(process, session_spec(RouteEnv(), tmp_path))
        session.native_id = NativeSessionId("thread")
        session.send = AsyncMock()
        await session.read()
        kind = "crashed" if isinstance(failure, HarnessError) else "protocol"
        assert await session.queue.get() == HarnessFailed(kind=kind)
        with pytest.raises(HarnessError) as raised:
            await asyncio.wait_for(session.prompt("again", None), 0.1)
        assert raised.value.kind == kind
        assert not session.calls
        session.send.assert_not_called()

    asyncio.run(check())


@pytest.mark.parametrize("rejected", [False, True])
def test_interrupt_cleans_thread_terminals(tmp_path: Path, rejected: bool) -> None:
    from delegate.harnesses.codex import RpcError

    async def check() -> None:
        session = CodexSession(Mock(), session_spec(RouteEnv(), tmp_path))
        session.native_id = NativeSessionId("thread")
        session.turn = "turn"
        session.request = AsyncMock(side_effect=[RpcError({}) if rejected else None, None])
        await session.interrupt()
        assert [call.args[0] for call in session.request.call_args_list] == [
            "turn/interrupt",
            "thread/backgroundTerminals/clean",
        ]
        assert session.request.call_args_list[-1].args[1].threadId == "thread"

    asyncio.run(check())


def test_close_cleans_terminals_before_ending_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.harnesses import codex

    cleaned = []

    async def clean(self: CodexSession) -> None:
        cleaned.append("clean")

    async def end(process: object) -> None:
        cleaned.append("end")

    monkeypatch.setattr(codex, "spawn", AsyncMock(return_value=Mock()))
    monkeypatch.setattr(codex, "end", end)
    monkeypatch.setattr(CodexSession, "start", AsyncMock())
    monkeypatch.setattr(CodexSession, "read", AsyncMock())
    monkeypatch.setattr(CodexSession, "clean_terminals", clean)

    async def check() -> None:
        async with codex.open_session(session_spec(RouteEnv(), tmp_path)):
            pass

    asyncio.run(check())
    assert cleaned == ["clean", "end"]


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "object", "properties": {"x": {"type": "string"}}},
        {"type": "object", "properties": {"x": {"type": "string"}}, "additionalProperties": False},
        {
            "type": "object",
            "properties": {"x": {"type": "object", "properties": {}}},
            "required": ["x"],
            "additionalProperties": False,
        },
    ],
)
def test_non_strict_schema_uses_prompt_validation(tmp_path: Path, schema: dict) -> None:
    from delegate.harnesses import codex_protocol as wire

    async def check() -> None:
        session = CodexSession(Mock(), session_spec(RouteEnv(), tmp_path))
        session.native_id = NativeSessionId("thread")
        session.must = AsyncMock(
            return_value=wire.TurnResult(turn=wire.Turn(id="turn", status="inProgress"))
        )
        await session.prompt("answer", schema)
        assert session.must.call_args.args[1].outputSchema is None
        await session.prompt("next", None)
        assert session.must.call_args.args[1].outputSchema is None

    asyncio.run(check())


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ({"responseTooManyFailedAttempts": {"httpStatusCode": 429}}, True),
        ({"httpConnectionFailed": {"httpStatusCode": 429}}, False),
        ("rateLimitExceeded", True),
    ],
)
def test_usage_limit_classification_matches_error_variant(code: object, expected: bool) -> None:
    from delegate.harnesses import codex_protocol as wire
    from delegate.harnesses.codex import is_usage_limit

    assert is_usage_limit(wire.TurnError(message="error", codexErrorInfo=code)) is expected


def test_unknown_exhausted_reset_is_not_replaced_by_known_window() -> None:
    from delegate.harnesses import codex_protocol as wire
    from delegate.harnesses.codex import reset_time

    limits = wire.RateLimits(
        primary=wire.RateLimitWindow(usedPercent=100),
        secondary=wire.RateLimitWindow(usedPercent=100, resetsAt=123),
    )
    assert reset_time(limits) is None


def test_model_specific_limits_do_not_replace_account_limits(tmp_path: Path) -> None:
    session = CodexSession(Mock(), session_spec(RouteEnv(), tmp_path))
    session.rate_limits(
        {"rateLimits": {"limitId": "codex", "primary": {"usedPercent": 10, "resetsAt": 100}}}
    )
    session.rate_limits(
        {"rateLimits": {"limitId": "model", "primary": {"usedPercent": 100, "resetsAt": 200}}}
    )
    assert session.limits is not None
    assert session.limits.primary is not None
    assert session.limits.primary.usedPercent == 10


@pytest.mark.parametrize("turn", [None, "new"])
def test_steering_requires_the_expected_turn(tmp_path: Path, turn: str | None) -> None:
    session = CodexSession(Mock(), session_spec(RouteEnv(), tmp_path))
    session.turn = turn
    session.native_id = NativeSessionId("thread")
    with pytest.raises(HarnessError) as raised:
        asyncio.run(session.steering.steer_turn("old", "next"))
    assert raised.value.kind == "steer_rejected"


@pytest.mark.parametrize(
    ("policy", "reviewer", "expected"),
    [("never", "user", "auto-accept-edits"), ("on-request", "guardian_subagent", "auto")],
)
def test_legacy_runtime_settings_preserve_permission_ceiling(
    policy: str, reviewer: str, expected: str
) -> None:
    from delegate.harnesses.codex import SandboxSetting, TurnContext, runtime_mode

    context = TurnContext(
        approval_policy=policy,
        approvals_reviewer=reviewer,
        sandbox_policy=SandboxSetting(type="workspace-write"),
    )
    assert runtime_mode(context) == expected


def test_push_cancellation_reaps_the_queue_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_codex import owner

    from delegate.harnesses import codex

    process = Mock(returncode=None)
    process.wait = AsyncMock(side_effect=[asyncio.CancelledError(), 0])
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=process))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(codex.CodexOrchestrator().push(owner("thread"), "-message"))
    process.kill.assert_called_once()
    assert process.wait.await_count == 2


def test_record_open_failure_does_not_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.harnesses import codex

    spawn = AsyncMock()
    monkeypatch.setattr(codex, "spawn", spawn)
    monkeypatch.setattr(codex, "recorder", Mock(side_effect=OSError("record")))

    async def check() -> None:
        async with codex.open_session(session_spec(RouteEnv(), tmp_path)):
            pass

    with pytest.raises(OSError):
        asyncio.run(check())
    spawn.assert_not_awaited()


def test_caller_timeout_is_not_an_open_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.harnesses import codex

    monkeypatch.setattr(codex, "spawn", AsyncMock(return_value=Mock()))
    monkeypatch.setattr(codex, "end", AsyncMock())
    monkeypatch.setattr(CodexSession, "start", AsyncMock())
    monkeypatch.setattr(CodexSession, "read", AsyncMock())
    monkeypatch.setattr(CodexSession, "clean_terminals", AsyncMock())

    async def check() -> None:
        async with codex.open_session(session_spec(RouteEnv(), tmp_path)):
            raise TimeoutError("caller")

    with pytest.raises(TimeoutError, match="caller"):
        asyncio.run(check())


def test_completed_turn_discards_unanswered_questions(tmp_path: Path) -> None:
    from delegate.harnesses import codex_protocol as wire

    session = CodexSession(Mock(), session_spec(RouteEnv(), tmp_path))
    session.native_id = NativeSessionId("thread")
    session.questions(
        1,
        wire.parse(
            wire.UserInputParams,
            {
                "threadId": "thread",
                "turnId": "old",
                "itemId": "item",
                "questions": [{"id": "q", "header": "h", "question": "q"}],
            },
        ),
    )
    session.turn_completed({"threadId": "thread", "turn": {"id": "old", "status": "completed"}})
    assert not session.turns


def test_old_completion_keeps_next_turn_file_approval_details(tmp_path: Path) -> None:
    from delegate.types import Approval

    async def check() -> None:
        session = CodexSession(Mock(), session_spec(RouteEnv(), tmp_path))
        session.native_id = NativeSessionId("thread")
        session.item_started(
            {
                "threadId": "thread",
                "turnId": "new",
                "item": {"type": "fileChange", "id": "file", "changes": [{"path": "next.txt"}]},
            }
        )
        session.turn_completed({"threadId": "thread", "turn": {"id": "old", "status": "completed"}})
        await session.serve(
            2,
            "item/fileChange/requestApproval",
            {"threadId": "thread", "turnId": "new", "itemId": "file"},
        )
        session.queue.get_nowait()
        approval = session.queue.get_nowait()
        assert isinstance(approval, Approval)
        assert approval.detail == "next.txt"

    asyncio.run(check())


def test_fixture_scrubber_removes_account_plan() -> None:
    from test_codex_replay import scrub

    assert scrub({"planType": "example-plan"}) == {"planType": None}


def test_reader_handles_record_failure_at_eof(tmp_path: Path) -> None:
    async def check() -> None:
        process = Mock()
        process.stdout.readline = AsyncMock(return_value=b"")
        process.wait = AsyncMock(return_value=0)
        tee = Mock()
        tee.write.side_effect = OSError("record")
        session = CodexSession(process, session_spec(RouteEnv(), tmp_path), tee)
        await session.read()
        assert await session.queue.get() == HarnessFailed(kind="protocol")
        assert session.closed == HarnessFailed(kind="protocol")

    asyncio.run(check())
