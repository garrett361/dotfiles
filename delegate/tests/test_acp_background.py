import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from delegate.harnesses import acp
from delegate.harnesses.prime_agent import PrimeAgentWorker
from delegate.types import HarnessFailed, TurnEnded
from tests.test_acp_lifecycle import session_for


def recording(name: str, harness: str = "prime-agent") -> list[dict]:
    path = Path(__file__).parent / "fixtures" / harness / f"{name}.jsonl"
    return [json.loads(line)["frame"] for line in path.read_text().splitlines()[1:]]


@pytest.mark.parametrize("name", ["same-cell", "new-cell"])
def test_reawaited_command_settles(tmp_path: Path, name: str) -> None:
    async def run() -> None:
        session = session_for(tmp_path)
        session.worker = PrimeAgentWorker()
        turn = acp.Turn("t", None)
        turn.open = 1
        session.turn = turn
        for frame in recording(name):
            if frame.get("method") == "session/update":
                update = frame["params"]["update"]
                session.update(update)
                if update.get("sessionUpdate") == "tool_call_update":
                    assert turn.background_pending or update.get("status") == "in_progress"
            elif frame.get("result", {}).get("stopReason"):
                session.conn = SimpleNamespace(send_request=AsyncMock(return_value=frame["result"]))
                await session.run_prompt(turn, "run")
        assert turn.done.is_set()
        events = []
        while not session.queue.empty():
            events.append(session.queue.get_nowait())
        assert sum(isinstance(event, TurnEnded) for event in events) == 1

    asyncio.run(run())


@pytest.mark.parametrize("followup_tool", [True, False])
def test_continuation_keeps_final_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, followup_tool: bool
) -> None:
    from delegate.types import Message

    async def run() -> None:
        async with asyncio.TaskGroup() as group:
            session = session_for(tmp_path)
            session.group = group
            session.worker = PrimeAgentWorker()
            turn = acp.Turn("t", None)
            turn.open = 1
            session.turn = turn
            after_prompt = False
            for frame in recording("background"):
                if frame.get("method") == "session/update":
                    update = frame["params"]["update"]
                    if after_prompt and not followup_tool:
                        sequence = (
                            update.get("_meta", {})
                            .get("ai.primeintellect.prime-agent", {})
                            .get("eventSequence", 0)
                        )
                        if sequence < 250:
                            continue
                    session.update(update)
                    assert not turn.done.is_set()
                    await asyncio.sleep(0)
                elif frame.get("result", {}).get("stopReason"):
                    session.conn = SimpleNamespace(
                        send_request=AsyncMock(return_value=frame["result"])
                    )
                    await session.run_prompt(turn, "run")
                    after_prompt = True
            await asyncio.wait_for(turn.done.wait(), 1)
            events = []
            while not session.queue.empty():
                events.append(session.queue.get_nowait())
            answers = [event.text for event in events if isinstance(event, Message)]
            assert "RESULT42" in answers[-1] and "CHECKED" in answers[-1]
            assert sum(isinstance(event, TurnEnded) for event in events) == 1

    monkeypatch.setattr(acp, "BACKGROUND_QUIET_S", 0.01, raising=False)
    asyncio.run(run())


@pytest.mark.parametrize("covering_report", [True, False])
def test_held_turn_retains_recorded_continuation_usage(
    tmp_path: Path, covering_report: bool
) -> None:
    async def run() -> None:
        group = asyncio.TaskGroup()
        await group.__aenter__()
        session = session_for(tmp_path)
        session.group = group
        turn = acp.Turn("t", None)
        turn.open = 1
        session.turn = turn
        frames = recording("background", "agy")
        first = next(
            frame["result"] for frame in frames if frame.get("result", {}).get("stopReason")
        )
        session.conn = SimpleNamespace(send_request=AsyncMock(return_value=first))
        turn.background_pending = True
        await session.run_prompt(turn, "run")
        updates = [
            frame["params"]["update"] for frame in frames if frame.get("method") == "session/update"
        ]
        last = next(
            update for update in reversed(updates) if update.get("sessionUpdate") == "usage_update"
        )
        session.update(last)
        expected = (
            first["usage"]["outputTokens"]
            + last["_meta"]["antigravity"]["turnUsage"]["outputTokens"]
        )
        if covering_report:
            turn.open = 1
            final = next(
                frame["result"]
                for frame in reversed(frames)
                if frame.get("result", {}).get("stopReason")
            )
            session.conn = SimpleNamespace(send_request=AsyncMock(return_value=final))
            await session.run_prompt(turn, "continuation")
        session.finish(turn)
        await group.__aexit__(None, None, None)
        events = []
        while not session.queue.empty():
            events.append(session.queue.get_nowait())
        ended = next(event for event in events if isinstance(event, TurnEnded))
        assert ended.usage is not None and ended.usage.output_tokens == expected

    asyncio.run(run())


@pytest.mark.parametrize("completes", [True, False])
def test_agy_held_tool_has_a_bounded_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, completes: bool
) -> None:
    async def run() -> None:
        async with asyncio.TaskGroup() as group:
            session = session_for(tmp_path)
            session.group = group
            turn = acp.Turn("t", None)
            session.turn = turn
            turn.background_pending = True
            updates = [
                frame["params"]["update"]
                for frame in recording("background", "agy")
                if frame.get("method") == "session/update"
            ]
            tool = next(update for update in updates if update.get("sessionUpdate") == "tool_call")
            session.update(tool)
            if completes:
                done = next(
                    update
                    for update in updates
                    if update.get("toolCallId") == tool["toolCallId"]
                    and update.get("status") == "completed"
                )
                session.update(done)
            group.create_task(session.watch_activity(turn, 0.05))
            try:
                await asyncio.wait_for(turn.done.wait(), 1)
            except TimeoutError:
                turn.done.set()
                pytest.fail("held tool did not reach its inactivity deadline")
            events = []
            while not session.queue.empty():
                events.append(session.queue.get_nowait())
            ended = next(event for event in events if isinstance(event, TurnEnded))
            assert ended.outcome == ("completed" if completes else "failed")

    monkeypatch.setattr(acp, "BACKGROUND_QUIET_S", 0.005)
    asyncio.run(run())


def test_recorded_report_survives_background_acknowledgement(tmp_path: Path) -> None:
    from delegate.machine import step
    from delegate.types import TurnStarted
    from tests.test_machine import CAPS, UNSTARTED

    async def run() -> None:
        path = Path(__file__).parent / "fixtures/dogfood/continuation-report.jsonl"
        messages = [json.loads(line)["text"] for line in path.read_text().splitlines()]
        session = session_for(tmp_path)
        session.worker = PrimeAgentWorker()
        turn = acp.Turn("t", None)
        turn.open = 1
        session.turn = turn
        state, _ = step(UNSTARTED, TurnStarted(turn_id="t"), CAPS)
        for index, text in enumerate(messages):
            if index == 2:
                turn.open = 0
                turn.background_pending = True
            session.update(
                {
                    "sessionUpdate": "agent_message_chunk",
                    "messageId": str(index),
                    "content": {"type": "text", "text": text},
                }
            )
            session.flush(turn)
            while not session.queue.empty():
                state, _ = step(state, session.queue.get_nowait(), CAPS)
        state, _ = step(state, TurnEnded(turn_id="t", outcome="completed", usage=None), CAPS)
        assert state.task.result == messages[1] + "\n\n" + messages[2]
        assert messages[0] not in state.task.result

    asyncio.run(run())


async def held_session(
    tmp_path: Path, group: asyncio.TaskGroup
) -> tuple[acp.AcpSession, acp.Turn, list[dict]]:
    """A recorded prime-agent prompt that settled with its command still running."""
    session = session_for(tmp_path)
    session.group = group
    session.worker = PrimeAgentWorker()
    turn = acp.Turn("t", None)
    turn.open = 1
    session.turn = turn
    frames = recording("background")
    settled = next(i for i, frame in enumerate(frames) if frame.get("result", {}).get("stopReason"))
    for frame in frames[:settled]:
        if frame.get("method") == "session/update":
            session.update(frame["params"]["update"])
    session.conn = SimpleNamespace(send_request=AsyncMock(return_value=frames[settled]["result"]))
    await session.run_prompt(turn, "run")
    assert not turn.done.is_set()
    continuation = [
        frame["params"]["update"]
        for frame in frames[settled + 1 :]
        if frame.get("method") == "session/update"
    ]
    return session, turn, continuation


def drained(session: acp.AcpSession) -> list:
    events = []
    while not session.queue.empty():
        events.append(session.queue.get_nowait())
    return events


def test_a_continuation_seen_only_as_its_usage_settles_the_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        async with asyncio.TaskGroup() as group:
            session, turn, continuation = await held_session(tmp_path, group)
            closing = [u for u in continuation if u.get("sessionUpdate") == "usage_update"][-1]
            session.update(closing)
            try:
                await asyncio.wait_for(turn.done.wait(), 1)
            except TimeoutError:
                turn.done.set()
                pytest.fail("the continuation's closing usage left the turn held")
            ended = [event for event in drained(session) if isinstance(event, TurnEnded)]
            assert [event.outcome for event in ended] == ["completed"]

    monkeypatch.setattr(acp, "BACKGROUND_QUIET_S", 0.01)
    asyncio.run(run())


def test_idle_session_info_does_not_cancel_settlement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.types import Message

    async def run() -> None:
        async with asyncio.TaskGroup() as group:
            session, turn, continuation = await held_session(tmp_path, group)
            for update in continuation:
                session.update(update)
            for update in [frame["params"]["update"] for frame in recording("idle-info")]:
                session.update(update)
            try:
                await asyncio.wait_for(turn.done.wait(), 1)
            except TimeoutError:
                turn.done.set()
                pytest.fail("an idle session_info_update cancelled the quiet settlement")
            events = drained(session)
            answers = [event.text for event in events if isinstance(event, Message)]
            assert "RESULT42" in answers[-1]
            assert sum(isinstance(event, TurnEnded) for event in events) == 1

    monkeypatch.setattr(acp, "BACKGROUND_QUIET_S", 0.05)
    asyncio.run(run())


def test_a_silent_hold_ends_after_its_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.types import Message

    async def run() -> None:
        async with asyncio.TaskGroup() as group:
            monkeypatch.setattr(PrimeAgentWorker, "hold_limit_s", 0.01)
            session, turn, _ = await held_session(tmp_path, group)
            started = asyncio.Event()
            now = 0.0

            def clock() -> float:
                started.set()
                return now

            turn.activity_at = 0
            monkeypatch.setattr(acp, "time", SimpleNamespace(monotonic=clock))
            await asyncio.wait_for(started.wait(), 1)
            started.clear()
            now = turn.activity_at = 0.01
            await asyncio.wait_for(started.wait(), 1)
            assert not turn.done.is_set()
            now = 0.02
            await asyncio.wait_for(turn.done.wait(), 1)
            events = drained(session)
            assert [event.text for event in events if isinstance(event, Message)] == ["STARTED"]
            ended = [event for event in events if isinstance(event, TurnEnded)]
            assert [event.outcome for event in ended] == ["failed"]
            assert HarnessFailed(kind="silence_expired") in events

    asyncio.run(run())


@pytest.mark.parametrize("method", [True, False])
def test_a_steer_on_a_held_turn_reaches_the_worker_as_a_prompt(
    tmp_path: Path, method: bool
) -> None:
    async def run() -> None:
        async with asyncio.TaskGroup() as group:
            session, turn, _ = await held_session(tmp_path, group)
            sent: list[tuple[str, dict]] = []
            requested = asyncio.Event()
            reply = {"stopReason": "end_turn"}

            async def send_request(name: str, params: dict) -> dict:
                sent.append((name, params))
                requested.set()
                return reply if name == "session/prompt" else {}

            session.conn = SimpleNamespace(send_request=send_request)
            steering = (
                acp.MethodSteering(session, "_session/steering", "injected")
                if method
                else acp.PromptSteering(session)
            )
            assert await steering.steer_turn(turn.id, "next") == "prompt"
            await asyncio.wait_for(requested.wait(), 1)
            assert [name for name, _ in sent] == ["session/prompt"]
            assert sent[0][1]["prompt"] == [{"type": "text", "text": "next"}]
            turn.done.set()

    asyncio.run(run())
