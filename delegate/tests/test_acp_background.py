import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from delegate.harnesses import acp
from delegate.harnesses.prime_agent import PrimeAgentWorker
from delegate.types import TurnEnded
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
                await asyncio.wait_for(turn.done.wait(), 0.15)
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
