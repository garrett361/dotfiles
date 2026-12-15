import asyncio
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from delegate.harnesses import codex_protocol as wire
from delegate.harnesses.codex import CodexSession
from delegate.prompts.keys import PromptKey
from delegate.prompts.render import render
from delegate.types import Message, NativeSessionId, TurnEnded
from tests.test_codex_replay import SCENARIOS, spec


def recorded_frames() -> list[dict]:
    path = Path(__file__).parent / "fixtures/codex/background.jsonl"
    return [
        entry["frame"]
        for line in path.read_text().splitlines()
        if (entry := json.loads(line)).get("type") == "emit_inbound" and "method" in entry["frame"]
    ]


def test_recorded_background_terminal_holds_task_until_continuation(tmp_path: Path) -> None:
    async def run() -> None:
        session = CodexSession(SimpleNamespace(pid=123), spec(SCENARIOS["start"], tmp_path, {}))
        events = []
        for frame in recorded_frames():
            params = frame.get("params", {})
            if frame["method"] == "turn/started":
                session.native_id = NativeSessionId(params["threadId"])
            if (
                frame["method"] == "item/completed"
                and params.get("item", {}).get("type") == "commandExecution"
            ):
                break
            await session.dispatch(frame)
            while not session.queue.empty():
                events.append(session.queue.get_nowait())
        assert not any(isinstance(event, TurnEnded) for event in events)
        assert session.turn is None
        assert [event.text for event in events if isinstance(event, Message)][-1] == "STARTED"

    asyncio.run(run())


def background_session(tmp_path: Path) -> CodexSession:
    template = render(
        PromptKey.BACKGROUND_COMPLETED,
        audience_harness=None,
        prompts_dir=None,
        exit="{exit}",
        command="{command}",
        output="{output}",
    )
    settings = replace(
        spec(SCENARIOS["start"], tmp_path, {}),
        background_completed=template,
        background_output=render(
            PromptKey.BACKGROUND_OUTPUT, audience_harness=None, prompts_dir=None, output="{output}"
        ),
    )
    return CodexSession(SimpleNamespace(pid=123), settings)


async def replay(session: CodexSession, *, complete: bool = True) -> None:
    for frame in recorded_frames():
        params = frame.get("params", {})
        if frame["method"] == "turn/started":
            session.native_id = NativeSessionId(params["threadId"])
        if (
            not complete
            and frame["method"] == "item/completed"
            and params.get("item", {}).get("type") == "commandExecution"
        ):
            break
        await session.dispatch(frame)


def test_continuation_sends_t3_prompt_and_preserves_usage_and_schema(tmp_path: Path) -> None:
    async def run() -> None:
        session = background_session(tmp_path)
        schema = {
            "type": "object",
            "properties": {"result": {"type": "string"}},
            "required": ["result"],
            "additionalProperties": False,
        }
        session.output_schema = schema
        received = asyncio.Event()

        async def start(method: str, params: wire.TurnStartParams, result: type) -> wire.TurnResult:
            assert method == "turn/start"
            assert (
                params.input[0].text == "Background command completed (exit 0): "
                "/bin/zsh -lc 'sleep 25; echo CODEX42'\n\nOutput tail:\nCODEX42"
            )
            assert params.outputSchema == schema
            assert params.effort == "low"
            session.turn_started(
                {
                    "threadId": session.native_id,
                    "turn": {"id": "continuation", "status": "inProgress"},
                }
            )
            session.item_completed(
                {
                    "threadId": session.native_id,
                    "turnId": "continuation",
                    "item": {"type": "agentMessage", "id": "answer", "text": "CODEX42"},
                }
            )
            session.turn_completed(
                {
                    "threadId": session.native_id,
                    "turn": {"id": "continuation", "status": "completed"},
                }
            )
            received.set()
            return wire.TurnResult(turn=wire.Turn(id="continuation", status="completed"))

        session.must = AsyncMock(side_effect=start)
        async with asyncio.TaskGroup() as group:
            worker = group.create_task(session.continue_background())
            await replay(session)
            await asyncio.wait_for(received.wait(), 1)
            worker.cancel()
        from delegate.machine import step
        from tests.test_machine import CAPS, UNSTARTED

        state = UNSTARTED
        events = []
        while not session.queue.empty():
            event = session.queue.get_nowait()
            events.append(event)
            state, _ = step(state, event, CAPS)
        assert state.task.status == "completed"
        assert state.task.result == "STARTED\n\nCODEX42"
        assert state.task.usage.input_tokens == 27461
        assert not state.task.live_usage
        assert [event.turn_id for event in events if isinstance(event, TurnEnded)] == [
            "id-3",
            "continuation",
        ]
        assert session.must.await_count == 1
        assert session.turn is None
        assert not session.commands and not session.turns

    asyncio.run(run())


def test_interrupt_held_turn_cleans_terminals_without_continuing(tmp_path: Path) -> None:
    async def run() -> None:
        session = background_session(tmp_path)
        session.request = AsyncMock()
        session.must = AsyncMock()
        await replay(session, complete=False)
        await session.interrupt()
        completion = recorded_frames()[-1]
        await session.dispatch(completion)
        assert not session.background_ready.is_set()
        assert session.held is None
        session.request.assert_awaited_once()
        assert session.request.call_args.args[0] == "thread/backgroundTerminals/clean"
        session.must.assert_not_called()
        events = []
        while not session.queue.empty():
            events.append(session.queue.get_nowait())
        assert [event.outcome for event in events if isinstance(event, TurnEnded)] == [
            "interrupted"
        ]

    asyncio.run(run())


def test_duplicate_turn_end_does_not_release_held_task(tmp_path: Path) -> None:
    async def run() -> None:
        session = background_session(tmp_path)
        await replay(session)
        end = next(frame for frame in recorded_frames() if frame["method"] == "turn/completed")
        await session.dispatch(end)
        events = []
        while not session.queue.empty():
            events.append(session.queue.get_nowait())
        assert not any(isinstance(event, TurnEnded) for event in events)

    asyncio.run(run())


def test_interrupt_during_continuation_start_interrupts_new_turn(tmp_path: Path) -> None:
    async def run() -> None:
        session = background_session(tmp_path)
        started = asyncio.Event()
        release = asyncio.Event()
        cleaned = asyncio.Event()

        async def start(*args: object) -> wire.TurnResult:
            started.set()
            await release.wait()
            session.turn_started(
                {"threadId": session.native_id, "turn": {"id": "next", "status": "inProgress"}}
            )
            return wire.TurnResult(turn=wire.Turn(id="next", status="inProgress"))

        async def request(method: str, *args: object) -> None:
            if method == "turn/interrupt":
                cleaned.set()

        session.must = AsyncMock(side_effect=start)
        session.request = AsyncMock(side_effect=request)
        async with asyncio.TaskGroup() as group:
            worker = group.create_task(session.continue_background())
            await replay(session)
            await asyncio.wait_for(started.wait(), 1)
            await session.interrupt()
            release.set()
            await asyncio.wait_for(cleaned.wait(), 0.1)
            worker.cancel()

    asyncio.run(run())


def test_multiple_commands_continue_once_after_all_complete(tmp_path: Path) -> None:
    async def run() -> None:
        session = background_session(tmp_path)
        await replay(session, complete=False)
        session.commands[("id-3", "second")] = wire.CommandItem(
            type="commandExecution", id="second", command="second"
        )
        first = recorded_frames()[-1]
        await session.dispatch(first)
        assert not session.background_ready.is_set()
        second = json.loads(json.dumps(first))
        second["params"]["item"]["id"] = "second"
        await session.dispatch(second)
        assert session.background_ready.is_set()
        await session.dispatch(second)
        assert len(session.background_results) == 2

    asyncio.run(run())


def test_failed_continuation_request_reports_failure(tmp_path: Path) -> None:
    async def run() -> None:
        from delegate.harnesses.codex import RpcError
        from delegate.types import HarnessFailed

        session = background_session(tmp_path)
        session.must = AsyncMock(side_effect=RpcError("refused"))
        async with asyncio.TaskGroup() as group:
            worker = group.create_task(session.continue_background())
            await replay(session)
            async with asyncio.timeout(1):
                while not isinstance(event := await session.queue.get(), HarnessFailed):
                    pass
            assert event.kind == "protocol"
            worker.cancel()

    asyncio.run(run())


def test_t3_empty_output_omits_output_heading(tmp_path: Path) -> None:
    async def run() -> None:
        session = background_session(tmp_path)
        await replay(session, complete=False)
        frame = recorded_frames()[-1]
        frame["params"]["item"]["aggregatedOutput"] = ""
        await session.dispatch(frame)
        called = asyncio.Event()

        async def prompt(text: str, schema: object) -> None:
            assert (
                text
                == "Background command completed (exit 0): /bin/zsh -lc 'sleep 25; echo CODEX42'"
            )
            called.set()

        session.prompt = AsyncMock(side_effect=prompt)
        async with asyncio.TaskGroup() as group:
            worker = group.create_task(session.continue_background())
            await asyncio.wait_for(called.wait(), 1)
            worker.cancel()

    asyncio.run(run())


def test_session_close_stops_continuation_before_terminal_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.harnesses import codex

    async def run() -> None:
        session = background_session(tmp_path)
        active = asyncio.Event()
        stopped = asyncio.Event()

        async def continuation() -> None:
            active.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        async def clean() -> None:
            assert stopped.is_set()

        session.read = AsyncMock(side_effect=asyncio.Event().wait)
        session.start = AsyncMock()
        session.continue_background = continuation
        session.clean_terminals = clean
        monkeypatch.setattr(codex, "spawn", AsyncMock(return_value=session.process))
        monkeypatch.setattr(codex, "end", AsyncMock())
        monkeypatch.setattr(codex, "CodexSession", lambda *args: session)
        async with codex.open_session(session.spec):
            await active.wait()

    asyncio.run(run())
