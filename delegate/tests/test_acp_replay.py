"""The real ACP worker roles against recorded agy and prime-agent sessions, in T3's replay form."""

import asyncio
import json
import stat
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from delegate.config import Target
from delegate.harnesses.acp import AcpWorker
from delegate.harnesses.agy import AgyWorker
from delegate.harnesses.base import Session, SessionSpec
from delegate.harnesses.prime_agent import PrimeAgentWorker
from delegate.routes.base import RouteEnv
from delegate.types import (
    Answer,
    Approval,
    Decision,
    Event,
    HarnessError,
    HarnessFailed,
    Message,
    NativeSessionId,
    Question,
    RuntimeMode,
    ToolCall,
    TurnEnded,
    TurnStarted,
)

FIXTURES = Path(__file__).parent / "fixtures"
REPLAY = Path(__file__).parent / "acp_replay.py"
EVENT_TIMEOUT_S = 10.0
PERMISSION_ROUND_TRIP_S = 0.5
AGY_MODEL = "gemini-3.1-pro"
SCRUBBED_MODEL = "<private>"
TRANSLATED = RouteEnv(base_url="http://127.0.0.1:9", api_key="local")

React = Callable[[Session, Event], object]


def frames(harness: str, scenario: str) -> list[dict]:
    lines = (FIXTURES / harness / f"{scenario}.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines[1:]]


def sent(harness: str, scenario: str, method: str) -> list[dict]:
    """The params of each request the client sent with method, in the recording's order."""
    return [
        entry["frame"]["params"]
        for entry in frames(harness, scenario)
        if entry["type"] == "expect_outbound" and entry["frame"].get("method") == method
    ]


def prompt_texts(harness: str, scenario: str, method: str = "session/prompt") -> list[str]:
    return [params["prompt"][0]["text"] for params in sent(harness, scenario, method)]


def launcher(tmp_path: Path, harness: str, scenario: str) -> str:
    path = tmp_path / "agent"
    fixture = FIXTURES / harness / f"{scenario}.jsonl"
    path.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{REPLAY}" "{fixture}" "$@"\n')
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def spec_for(
    tmp_path: Path,
    harness: str,
    model: str,
    route: RouteEnv,
    mode: RuntimeMode = "full-access",
    resume: str | None = None,
) -> SessionSpec:
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "DG_REPLAY_LOG": str(tmp_path / "replay.log"),
        "DG_STATE_DIR": str(tmp_path / "state"),
    }
    return SessionSpec(
        target=Target(name="t", harness=harness, model=model),
        cwd=tmp_path,
        env=env,
        route=route,
        runtime_mode=mode,
        interaction_mode="default",
        resume=NativeSessionId(resume) if resume else None,
    )


async def turn(session: Session, text: str, react: React | None = None) -> list[Event]:
    """Prompt once and collect the events up to the turn's end or the session's failure."""
    found: list[Event] = []
    await session.prompt(text, None)
    events = aiter(session.events())
    while True:
        event = await asyncio.wait_for(anext(events), EVENT_TIMEOUT_S)
        found.append(event)
        if react is not None:
            reaction = react(session, event)
            if asyncio.iscoroutine(reaction):
                await reaction
        if isinstance(event, TurnEnded) or (
            isinstance(event, HarnessFailed) and event.kind == "crashed"
        ):
            return found


async def replay(
    tmp_path: Path,
    worker: AcpWorker,
    spec: SessionSpec,
    text: str,
    react: React | None = None,
) -> list[Event]:
    async with worker.open(spec) as session:
        return await turn(session, text, react)


def misses(tmp_path: Path) -> list[str]:
    log = tmp_path / "replay.log"
    lines = log.read_text().splitlines() if log.exists() else []
    return [line for line in lines if not line.startswith("stop ")]


def agy(tmp_path: Path, scenario: str) -> AgyWorker:
    return AgyWorker(binary=launcher(tmp_path, "agy", scenario))


def prime_agent(tmp_path: Path, scenario: str) -> PrimeAgentWorker:
    return PrimeAgentWorker(binary=launcher(tmp_path, "prime-agent", scenario))


def kinds(events: list[Event]) -> list[str]:
    return [type(event).__name__ for event in events]


def test_agy_start_reports_the_reply_and_the_turns_usage(tmp_path: Path) -> None:
    spec = spec_for(tmp_path, "agy", AGY_MODEL, TRANSLATED)
    events = asyncio.run(
        replay(tmp_path, agy(tmp_path, "start"), spec, prompt_texts("agy", "start")[0])
    )
    assert kinds(events) == ["TurnStarted", "UsageUpdated", "Message", "TurnEnded"]
    assert isinstance(events[2], Message) and events[2].text == "pong"
    ended = events[-1]
    assert isinstance(ended, TurnEnded) and ended.outcome == "completed"
    reported = next(
        entry["frame"]["result"]["usage"]
        for entry in frames("agy", "start")
        if entry["frame"].get("method") == "session/prompt" and "result" in entry["frame"]
    )
    assert ended.usage is not None
    assert ended.usage.input_tokens == reported["inputTokens"] + reported["cachedReadTokens"]
    assert ended.usage.output_tokens == reported["outputTokens"]
    assert ended.usage.billing == "metered" and ended.usage.reported_cost_usd is None
    assert misses(tmp_path) == []


def test_agy_question_is_asked_and_the_chosen_label_is_sent_as_its_value(tmp_path: Path) -> None:
    asked: list[Question] = []

    async def answer(session: Session, event: Event) -> None:
        if isinstance(event, Question):
            asked.append(event)
            await session.respond(Answer(request_id=event.request_id, choice="Red"))

    spec = spec_for(tmp_path, "agy", AGY_MODEL, TRANSLATED)
    text = prompt_texts("agy", "question")[0]
    events = asyncio.run(replay(tmp_path, agy(tmp_path, "question"), spec, text, answer))
    assert [question.choices for question in asked] == [("Red", "Blue")]
    assert isinstance(events[-1], TurnEnded) and events[-1].outcome == "completed"
    assert any(isinstance(e, Message) and e.text == "Red" for e in events)
    assert misses(tmp_path) == []


@pytest.mark.parametrize("mode", ["approval-required", "auto-accept-edits", "auto"])
def test_agy_asks_dg_before_a_command_when_runtime_requires_approval(
    tmp_path: Path, mode: RuntimeMode
) -> None:
    asked: list[Approval] = []

    async def approve(session: Session, event: Event) -> None:
        if isinstance(event, Approval):
            asked.append(event)
            await session.respond(Decision(request_id=event.request_id, verdict="allow_once"))

    spec = spec_for(tmp_path, "agy", AGY_MODEL, TRANSLATED, mode=mode)
    text = prompt_texts("agy", "approval")[0]
    events = asyncio.run(replay(tmp_path, agy(tmp_path, "approval"), spec, text, approve))
    assert [approval.action for approval in asked] == ["echo hi > made.txt"]
    assert isinstance(events[-1], TurnEnded) and events[-1].outcome == "completed"
    assert misses(tmp_path) == []


def test_agy_full_access_answers_permission_itself(tmp_path: Path) -> None:
    spec = spec_for(tmp_path, "agy", AGY_MODEL, TRANSLATED)
    text = prompt_texts("agy", "steer")[0]
    steer = prompt_texts("agy", "steer")[1]

    async def join(session: Session, event: Event) -> None:
        if isinstance(event, ToolCall) and session.steering is not None:
            await session.steering.steer_turn(event.turn_id, steer)

    events = asyncio.run(replay(tmp_path, agy(tmp_path, "steer"), spec, text, join))
    assert not any(isinstance(event, Approval) for event in events)
    assert kinds(events).count("TurnStarted") == 1 and kinds(events).count("TurnEnded") == 1
    assert isinstance(events[-1], TurnEnded) and events[-1].outcome == "completed"
    assert any(isinstance(e, Message) and "STEERED" in e.text for e in events)
    assert misses(tmp_path) == []


def test_agy_interrupt_cancels_the_turn(tmp_path: Path) -> None:
    async def stop(session: Session, event: Event) -> None:
        if isinstance(event, ToolCall):
            await asyncio.sleep(PERMISSION_ROUND_TRIP_S)
            await session.interrupt()

    spec = spec_for(tmp_path, "agy", AGY_MODEL, TRANSLATED)
    text = prompt_texts("agy", "interrupt")[0]
    events = asyncio.run(replay(tmp_path, agy(tmp_path, "interrupt"), spec, text, stop))
    assert isinstance(events[-1], TurnEnded) and events[-1].outcome == "interrupted"
    assert misses(tmp_path) == []


def test_agy_resume_reopens_the_session_without_a_new_one(tmp_path: Path) -> None:
    resumed = sent("agy", "resume", "session/resume")[0]["sessionId"]
    spec = spec_for(tmp_path, "agy", AGY_MODEL, TRANSLATED, resume=resumed)
    worker = agy(tmp_path, "resume")

    async def run() -> tuple[str | None, list[Event]]:
        async with worker.open(spec) as session:
            return session.native_id, await turn(session, prompt_texts("agy", "resume")[0])

    native, events = asyncio.run(run())
    assert native == resumed
    assert sent("agy", "resume", "session/new") == []
    assert isinstance(events[-1], TurnEnded) and events[-1].outcome == "completed"
    assert misses(tmp_path) == []


def test_agy_exiting_mid_turn_is_a_crash(tmp_path: Path) -> None:
    spec = spec_for(tmp_path, "agy", AGY_MODEL, TRANSLATED)
    text = prompt_texts("agy", "crash")[0]
    events = asyncio.run(replay(tmp_path, agy(tmp_path, "crash"), spec, text))
    assert events[-1] == HarnessFailed(kind="crashed")
    assert not any(isinstance(event, TurnEnded) for event in events)


def test_agy_refusal_stop_is_a_usage_limit(tmp_path: Path) -> None:
    spec = spec_for(tmp_path, "agy", AGY_MODEL, TRANSLATED)
    text = prompt_texts("agy", "usage_limit")[0]
    events = asyncio.run(replay(tmp_path, agy(tmp_path, "usage_limit"), spec, text))
    assert HarnessFailed(kind="usage_limit") in events
    assert isinstance(events[-1], TurnEnded) and events[-1].outcome == "failed"


def test_prime_agent_start_reports_cost_and_stops_its_daemon_session(tmp_path: Path) -> None:
    spec = spec_for(tmp_path, "prime-agent", SCRUBBED_MODEL, RouteEnv())
    text = prompt_texts("prime-agent", "start")[0]
    events = asyncio.run(replay(tmp_path, prime_agent(tmp_path, "start"), spec, text))
    assert kinds(events) == ["TurnStarted", "UsageUpdated", "Message", "TurnEnded"]
    ended = events[-1]
    assert isinstance(ended, TurnEnded) and ended.usage is not None
    assert ended.usage.reported_cost_usd == 0.0 and ended.usage.reasoning_tokens is None
    assert (tmp_path / "replay.log").read_text().splitlines() == ["stop agent-1"]


def test_prime_agent_steers_through_its_steering_method(tmp_path: Path) -> None:
    steer = prompt_texts("prime-agent", "steer", "_session/steering")[0]

    async def join(session: Session, event: Event) -> None:
        if isinstance(event, ToolCall) and session.steering is not None:
            await session.steering.steer_turn(event.turn_id, steer)

    spec = spec_for(tmp_path, "prime-agent", SCRUBBED_MODEL, RouteEnv())
    text = prompt_texts("prime-agent", "steer")[0]
    events = asyncio.run(replay(tmp_path, prime_agent(tmp_path, "steer"), spec, text, join))
    assert isinstance(events[-1], TurnEnded) and events[-1].outcome == "completed"
    assert misses(tmp_path) == []


def test_prime_agent_interrupt_and_crash(tmp_path: Path) -> None:
    async def stop(session: Session, event: Event) -> None:
        if isinstance(event, ToolCall):
            await session.interrupt()

    spec = spec_for(tmp_path / "a", "prime-agent", SCRUBBED_MODEL, RouteEnv())
    (tmp_path / "a").mkdir()
    text = prompt_texts("prime-agent", "interrupt")[0]
    worker = prime_agent(tmp_path / "a", "interrupt")
    events = asyncio.run(replay(tmp_path / "a", worker, spec, text, stop))
    assert isinstance(events[-1], TurnEnded) and events[-1].outcome == "interrupted"
    (tmp_path / "b").mkdir()
    spec = spec_for(tmp_path / "b", "prime-agent", SCRUBBED_MODEL, RouteEnv())
    text = prompt_texts("prime-agent", "crash")[0]
    events = asyncio.run(replay(tmp_path / "b", prime_agent(tmp_path / "b", "crash"), spec, text))
    assert events[-1] == HarnessFailed(kind="crashed")


@pytest.mark.parametrize(
    ("harness", "worker"),
    [("agy", agy), ("prime-agent", prime_agent)],
)
def test_a_steer_after_the_turn_ended_is_rejected(
    tmp_path: Path, harness: str, worker: Callable[[Path, str], AcpWorker]
) -> None:
    model = AGY_MODEL if harness == "agy" else SCRUBBED_MODEL
    route = TRANSLATED if harness == "agy" else RouteEnv()
    spec = spec_for(tmp_path, harness, model, route)

    async def run() -> None:
        async with worker(tmp_path, "start").open(spec) as session:
            await turn(session, prompt_texts(harness, "start")[0])
            assert session.steering is not None
            with pytest.raises(HarnessError) as error:
                await session.steering.steer_turn("old", "late")
            assert error.value.kind == "steer_rejected"

    asyncio.run(run())


def test_events_start_with_the_turn(tmp_path: Path) -> None:
    spec = spec_for(tmp_path, "agy", AGY_MODEL, TRANSLATED)
    events = asyncio.run(
        replay(tmp_path, agy(tmp_path, "start"), spec, prompt_texts("agy", "start")[0])
    )
    assert isinstance(events[0], TurnStarted)
    assert {event.turn_id for event in events if hasattr(event, "turn_id")} == {events[0].turn_id}


def test_prime_agent_stops_its_session_when_the_model_is_not_offered(tmp_path: Path) -> None:
    spec = spec_for(tmp_path, "prime-agent", "not-offered", RouteEnv())

    async def run() -> None:
        async with prime_agent(tmp_path, "start").open(spec):
            pytest.fail("opened a session on a model the agent does not offer")

    with pytest.raises(HarnessError) as error:
        asyncio.run(run())
    assert error.value.kind == "protocol"
    assert "stop agent-1" in (tmp_path / "replay.log").read_text().splitlines()


def test_acp_accepts_the_per_turn_output_schema(tmp_path: Path) -> None:
    spec = spec_for(tmp_path, "agy", AGY_MODEL, TRANSLATED)

    async def run() -> None:
        async with agy(tmp_path, "start").open(spec) as session:
            await session.prompt(prompt_texts("agy", "start")[0], {"type": "object"})
            async for event in session.events():
                if isinstance(event, TurnEnded):
                    assert event.outcome == "completed"
                    break

    asyncio.run(run())


def test_teardown_settles_pending_replies_before_closing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from acp.connection import Connection

    pending = None
    original = Connection.close

    async def close(connection: Connection) -> None:
        assert pending is not None and pending.done()
        assert pending.result() is None
        await original(connection)

    monkeypatch.setattr(Connection, "close", close)

    async def run() -> None:
        nonlocal pending
        spec = spec_for(tmp_path, "agy", AGY_MODEL, TRANSLATED)
        async with agy(tmp_path, "start").open(spec) as session:
            pending = asyncio.get_running_loop().create_future()
            session.pending["r"] = pending

    asyncio.run(run())


def test_release_runs_after_the_client_cannot_create_more_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = prime_agent(tmp_path, "start")
    release = worker.release

    async def settled_release(session: Session) -> None:
        assert session.process.returncode is not None
        await release(session)

    monkeypatch.setattr(worker, "release", settled_release)
    spec = spec_for(tmp_path, "prime-agent", SCRUBBED_MODEL, RouteEnv())
    asyncio.run(replay(tmp_path, worker, spec, prompt_texts("prime-agent", "start")[0]))
