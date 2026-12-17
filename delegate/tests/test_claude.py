"""Claude: the worker role replayed from fixtures and run live, and the orchestrator role."""

import asyncio
import json
import os
import re
import shutil
import signal
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import pytest

from delegate.config import Config, Target
from delegate.delegate import first_prompt
from delegate.env import worker_env
from delegate.harnesses.base import ProcInfo, Session, SessionSpec, WorkerCapabilities
from delegate.harnesses.claude import (
    HOME,
    WORKSPACE,
    ClaudeHarness,
    ClaudeOrchestrator,
    ClaudeSession,
    ClaudeWorker,
    Normalizer,
    Recording,
    Spawned,
    cli_version,
    command,
    permission_mode,
    recorded,
    route_env,
    workspace_paths,
)
from delegate.model import Owner, Thread
from delegate.prompts.keys import PromptKey
from delegate.prompts.render import render
from delegate.routes.base import RouteEnv
from delegate.store import proc_ref
from delegate.targets import DelegateRequest
from delegate.types import (
    RUNTIME_MODES,
    Answer,
    Approval,
    Decision,
    Event,
    HarnessError,
    HarnessFailed,
    InteractionMode,
    Message,
    NativeSessionId,
    Question,
    RuntimeMode,
    TaskId,
    ThreadId,
    ToolCall,
    TurnEnded,
    TurnStarted,
)

FIXTURES = Path(__file__).parent / "fixtures" / "claude"
RECORD_ENV = "DG_RECORD_FIXTURES"
MODEL = "claude-haiku-5-5"
BASE_ENV = ("PATH", "HOME", "USER", "LANG", "TERM", "TMPDIR")
PLACEHOLDER = re.compile(r"<id:\d+>")
RESUMED = NativeSessionId("00000000-0000-4000-8000-000000000001")
SCHEMA = {
    "type": "object",
    "properties": {"verdict": {"enum": ["pass", "fail"]}, "evidence": {"type": "string"}},
    "required": ["verdict", "evidence"],
}

Opener = Callable[[SessionSpec], AbstractAsyncContextManager[Session]]


@dataclass(frozen=True, kw_only=True, slots=True)
class Drive:
    """One scenario run: how to open sessions, how long to wait, and whether processes are real."""

    open: Opener
    first: Opener
    live: bool
    wait_s: float


class Replay:
    """A wire that plays a fixture: each write must match the next expect_outbound."""

    def __init__(self, path: Path, argv: Sequence[str], spec: SessionSpec) -> None:
        lines = path.read_text().splitlines()
        self.entries = deque(json.loads(line) for line in lines[1:])
        self.argv = list(argv)
        home = spec.env.get("HOME", "")
        self.normalize = Normalizer(workspace_paths(spec.cwd, home))
        self.paths = {WORKSPACE: str(spec.cwd), HOME: home}
        self.inbound: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self.mismatches: list[tuple[object, object]] = []

    @property
    def pids(self) -> tuple[int, ...]:
        return ()

    def actual(self, found: re.Match[str]) -> str:
        placeholder = found.group(0)
        bound = next(
            (real for real, mark in self.normalize.ids.items() if mark == placeholder), None
        )
        if bound is None:
            self.normalize.ids[placeholder] = placeholder
            return placeholder
        return bound

    def restore(self, value: object) -> object:
        if isinstance(value, str):
            for placeholder, real in self.paths.items():
                value = value.replace(placeholder, real)
            return PLACEHOLDER.sub(self.actual, value)
        if isinstance(value, list):
            return [self.restore(item) for item in value]
        if isinstance(value, dict):
            return {key: self.restore(item) for key, item in value.items()}
        return value

    def expect(self, frame: Mapping[str, object]) -> None:
        actual = self.normalize(dict(frame))
        entry = self.entries.popleft() if self.entries else None
        if entry is None or entry["type"] != "expect_outbound" or entry["frame"] != actual:
            self.mismatches.append((entry, actual))
            raise AssertionError(entry, actual)
        while self.entries and self.entries[0]["type"] != "expect_outbound":
            entry = self.entries.popleft()
            if entry["type"] == "runtime_exit":
                if entry["status"] != "cancelled":
                    self.inbound.put_nowait(None)
                return
            self.inbound.put_nowait(cast("dict[str, Any]", self.restore(entry["frame"])))

    async def connect(self) -> None:
        self.expect({"type": "spawn", "argv": self.argv})

    async def write(self, data: str) -> None:
        self.expect(json.loads(data))

    async def read_messages(self) -> AsyncIterator[dict[str, Any]]:
        while (frame := await self.inbound.get()) is not None:
            yield frame

    async def close(self) -> None:
        return None

    def is_ready(self) -> bool:
        return True

    async def end_input(self) -> None:
        return None


def base_spec(cwd: Path, env: Mapping[str, str]) -> SessionSpec:
    return SessionSpec(
        target=Target(name="haiku", harness="claude", model=MODEL),
        cwd=cwd,
        env=env,
        route=RouteEnv(),
        runtime_mode="full-access",
        interaction_mode="default",
        plan_captured=render(PromptKey.PLAN_CAPTURED, audience_harness="claude", prompts_dir=None),
    )


async def drive(
    session: Session,
    wait_s: float,
    react: Callable[[Event], Awaitable[None]] | None = None,
) -> list[Event]:
    """Every event until the turn ends, the session fails or its events stop."""
    seen: list[Event] = []
    events = session.events()
    while True:
        try:
            event = await asyncio.wait_for(anext(events), wait_s)
        except StopAsyncIteration:
            return seen
        seen.append(event)
        if react is not None:
            await react(event)
        if isinstance(event, (TurnEnded, HarnessFailed)):
            return seen


def last_text(events: Sequence[Event]) -> str:
    return next(event.text for event in reversed(events) if isinstance(event, Message))


def ended(events: Sequence[Event]) -> TurnEnded:
    found = events[-1]
    assert isinstance(found, TurnEnded), events
    return found


async def start(run: Drive, spec: SessionSpec) -> None:
    async with run.open(spec) as session:
        await session.prompt("Reply with exactly the word PONG.", None)
        events = await drive(session, run.wait_s)
    assert isinstance(events[0], TurnStarted)
    turn = ended(events)
    assert turn.turn_id == events[0].turn_id
    assert turn.outcome == "completed"
    assert "PONG" in last_text(events)
    assert turn.usage is not None
    assert turn.usage.model == MODEL
    assert turn.usage.billing in ("subscription", "metered")
    assert turn.usage.output_tokens > 0
    assert turn.usage.input_tokens >= turn.usage.cache_read_tokens + turn.usage.cache_write_tokens


async def steer(run: Drive, spec: SessionSpec) -> None:
    async with run.open(spec) as session:
        steering = session.steering
        assert steering is not None

        async def react(event: Event) -> None:
            if isinstance(event, ToolCall):
                await steering.steer_turn(
                    event.turn_id, "Also include the word STEERED in your final reply."
                )

        await session.prompt(
            "Use the Bash tool to run exactly `sleep 6`, then reply with the single word DONE.",
            None,
        )
        events = await drive(session, run.wait_s, react)
    assert ended(events).outcome == "completed"
    assert sum(isinstance(event, TurnEnded) for event in events) == 1
    assert "STEERED" in last_text(events)


async def question(run: Drive, spec: SessionSpec) -> None:
    asked: list[Question] = []
    async with run.open(spec) as session:

        async def react(event: Event) -> None:
            if isinstance(event, Question):
                asked.append(event)
                blue = next(choice for choice in event.choices if choice.lower() == "blue")
                await session.respond(Answer(request_id=event.request_id, choice=blue))

        await session.prompt(
            "Use the AskUserQuestion tool to ask me which color I prefer, with the options "
            "red and blue. Then reply with only the color I chose.",
            None,
        )
        events = await drive(session, run.wait_s, react)
    assert len(asked) == 1
    assert asked[0].turn_id == ended(events).turn_id
    assert {choice.lower() for choice in asked[0].choices} == {"red", "blue"}
    assert ended(events).outcome == "completed"
    assert "blue" in last_text(events).lower()


async def approval(run: Drive, spec: SessionSpec) -> None:
    asked: list[Approval] = []
    async with run.open(replace(spec, runtime_mode="approval-required")) as session:

        async def react(event: Event) -> None:
            if isinstance(event, Approval):
                asked.append(event)
                await session.respond(Decision(request_id=event.request_id, verdict="allow_once"))

        await session.prompt(
            "Use the Bash tool to run `touch dg-approved.txt`, then reply with the single word "
            "CREATED.",
            None,
        )
        events = await drive(session, run.wait_s, react)
    assert [(found.action, found.detail) for found in asked] == [("Bash", "touch dg-approved.txt")]
    assert ended(events).outcome == "completed"
    assert "CREATED" in last_text(events)


async def interrupt(run: Drive, spec: SessionSpec) -> None:
    async with run.open(spec) as session:

        async def react(event: Event) -> None:
            if isinstance(event, ToolCall):
                await session.interrupt()

        await session.prompt(
            "Use the Bash tool to run exactly `sleep 30`, then reply with the single word DONE.",
            None,
        )
        events = await drive(session, run.wait_s, react)
    assert ended(events).outcome == "interrupted"


async def resume(run: Drive, spec: SessionSpec) -> None:
    native_id = RESUMED
    if run.live:
        async with run.first(spec) as session:
            await session.prompt(
                "Remember the code word kiwi. Reply with the single word OK.", None
            )
            await drive(session, run.wait_s)
            assert session.native_id is not None
            native_id = session.native_id
    async with run.open(replace(spec, resume=native_id)) as session:
        assert session.native_id == native_id
        await session.prompt("What code word did I give you? Reply with just the word.", None)
        events = await drive(session, run.wait_s)
    assert ended(events).outcome == "completed"
    assert "kiwi" in last_text(events).lower()


async def crash(run: Drive, spec: SessionSpec) -> None:
    async with run.open(spec) as session:

        async def react(event: Event) -> None:
            if isinstance(event, ToolCall):
                for pid in session.pids:
                    os.kill(pid, signal.SIGKILL)

        await session.prompt(
            "Use the Bash tool to run exactly `sleep 30`, then reply with the single word DONE.",
            None,
        )
        events = await drive(session, run.wait_s, react)
    assert any(isinstance(event, ToolCall) for event in events)
    assert not any(isinstance(event, TurnEnded) for event in events)


async def usage_limit(run: Drive, spec: SessionSpec) -> None:
    async with run.open(spec) as session:
        await session.prompt("Reply with exactly the word PONG.", None)
        events = await drive(session, run.wait_s)
    assert events[-1] == HarnessFailed(kind="usage_limit", reset_at=2000000000.0)


async def plan(run: Drive, spec: SessionSpec) -> None:
    async with run.open(replace(spec, interaction_mode="plan")) as session:

        async def react(event: Event) -> None:
            if isinstance(event, Question):
                await session.respond(Answer(request_id=event.request_id, choice=event.choices[0]))

        await session.prompt(
            "Plan how to add a file named NOTES.md whose one line reads hello to this folder. "
            "Keep the plan to two lines, ask nothing, and present it for approval when ready.",
            None,
        )
        events = await drive(session, run.wait_s, react)
    assert ended(events).outcome == "completed"
    assert "NOTES.md" in last_text(events)
    assert not (spec.cwd / "NOTES.md").exists()


async def wake(run: Drive, spec: SessionSpec) -> None:
    async with run.open(spec) as session:
        await session.prompt(
            "Use the Bash tool with run_in_background set to true to run exactly "
            "`sleep 3; echo WOKE`. Do not wait for it: reply with the single word STARTED now.",
            None,
        )
        first = await drive(session, run.wait_s)
        woke = await drive(session, run.wait_s)
    assert ended(first).outcome == "completed"
    assert ended(woke).turn_id != ended(first).turn_id
    assert not any(isinstance(event, TurnStarted) for event in woke)
    assert ended(woke).usage is not None


SCENARIOS: Mapping[str, Callable[[Drive, SessionSpec], Coroutine[Any, Any, None]]] = {
    "start": start,
    "steer": steer,
    "question": question,
    "approval": approval,
    "interrupt": interrupt,
    "resume": resume,
    "crash": crash,
    "usage_limit": usage_limit,
    "plan": plan,
    "wake": wake,
}
LIVE_ONLY_BY_HAND = frozenset({"usage_limit"})


def replay_opener(path: Path, wires: list[Replay]) -> Opener:
    def wire(argv: Sequence[str], spec: SessionSpec) -> Replay:
        found = Replay(path, argv, spec)
        wires.append(found)
        return found

    return ClaudeWorker(wire).open


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_the_worker_role_replays_each_recorded_scenario(name: str, tmp_path: Path) -> None:
    path = FIXTURES / f"{name}.ndjson"
    wires: list[Replay] = []
    opener = replay_opener(path, wires)
    run = Drive(open=opener, first=opener, live=False, wait_s=10.0)
    env = {"PATH": "/usr/bin", "HOME": "/home/you"}
    asyncio.run(SCENARIOS[name](run, base_spec(tmp_path, env)))
    assert [wire.mismatches for wire in wires] == [[]]
    assert not any(entry["type"] == "expect_outbound" for entry in wires[0].entries)


def live_env() -> dict[str, str]:
    return {name: os.environ[name] for name in BASE_ENV if name in os.environ}


@pytest.mark.live
@pytest.mark.parametrize("name", sorted(set(SCENARIOS) - LIVE_ONLY_BY_HAND))
def test_the_worker_role_runs_each_scenario_live(name: str, tmp_path: Path) -> None:
    if shutil.which("claude") is None:
        pytest.skip("claude is not installed")
    record = bool(os.environ.get(RECORD_ENV))

    def wire(argv: Sequence[str], spec: SessionSpec) -> Spawned | Recording:
        spawned = Spawned(argv, spec)
        if not record:
            return spawned
        return Recording(spawned, FIXTURES / f"{name}.ndjson", name, cli_version())

    run = Drive(open=ClaudeWorker(wire).open, first=ClaudeWorker().open, live=True, wait_s=120.0)
    asyncio.run(SCENARIOS[name](run, base_spec(tmp_path, live_env())))


@pytest.mark.live
def test_live_claude_accepts_effort(tmp_path: Path) -> None:
    if shutil.which("claude") is None:
        pytest.skip("claude is not installed")
    effort = os.environ.get("DG_LIVE_EFFORT", "low")
    spec = base_spec(tmp_path, live_env())
    spec = replace(spec, target=replace(spec.target, effort=effort))
    run = Drive(open=ClaudeWorker().open, first=ClaudeWorker().open, live=True, wait_s=120.0)
    asyncio.run(SCENARIOS["start"](run, spec))


def test_spawned_gives_claude_exactly_the_worker_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dumped = tmp_path / "env.json"
    fake = tmp_path / "bin" / "claude"
    fake.parent.mkdir()
    fake.write_text(
        "#!/bin/sh\n"
        f'exec python3 -c \'import json, os; json.dump(dict(os.environ), open("{dumped}", "w"))\'\n'
    )
    fake.chmod(0o755)
    monkeypatch.setenv("DG_TEST_CANARY", "orchestrator-only")
    env = {"PATH": f"{fake.parent}:/usr/bin:/bin", "HOME": str(tmp_path)}
    spec = base_spec(tmp_path, env)

    async def run() -> None:
        spawned = Spawned(["claude", "--version"], spec)
        await spawned.connect()
        assert spawned.process is not None
        await spawned.process.wait()

    asyncio.run(run())
    seen = json.loads(dumped.read_text())
    assert "DG_TEST_CANARY" not in seen
    assert {name: seen[name] for name in env} == env
    assert seen["PWD"] == str(tmp_path)


def test_a_missing_claude_binary_fails_as_not_installed(tmp_path: Path) -> None:
    spec = base_spec(tmp_path, {"PATH": str(tmp_path), "HOME": str(tmp_path)})

    async def run() -> None:
        async with ClaudeWorker().open(spec):
            pass

    with pytest.raises(HarnessError) as caught:
        asyncio.run(run())
    assert caught.value.kind == "not_installed"


@pytest.mark.parametrize(
    ("runtime", "interaction", "expected"),
    [
        ("approval-required", "default", "default"),
        ("auto-accept-edits", "default", "acceptEdits"),
        ("auto", "default", "auto"),
        ("full-access", "default", "bypassPermissions"),
        *[(mode, "plan", "plan") for mode in RUNTIME_MODES],
    ],
)
def test_modes_map_to_permission_modes_as_t3_does(
    runtime: RuntimeMode, interaction: InteractionMode, expected: str, tmp_path: Path
) -> None:
    spec = replace(base_spec(tmp_path, {}), runtime_mode=runtime, interaction_mode=interaction)
    assert permission_mode(spec) == expected


def test_capabilities_match_the_probes(tmp_path: Path) -> None:
    harness = ClaudeHarness(tmp_path)
    assert harness.worker.capabilities("2.1.347") == WorkerCapabilities(
        can_ask_questions=True,
        can_request_approval=True,
        can_resume=True,
        modes=RUNTIME_MODES,
        can_plan=True,
        can_steer="yes",
    )
    caps = harness.orchestrator.capabilities("2.1.347")
    assert caps.runs_background_commands
    assert caps.shell_timeout_s == 600
    assert not caps.sandboxed_shell
    assert not caps.can_receive_push


def proc(pid: int, *argv: str, exe: str = "") -> ProcInfo:
    return ProcInfo(pid=pid, started=0.0, argv=argv, exe=exe)


def test_the_orchestrator_is_a_process_whose_argv0_is_claude_or_claude_pid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CLAUDE_PID", raising=False)
    role = ClaudeOrchestrator(tmp_path)
    versioned = "/home/you/.local/share/claude/versions/2.1.347"
    assert role.is_me(proc(10, "claude"))
    assert role.is_me(proc(11, "/home/you/.local/bin/claude", "--resume", "x"))
    assert not role.is_me(proc(12, "node", "cli.js", exe=versioned))
    assert not role.is_me(proc(13, "/usr/bin/zsh", "-c", "claude"))
    monkeypatch.setenv("CLAUDE_PID", "12")
    assert role.is_me(proc(12, "node", "cli.js"))


def test_the_hook_records_live_modes_by_session_and_plan_keeps_the_last_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    role = ClaudeOrchestrator(tmp_path / "claude")
    session = "e1683299-0000-4000-8000-000000000000"
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "e1683299-0000-4000-8000-00000000ffff")
    me = proc(1, "claude")
    assert role.modes(me, session) == (None, None)
    hook = "pre-tool-use"
    role.on_hook(hook, {"session_id": session, "permission_mode": "acceptEdits"})
    assert role.modes(me, session) == ("auto-accept-edits", "default")
    assert role.modes(me, None) == (None, None)
    role.on_hook(hook, {"session_id": session, "permission_mode": "plan"})
    assert role.modes(me, session) == ("auto-accept-edits", "plan")
    role.on_hook(hook, {"session_id": session, "permission_mode": "bypassPermissions"})
    assert role.modes(me, session) == ("full-access", "default")
    role.on_hook(hook, {"session_id": "../escape", "permission_mode": "default"})
    role.on_hook("post-tool-use", {"session_id": session, "permission_mode": "default"})
    assert role.modes(me, session) == ("full-access", "default")
    assert sorted(path.name for path in (tmp_path / "claude").iterdir()) == [f"{session}.json"]
    assert role.session_env == "CLAUDE_CODE_SESSION_ID"


def test_recordings_keep_only_the_fields_the_worker_reads() -> None:
    init = {
        "type": "system",
        "subtype": "init",
        "session_id": "s",
        "model": MODEL,
        "apiKeySource": "none",
        "mcp_servers": [{"name": "private"}],
        "cwd": "/somewhere",
    }
    assert recorded(init) == {
        "type": "system",
        "subtype": "init",
        "session_id": "s",
        "model": MODEL,
        "apiKeySource": "none",
    }
    assert recorded({"type": "system", "subtype": "hook_started", "hook_name": "x"}) is None
    assert recorded({"type": "user", "message": {"content": "tool output"}}) is None
    response = {
        "type": "control_response",
        "response": {
            "subtype": "success",
            "request_id": "r",
            "response": {"account": {"email": "someone"}},
        },
    }
    assert recorded(response) == {
        "type": "control_response",
        "response": {"subtype": "success", "request_id": "r"},
    }


def test_the_normalizer_numbers_ids_by_first_appearance_and_hides_paths(tmp_path: Path) -> None:
    normalize = Normalizer(workspace_paths(tmp_path / "work", "/home/you"))
    session = "1c98add3-7614-41dc-b7ec-0fd98f379592"
    frames = [
        ["claude", f"--session-id={session}"],
        {"request_id": "req_1_ab12cd34", "path": f"{tmp_path}/work/a.txt", "home": "/home/you/x"},
        {"tool": "toolu_018Jix2uMYCfds3PQidMtuta", "again": session},
    ]
    assert [normalize(frame) for frame in frames] == [
        ["claude", "--session-id=<id:1>"],
        {"request_id": "<id:2>", "path": "<workspace>/a.txt", "home": "<home>/x"},
        {"tool": "<id:3>", "again": "<id:1>"},
    ]


def test_fixtures_hold_no_home_or_workspace_paths() -> None:
    home = str(Path.home())
    for path in FIXTURES.glob("*.ndjson"):
        text = path.read_text()
        assert home not in text, path.name
        assert "/private/var/folders" not in text, path.name


class FakeClient:
    """Stands in for ClaudeSDKClient where a test feeds frames straight to the session."""

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self.wrote = asyncio.Event()

    async def query(self, messages: AsyncIterator[dict[str, Any]]) -> None:
        self.sent += [message async for message in messages]
        self.wrote.set()


def test_the_native_route_keeps_the_users_login_not_an_api_key_from_the_shell(
    tmp_path: Path,
) -> None:
    thread = Thread(
        id=ThreadId("b7e2"),
        target=Target(name="haiku", harness="claude", model=MODEL),
        cwd=tmp_path,
        owner=Owner(proc=proc_ref(), harness="claude", parent_thread=None),
        runtime_mode="auto",
        interaction_mode="default",
        depth=1,
        max_depth=1,
        created=0.0,
    )
    shell = {"PATH": "/usr/bin", "HOME": "/home/you", "ANTHROPIC_API_KEY": "SHELL_VALUE"}
    env = worker_env(ClaudeWorker(), RouteEnv(), thread, TaskId("a41c"), shell)
    assert "ANTHROPIC_API_KEY" not in env
    headers = {"X-One": "first-value", "X-Two": "second-value"}
    route = RouteEnv(api_key="ROUTE_VALUE", headers=headers)
    routed = route_env(replace(base_spec(tmp_path, env), route=route))
    assert routed.env["ANTHROPIC_API_KEY"] == "ROUTE_VALUE"
    assert routed.env["ANTHROPIC_CUSTOM_HEADERS"] == "X-One: first-value\nX-Two: second-value"
    argv = command(routed, NativeSessionId("s"))
    assert not any(value in arg for arg in argv for value in headers.values())


def fed(tmp_path: Path, **changes: str) -> tuple[ClaudeSession, FakeClient]:
    """A session whose frames a test feeds by hand, writing into a FakeClient."""
    spec = replace(base_spec(tmp_path, {}), **changes)
    session = ClaudeSession(spec, NativeSessionId("s"))
    client = FakeClient()
    session.client = cast("Any", client)
    return session, client


def result(*prompts: str, **fields: object) -> dict[str, object]:
    return {"type": "result", "subtype": "success", "user_message_uuids": list(prompts), **fields}


def limit(kind: str, status: str, resets: float | None = None) -> dict[str, object]:
    info = {"status": status, "rateLimitType": kind, "resetsAt": resets}
    return {"type": "rate_limit_event", "rate_limit_info": info}


def spent(output_tokens: int) -> dict[str, object]:
    return {"model_usage_since_last_result": {MODEL: {"outputTokens": output_tokens}}}


async def drained(session: ClaudeSession) -> list[Event]:
    session.stop_events()
    return [event async for event in session.events()]


async def fed_turn(session: ClaudeSession, client: FakeClient, *frames: dict[str, object]) -> str:
    """Prompt once, feed frames naming the prompt as {turn}, and return the prompt's id."""
    await session.prompt("hello", None)
    turn_id = str(client.sent[-1]["uuid"])
    for frame in frames:
        await session.observe(json.loads(json.dumps(frame).replace("{turn}", turn_id)))
    return turn_id


def test_a_steer_claude_drops_after_queuing_is_never_replayed(tmp_path: Path) -> None:
    session, client = fed(tmp_path)

    async def run() -> list[Event]:
        turn_id = await fed_turn(session, client)
        steering = session.steering
        assert steering is not None
        client.wrote.clear()
        async with asyncio.TaskGroup() as group:
            group.create_task(steering.steer_turn(turn_id, "also this"))
            await client.wrote.wait()
            steer_id = client.sent[1]["uuid"]
            await session.observe(
                {"type": "command_lifecycle", "command_uuid": steer_id, "state": "queued"}
            )
        await session.observe(
            {"type": "command_lifecycle", "command_uuid": steer_id, "state": "discarded"}
        )
        assert len(client.sent) == 2
        await session.observe(result(turn_id))
        return await drained(session)

    events = asyncio.run(run())
    assert [type(event) for event in events] == [TurnStarted, TurnEnded]


def test_a_blocking_limit_of_one_type_is_not_cleared_by_another_type(tmp_path: Path) -> None:
    session, client = fed(tmp_path)
    frames = (
        limit("five_hour", "rejected", 2000000000.0),
        limit("seven_day", "allowed_warning"),
        result("{turn}", is_error=True, terminal_reason="blocking_limit"),
    )

    async def run() -> list[Event]:
        await fed_turn(session, client, *frames)
        return await drained(session)

    assert asyncio.run(run())[-1] == HarnessFailed(kind="usage_limit", reset_at=2000000000.0)


def test_a_blocking_limit_without_a_reset_time_leaves_the_reset_unknown(tmp_path: Path) -> None:
    session, client = fed(tmp_path)
    frames = (
        limit("five_hour", "rejected", 2000000000.0),
        limit("seven_day", "rejected"),
        result("{turn}", is_error=True, api_error_status=429, terminal_reason="api_error"),
    )

    async def run() -> list[Event]:
        await fed_turn(session, client, *frames)
        return await drained(session)

    assert asyncio.run(run())[-1] == HarnessFailed(kind="usage_limit", reset_at=None)


def test_a_usage_limit_reports_the_latest_reset_it_saw(tmp_path: Path) -> None:
    session, client = fed(tmp_path)
    rejected = {"status": "rejected", "rateLimitType": "five_hour", "resetsAt": 2000000000.0}
    frames = (
        limit("seven_day", "rejected", 2000003600.0),
        {
            "type": "assistant",
            "error": "rate_limit",
            "api_error_params": {"rate_limit_info": rejected},
            "message": {"content": []},
        },
        result("{turn}", is_error=True, api_error_status=429),
    )

    async def run() -> list[Event]:
        await fed_turn(session, client, *frames)
        return await drained(session)

    assert asyncio.run(run())[-1] == HarnessFailed(kind="usage_limit", reset_at=2000003600.0)


def test_a_turn_that_fails_leaves_no_usage_for_the_next_turn(tmp_path: Path) -> None:
    session, client = fed(tmp_path)

    async def run() -> list[Event]:
        await fed_turn(session, client, result("{turn}", api_error_status=429, **spent(10)))
        await fed_turn(session, client, result("{turn}", **spent(5)))
        return await drained(session)

    ended = asyncio.run(run())[-1]
    assert isinstance(ended, TurnEnded)
    assert ended.usage is not None
    assert ended.usage.output_tokens == 5


def test_a_result_naming_no_prompt_ends_the_current_turn(tmp_path: Path) -> None:
    session, client = fed(tmp_path)

    async def run() -> tuple[str, list[Event]]:
        turn_id = await fed_turn(session, client, {"type": "result", "subtype": "success"})
        return turn_id, await drained(session)

    turn_id, events = asyncio.run(run())
    assert (ended(events).turn_id, ended(events).outcome) == (turn_id, "completed")


def test_a_wake_turn_reports_its_text_and_usage_under_its_own_id(tmp_path: Path) -> None:
    from claude_agent_sdk import PermissionResultDeny, ToolPermissionContext

    session, client = fed(tmp_path)
    wake = (
        {"type": "system", "subtype": "init", "session_id": "s", "model": MODEL},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "WOKE"}]}},
    )

    async def run() -> tuple[str, object, list[Event]]:
        turn_id = await fed_turn(session, client, result("{turn}"))
        for frame in wake:
            await session.observe(frame)
        ask = await session.can_use_tool("Bash", {}, ToolPermissionContext(tool_use_id="t"))
        await session.observe(result(origin={"kind": "task-notification"}, **spent(4)))
        return turn_id, ask, await drained(session)

    turn_id, ask, events = asyncio.run(run())
    assert isinstance(ask, PermissionResultDeny)
    woke, ended = events[-2:]
    assert isinstance(woke, Message) and woke.text == "WOKE"
    assert isinstance(ended, TurnEnded) and ended.turn_id == woke.turn_id != turn_id
    assert ended.outcome == "completed"
    assert ended.usage is not None and ended.usage.output_tokens == 4
    assert sum(isinstance(event, TurnStarted) for event in events) == 1


def test_a_prompt_with_a_schema_sends_only_its_text_and_reads_no_native_output(
    tmp_path: Path,
) -> None:
    session, client = fed(tmp_path)

    async def run() -> list[Event]:
        await session.prompt("hello", SCHEMA)
        turn_id = str(client.sent[0]["uuid"])
        await session.observe(result(turn_id, structured_output={"verdict": "pass"}))
        return await drained(session)

    events = asyncio.run(run())
    assert client.sent[0]["message"]["content"] == "hello"
    assert [type(event) for event in events] == [TurnStarted, TurnEnded]
    spec = base_spec(tmp_path, {})
    assert not any("json-schema" in arg for arg in command(spec, NativeSessionId("s")))


def test_a_malformed_question_fails_the_session_as_drift_and_is_denied(tmp_path: Path) -> None:
    from claude_agent_sdk import PermissionResultDeny, ToolPermissionContext

    session, client = fed(tmp_path)

    async def run() -> tuple[object, list[Event]]:
        await fed_turn(session, client)
        context = ToolPermissionContext(tool_use_id="t")
        ask = await session.can_use_tool("AskUserQuestion", {"questions": "x"}, context)
        return ask, await drained(session)

    ask, events = asyncio.run(run())
    assert isinstance(ask, PermissionResultDeny)
    assert isinstance(events[-1], HarnessFailed) and events[-1].kind == "protocol_drift"


@pytest.mark.parametrize("interaction", ["plan", "default"])
def test_exit_plan_mode_is_denied_with_dgs_stop_message_and_the_plan_is_the_result(
    interaction: str, tmp_path: Path
) -> None:
    from claude_agent_sdk import PermissionResultDeny, ToolPermissionContext

    session, client = fed(tmp_path, interaction_mode=interaction, plan_captured="STOP HERE")

    async def run() -> tuple[object, list[Event]]:
        turn_id = await fed_turn(session, client)
        context = ToolPermissionContext(tool_use_id="t")
        ask = await session.can_use_tool("ExitPlanMode", {"plan": "1. do it"}, context)
        text = {"type": "assistant", "message": {"content": [{"type": "text", "text": "ok"}]}}
        await session.observe(text)
        await session.observe(result(turn_id))
        return ask, await drained(session)

    ask, events = asyncio.run(run())
    assert ask == PermissionResultDeny(message="STOP HERE", interrupt=False)
    assert last_text(events) == "1. do it"
    assert ended(events).outcome == "completed"


def test_a_claude_brief_opens_a_text_block_with_its_first_skill_as_a_command(
    tmp_path: Path,
) -> None:
    req = DelegateRequest(brief="Look at x.", title="t", cwd=tmp_path, skills=("review", "report"))
    target = Target(name="haiku", harness="claude", model=MODEL)
    session, client = fed(tmp_path)
    asyncio.run(session.prompt(first_prompt(req, target, Config()), None))
    sent = client.sent[0]["message"]["content"]
    blocks = [sent] if isinstance(sent, str) else [block["text"] for block in sent]
    assert blocks[-1].startswith("/review\n")
    assert "Use the report skill for this task." in blocks[-1]
    assert blocks[-1].endswith("Look at x.")
    assert "[dg:" not in blocks[0]


def test_recorded_rate_limits_keep_only_whether_they_block_and_a_fixed_reset() -> None:
    overage = {"status": "rejected", "rateLimitType": "five_hour", "resetsAt": 1797332400}
    overage |= {"overageStatus": "allowed", "isUsingOverage": True, "overageInUse": True}
    frame = {"type": "rate_limit_event", "rate_limit_info": overage}
    assert recorded(frame) == {
        "type": "rate_limit_event",
        "rate_limit_info": {
            "status": "allowed",
            "rateLimitType": "five_hour",
            "resetsAt": 2000000000,
        },
    }


def test_recorded_fixtures_hold_no_account_state() -> None:
    for path in FIXTURES.glob("*.ndjson"):
        text = path.read_text()
        assert not re.search(r"overage|isUsingOverage|1797\d{6}", text), path.name


def test_a_changed_sdk_surface_fails_as_protocol_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import claude_agent_sdk

    class Changed:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise TypeError("unexpected keyword argument")

    monkeypatch.setattr(claude_agent_sdk, "ClaudeSDKClient", Changed)
    spec = base_spec(tmp_path, {})

    async def run() -> None:
        async with ClaudeWorker(lambda argv, spec: Tracked()).open(spec):
            pass

    with pytest.raises(HarnessError) as caught:
        asyncio.run(run())
    assert caught.value.kind == "protocol_drift"


class Tracked:
    """A wire that only notes whether it was closed."""

    def __init__(self) -> None:
        self.closed = False

    @property
    def pids(self) -> tuple[int, ...]:
        return ()

    async def connect(self) -> None:
        return None

    async def write(self, data: str) -> None:
        return None

    async def read_messages(self) -> AsyncIterator[dict[str, Any]]:
        await asyncio.Event().wait()
        yield {}

    async def close(self) -> None:
        self.closed = True

    def is_ready(self) -> bool:
        return True

    async def end_input(self) -> None:
        return None


def test_a_session_that_fails_to_start_closes_its_wire(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLAUDE_CODE_STREAM_CLOSE_TIMEOUT", "not-a-number")
    wire = Tracked()
    spec = base_spec(tmp_path, {})

    async def run() -> None:
        async with ClaudeWorker(lambda argv, spec: wire).open(spec):
            pass

    with pytest.raises(HarnessError):
        asyncio.run(run())
    assert wire.closed


def test_closing_an_exited_claude_signals_no_process_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "bin" / "claude"
    fake.parent.mkdir()
    fake.write_text("#!/bin/sh\nexit 0\n")
    fake.chmod(0o755)
    signalled: list[int] = []
    monkeypatch.setattr(os, "killpg", lambda group, sig: signalled.append(group))
    spec = base_spec(tmp_path, {"PATH": f"{fake.parent}:/usr/bin:/bin"})

    async def run() -> None:
        spawned = Spawned(["claude"], spec)
        await spawned.connect()
        assert spawned.process is not None
        await spawned.process.wait()
        await spawned.close()

    asyncio.run(run())
    assert signalled == []


def test_unacknowledged_steer_does_not_hold_the_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.harnesses import claude

    monkeypatch.setattr(claude, "ACK_TIMEOUT_S", 0.001)
    session, client = fed(tmp_path)

    async def run() -> list[Event]:
        turn_id = await fed_turn(session, client)
        with pytest.raises(HarnessError) as error:
            await session.steering.steer_turn(turn_id, "also this")
        assert error.value.kind == "steer_rejected"
        await session.observe(result(turn_id))
        return await drained(session)

    assert [type(event) for event in asyncio.run(run())] == [TurnStarted, TurnEnded]
