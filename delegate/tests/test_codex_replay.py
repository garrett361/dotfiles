"""Codex replay tests; as a script, `play FIXTURE CWD REPORT` serves one, `record NAME` records."""

import asyncio
import contextlib
import copy
import json
import os
import re
import shutil
import signal
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from delegate.config import Target
from delegate.harnesses import codex_protocol as wire
from delegate.harnesses.base import Session, SessionSpec
from delegate.harnesses.codex import RECORD_ENV, CodexSession, CodexWorker
from delegate.routes.base import RouteEnv
from delegate.types import (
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
    RequestId,
    RuntimeMode,
    TurnEnded,
    TurnStarted,
)

FIXTURES = Path(__file__).parent / "fixtures" / "codex"
MODEL = "gpt-5.6-luna"
EFFORT = "low"
WORK = "/work"
RESET_AT = 1_900_000_000
STEER_DELAY_S = 1.0
REPLAY_TIMEOUT_S = 20.0
PAUSE_ENV = "DG_REPLAY_PAUSE_S"
TIME_KEYS = frozenset(
    {
        "createdAt",
        "updatedAt",
        "recencyAt",
        "startedAt",
        "completedAt",
        "durationMs",
        "emittedAtMs",
        "startedAtMs",
        "completedAtMs",
        "sectionEnteredAt",
    }
)
SCRUBBED: Mapping[str, object] = {
    "gitInfo": None,
    "instructionSources": [],
    "installationId": None,
    "serverName": None,
    "email": None,
    "planType": None,
    "backendOrigin": "https://example.com",
    "workspaceName": None,
    "userId": None,
}
KEPT_ITEMS = frozenset({*wire.ITEMS, "userMessage"})
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
ITEM_ID = re.compile(r"\b(?:msg|rs|call|fc|ws|ig|ctc)_[0-9A-Za-z]{12,}")
USER_AGENT = re.compile(r"^([^/\s]+/\S+) .*$")
PLAYER = (sys.executable, str(Path(__file__).resolve()), "play")

Hook = Callable[[Session, Event], Awaitable[None]]


@dataclass(frozen=True, kw_only=True)
class Act:
    text: str
    hook: Hook | None = None
    schema: Mapping[str, object] | None = None


@dataclass(frozen=True, kw_only=True)
class Scenario:
    acts: tuple[Act, ...]
    runtime_mode: RuntimeMode = "full-access"
    interaction_mode: InteractionMode = "default"
    setup: str | None = None


async def steer_once(session: Session, event: Event) -> None:
    if isinstance(event, TurnStarted) and session.steering is not None:
        await asyncio.sleep(STEER_DELAY_S)
        await session.steering.steer_turn(
            event.turn_id,
            "Change of plan: skip the command and reply with exactly the word STEERED.",
        )


async def interrupt_once(session: Session, event: Event) -> None:
    if isinstance(event, TurnStarted):
        await asyncio.sleep(STEER_DELAY_S)
        await session.interrupt()


async def crash(session: Session, event: Event) -> None:
    if isinstance(event, TurnStarted):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(session.pids[0], signal.SIGKILL)


async def decide(session: Session, event: Event) -> None:
    if isinstance(event, Approval):
        await session.respond(Decision(request_id=event.request_id, verdict="allow_once"))
    elif isinstance(event, Question):
        await session.respond(Answer(request_id=event.request_id, choice=event.choices[-1]))


VERDICT = {
    "type": "object",
    "properties": {"verdict": {"type": "string", "enum": ["yes", "no"]}},
    "required": ["verdict"],
    "additionalProperties": False,
}
SLOW = "Run the shell command `sleep 20` and then reply with exactly the word FIRST."

SCENARIOS: Mapping[str, Scenario] = {
    "start": Scenario(acts=(Act(text="Reply with exactly the word PONG and nothing else."),)),
    "structured": Scenario(
        acts=(Act(text="Is 2 + 2 equal to 4? Answer in the required format.", schema=VERDICT),)
    ),
    "steer": Scenario(acts=(Act(text=SLOW, hook=steer_once),)),
    "interrupt": Scenario(acts=(Act(text=SLOW, hook=interrupt_once),)),
    "approval": Scenario(
        runtime_mode="approval-required",
        acts=(
            Act(
                text="Create a file named approved.txt containing the word yes, "
                "then reply with exactly the word DONE.",
                hook=decide,
            ),
        ),
    ),
    "question": Scenario(
        interaction_mode="plan",
        acts=(
            Act(
                text="Before anything else, use the request_user_input tool to ask me which "
                "color I prefer, with exactly two options: red and blue. After I answer, reply "
                "with only the color I chose.",
                hook=decide,
            ),
        ),
    ),
    "resume": Scenario(
        setup="Remember the word ZEBRA. Reply with exactly the word OK.",
        acts=(Act(text="Which word did I ask you to remember? Reply with only that word."),),
    ),
    "crash": Scenario(acts=(Act(text=SLOW, hook=crash),)),
}


def spec(
    scenario: Scenario,
    cwd: Path,
    env: Mapping[str, str],
    resume: NativeSessionId | None = None,
) -> SessionSpec:
    return SessionSpec(
        target=Target(name="codex", harness="codex", model=MODEL, effort=EFFORT),
        cwd=cwd,
        env=env,
        route=RouteEnv(),
        runtime_mode=scenario.runtime_mode,
        interaction_mode=scenario.interaction_mode,
        resume=resume,
    )


async def act(session: Session, step: Act) -> list[Event]:
    await session.prompt(step.text, step.schema)
    seen: list[Event] = []
    async with contextlib.aclosing(session.events()) as events:
        async for event in events:
            seen.append(event)
            if isinstance(event, TurnEnded):
                break
            if isinstance(event, HarnessFailed) and event.kind != "usage_limit":
                break
            if step.hook is not None:
                await step.hook(session, event)
    return seen


@dataclass(kw_only=True)
class Outcome:
    native_id: NativeSessionId | None = None
    events: list[Event] = field(default_factory=list)
    counted_turns: int = 0


async def run(worker: CodexWorker, scenario: Scenario, session_spec: SessionSpec) -> Outcome:
    found = Outcome()
    async with worker.open(session_spec) as session:
        found.native_id = session.native_id
        for step in scenario.acts:
            found.events += await act(session, step)
        if isinstance(session, CodexSession):
            found.counted_turns = len(session.turns)
    return found


def messages(outcome: Outcome) -> list[str]:
    return [event.text for event in outcome.events if isinstance(event, Message)]


def ended(outcome: Outcome) -> TurnEnded:
    return next(event for event in outcome.events if isinstance(event, TurnEnded))


def stable(value: object) -> str:
    return json.dumps(value, sort_keys=True)


def swap(value: object, pairs: list[tuple[str, str]]) -> object:
    if isinstance(value, str):
        for old, new in pairs:
            value = value.replace(old, new)
        return value
    if isinstance(value, list):
        return [swap(part, pairs) for part in value]
    if isinstance(value, dict):
        return {key: swap(part, pairs) for key, part in value.items()}
    return value


def path_pairs(cwd: str) -> list[tuple[str, str]]:
    real = os.path.realpath(cwd)
    pairs = {real: WORK, cwd: WORK, real.removeprefix("/private"): WORK}
    pairs[str(Path.home())] = "~"
    return sorted(pairs.items(), key=lambda pair: -len(pair[0]))


def write_report(report: Path, cursor: int, total: int, problem: object = None) -> None:
    written = report.with_suffix(".tmp")
    written.write_text(json.dumps({"cursor": cursor, "total": total, "problem": problem}))
    written.replace(report)


def play(fixture: Path, cwd: str, report: Path) -> int:
    """Serve a transcript on stdio in place of codex app-server, as T3's replay client does."""
    entries = json.loads(fixture.read_text())["entries"]
    pairs = path_pairs(cwd)
    cursor = 0

    def drain() -> int | None:
        nonlocal cursor
        stop = cursor
        while stop < len(entries) and entries[stop]["type"] == "emit_inbound":
            stop += 1
        crashes = stop < len(entries) and entries[stop].get("status") == "error"
        if crashes:
            write_report(report, stop + 1, len(entries))
        for entry in entries[cursor:stop]:
            sys.stdout.write(json.dumps(entry["frame"]) + "\n")
            sys.stdout.flush()
        cursor = stop
        if crashes:
            time.sleep(float(os.environ.get(PAUSE_ENV, "0")))
            return 1
        return None

    code = drain()
    if code is not None:
        return code
    for line in sys.stdin:
        actual = swap(json.loads(line), pairs)
        expected = entries[cursor] if cursor < len(entries) else None
        if expected is None or expected["type"] != "expect_outbound":
            write_report(report, cursor, len(entries), {"unexpected": actual})
            return 3
        if stable(expected["frame"]) != stable(actual):
            write_report(
                report, cursor, len(entries), {"expected": expected["frame"], "actual": actual}
            )
            return 3
        cursor += 1
        code = drain()
        if code is not None:
            return code
    if cursor < len(entries) and entries[cursor]["type"] == "runtime_exit":
        cursor += 1
    write_report(report, cursor, len(entries))
    return 0


def fixture(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text())


def scrub(value: object) -> object:
    if isinstance(value, list):
        return [scrub(part) for part in value]
    if not isinstance(value, dict):
        return value
    cleaned = {}
    for key, part in value.items():
        if key in TIME_KEYS and isinstance(part, int | float):
            cleaned[key] = 0
        elif key in SCRUBBED:
            cleaned[key] = SCRUBBED[key]
        elif key == "userAgent" and isinstance(part, str):
            cleaned[key] = USER_AGENT.sub(r"\1 (os)", part)
        else:
            cleaned[key] = scrub(part)
    return cleaned


def kept(entry: Mapping[str, object]) -> bool:
    """Inbound frames the worker reads, so fixtures hold no more of the user's data than needed."""
    frame = entry.get("frame")
    if entry.get("dir") != "in" or not isinstance(frame, dict) or "method" not in frame:
        return True
    method = frame["method"]
    if "id" in frame:
        return True
    if method not in wire.METHODS:
        return False
    item = frame.get("params", {}).get("item")
    return not isinstance(item, dict) or item.get("type") in KEPT_ITEMS


def renamed(text: str, names: dict[str, str]) -> str:
    def name(found: re.Match[str], prefix: str) -> str:
        return names.setdefault(found.group(0), f"{prefix}-{len(names) + 1}")

    text = UUID.sub(lambda found: name(found, "id"), text)
    return ITEM_ID.sub(lambda found: name(found, "item"), text)


def normalize(raw: list[dict], cwd: str, scenario: str, metadata: dict) -> dict:
    """A recorded stdio log as a T3-form transcript, with ids, paths and times normalized."""
    names: dict[str, str] = {}
    entries = []
    version = ""
    for entry in filter(kept, raw):
        if "exit" in entry:
            status = "success" if entry["exit"] == 0 else "error"
            entries.append({"type": "runtime_exit", "status": status})
            continue
        frame = scrub(swap(entry["frame"], path_pairs(cwd)))
        frame = json.loads(renamed(json.dumps(frame), names))
        user_agent = (frame.get("result") or {}).get("userAgent") if "result" in frame else None
        if isinstance(user_agent, str):
            version = user_agent.split("/")[1].split()[0]
        kind = "expect_outbound" if entry["dir"] == "out" else "emit_inbound"
        entries.append({"type": kind, "frame": frame})
    metadata = json.loads(renamed(json.dumps(metadata), names))
    return {
        "provider": "codex",
        "protocol": "codex.app-server",
        "version": version,
        "scenario": scenario,
        "metadata": metadata,
        "entries": entries,
    }


def usage_limit(start: dict) -> dict:
    """The start transcript with its turn ended by a usage limit, in the frames T3 classifies."""
    head = []
    thread_id = turn_id = ""
    for entry in start["entries"]:
        head.append(entry)
        frame = entry.get("frame", {})
        if frame.get("method") == "turn/started":
            thread_id = frame["params"]["threadId"]
            turn_id = frame["params"]["turn"]["id"]
            break
    completed = next(
        index
        for index, entry in enumerate(start["entries"])
        if entry.get("frame", {}).get("method") == "turn/completed"
    )
    closing = start["entries"][completed + 1 :]
    error = {
        "message": "You've hit your usage limit. Try again later.",
        "codexErrorInfo": "usageLimitExceeded",
        "additionalDetails": None,
    }
    window = {"usedPercent": 100, "windowDurationMins": 300, "resetsAt": RESET_AT}
    tail = [
        {
            "method": "account/rateLimits/updated",
            "params": {"rateLimits": {"limitId": "codex", "primary": window, "secondary": None}},
        },
        {
            "method": "error",
            "params": {
                "error": error,
                "willRetry": False,
                "threadId": thread_id,
                "turnId": turn_id,
            },
        },
        {
            "method": "turn/completed",
            "params": {
                "threadId": thread_id,
                "turn": {
                    "id": turn_id,
                    "items": [],
                    "status": "failed",
                    "error": error,
                    "startedAt": 0,
                    "completedAt": 0,
                    "durationMs": 0,
                },
            },
        },
    ]
    return {
        **start,
        "scenario": "usage_limit",
        "metadata": {"synthesized": "start, with the frames T3's codexUsageLimitError reads"},
        "entries": [
            *head,
            *({"type": "emit_inbound", "frame": frame} for frame in tail),
            *closing,
        ],
    }


async def record(name: str) -> Path:
    """Record one scenario against the real codex and store it as a fixture."""
    FIXTURES.mkdir(parents=True, exist_ok=True)
    if name == "usage_limit":
        path = FIXTURES / "usage_limit.json"
        path.write_text(json.dumps(usage_limit(fixture("start")), indent=1) + "\n")
        return path
    scenario = SCENARIOS[name]
    root = Path(tempfile.mkdtemp(prefix="dg-codex-record-"))
    cwd = root / "work"
    cwd.mkdir()
    logs = root / "logs"
    base = {key: os.environ[key] for key in ("PATH", "HOME", "LANG", "TERM") if key in os.environ}
    worker = CodexWorker()
    metadata: dict = {"model": MODEL, "effort": EFFORT}
    try:
        resume = None
        if scenario.setup is not None:
            setup = Scenario(acts=(Act(text=scenario.setup),))
            first = await run(worker, setup, spec(setup, cwd, base))
            resume = first.native_id
            metadata["resume"] = resume
        await run(worker, scenario, spec(scenario, cwd, {**base, RECORD_ENV: str(logs)}, resume))
        (log,) = logs.iterdir()
        raw = [json.loads(line) for line in log.read_text().splitlines()]
        path = FIXTURES / f"{name}.json"
        transcript = normalize(raw, str(cwd), name, metadata)
        path.write_text(json.dumps(transcript, indent=1) + "\n")
        return path
    finally:
        shutil.rmtree(root, ignore_errors=True)


@dataclass(kw_only=True)
class Replay:
    outcome: Outcome
    report: dict


async def replay(transcript: dict, scenario: Scenario, tmp: Path, pause_s: float = 0.0) -> Replay:
    cwd = tmp / "work"
    cwd.mkdir(exist_ok=True)
    report = tmp / "report.json"
    served = tmp / "transcript.json"
    served.write_text(json.dumps(transcript))
    worker = CodexWorker((*PLAYER, str(served), str(cwd), str(report)))
    resume = transcript["metadata"].get("resume")
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp), PAUSE_ENV: str(pause_s)}
    session_spec = spec(scenario, cwd, env, None if resume is None else NativeSessionId(resume))
    outcome = await asyncio.wait_for(run(worker, scenario, session_spec), REPLAY_TIMEOUT_S)
    return Replay(outcome=outcome, report=json.loads(report.read_text()))


def names() -> Iterator[str]:
    yield from sorted(path.stem for path in FIXTURES.glob("*.json"))


def replayed(
    name: str,
    tmp_path: Path,
    transcript: dict | None = None,
    *,
    served: bool = True,
    pause_s: float = 0.0,
) -> Replay:
    scenario = SCENARIOS.get(name, SCENARIOS["start"])
    result = asyncio.run(replay(transcript or fixture(name), scenario, tmp_path, pause_s))
    if served:
        assert result.report["problem"] is None
        assert result.report["cursor"] == result.report["total"]
    return result


def edited(name: str, method: str, change: Callable[[dict], None]) -> dict:
    """A recorded transcript with change applied to the params of its first frame of method."""
    transcript = fixture(name)
    frame = next(
        e["frame"] for e in transcript["entries"] if e.get("frame", {}).get("method") == method
    )
    change(frame["params"])
    return transcript


def test_a_frame_that_breaks_the_schema_fails_the_session_as_protocol(tmp_path: Path) -> None:
    def paused(params: dict) -> None:
        params["turn"]["status"] = "paused"

    transcript = edited("start", "turn/completed", paused)
    outcome = replayed("start", tmp_path, transcript, served=False).outcome
    assert outcome.events[-1] == HarnessFailed(kind="protocol")


def test_prompt_after_a_bad_frame_fails_fast(tmp_path: Path) -> None:
    def paused(params: dict) -> None:
        params["turn"]["status"] = "paused"

    transcript = edited("start", "turn/completed", paused)
    scenario = Scenario(acts=(*SCENARIOS["start"].acts, Act(text="again")))
    with pytest.raises(HarnessError) as raised:
        asyncio.run(asyncio.wait_for(replay(transcript, scenario, tmp_path), 2))
    assert raised.value.kind == "protocol"


def test_every_scenario_has_a_fixture() -> None:
    assert sorted([*SCENARIOS, "usage_limit"]) == list(names())


def test_fixtures_record_the_stored_protocol_version() -> None:
    assert {fixture(name)["version"] for name in names()} == {wire.stored_version()}


def test_start_completes_with_the_reply_and_its_usage(tmp_path: Path) -> None:
    outcome = replayed("start", tmp_path).outcome
    turn = ended(outcome)
    assert messages(outcome)[-1] == "PONG"
    assert turn.outcome == "completed"
    assert turn.usage is not None
    assert turn.usage.billing == "subscription"
    assert turn.usage.input_tokens >= turn.usage.cache_read_tokens > 0
    assert turn.usage.output_tokens > 0


def test_structured_output_sends_the_schema_and_returns_matching_json(tmp_path: Path) -> None:
    turn_start = next(
        entry["frame"]
        for entry in fixture("structured")["entries"]
        if entry["frame"].get("method") == "turn/start"
    )
    assert turn_start["params"]["outputSchema"] == VERDICT
    outcome = replayed("structured", tmp_path).outcome
    assert json.loads(messages(outcome)[-1]) == {"verdict": "yes"}


@pytest.mark.slow
def test_steer_joins_the_running_turn(tmp_path: Path) -> None:
    outcome = replayed("steer", tmp_path).outcome
    assert ended(outcome).outcome == "completed"
    assert messages(outcome)[-1] == "STEERED"


@pytest.mark.slow
def test_interrupt_ends_the_turn_as_interrupted(tmp_path: Path) -> None:
    outcome = replayed("interrupt", tmp_path).outcome
    assert ended(outcome).outcome == "interrupted"


def test_an_approved_change_lets_the_turn_finish(tmp_path: Path) -> None:
    outcome = replayed("approval", tmp_path).outcome
    (approval,) = [event for event in outcome.events if isinstance(event, Approval)]
    assert approval.request_id == RequestId("a0")
    assert (approval.action, approval.detail) == ("file_change", "/work/approved.txt")
    assert ended(outcome).outcome == "completed"
    assert messages(outcome)[-1] == "DONE"


def test_a_question_is_answered_with_its_choice(tmp_path: Path) -> None:
    outcome = replayed("question", tmp_path).outcome
    (question,) = [event for event in outcome.events if isinstance(event, Question)]
    assert {choice.lower() for choice in question.choices} == {"red", "blue"}
    assert ended(outcome).outcome == "completed"
    assert "blue" in messages(outcome)[-1].lower()


def test_resume_continues_the_recorded_thread(tmp_path: Path) -> None:
    outcome = replayed("resume", tmp_path).outcome
    assert outcome.counted_turns == 0
    assert outcome.native_id == fixture("resume")["metadata"]["resume"]
    assert messages(outcome)[-1] == "ZEBRA"
    usage = ended(outcome).usage
    assert usage is not None
    assert (usage.input_tokens, usage.output_tokens) == (12883, 7)


def test_a_crashed_app_server_fails_the_session(tmp_path: Path) -> None:
    outcome = replayed("crash", tmp_path).outcome
    assert outcome.events[-1] == HarnessFailed(kind="crashed")


def test_a_crash_is_reported_even_when_its_kill_lands_first(tmp_path: Path) -> None:
    outcome = replayed("crash", tmp_path, pause_s=1.0).outcome
    assert outcome.events[-1] == HarnessFailed(kind="crashed")


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("Model unavailable", "Model unavailable "),
        ('{"error":{"message":"Unknown model `org/name`"}}', "Unknown model `org/name` "),
        ("Bearer abc123", ""),
        ("Authorization: abc123", ""),
    ],
)
def test_failed_turn_reports_safe_provider_error(tmp_path: Path, body: str, expected: str) -> None:
    def failed(params: dict) -> None:
        params["turn"]["error"] = {
            "message": (
                f"unexpected status 404 Not Found: {body}, "
                "url: https://example.com/?key=secret, request id: req_123\nmore"
            ),
            "codexErrorInfo": {"httpConnectionFailed": {"httpStatusCode": 404}},
            "additionalDetails": "Authorization: Bearer secret",
        }

    transcript = edited("usage_limit", "turn/completed", failed)
    turn = ended(replayed("usage_limit", tmp_path, transcript).outcome)
    assert turn.failure_detail == f"HTTP 404 {expected}request_id=req_123"


def test_usage_limit_fails_with_its_reset_time(tmp_path: Path) -> None:
    outcome = replayed("usage_limit", tmp_path).outcome
    assert HarnessFailed(kind="usage_limit", reset_at=float(RESET_AT)) in outcome.events
    assert ended(outcome).outcome == "failed"


def test_a_server_request_dg_does_not_answer_gets_an_error(tmp_path: Path) -> None:
    transcript = fixture("start")
    entries = transcript["entries"]
    started = next(
        index for index, e in enumerate(entries) if e["frame"].get("method") == "turn/started"
    )
    method = "mcpServer/elicitation/request"
    asked = {"id": 7, "method": method, "params": {"threadId": "id-1", "turnId": "id-2"}}
    refused = {"id": 7, "error": {"code": -32601, "message": method}}
    entries[started + 1 : started + 1] = [
        {"type": "emit_inbound", "frame": asked},
        {"type": "expect_outbound", "frame": refused},
    ]
    outcome = replayed("start", tmp_path, transcript).outcome
    assert ended(outcome).outcome == "completed"


def test_each_of_several_questions_is_asked_and_answered_together(tmp_path: Path) -> None:
    transcript = fixture("question")
    size = {
        "id": "size",
        "header": "Size",
        "question": "Which size?",
        "isOther": False,
        "isSecret": False,
        "options": [{"label": "Small", "description": ""}, {"label": "Large", "description": ""}],
    }
    for entry in transcript["entries"]:
        frame = entry.get("frame", {})
        if frame.get("method") == "item/tool/requestUserInput":
            frame["params"]["questions"].append(size)
        elif "answers" in frame.get("result", {}):
            frame["result"]["answers"]["size"] = {"answers": ["Large"]}
    outcome = replayed("question", tmp_path, transcript).outcome
    asked = [event for event in outcome.events if isinstance(event, Question)]
    assert [(event.request_id, event.text) for event in asked] == [
        ("q0.1", "Which color do you prefer?"),
        ("q0.2", "Which size?"),
    ]
    assert ended(outcome).outcome == "completed"


def test_a_frame_the_transcript_does_not_expect_is_reported(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    transcript = fixture("start")
    first = transcript["entries"][0]
    first["frame"]["params"]["clientInfo"]["name"] = "other"
    bad.write_text(json.dumps(transcript))
    cwd = tmp_path / "work"
    cwd.mkdir()
    report = tmp_path / "report.json"
    worker = CodexWorker((*PLAYER, str(bad), str(cwd), str(report)))
    session_spec = spec(SCENARIOS["start"], cwd, {"PATH": os.environ["PATH"]})

    async def opened() -> None:
        async with worker.open(session_spec):
            pass

    with pytest.raises(HarnessError) as raised:
        asyncio.run(opened())
    assert raised.value.kind == "crashed"
    assert json.loads(report.read_text())["problem"]["actual"]["params"]["clientInfo"] == {
        "name": "dg",
        "version": "1",
    }


@pytest.mark.parametrize(
    ("code", "kind"),
    [
        ("rateLimitExceeded", "usage_limit"),
        ({"responseTooManyFailedAttempts": {"httpStatusCode": 429}}, "usage_limit"),
        ("unauthorized", "auth"),
    ],
)
def test_error_notifications_classify_failed_turns(tmp_path: Path, code: object, kind: str) -> None:
    def changed(params: dict) -> None:
        params["error"]["codexErrorInfo"] = code
        params["willRetry"] = False

    transcript = edited("usage_limit", "error", changed)
    for entry in transcript["entries"]:
        frame = entry.get("frame", {})
        if frame.get("method") == "turn/completed":
            frame["params"]["turn"]["error"] = None
    outcome = replayed("usage_limit", tmp_path, transcript, served=kind != "auth").outcome
    failures = [event for event in outcome.events if isinstance(event, HarnessFailed)]
    assert failures[0].kind == kind


@pytest.mark.slow
def test_rejected_steer_reports_steer_rejected(tmp_path: Path) -> None:
    transcript = fixture("steer")
    request = next(
        e["frame"]
        for e in transcript["entries"]
        if e.get("frame", {}).get("method") == "turn/steer"
    )
    response = next(
        e["frame"]
        for e in transcript["entries"]
        if e["type"] == "emit_inbound" and e.get("frame", {}).get("id") == request["id"]
    )
    response.pop("result")
    response["error"] = {"code": -32000, "message": "rejected"}
    with pytest.raises(HarnessError) as raised:
        asyncio.run(replay(transcript, SCENARIOS["steer"], tmp_path))
    assert raised.value.kind == "steer_rejected"


def test_subagent_usage_marks_parent_usage_partial(tmp_path: Path) -> None:
    transcript = fixture("start")
    entries = transcript["entries"]
    index = next(
        i
        for i, entry in enumerate(entries)
        if entry.get("frame", {}).get("method") == "thread/tokenUsage/updated"
    )
    child = copy.deepcopy(entries[index])
    child["frame"]["params"]["threadId"] = "child"
    entries.insert(index, child)
    usage = ended(replayed("start", tmp_path, transcript).outcome).usage
    assert usage is not None
    assert usage.status == "partial"


if __name__ == "__main__":
    command, *rest = sys.argv[1:]
    if command == "play":
        sys.exit(play(Path(rest[0]), rest[1], Path(rest[2])))
    for scenario_name in rest:
        print(asyncio.run(record(scenario_name)))
