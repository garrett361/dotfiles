"""The Agent Client Protocol worker client shared by agy and prime-agent."""

import asyncio
import contextlib
import fcntl
import itertools
import json
import os
import re
import subprocess
import tempfile
import time
from abc import abstractmethod
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Literal

from typing_extensions import override

from delegate.config import Target
from delegate.harnesses.base import (
    EffortDiscoveryError,
    ModelInfo,
    Session,
    SessionSpec,
    Steering,
    WorkerRole,
    end,
    spawn,
)
from delegate.routes.base import RouteEnv
from delegate.types import (
    Answer,
    Approval,
    Billing,
    Decision,
    Effort,
    Event,
    HarnessError,
    HarnessFailed,
    Message,
    NativeSessionId,
    Question,
    Reply,
    RequestId,
    RuntimeMode,
    ToolCall,
    TurnEnded,
    TurnStarted,
    Usage,
    UsageUpdated,
)

if TYPE_CHECKING:
    from acp.connection import Connection, StreamEvent, StreamObserver

Json = dict[str, Any]
Disposition = Literal["allow", "ask", "deny"]
Outcome = Literal["completed", "failed", "interrupted"]

PROTOCOL_VERSION = 1
CLIENT_INFO = {"name": "dg", "version": "1"}
RECORD_ENV = "DG_RECORD_DIR"
STATE_ENV = "DG_STATE_DIR"
DEFAULT_STATE = "~/.local/state/delegate"
EFFORT_CACHE_FILE = "efforts.json"
EFFORT_IDS = ("thought_level", "reasoningEffort", "reasoning_effort")
EFFORT_CATEGORIES = ("thought_level",)
MODEL_OPTION = "model"
PROBE_TIMEOUT_S = 15.0
START_TIMEOUT_S = 50.0
SETTLE_TIMEOUT_S = 5.0
COMMAND_TIMEOUT_S = 8.0
QUERY_TIMEOUT_S = 30.0
AUTH_REQUIRED = -32000
CANCELLED: Json = {"outcome": {"outcome": "cancelled"}}
READ_KINDS = frozenset({"read", "search", "think"})
MUTATION_KINDS = frozenset({"edit", "delete", "move"})
PATH_KEYS = ("path", "filePath", "file_path")
CHANGE_OPERATIONS = frozenset({"add", "delete", "modify", "copy"})
SUMMARY_CHARS = 400
FORM_FIELD = re.compile(r"q(\d+)")
OTHER_SUFFIX = "_other"
PASS_SUFFIX = "_env"
VERDICT_KINDS: Mapping[str, tuple[str, ...]] = {
    "allow_once": ("allow_once",),
    "allow_session": ("allow_always", "allow_once"),
    "deny": ("reject_once", "reject_always"),
}
USAGE_LIMIT = re.compile(r"QUOTA_EXHAUSTED|RESOURCE_EXHAUSTED|\b429\b", re.IGNORECASE)
RESET_STAMP = re.compile(r"quotaResetTimeStamp\"?\s*:\s*\"?([^\s\]\",}]+)")
RESET_DELAY = re.compile(
    r"(?:quotaResetDelay|retryDelay)\"?\s*:\s*\"?((?:\d+(?:\.\d+)?(?:ns|us|ms|h|m|s))+)"
)
RESETS_IN = re.compile(r"Resets in ((?:\d+(?:\.\d+)?(?:ns|us|ms|h|m|s))+)")
DURATION_PART = re.compile(r"(\d+(?:\.\d+)?)(ns|us|ms|h|m|s)")
DURATION_UNIT_S = {"ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1.0, "m": 60.0, "h": 3600.0}


def go_duration_s(text: str) -> float:
    return sum(float(n) * DURATION_UNIT_S[unit] for n, unit in DURATION_PART.findall(text))


def reset_at(text: str, now: float) -> float | None:
    """When a usage limit lifts, from the reset stamp or delay an error names, as T3 reads them."""
    from datetime import datetime

    stamp = RESET_STAMP.search(text)
    if stamp:
        with contextlib.suppress(ValueError):
            return datetime.fromisoformat(stamp.group(1).replace("Z", "+00:00")).timestamp()
    delay = RESET_DELAY.search(text) or RESETS_IN.search(text)
    return now + go_duration_s(delay.group(1)) if delay else None


def error_failure(code: int, text: str, now: float) -> HarnessFailed | None:
    """The failure an agent's error reply means, or None for a failed turn the thread survives."""
    if code == AUTH_REQUIRED:
        return HarnessFailed(kind="auth")
    if USAGE_LIMIT.search(text):
        return HarnessFailed(kind="usage_limit", reset_at=reset_at(text, now))
    return None


def as_dict(value: object) -> Json:
    return value if isinstance(value, dict) else {}


def as_list(value: object) -> list[Any]:
    return value if isinstance(value, list) else []


def text_of(value: object) -> str:
    return value if isinstance(value, str) else ""


def option_choices(option: Json) -> list[Json]:
    """Flatten flat and grouped ACP select options (T3 AntigravityProvider.ts:145)."""
    found: list[Json] = []
    for entry in map(as_dict, as_list(option.get("options"))):
        nested = as_list(entry.get("options"))
        if nested:
            found.extend(map(as_dict, nested))
        elif "value" in entry:
            found.append(entry)
    return found


def effort_option(options: Sequence[Json]) -> Json | None:
    """The advertised effort config option (T3 acpRegistry.ts:288-306)."""
    for option in options:
        if option.get("category") in EFFORT_CATEGORIES or option.get("id") in EFFORT_IDS:
            return option
    return None


def option_values(option: Json) -> tuple[Effort, ...]:
    found: list[Effort] = []
    for choice in option_choices(option):
        value = choice.get("value")
        if isinstance(value, str) or (isinstance(value, int) and not isinstance(value, bool)):
            found.append(value)
    return tuple(found)


async def set_effort(session: "AcpSession", options: Sequence[Json]) -> None:
    """Apply the target's effort through the session's advertised effort config option."""
    wanted = session.spec.target.effort
    if wanted is None:
        return
    option = effort_option(options)
    if option is None:
        raise HarnessError("protocol", str(wanted))
    current = option.get("currentValue")
    if type(current) is type(wanted) and current == wanted:
        return
    params = {
        "sessionId": session.native_id,
        "configId": text_of(option.get("id")),
        "value": wanted,
    }
    await session.request("session/set_config_option", params)


def bounded(text: str, limit: int = SUMMARY_CHARS) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def changed_paths(tool: Json) -> tuple[str, ...] | None:
    """Every path a tool call changes, or None when any part cannot be read (T3's clientPolicy)."""
    paths: list[str] = []
    for location in as_list(tool.get("locations")):
        paths.append(text_of(as_dict(location).get("path")))
    for entry in map(as_dict, as_list(tool.get("content"))):
        kind = entry.get("type")
        if kind in ("content", "terminal"):
            continue
        if kind != "diff":
            return None
        paths.append(text_of(entry.get("path")))
        for change in map(as_dict, as_list(entry.get("changes"))):
            operation = change.get("operation")
            if operation == "move":
                paths += [text_of(change.get("oldPath")), text_of(change.get("path"))]
            elif operation in CHANGE_OPERATIONS:
                paths.append(text_of(change.get("path")))
            else:
                return None
    raw = as_dict(tool.get("rawInput"))
    paths += [text_of(raw[key]) for key in PATH_KEYS if raw.get(key) is not None]
    if any(not path.strip() or "\0" in path or path.startswith("~") for path in paths):
        return None
    return tuple(paths)


def within(paths: tuple[str, ...] | None, root: Path) -> bool:
    """True when the change names a path and every one resolves inside root."""
    if not paths:
        return False
    base = root.resolve()
    for path in paths:
        resolved = (root / path).resolve()
        if resolved != base and base not in resolved.parents:
            return False
    return True


def disposition(mode: RuntimeMode, tool: Json, cwd: Path) -> Disposition:
    """T3's acpPermissionDisposition without a sandbox: reads pass, the mode decides the rest."""
    kind = text_of(tool.get("kind")) or "other"
    if kind in READ_KINDS:
        return "allow"
    if mode == "approval-required":
        return "ask"
    if mode == "auto-accept-edits":
        return "allow" if kind in MUTATION_KINDS and within(changed_paths(tool), cwd) else "ask"
    return "allow"


def option_for(options: Sequence[Json], kinds: Sequence[str]) -> Json:
    """The first option of the first listed kind, as T3's selectPermissionOptionId picks it."""
    for kind in kinds:
        for option in options:
            if option.get("kind") == kind and text_of(option.get("optionId")).strip():
                return {"outcome": {"outcome": "selected", "optionId": option["optionId"]}}
    return CANCELLED


@dataclass(frozen=True, kw_only=True, slots=True)
class FormField:
    """One question of a form elicitation; choices map each label to the value it sends."""

    key: str
    title: str
    choices: tuple[tuple[str, str], ...]
    other: str | None
    many: bool


def choice_entries(prop: Json) -> list[Json]:
    if prop.get("type") == "array":
        items = as_dict(prop.get("items"))
        return [as_dict(entry) for entry in as_list(items.get("anyOf") or items.get("oneOf"))]
    entries = as_list(prop.get("oneOf") or prop.get("anyOf"))
    if entries:
        return [as_dict(entry) for entry in entries]
    return [{"const": value} for value in as_list(prop.get("enum")) if isinstance(value, str)]


def form_fields(schema: Json) -> list[FormField]:
    """A form's questions in T3's order for agy's ask_question: qN by N, each with its qN_other."""
    properties = {key: as_dict(prop) for key, prop in as_dict(schema.get("properties")).items()}
    keys = [
        key
        for key in properties
        if not (key.endswith(OTHER_SUFFIX) and key.removesuffix(OTHER_SUFFIX) in properties)
    ]
    if all(FORM_FIELD.fullmatch(key) for key in keys):
        keys.sort(key=lambda key: int(key[1:]))
    fields = []
    for key in keys:
        prop = properties[key]
        entries = [entry for entry in choice_entries(prop) if isinstance(entry.get("const"), str)]
        choices = tuple(
            (text_of(entry.get("title")).strip() or entry["const"], entry["const"])
            for entry in entries
        )
        other = f"{key}{OTHER_SUFFIX}"
        fields.append(
            FormField(
                key=key,
                title=text_of(prop.get("title")).strip() or key,
                choices=choices,
                other=other if other in properties else None,
                many=prop.get("type") == "array",
            )
        )
    return fields


def form_answer(field: FormField, reply: Reply | None) -> Json:
    """The form content one answer fills in: a chosen value, or free text in the other field."""
    if not isinstance(reply, Answer):
        return {}
    picked = reply.choice if reply.choice is not None else reply.text
    if picked is None:
        return {}
    for label, value in field.choices:
        if picked in (label, value):
            return {field.key: [value] if field.many else value}
    if field.other is not None:
        return {field.other: picked}
    return {} if field.choices else {field.key: picked}


def usage_tokens(report: Json, key: str) -> int:
    value = report.get(key)
    return value if isinstance(value, int) else 0


BACKGROUND_QUIET_S = 3.0
PROGRESS_KINDS = frozenset(
    {
        "agent_message",
        "agent_message_chunk",
        "agent_thought",
        "agent_thought_chunk",
        "tool_call",
        "tool_call_update",
        "tool_call_content_chunk",
        "terminal_output_chunk",
        "terminal_update",
        "plan",
        "plan_update",
        "plan_removed",
        "compaction_update",
        "compaction_summary_chunk",
    }
)


class Turn:
    """One dg turn: one or more ACP prompts, the first and any steers that join it."""

    def __init__(self, turn_id: str, cost: float | None) -> None:
        self.id = turn_id
        self.open = 0
        self.interrupted = False
        self.reports: list[Json] = []
        self.stops: list[str] = []
        self.failure: HarnessFailed | None = None
        self.errored = False
        self.cost_start = cost
        self.live_report: Json | None = None
        self.done = asyncio.Event()
        self.chunks: list[str] = []
        self.message_id: object = None
        self.activity_at = time.monotonic()
        self.tools: set[str] = set()
        self.background_pending = False
        self.continuation_started = False
        self.finalize_generation = 0
        self.hold_bounded = False


class Recorder:
    """Record mode: every frame both ways, appended as JSON lines for the fixture tools."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file: IO[str] = path.open("a")

    def observe(self, event: "StreamEvent") -> None:
        self.write({"dir": event.direction.value, "msg": event.message})

    def write(self, record: Json) -> None:
        self.file.write(json.dumps(record) + "\n")
        self.file.flush()

    def close(self, code: int | None) -> None:
        self.write({"exit": code})
        self.file.close()


def option_env_names(options: Mapping[str, str]) -> tuple[str, ...]:
    """The variables a target's *_env options name."""
    return tuple(name for key, name in options.items() if key.endswith(PASS_SUFFIX))


def passed_env(options: Mapping[str, str]) -> dict[str, str]:
    """The variables a target's *_env options name, copied from dg's own environment."""
    return {name: os.environ[name] for name in option_env_names(options) if name in os.environ}


async def run_command(argv: Sequence[str], env: Mapping[str, str] | None = None) -> tuple[int, str]:
    """Run a harness's own command line within an effect's time, killing it if it overstays."""
    try:
        process = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env=None if env is None else dict(env),
        )
    except OSError:
        return -1, ""
    try:
        stdout, _ = await asyncio.wait_for(process.communicate(), COMMAND_TIMEOUT_S)
    except TimeoutError:
        return -1, ""
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    return process.returncode or 0, stdout.decode(errors="replace")


def recorder(spec: SessionSpec, harness: str) -> Recorder | None:
    folder = spec.env.get(RECORD_ENV)
    if not folder:
        return None
    return Recorder(Path(folder) / f"{harness}-{int(time.time() * 1000)}-{os.getpid()}.jsonl")


class AcpSession(Session):
    """One ACP session over the agent's stdio: turns, requests and events."""

    def __init__(
        self,
        worker: "AcpWorker",
        spec: SessionSpec,
        process: asyncio.subprocess.Process,
        group: asyncio.TaskGroup,
    ) -> None:
        self.worker = worker
        self.spec = spec
        self.process = process
        self.group = group
        self.native_id: NativeSessionId | None = None
        self.agent_id = ""
        self.steering: Steering | None = None
        self.pids: tuple[int, ...] = (process.pid,)
        self.conn: Connection | None = None
        self.queue: asyncio.Queue[Event | None] = asyncio.Queue()
        self.turn: Turn | None = None
        self.turn_numbers = itertools.count(1)
        self.request_numbers = itertools.count(1)
        self.pending: dict[RequestId, asyncio.Future[Reply | None]] = {}
        self.cost: float | None = None
        self.fresh = False
        self.closing = False
        self.info: Json = {}
        self.started: Json = {}
        self.permission_policy: Callable[[Json], Disposition] = lambda tool: (
            self.worker.disposition(self.spec, tool)
        )

    def connection(self) -> "Connection":
        if self.conn is None:
            raise HarnessError("crashed")
        return self.conn

    async def request(self, method: str, params: Json) -> Json:
        """Send one request; a closed connection is a crash, an error reply a RequestError."""
        try:
            result = await self.connection().send_request(method, params)
        except ConnectionError as error:
            raise HarnessError("crashed") from error
        if not isinstance(result, dict):
            raise HarnessError("protocol_drift")
        return result

    async def notify(self, method: str, params: Json) -> None:
        try:
            await self.connection().send_notification(method, params)
        except ConnectionError as error:
            raise HarnessError("crashed") from error

    def emit(self, event: Event) -> None:
        self.queue.put_nowait(event)

    async def start(self) -> None:
        """Initialize, then open a new session or resume the one named, then apply the spec."""
        from acp.exceptions import RequestError

        try:
            self.info = await self.request(
                "initialize",
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "clientCapabilities": self.worker.client_capabilities(),
                    "clientInfo": CLIENT_INFO,
                },
            )
            await self.worker.authenticate(self)
            cwd = str(self.spec.cwd)
            if self.spec.resume is not None:
                method = self.worker.resume_method(self.info)
                params = {"sessionId": self.spec.resume, "cwd": cwd, "mcpServers": []}
                self.started = await self.request(method, params)
                self.native_id = self.spec.resume
            else:
                self.started = await self.request("session/new", {"cwd": cwd, "mcpServers": []})
                self.native_id = NativeSessionId(text_of(self.started.get("sessionId")))
                self.fresh = True
            await self.worker.configure(self)
        except RequestError as error:
            kind = "auth" if error.code == AUTH_REQUIRED else "protocol"
            raise HarnessError(kind, str(error)) from error
        if not self.native_id:
            raise HarnessError("protocol")
        self.steering = self.worker.steering(self)

    async def handle(self, method: str, params: object, is_notification: bool) -> object:
        """The connection's handler for everything the agent sends."""
        from acp.exceptions import RequestError

        body = as_dict(params)
        if method == "session/update":
            self.update(as_dict(body.get("update")))
            return None
        if method == "session/request_permission":
            return await self.permission(body)
        if method == "elicitation/create":
            return await self.elicit(body)
        if is_notification:
            return None
        raise RequestError.method_not_found(method)

    def update(self, update: Json) -> None:
        kind = update.get("sessionUpdate")
        if self.turn is not None and self.worker.backgrounded(update):
            self.turn.background_pending = True
            self.turn.continuation_started = False
        if self.worker.heartbeat(update):
            return
        if self.turn is not None and (kind in PROGRESS_KINDS or kind == "usage_update"):
            self.turn.finalize_generation += 1
        background_work = self.worker.background_work(update)
        if self.turn is not None and background_work is not None:
            self.turn.background_pending = background_work
        if self.turn is not None and kind in PROGRESS_KINDS:
            self.turn.activity_at = time.monotonic()
            if kind in ("tool_call", "tool_call_update"):
                tool_id = text_of(update.get("toolCallId"))
                if update.get("status") in ("completed", "failed"):
                    self.turn.tools.discard(tool_id)
                elif tool_id:
                    self.turn.tools.add(tool_id)
                if self.worker.tools_outlive_prompt:
                    self.defer_finish(self.turn)
        if kind == "usage_update":
            cost = as_dict(update.get("cost"))
            if cost.get("currency") == "USD" and isinstance(cost.get("amount"), int | float):
                self.cost = float(cost["amount"])
            turn = self.turn
            if turn is not None:
                for metadata in as_dict(update.get("_meta")).values():
                    report = as_dict(as_dict(metadata).get("turnUsage"))
                    if report:
                        turn.live_report = report
                usage = self.usage(turn, live=True)
                if usage is not None:
                    self.emit(UsageUpdated(turn_id=turn.id, usage=usage))
                self.defer_finish(turn)
            return
        turn = self.turn
        if turn is None:
            return
        if kind == "agent_message_chunk":
            if turn.open == 0 and turn.background_pending:
                turn.continuation_started = True
            content = as_dict(update.get("content"))
            if content.get("type") != "text":
                return
            message_id = update.get("messageId")
            if message_id != turn.message_id:
                self.flush(turn)
                turn.message_id = message_id
            turn.chunks.append(text_of(content.get("text")))
        elif kind == "tool_call":
            self.flush(turn)
            name = text_of(update.get("kind")) or "other"
            summary = text_of(update.get("title")) or text_of(update.get("name"))
            self.emit(ToolCall(turn_id=turn.id, name=name, summary=bounded(summary)))

    def flush(self, turn: Turn) -> None:
        text = "".join(turn.chunks)
        turn.chunks = []
        turn.message_id = None
        if text.strip():
            failure = self.worker.message_failure(text)
            if failure is not None:
                turn.failure = failure
                turn.errored = True
            self.emit(Message(turn_id=turn.id, text=text, continuation=turn.continuation_started))

    async def ask(self, request: Question | Approval) -> Reply | None:
        future: asyncio.Future[Reply | None] = asyncio.get_running_loop().create_future()
        self.pending[request.request_id] = future
        self.emit(request)
        try:
            return await future
        finally:
            self.pending.pop(request.request_id, None)

    def request_id(self) -> RequestId:
        return RequestId(f"r{next(self.request_numbers)}")

    async def permission(self, body: Json) -> Json:
        """Answer session/request_permission from the mode, asking dg only where T3 would ask."""
        tool = as_dict(body.get("toolCall"))
        options = [as_dict(option) for option in as_list(body.get("options"))]
        turn = self.turn
        if turn is None or turn.interrupted:
            return CANCELLED
        title = text_of(tool.get("title")) or text_of(tool.get("kind")) or "tool"
        if self.worker.is_question(tool):
            labels = [text_of(o.get("name")).strip() or text_of(o.get("optionId")) for o in options]
            question = Question(
                request_id=self.request_id(), turn_id=turn.id, text=title, choices=tuple(labels)
            )
            reply = await self.ask(question)
            picked = (reply.choice or reply.text) if isinstance(reply, Answer) else None
            for label, option in zip(labels, options, strict=True):
                if picked is not None and picked in (label, option.get("optionId")):
                    return {"outcome": {"outcome": "selected", "optionId": option["optionId"]}}
            return CANCELLED
        decided = self.permission_policy(tool)
        if decided != "ask":
            return option_for(
                options, VERDICT_KINDS["allow_once" if decided == "allow" else "deny"]
            )
        detail = json.dumps(tool.get("rawInput") or {}, sort_keys=True)
        approval = Approval(
            request_id=self.request_id(), turn_id=turn.id, action=title, detail=bounded(detail)
        )
        reply = await self.ask(approval)
        if not isinstance(reply, Decision):
            return CANCELLED
        return option_for(options, VERDICT_KINDS[reply.verdict])

    async def elicit(self, body: Json) -> Json:
        """A form elicitation, as T3 handles agy's ask_question: one dg question per field."""
        turn = self.turn
        schema = as_dict(body.get("requestedSchema"))
        fields = form_fields(schema)
        if body.get("mode") != "form" or not fields or turn is None or turn.interrupted:
            return {"action": "decline"}
        questions = [
            Question(
                request_id=self.request_id(),
                turn_id=turn.id,
                text=field.title,
                choices=tuple(label for label, _ in field.choices),
            )
            for field in fields
        ]
        replies = await asyncio.gather(*(self.ask(question) for question in questions))
        if any(reply is None for reply in replies):
            return {"action": "cancel"}
        content: Json = {}
        for field, reply in zip(fields, replies, strict=True):
            content |= form_answer(field, reply)
        if {key for key in as_list(schema.get("required")) if isinstance(key, str)} - set(content):
            return {"action": "cancel"}
        return {"action": "accept", "content": content}

    @override
    async def prompt(self, text: str, output_schema: Mapping[str, object] | None) -> None:
        previous = self.turn
        if previous is not None and previous.interrupted:
            try:
                await asyncio.wait_for(previous.done.wait(), SETTLE_TIMEOUT_S)
            except TimeoutError as error:
                raise HarnessError("protocol") from error
        elif previous is not None:
            raise HarnessError("protocol")
        if self.native_id is None or self.process.returncode is not None:
            raise HarnessError("crashed")
        start = 0.0 if self.cost is None and self.fresh else self.cost
        turn = Turn(f"{self.native_id}:{next(self.turn_numbers)}", start)
        self.turn = turn
        self.emit(TurnStarted(turn_id=turn.id))
        self.send_prompt(turn, text)
        if self.worker.inactivity_timeout_s is not None:
            self.group.create_task(self.watch_activity(turn, self.worker.inactivity_timeout_s))

    async def watch_activity(self, turn: Turn, limit_s: float) -> None:
        while not turn.done.is_set():
            delay = max(0.001, limit_s - (time.monotonic() - turn.activity_at))
            try:
                await asyncio.wait_for(turn.done.wait(), delay)
            except TimeoutError:
                held = turn.open == 0 and turn.background_pending
                if self.pending or (turn.tools and not held):
                    turn.activity_at = time.monotonic()
                elif time.monotonic() - turn.activity_at >= limit_s:
                    turn.failure = HarnessFailed(kind="protocol")
                    turn.errored = True
                    self.finish(turn)

    def send_prompt(self, turn: Turn, text: str) -> None:
        turn.open += 1
        self.group.create_task(self.run_prompt(turn, text))

    async def run_prompt(self, turn: Turn, text: str) -> None:
        from acp.exceptions import RequestError

        params = {"sessionId": self.native_id, "prompt": [{"type": "text", "text": text}]}
        try:
            result = await self.request("session/prompt", params)
            if result.get("stopReason") not in (
                "end_turn",
                "max_tokens",
                "max_turn_requests",
                "refusal",
                "cancelled",
            ):
                raise HarnessError("protocol_drift")
        except RequestError as error:
            detail = f"{error} {json.dumps(error.data)}"
            turn.failure = self.worker.failure(error.code, detail, time.time())
            turn.errored = True
        except HarnessError as error:
            turn.failure = HarnessFailed(kind=error.kind)
            turn.errored = True
        else:
            turn.reports.append(result)
            if as_dict(result.get("usage")):
                turn.live_report = None
            turn.stops.append(text_of(result.get("stopReason")))
        finally:
            turn.open -= 1
            if turn.open == 0:
                if self.worker.tools_outlive_prompt and turn.tools:
                    turn.background_pending = True
                if turn.background_pending and self.outcome(turn) == "completed":
                    self.flush(turn)
                    self.hold(turn)
                else:
                    self.finish(turn)

    def hold(self, turn: Turn) -> None:
        limit_s = self.worker.hold_limit_s
        if limit_s is not None and not turn.hold_bounded:
            turn.hold_bounded = True
            self.group.create_task(self.expire_hold(turn, limit_s))

    async def expire_hold(self, turn: Turn, limit_s: float) -> None:
        """End a turn held for its commands once the session stays silent, as T3 bounds it."""
        quiet_since = time.monotonic()
        while not turn.done.is_set():
            quiet_since = max(quiet_since, turn.activity_at)
            delay = max(0.001, quiet_since + limit_s - time.monotonic())
            try:
                await asyncio.wait_for(turn.done.wait(), delay)
            except TimeoutError:
                if self.turn is not turn:
                    return
                if self.pending or turn.open or turn.tools:
                    quiet_since = time.monotonic()
                elif time.monotonic() - quiet_since >= limit_s:
                    turn.background_pending = False
                    self.finish(turn)

    def join(self, turn: Turn, text: str) -> bool:
        """Carry a held turn on with a new prompt once its own prompt settled, as T3 steers."""
        if turn.open or not turn.background_pending or turn.interrupted or self.pending:
            return False
        self.send_prompt(turn, text)
        return True

    def defer_finish(self, turn: Turn) -> None:
        if turn.open == 0 and turn.background_pending and not turn.tools:
            self.group.create_task(self.finish_when_quiet(turn, turn.finalize_generation))

    async def finish_when_quiet(self, turn: Turn, generation: int) -> None:
        try:
            await asyncio.wait_for(turn.done.wait(), BACKGROUND_QUIET_S)
        except TimeoutError:
            if (
                self.turn is turn
                and turn.finalize_generation == generation
                and turn.open == 0
                and not turn.tools
            ):
                turn.background_pending = False
                self.finish(turn)

    def finish(self, turn: Turn) -> None:
        if turn.done.is_set():
            return
        if self.turn is turn:
            self.flush(turn)
            self.turn = None
        turn.done.set()
        failure = turn.failure or self.worker.stop_failure(turn.stops)
        if failure is not None:
            self.emit(failure)
        self.emit(
            TurnEnded(
                turn_id=turn.id,
                outcome=self.outcome(turn),
                usage=self.usage(turn, live=turn.live_report is not None),
            )
        )

    def outcome(self, turn: Turn) -> Outcome:
        if turn.interrupted or "cancelled" in turn.stops:
            return "interrupted"
        if turn.errored or any(stop in self.worker.failed_stops for stop in turn.stops):
            return "failed"
        return "completed"

    def usage(self, turn: Turn, *, live: bool = False) -> Usage | None:
        """The turn's usage in dg's convention: input counts cache reads and writes."""
        reports = [as_dict(report.get("usage")) for report in turn.reports]
        reports = [report for report in reports if report]
        if live and turn.live_report is not None:
            reports = [*reports, turn.live_report]
        if not reports and (not live or self.cost is None):
            return None
        cost = None
        if self.cost is not None and (turn.cost_start is not None or self.spec.resume is None):
            cost = max(self.cost - (turn.cost_start or 0.0), 0.0)
        thoughts = [usage_tokens(report, "thoughtTokens") for report in reports]
        reads = sum(usage_tokens(report, "cachedReadTokens") for report in reports)
        writes = sum(usage_tokens(report, "cachedWriteTokens") for report in reports)
        uncached = sum(usage_tokens(report, "inputTokens") for report in reports)
        return Usage(
            harness=self.worker.harness,
            model=self.spec.target.model,
            billing=self.worker.billing(self.spec.route),
            status="complete"
            if not live
            and (
                len(reports) == len(turn.reports)
                or (
                    self.worker.final_usage_covers_turn
                    and bool(as_dict(turn.reports[-1].get("usage")))
                )
            )
            else "partial",
            input_tokens=uncached + reads + writes,
            cache_read_tokens=reads,
            cache_write_tokens=writes,
            output_tokens=sum(usage_tokens(report, "outputTokens") for report in reports),
            reasoning_tokens=sum(thoughts)
            if reports and all(type(r.get("thoughtTokens")) is int for r in reports)
            else None,
            reported_cost_usd=cost,
        )

    @override
    async def interrupt(self) -> None:
        turn = self.turn
        if turn is None:
            return
        turn.interrupted = True
        for future in self.pending.values():
            if not future.done():
                future.set_result(None)
        await self.notify("session/cancel", {"sessionId": self.native_id})
        if turn.open == 0:
            self.finish(turn)

    @override
    async def respond(self, reply: Reply) -> None:
        future = self.pending.get(reply.request_id)
        if future is None:
            raise HarnessError("protocol")
        if not future.done():
            future.set_result(reply)

    @override
    async def events(self) -> AsyncIterator[Event]:
        while (event := await self.queue.get()) is not None:
            yield event

    async def watch(self) -> None:
        """End the event stream when the agent exits; an exit dg did not ask for is a crash."""
        await self.process.wait()
        for future in self.pending.values():
            if not future.done():
                future.set_result(None)
        if not self.closing:
            self.emit(HarnessFailed(kind="crashed"))
        self.queue.put_nowait(None)


class PromptSteering(Steering):
    """Steering by a second session/prompt, which joins the running turn (agy 1.5.0 and later)."""

    def __init__(self, session: AcpSession) -> None:
        self.session = session

    @override
    async def steer_turn(self, turn_id: str, text: str) -> None:
        session = self.session
        turn = session.turn
        if turn is None or turn.id != turn_id or turn.interrupted or session.pending:
            raise HarnessError("steer_rejected")
        session.send_prompt(turn, text)


class MethodSteering(Steering):
    """Steering by an extension request that answers at once whether the turn took it."""

    def __init__(self, session: AcpSession, method: str, accepted: str) -> None:
        self.session = session
        self.method = method
        self.accepted = accepted

    @override
    async def steer_turn(self, turn_id: str, text: str) -> None:
        from acp.exceptions import RequestError

        session = self.session
        if (
            session.turn is None
            or session.turn.id != turn_id
            or session.turn.interrupted
            or session.pending
        ):
            raise HarnessError("steer_rejected")
        if session.join(session.turn, text):
            return
        params = {"sessionId": session.native_id, "prompt": [{"type": "text", "text": text}]}
        try:
            result = await session.request(self.method, params)
        except RequestError as error:
            raise HarnessError("steer_rejected") from error
        if result.get("outcome") != self.accepted:
            raise HarnessError("steer_rejected")


class AcpWorker(WorkerRole):
    """An ACP harness's worker role; subclasses name the command and the harness's own rules."""

    @override
    def accepts_option(self, name: str) -> bool:
        return name.endswith(PASS_SUFFIX) or super().accepts_option(name)

    @override
    def passed_env_names(self, target: Target) -> tuple[str, ...]:
        return option_env_names(target.options)

    harness: str
    inactivity_timeout_s: float | None = None
    hold_limit_s: float | None = None
    final_usage_covers_turn: bool = False
    tools_outlive_prompt: bool = False
    failed_stops: frozenset[str] = frozenset({"refusal"})

    def __init__(self, binary: str) -> None:
        self.binary = binary

    @abstractmethod
    def argv(self, spec: SessionSpec) -> list[str]: ...

    def env(self, spec: SessionSpec) -> dict[str, str]:
        return {**spec.env, **passed_env(spec.target.options)}

    def heartbeat(self, update: Json) -> bool:
        return False

    def background_work(self, update: Json) -> bool | None:
        return None

    def backgrounded(self, update: Json) -> bool:
        return False

    def message_failure(self, text: str) -> HarnessFailed | None:
        return None

    def billing(self, route: RouteEnv) -> Billing:
        return "metered"

    def client_capabilities(self) -> Json:
        return {"fs": {"readTextFile": False, "writeTextFile": False}, "terminal": False}

    async def authenticate(self, session: AcpSession) -> None:
        return None

    def resume_method(self, info: Json) -> str:
        """session/resume where offered (no history replay, as T3 prefers), else session/load."""
        capabilities = as_dict(as_dict(info.get("agentCapabilities")).get("sessionCapabilities"))
        return "session/resume" if "resume" in capabilities else "session/load"

    async def configure(self, session: AcpSession) -> None:
        return None

    def steering(self, session: AcpSession) -> Steering | None:
        return None

    def is_question(self, tool: Json) -> bool:
        return False

    def disposition(self, spec: SessionSpec, tool: Json) -> Disposition:
        return disposition(spec.runtime_mode, tool, spec.cwd)

    def failure(self, code: int, text: str, now: float) -> HarnessFailed | None:
        """What an error reply to a prompt means for the thread."""
        return error_failure(code, text, now)

    def stop_failure(self, stops: Sequence[str]) -> HarnessFailed | None:
        return None

    async def release(self, session: AcpSession) -> None:
        return None

    @override
    def open(self, spec: SessionSpec) -> AbstractAsyncContextManager[Session]:
        return open_session(self, spec)

    @override
    def list_models(self, route: RouteEnv) -> list[ModelInfo]:
        return []


def sole(error: BaseExceptionGroup) -> BaseException:
    """The one exception a task group wrapped, so callers see a HarnessError and not a group."""
    return error.exceptions[0] if len(error.exceptions) == 1 else error


@contextlib.asynccontextmanager
async def grouped() -> AsyncGenerator[asyncio.TaskGroup]:
    """A TaskGroup whose block's own exception leaves it unwrapped."""
    try:
        async with asyncio.TaskGroup() as group:
            yield group
    except BaseExceptionGroup as error:
        raise sole(error) from None


@contextlib.asynccontextmanager
async def open_session(worker: AcpWorker, spec: SessionSpec) -> AsyncGenerator[Session]:
    """Start the agent in its own process group and hold one ACP session until the block ends."""
    from acp.connection import Connection

    record = recorder(spec, worker.harness)
    try:
        process = await spawn(worker.argv(spec), env=worker.env(spec), cwd=spec.cwd)
    except BaseException as error:
        if record is not None:
            record.close(None)
        if isinstance(error, FileNotFoundError):
            raise HarnessError("not_installed") from error
        raise
    try:
        async with grouped() as group:
            session = AcpSession(worker, spec, process, group)
            assert process.stdin is not None and process.stdout is not None
            observers: list[StreamObserver] | None = None
            if record is not None:
                observers = [record.observe]
            session.conn = Connection(
                session.handle, process.stdin, process.stdout, observers=observers
            )
            watcher = group.create_task(session.watch())
            started = False
            try:
                try:
                    await asyncio.wait_for(session.start(), START_TIMEOUT_S)
                except TimeoutError as error:
                    raise HarnessError("protocol") from error
                started = True
                yield session
            finally:
                session.closing = True
                for future in session.pending.values():
                    if not future.done():
                        future.set_result(None)
                try:
                    try:
                        await session.connection().close()
                    finally:
                        await end(process)
                        await watcher
                finally:
                    try:
                        await worker.release(session)
                    except Exception:
                        if started:
                            raise

    finally:
        if process.returncode is None:
            await end(process)
        if record is not None:
            record.close(process.returncode)


def option_value(argv: Sequence[str], name: str) -> str | None:
    for index, argument in enumerate(argv):
        if argument.startswith(f"{name}="):
            return argument.partition("=")[2]
        if argument == name and index + 1 < len(argv):
            return argv[index + 1]
    return None


@cache
def installed_version(binary: str) -> str:
    try:
        found = subprocess.run(
            [binary, "--version"],
            capture_output=True,
            text=True,
            timeout=QUERY_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return found.stdout.strip()


async def probe_acp(
    argv: Sequence[str],
    *,
    env: Mapping[str, str],
    cwd: Path,
    auth_method: str | None = None,
    all_models: bool = False,
    model_select: Callable[[Json], str | None] | None = None,
) -> dict[str, tuple[Effort, ...]] | None:
    """Start one short ACP session to read advertised effort configOptions per model."""
    from acp.connection import Connection
    from acp.exceptions import RequestError

    try:
        process = await spawn(argv, env=env, cwd=cwd)
    except OSError as error:
        raise EffortDiscoveryError(str(error) or type(error).__name__) from error
    conn: Connection | None = None
    try:
        assert process.stdin is not None and process.stdout is not None

        async def ignore(method: str, params: object, is_notification: bool) -> object:
            return None

        conn = Connection(ignore, process.stdin, process.stdout)
        init_params = {
            "protocolVersion": PROTOCOL_VERSION,
            "clientCapabilities": {},
            "clientInfo": CLIENT_INFO,
        }
        info = as_dict(
            await asyncio.wait_for(conn.send_request("initialize", init_params), PROBE_TIMEOUT_S)
        )
        methods = [as_dict(m).get("id") for m in as_list(info.get("authMethods"))]
        if auth_method is not None and auth_method in methods:
            auth_params = {"methodId": auth_method}
            await asyncio.wait_for(conn.send_request("authenticate", auth_params), PROBE_TIMEOUT_S)
        new_params = {"cwd": str(cwd), "mcpServers": []}
        started = as_dict(
            await asyncio.wait_for(conn.send_request("session/new", new_params), PROBE_TIMEOUT_S)
        )
        session_id = text_of(started.get("sessionId"))
        options = [as_dict(o) for o in as_list(started.get("configOptions"))]
        model_opt = next((o for o in options if o.get("id") == MODEL_OPTION), None)
        if all_models and model_opt is not None and session_id:
            found: dict[str, tuple[Effort, ...]] = {}
            current = text_of(model_opt.get("currentValue"))
            for choice in option_choices(model_opt):
                model = text_of(choice.get("value"))
                if not model:
                    continue
                if model == current:
                    model_opts = options
                else:
                    params = {"sessionId": session_id, "configId": MODEL_OPTION, "value": model}
                    reply = as_dict(
                        await asyncio.wait_for(
                            conn.send_request("session/set_config_option", params), PROBE_TIMEOUT_S
                        )
                    )
                    model_opts = [as_dict(o) for o in as_list(reply.get("configOptions"))]
                    current = model
                    if not model_opts:
                        continue
                opt = effort_option(model_opts)
                found[model] = option_values(opt) if opt is not None else ()
            return found
        if model_select is not None and model_opt is not None and session_id:
            chosen = model_select(model_opt)
            if chosen is None:
                return None
            if chosen != model_opt.get("currentValue"):
                params = {"sessionId": session_id, "configId": MODEL_OPTION, "value": chosen}
                reply = as_dict(
                    await asyncio.wait_for(
                        conn.send_request("session/set_config_option", params), PROBE_TIMEOUT_S
                    )
                )
                model_opts = [as_dict(o) for o in as_list(reply.get("configOptions"))]
                if not model_opts:
                    return None
                options = model_opts
        opt = effort_option(options)
        return {"": option_values(opt) if opt is not None else ()}
    except (OSError, TimeoutError, ConnectionError, RequestError, ValueError) as error:
        raise EffortDiscoveryError(str(error) or type(error).__name__) from error
    finally:
        if conn is not None:
            with contextlib.suppress(OSError, ConnectionError):
                await conn.close()
        await end(process)


def probe_cached(
    harness: str,
    version: str,
    run: Callable[[], dict[str, tuple[Effort, ...]] | None],
    *,
    key: str | None = None,
) -> dict[str, tuple[Effort, ...]] | None:
    """Read the versioned effort cache, else run the probe and update the cache."""
    cached = read_effort_cache(harness, version) if version else {}
    if key is None and cached:
        return cached
    if key is not None and key in cached:
        return cached
    found = run()
    if found and version:
        write_effort_cache(harness, version, found)
    return found


def cache_path(harness: str) -> Path:
    root = os.environ.get(STATE_ENV) or DEFAULT_STATE
    return Path(root).expanduser() / harness / EFFORT_CACHE_FILE


def read_effort_cache(harness: str, version: str) -> dict[str, tuple[Effort, ...]]:
    if not version:
        return {}
    path = cache_path(harness)
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict) or raw.get("version") != version:
        return {}
    entries = raw.get("entries")
    if not isinstance(entries, dict):
        return {}
    loaded: dict[str, tuple[Effort, ...]] = {}
    for key, values in entries.items():
        if isinstance(key, str) and isinstance(values, list):
            items = tuple(
                v
                for v in values
                if isinstance(v, str) or (isinstance(v, int) and not isinstance(v, bool))
            )
            loaded[key] = items
    return loaded


def write_effort_cache(
    harness: str, version: str, entries: Mapping[str, tuple[Effort, ...]]
) -> None:
    if not version:
        return
    path = cache_path(harness)
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock_path = path.with_suffix(".lock")
        with lock_path.open("a+") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            try:
                merged = {**read_effort_cache(harness, version), **entries}
                payload = {"version": version, "entries": {k: list(v) for k, v in merged.items()}}
                fd, tmp_name = tempfile.mkstemp(
                    dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
                )
                tmp = Path(tmp_name)
                try:
                    with os.fdopen(fd, "w") as handle:
                        handle.write(json.dumps(payload))
                    tmp.chmod(0o600)
                    os.replace(tmp, path)
                finally:
                    tmp.unlink(missing_ok=True)
            finally:
                fcntl.flock(lock_file, fcntl.LOCK_UN)
    except OSError:
        return
