"""Claude Code: worker role through claude-agent-sdk, and its orchestrator role."""

import asyncio
import contextlib
import json
import os
import re
import shutil
import subprocess
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path
from typing import (
    IO,
    TYPE_CHECKING,
    Any,
    Literal,
    Protocol,
    TypeVar,
    assert_never,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)

from typing_extensions import override

from delegate.config import Target
from delegate.harnesses.base import (
    Harness,
    ModelInfo,
    OrchestratorCapabilities,
    OrchestratorRole,
    ProcInfo,
    Session,
    SessionSpec,
    SetupHook,
    Steering,
    WorkerCapabilities,
    WorkerRole,
    end,
    spawn,
)
from delegate.model import Owner
from delegate.routes.base import RouteEnv
from delegate.types import (
    RUNTIME_MODES,
    Answer,
    Approval,
    Billing,
    Decision,
    Effort,
    Event,
    FailureKind,
    HarnessError,
    HarnessFailed,
    InteractionMode,
    LoginState,
    Message,
    NativeSessionId,
    PlanWindow,
    Question,
    Reply,
    RequestId,
    RuntimeMode,
    ToolCall,
    TurnEnded,
    TurnStarted,
    Usage,
)
from delegate.usage import delta

if TYPE_CHECKING:
    from claude_agent_sdk import (
        ClaudeSDKClient,
        PermissionResult,
        PermissionUpdate,
        ToolPermissionContext,
        Transport,
    )
    from pydantic import TypeAdapter

NAME = "claude"
BINARY = "claude"
PROTOCOL = "stream-json"
PERMISSION_MODES: Mapping[RuntimeMode, str] = {
    "approval-required": "default",
    "auto-accept-edits": "acceptEdits",
    "auto": "auto",
    "full-access": "bypassPermissions",
}
PLAN = "plan"
BYPASS = "bypassPermissions"
LIVE_MODES: Mapping[str, RuntimeMode] = {
    "default": "approval-required",
    "manual": "approval-required",
    "dontAsk": "approval-required",
    "acceptEdits": "auto-accept-edits",
    "auto": "auto",
    "bypassPermissions": "full-access",
}
SETTING_SOURCES = "user,project,local"
CONTROL = frozenset({"control_request", "control_response", "control_cancel_request"})
DROPPED = frozenset({"cancelled", "discarded", "refused"})
LIMIT_RESULTS = (None, "api_error", "blocking_limit")
OVERAGE_ALLOWED = frozenset({"allowed", "allowed_warning"})
HUMAN_ORIGINS = (None, "human")
UNKNOWN_LIMIT = "unknown"
RATE_LIMITED = 429
ASK = "AskUserQuestion"
EXIT_PLAN = "ExitPlanMode"
SUMMARY_KEYS = ("command", "file_path", "pattern", "url", "query", "description")
SUBSCRIPTION_KEY_SOURCE = "none"
ENTRYPOINT = "sdk-py"
PID_ENV = "CLAUDE_PID"
SESSION_ENV = "CLAUDE_CODE_SESSION_ID"
CONFIG_ENV = "CLAUDE_CONFIG_DIR"
BASE_URL_ENV = "ANTHROPIC_BASE_URL"
API_KEY_ENV = "ANTHROPIC_API_KEY"
CREDENTIAL_ENV = ("CLAUDE_CODE_OAUTH_TOKEN", CONFIG_ENV)
CREDENTIAL_NAMES = (API_KEY_ENV, CREDENTIAL_ENV[0])
DOT_DIR = ".claude"
SKILLS_DIR = "skills"
SKILL_FILE = "SKILL.md"
PRE_TOOL_USE = "pre-tool-use"
SESSION_ID = re.compile(r"[A-Za-z0-9-]{1,128}")
SHELL_TIMEOUT_S = 600
ACK_TIMEOUT_S = 5.0
CLOSE_TIMEOUT_S = 5.0
VERSION_TIMEOUT_S = 10.0
QUEUE_SIZE = 256
SDK_DRIFT = (ImportError, AttributeError, TypeError)
ID = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
    r"|toolu_[A-Za-z0-9]+|req_\d+_[0-9a-f]+"
)
COMMAND_LINE = re.compile(r"^/[A-Za-z0-9:_-]+$", re.MULTILINE)
MARKER = "<id:{}>"
WORKSPACE = "<workspace>"
HOME = "<home>"
EVERY = "*"
RECORDED_RESET = 2000000000
LEDGER_FIELDS = dict.fromkeys(
    (
        "inputTokens",
        "outputTokens",
        "cacheReadInputTokens",
        "cacheCreationInputTokens",
        "thinkingTokens",
        "costUSD",
    )
)
KEPT: Mapping[str, Mapping[str, Any]] = {
    "system": dict.fromkeys(
        (
            "type",
            "subtype",
            "session_id",
            "model",
            "apiKeySource",
            "permissionMode",
            "user_message_uuids",
        )
    ),
    "assistant": {
        **dict.fromkeys(("type", "parent_tool_use_id", "error", "user_message_uuids")),
        "message": {"content": dict.fromkeys(("type", "text", "name", "id", "input"))},
        "api_error_params": {"rate_limit_info": None},
    },
    "result": {
        **dict.fromkeys(
            (
                "type",
                "subtype",
                "is_error",
                "user_message_uuid",
                "user_message_uuids",
                "terminal_reason",
                "api_error_status",
            )
        ),
        "origin": {"kind": None},
        "modelUsage": {EVERY: LEDGER_FIELDS},
        "model_usage_since_last_result": {EVERY: LEDGER_FIELDS},
    },
    "command_lifecycle": dict.fromkeys(("type", "command_uuid", "state")),
    "rate_limit_event": {"type": None, "rate_limit_info": None},
    "control_request": {
        "type": None,
        "request_id": None,
        "request": dict.fromkeys(
            ("subtype", "tool_name", "input", "tool_use_id", "title", "description")
        ),
    },
    "control_response": {
        "type": None,
        "response": dict.fromkeys(("subtype", "request_id", "error")),
    },
    "control_cancel_request": dict.fromkeys(("type", "request_id")),
}
KEPT_SYSTEM = frozenset({"init", "status"})

Outcome = Literal["completed", "failed", "interrupted"]
Stop = Literal["interrupted", "auth"]
T = TypeVar("T")
N = TypeVar("N", int, float)


@dataclass(frozen=True, kw_only=True, slots=True)
class Block:
    type: str
    text: str = ""
    name: str = ""
    id: str = ""
    input: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True, slots=True)
class Body:
    content: tuple[Block, ...] = ()


@dataclass(frozen=True, kw_only=True, slots=True)
class LimitInfo:
    status: str
    rateLimitType: str | None = None
    resetsAt: float | None = None
    overageStatus: str | None = None
    isUsingOverage: bool = False
    overageInUse: bool = False


@dataclass(frozen=True, kw_only=True, slots=True)
class ApiErrorParams:
    rate_limit_info: LimitInfo | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class Ledger:
    """One model's token counts, as Claude reports them."""

    inputTokens: int = 0
    outputTokens: int = 0
    cacheReadInputTokens: int = 0
    cacheCreationInputTokens: int = 0
    thinkingTokens: int | None = None
    costUSD: float | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class Origin:
    kind: str | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class SystemFrame:
    task_id: str = ""
    task_type: str = ""
    is_backgrounded: bool = False
    type: Literal["system"]
    subtype: str
    session_id: str = ""
    model: str = ""
    apiKeySource: str = ""
    permissionMode: str | None = None
    user_message_uuids: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True, slots=True)
class AssistantFrame:
    type: Literal["assistant"]
    message: Body
    parent_tool_use_id: str | None = None
    error: str | None = None
    user_message_uuids: tuple[str, ...] = ()
    api_error_params: ApiErrorParams | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class ResultFrame:
    type: Literal["result"]
    subtype: str
    is_error: bool = False
    user_message_uuid: str | None = None
    user_message_uuids: tuple[str, ...] = ()
    terminal_reason: str | None = None
    api_error_status: int | None = None
    origin: Origin | None = None
    modelUsage: Mapping[str, Ledger] = field(default_factory=dict)
    model_usage_since_last_result: Mapping[str, Ledger] | None = None

    @property
    def prompts(self) -> frozenset[str]:
        """The user messages this result answers."""
        single = () if self.user_message_uuid is None else (self.user_message_uuid,)
        return frozenset(self.user_message_uuids or single)

    @property
    def human(self) -> bool:
        """Whether a prompt started this run rather than Claude itself (T3 5735-5749)."""
        return self.origin is None or self.origin.kind in HUMAN_ORIGINS


@dataclass(frozen=True, kw_only=True, slots=True)
class LifecycleFrame:
    type: Literal["command_lifecycle"]
    command_uuid: str
    state: str


@dataclass(frozen=True, kw_only=True, slots=True)
class RateLimitFrame:
    type: Literal["rate_limit_event"]
    rate_limit_info: LimitInfo


Frame = SystemFrame | AssistantFrame | ResultFrame | LifecycleFrame | RateLimitFrame
FRAMES: Mapping[str, type] = {
    "system": SystemFrame,
    "assistant": AssistantFrame,
    "result": ResultFrame,
    "command_lifecycle": LifecycleFrame,
    "rate_limit_event": RateLimitFrame,
}


@dataclass(frozen=True, kw_only=True, slots=True)
class Choice:
    label: str


@dataclass(frozen=True, kw_only=True, slots=True)
class Asked:
    question: str
    options: tuple[Choice, ...] = ()


@dataclass(frozen=True, kw_only=True, slots=True)
class AskInput:
    questions: tuple[Asked, ...]


@cache
def adapter(kind: type) -> "TypeAdapter[Any]":
    from pydantic import TypeAdapter

    return TypeAdapter(kind)


def parse(kind: type[T], raw: object) -> T:
    """Raw protocol input as one of this module's closed types, or protocol_drift."""
    from pydantic import ValidationError

    try:
        return adapter(kind).validate_python(raw)
    except ValidationError as error:
        raise HarnessError("protocol_drift", str(error)) from error


def frame_of(raw: Mapping[str, object]) -> Frame | None:
    kind = FRAMES.get(str(raw.get("type")))
    return None if kind is None else cast("Frame", parse(kind, raw))


def limit_blocks(info: LimitInfo) -> bool:
    """A rejection with no overage to fall back on, as T3 reads it."""
    overage = info.overageStatus in OVERAGE_ALLOWED or info.isUsingOverage or info.overageInUse
    return info.status == "rejected" and not overage


def scrubbed(info: object) -> object:
    """A rate limit as a recording keeps it: whether it blocked, its type and a fixed reset."""
    if not isinstance(info, dict):
        return info
    status = "rejected" if limit_blocks(parse(LimitInfo, info)) else "allowed"
    kept = {"status": status, "rateLimitType": info.get("rateLimitType")}
    return kept | ({"resetsAt": RECORDED_RESET} if info.get("resetsAt") is not None else {})


def prune(value: object, kept: Mapping[str, Any] | None) -> object:
    """Only the fields this module reads, so a recording keeps nothing else of the session."""
    if kept is None:
        return value
    if isinstance(value, list):
        return [prune(item, kept) for item in value]
    if not isinstance(value, dict):
        return value
    if EVERY in kept:
        return {key: prune(item, kept[EVERY]) for key, item in value.items()}
    return {key: prune(value[key], sub) for key, sub in kept.items() if key in value}


def recorded(frame: Mapping[str, object]) -> object | None:
    """A frame as a recording keeps it, or None for frames this module never reads."""
    kind = str(frame.get("type"))
    if kind == "system" and frame.get("subtype") not in KEPT_SYSTEM:
        return None
    kept = KEPT.get(kind)
    if kept is None:
        return None
    pruned = cast("dict[str, Any]", prune(frame, kept))
    if "rate_limit_info" in pruned:
        pruned["rate_limit_info"] = scrubbed(pruned["rate_limit_info"])
    params = pruned.get("api_error_params")
    if isinstance(params, dict) and "rate_limit_info" in params:
        pruned["api_error_params"] = {"rate_limit_info": scrubbed(params["rate_limit_info"])}
    return pruned


class Normalizer:
    """Replaces known paths, and ids with placeholders numbered in order of first appearance."""

    def __init__(self, paths: Mapping[str, str]) -> None:
        self.paths = sorted(paths.items(), key=lambda item: -len(item[0]))
        self.ids: dict[str, str] = {}

    def marker(self, found: re.Match[str]) -> str:
        actual = found.group(0)
        if actual not in self.ids:
            self.ids[actual] = MARKER.format(len(self.ids) + 1)
        return self.ids[actual]

    def __call__(self, value: object) -> object:
        if isinstance(value, str):
            for actual, placeholder in self.paths:
                value = value.replace(actual, placeholder)
            return ID.sub(self.marker, value)
        if isinstance(value, list):
            return [self(item) for item in value]
        if isinstance(value, dict):
            return {key: self(item) for key, item in value.items()}
        return value


def workspace_paths(cwd: Path, home: str | None) -> dict[str, str]:
    paths = {str(cwd): WORKSPACE, str(cwd.resolve()): WORKSPACE}
    if home:
        paths |= {home: HOME, str(Path(home).resolve()): HOME}
    return paths


class Wire(Protocol):
    """The claude-agent-sdk Transport surface, plus the processes it started."""

    @property
    def pids(self) -> tuple[int, ...]: ...

    async def connect(self) -> None: ...

    async def write(self, data: str) -> None: ...

    def read_messages(self) -> AsyncIterator[dict[str, Any]]: ...

    async def close(self) -> None: ...

    def is_ready(self) -> bool: ...

    async def end_input(self) -> None: ...


WireFactory = Callable[[Sequence[str], SessionSpec], Wire]


class Spawned:
    """The claude process on pipes, with the worker's environment and none of dg's own."""

    def __init__(self, argv: Sequence[str], spec: SessionSpec) -> None:
        self.argv = tuple(argv)
        self.spec = spec
        self.process: asyncio.subprocess.Process | None = None

    @property
    def pids(self) -> tuple[int, ...]:
        return () if self.process is None else (self.process.pid,)

    @property
    def exit_code(self) -> int | None:
        return None if self.process is None else self.process.returncode

    async def connect(self) -> None:
        path = shutil.which(self.argv[0], path=self.spec.env.get("PATH"))
        if path is None:
            raise HarnessError("not_installed")
        env = {**self.spec.env, "CLAUDE_CODE_ENTRYPOINT": ENTRYPOINT, "PWD": str(self.spec.cwd)}
        self.process = await spawn([path, *self.argv[1:]], env=env, cwd=self.spec.cwd)

    async def write(self, data: str) -> None:
        stdin = None if self.process is None else self.process.stdin
        if stdin is None or stdin.is_closing():
            raise HarnessError("crashed")
        stdin.write(data.encode())
        try:
            await stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as error:
            raise HarnessError("crashed") from error

    async def read_messages(self) -> AsyncIterator[dict[str, Any]]:
        process = self.process
        if process is None or process.stdout is None:
            raise HarnessError("crashed")
        while True:
            try:
                line = await process.stdout.readline()
            except ValueError as error:
                raise HarnessError("protocol_drift") from error
            if not line:
                break
            stripped = line.strip()
            if not stripped.startswith(b"{"):
                continue
            try:
                yield json.loads(stripped)
            except json.JSONDecodeError as error:
                raise HarnessError("protocol_drift") from error
        await process.wait()

    async def close(self) -> None:
        if self.process is not None and self.process.returncode is None:
            await end(self.process, CLOSE_TIMEOUT_S)

    def is_ready(self) -> bool:
        return self.process is not None and self.process.returncode is None

    async def end_input(self) -> None:
        if self.process is not None and self.process.stdin is not None:
            self.process.stdin.close()


class Wrapped:
    """A wire that forwards every call to the wire it wraps; subclasses change some."""

    def __init__(self, inner: Wire) -> None:
        self.inner = inner

    @property
    def pids(self) -> tuple[int, ...]:
        return self.inner.pids

    async def connect(self) -> None:
        await self.inner.connect()

    async def write(self, data: str) -> None:
        await self.inner.write(data)

    def read_messages(self) -> AsyncIterator[dict[str, Any]]:
        return self.inner.read_messages()

    async def close(self) -> None:
        await self.inner.close()

    def is_ready(self) -> bool:
        return self.inner.is_ready()

    async def end_input(self) -> None:
        await self.inner.end_input()


class Recording(Wrapped):
    """Record mode: tees a Spawned wire into a replay fixture in T3's form."""

    def __init__(self, inner: Spawned, path: Path, scenario: str, version: str) -> None:
        super().__init__(inner)
        self.spawned = inner
        self.path = path
        self.header = {
            "type": "transcript_start",
            "provider": NAME,
            "protocol": PROTOCOL,
            "version": version,
            "scenario": scenario,
        }
        spec = inner.spec
        self.normalize = Normalizer(workspace_paths(spec.cwd, spec.env.get("HOME")))
        self.file: IO[str] | None = None

    def line(self, entry: Mapping[str, object]) -> None:
        if self.file is not None:
            self.file.write(json.dumps(entry) + "\n")
            self.file.flush()

    def exit(self, code: int | None) -> None:
        status = "cancelled" if code is None else "success" if code == 0 else "error"
        self.line({"type": "runtime_exit", "status": status})
        if self.file is not None:
            self.file.close()
            self.file = None

    @override
    async def connect(self) -> None:
        self.file = self.path.open("w")
        self.line(self.header)
        spawned = {"type": "spawn", "argv": list(self.spawned.argv)}
        self.line({"type": "expect_outbound", "frame": self.normalize(spawned)})
        await self.inner.connect()

    @override
    async def write(self, data: str) -> None:
        self.line({"type": "expect_outbound", "frame": self.normalize(json.loads(data))})
        await self.inner.write(data)

    @override
    async def read_messages(self) -> AsyncIterator[dict[str, Any]]:
        async for frame in self.inner.read_messages():
            kept = recorded(frame)
            if kept is not None:
                self.line({"type": "emit_inbound", "frame": self.normalize(kept)})
            yield frame
        self.exit(self.spawned.exit_code)

    @override
    async def close(self) -> None:
        await self.inner.close()
        if self.file is not None:
            self.exit(None)


class Split(Wrapped):
    """Gives the SDK the control protocol and the session every other frame."""

    def __init__(self, inner: Wire, session: "ClaudeSession") -> None:
        super().__init__(inner)
        self.session = session

    @override
    async def read_messages(self) -> AsyncIterator[dict[str, Any]]:
        ended: FailureKind | None = None
        try:
            async for frame in self.inner.read_messages():
                if frame.get("type") in CONTROL:
                    yield frame
                else:
                    await self.session.observe(frame)
        except HarnessError as error:
            ended = error.kind
        finally:
            self.session.stop_events(ended)
        raise HarnessError(ended or "crashed")


class Turn:
    """One dg turn: its prompt and the steers it owes answers to, until results cover them."""

    def __init__(self, turn_id: str) -> None:
        self.id = turn_id
        self.owed = {turn_id}
        self.steers: dict[str, str] = {}
        self.background: set[str] = set()
        self.held: ResultFrame | None = None
        self.stop: Stop | None = None
        self.plan: str | None = None
        self.blocked: dict[str, float | None] = {}
        self.assistant_limit: tuple[str | None, float | None] | None = None


def new_id() -> str:
    return str(uuid.uuid4())


def permission_mode(spec: SessionSpec) -> str:
    """T3's mapping (ClaudeAdapterV2.ts permissionModeForClaudeRuntimePolicy)."""
    if spec.interaction_mode == PLAN:
        return PLAN
    return PERMISSION_MODES[spec.runtime_mode]


def usage_of(ledgers: Iterable[Ledger], model: str, billing: Billing) -> Usage:
    entries = list(ledgers)
    thinking = [entry.thinkingTokens for entry in entries if entry.thinkingTokens is not None]
    costs = [entry.costUSD for entry in entries if entry.costUSD is not None]
    cache_read = sum(entry.cacheReadInputTokens for entry in entries)
    cache_write = sum(entry.cacheCreationInputTokens for entry in entries)
    return Usage(
        harness=NAME,
        model=model,
        billing=billing,
        status="complete",
        input_tokens=sum(entry.inputTokens for entry in entries) + cache_read + cache_write,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        output_tokens=sum(entry.outputTokens for entry in entries),
        reasoning_tokens=sum(thinking) if thinking else None,
        reported_cost_usd=sum(costs) if costs else None,
    )


def added(left: N | None, right: N | None) -> N | None:
    if left is None or right is None:
        return right if left is None else left
    return left + right


def plus(before: Usage | None, part: Usage) -> Usage:
    if before is None:
        return part
    return replace(
        part,
        input_tokens=before.input_tokens + part.input_tokens,
        cache_read_tokens=before.cache_read_tokens + part.cache_read_tokens,
        cache_write_tokens=before.cache_write_tokens + part.cache_write_tokens,
        output_tokens=before.output_tokens + part.output_tokens,
        reasoning_tokens=added(before.reasoning_tokens, part.reasoning_tokens),
        reported_cost_usd=added(before.reported_cost_usd, part.reported_cost_usd),
    )


def usage_limited(turn: Turn, result: ResultFrame) -> bool:
    """T3's usageLimited (ClaudeAdapterV2.ts 14289), and a result that is a bare 429."""
    if result.api_error_status == RATE_LIMITED:
        return True
    limited = bool(turn.blocked) or turn.assistant_limit is not None
    failed = result.subtype != "success" or result.api_error_status is None
    return limited and failed and result.terminal_reason in LIMIT_RESULTS


def reset_at(turn: Turn) -> float | None:
    """T3's reset (ClaudeAdapterV2.ts 14350-14366): the latest, or none if a limit has none."""
    times = list(turn.blocked.values())
    if turn.assistant_limit is not None:
        kind, reset = turn.assistant_limit
        if kind is not None and kind not in turn.blocked:
            times.append(reset)
    known = [time for time in times if time is not None]
    return max(known) if known and len(known) == len(times) else None


def turn_outcome(turn: Turn, result: ResultFrame | None) -> Outcome:
    if turn.stop == "interrupted":
        return "interrupted"
    if result is not None and result.subtype == "success" and not result.is_error:
        return "completed"
    return "failed"


def summary(data: Mapping[str, object]) -> str:
    return next((str(data[key]) for key in SUMMARY_KEYS if data.get(key)), "")


def session_rules(tool: str, suggestions: Sequence["PermissionUpdate"]) -> list["PermissionUpdate"]:
    """T3's toSessionPermissionUpdates: Claude's suggestions kept for the session, or the tool."""
    from claude_agent_sdk import PermissionUpdate
    from claude_agent_sdk.types import PermissionRuleValue

    if suggestions:
        return [replace(suggestion, destination="session") for suggestion in suggestions]
    rule = PermissionRuleValue(tool_name=tool)
    return [
        PermissionUpdate(type="addRules", rules=[rule], behavior="allow", destination="session")
    ]


def content(text: str) -> str | list[dict[str, str]]:
    """T3's skill dispatch: a /name line opens its own text block, where Claude expands it."""
    found = COMMAND_LINE.search(text)
    if found is None or found.start() == 0:
        return text
    lead, command = text[: found.start()].rstrip(), text[found.start() :]
    return [{"type": "text", "text": lead}, {"type": "text", "text": command}]


async def single(message: Mapping[str, object]) -> AsyncIterator[dict[str, Any]]:
    yield dict(message)


class ClaudeSteering(Steering):
    def __init__(self, session: "ClaudeSession") -> None:
        self.session = session

    @override
    async def steer(self, text: str) -> None:
        await self.session.steer(text)


class ClaudeSession(Session):
    """One claude process: frames arrive through Split, permission asks through can_use_tool."""

    def __init__(self, spec: SessionSpec, native_id: NativeSessionId) -> None:
        self.spec = spec
        self.native_id = native_id
        self.steering = ClaudeSteering(self)
        self.pids = ()
        self.client: ClaudeSDKClient | None = None
        self.queue: asyncio.Queue[Event | None] = asyncio.Queue(QUEUE_SIZE)
        self.ended: FailureKind | None = None
        self.over = False
        self.turns: dict[str, Turn] = {}
        self.wake: Turn | None = None
        self.acks: dict[str, asyncio.Future[str]] = {}
        self.replies: dict[RequestId, asyncio.Future[Reply]] = {}
        self.model = spec.target.model
        self.billing: Billing = "unknown"
        self.opened: str | None = None
        self.mode: str | None = None
        self.spent: Usage | None = None
        self.totals: Usage | None = None

    async def emit(self, event: Event) -> None:
        await self.queue.put(event)

    def stop_events(self, ended: FailureKind | None = None) -> None:
        """End events(); with a kind, events() raises it for the supervisor to report."""
        self.ended = ended
        try:
            self.queue.put_nowait(None)
        except asyncio.QueueFull:
            self.over = True

    @override
    async def events(self) -> AsyncIterator[Event]:
        while not (self.over and self.queue.empty()):
            event = await self.queue.get()
            if event is None:
                break
            yield event
        if self.ended is not None:
            raise HarnessError(self.ended)

    def sdk(self) -> "ClaudeSDKClient":
        if self.client is None:
            raise HarnessError("crashed")
        return self.client

    def current(self) -> Turn | None:
        return next((turn for turn in reversed(self.turns.values()) if turn.stop is None), None)

    def owner(self, prompts: Iterable[str]) -> Turn | None:
        wanted = set(prompts)
        if not wanted:
            return self.wake or self.current()
        return next((turn for turn in self.turns.values() if turn.owed & wanted), None)

    async def send(
        self, text: str | list[dict[str, str]], message_id: str, **extra: object
    ) -> None:
        message = {
            "type": "user",
            "message": {"role": "user", "content": text},
            "parent_tool_use_id": None,
            "session_id": self.native_id,
            "uuid": message_id,
            **extra,
        }
        await self.control(lambda client: client.query(single(message)))

    async def control(self, call: Callable[["ClaudeSDKClient"], Any]) -> None:
        try:
            await call(self.sdk())
        except HarnessError:
            raise
        except SDK_DRIFT as error:
            raise HarnessError("protocol_drift", type(error).__name__) from error
        except Exception as error:
            raise HarnessError("protocol", type(error).__name__) from error

    @override
    async def prompt(self, text: str, output_schema: Mapping[str, object] | None) -> None:
        """Start a turn; a schema is asked for by the brief and checked by dg, as T3 does."""
        opened = self.opened
        if self.mode == PLAN and opened is not None and opened != PLAN:
            await self.control(lambda client: client.set_permission_mode(cast("Any", opened)))
            self.mode = opened
        turn = Turn(new_id())
        self.turns[turn.id] = turn
        await self.emit(TurnStarted(turn_id=turn.id))
        await self.send(content(text), turn.id)

    async def steer(self, text: str) -> None:
        """Join the running turn with priority next; a steer refused at once is steer_rejected."""
        turn = self.current()
        if turn is None:
            raise HarnessError("steer_rejected")
        message_id = new_id()
        ack: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        self.acks[message_id] = ack
        turn.owed.add(message_id)
        turn.steers[message_id] = text
        try:
            await self.send(text, message_id, priority="next")
            state = await asyncio.wait_for(ack, ACK_TIMEOUT_S)
        except TimeoutError:
            return
        finally:
            self.acks.pop(message_id, None)
        if state in DROPPED:
            raise HarnessError("steer_rejected")

    @override
    async def interrupt(self) -> None:
        for turn in self.turns.values():
            turn.stop = turn.stop or "interrupted"
        await self.control(lambda client: client.interrupt())

    @override
    async def respond(self, reply: Reply) -> None:
        future = self.replies.get(reply.request_id)
        if future is not None and not future.done():
            future.set_result(reply)

    async def ask(self, request: Question | Approval) -> Reply:
        future: asyncio.Future[Reply] = asyncio.get_running_loop().create_future()
        self.replies[request.request_id] = future
        try:
            await self.emit(request)
            return await future
        finally:
            self.replies.pop(request.request_id, None)

    async def can_use_tool(
        self, tool: str, data: dict[str, Any], context: "ToolPermissionContext"
    ) -> "PermissionResult":
        """T3's canUseTool (ClaudeAdapterV2.ts 14677); drift fails the session and denies."""
        from claude_agent_sdk import PermissionResultDeny

        try:
            return await self.permission(tool, data, context)
        except HarnessError as error:
            await self.emit(HarnessFailed(kind=error.kind))
            return PermissionResultDeny()

    async def permission(
        self, tool: str, data: dict[str, Any], context: "ToolPermissionContext"
    ) -> "PermissionResult":
        from claude_agent_sdk import PermissionResultAllow, PermissionResultDeny

        turn = self.current()
        if turn is None or self.wake is not None:
            return PermissionResultDeny()
        request_id = context.tool_use_id or new_id()
        if tool == ASK:
            return PermissionResultAllow(updated_input=await self.questions(turn, request_id, data))
        if tool == EXIT_PLAN:
            plan = data.get(PLAN)
            turn.plan = plan if isinstance(plan, str) else turn.plan
            return PermissionResultDeny(message=self.spec.plan_captured)
        detail = summary(data) or context.title or context.description or json.dumps(data)
        approval = Approval(
            request_id=RequestId(request_id), turn_id=turn.id, action=tool, detail=detail
        )
        reply = await self.ask(approval)
        match reply:
            case Answer():
                return PermissionResultDeny()
            case Decision(verdict="deny"):
                return PermissionResultDeny()
            case Decision(verdict="allow_session"):
                rules = session_rules(tool, context.suggestions)
                return PermissionResultAllow(updated_input=data, updated_permissions=rules)
            case Decision():
                return PermissionResultAllow(updated_input=data)
            case _:
                assert_never(reply)

    async def questions(self, turn: Turn, request_id: str, data: dict[str, Any]) -> dict[str, Any]:
        """AskUserQuestion's questions, each its own dg question, answered in updated_input."""
        asked = parse(AskInput, data)
        many = len(asked.questions) > 1
        answers: dict[str, str] = {}
        for index, item in enumerate(asked.questions):
            question = Question(
                request_id=RequestId(f"{request_id}.{index}" if many else request_id),
                turn_id=turn.id,
                text=item.question,
                choices=tuple(choice.label for choice in item.options),
            )
            reply = await self.ask(question)
            text = (reply.choice or reply.text) if isinstance(reply, Answer) else None
            answers[item.question] = text or ""
        return {**data, "answers": answers}

    async def observe(self, raw: Mapping[str, object]) -> None:
        frame = frame_of(raw)
        match frame:
            case None:
                return
            case SystemFrame():
                await self.on_system(frame)
            case AssistantFrame():
                await self.on_assistant(frame)
            case LifecycleFrame():
                await self.on_lifecycle(frame)
            case RateLimitFrame():
                self.on_limit(frame.rate_limit_info)
            case ResultFrame():
                await self.on_result(frame)
            case _:
                assert_never(frame)

    async def on_system(self, frame: SystemFrame) -> None:
        if (
            frame.subtype == "task_started"
            and frame.task_type == "local_bash"
            and frame.is_backgrounded
        ):
            turn = self.current()
            if turn is not None and frame.task_id:
                turn.background.add(frame.task_id)
        elif frame.subtype == "task_notification":
            for turn in tuple(self.turns.values()):
                if frame.task_id in turn.background:
                    turn.background.remove(frame.task_id)
                    if not turn.background and not turn.owed and turn.held is not None:
                        await self.finish(turn, turn.held)
        if frame.permissionMode is not None:
            self.mode = frame.permissionMode
            self.opened = self.opened or frame.permissionMode
        if frame.subtype != "init":
            return
        if frame.session_id:
            self.native_id = NativeSessionId(frame.session_id)
        self.model = frame.model or self.model
        native_login = (
            frame.apiKeySource == SUBSCRIPTION_KEY_SOURCE
            and not self.spec.route.base_url
            and self.spec.route.api_key is None
            and not self.spec.env.get(API_KEY_ENV)
        )
        self.billing = "subscription" if native_login else "metered"
        if not frame.user_message_uuids and not self.turns:
            self.wake = Turn(new_id())

    async def on_assistant(self, frame: AssistantFrame) -> None:
        turn = self.owner(frame.user_message_uuids)
        if turn is None or frame.parent_tool_use_id is not None:
            return
        if frame.error == "authentication_failed":
            turn.stop = "auth"
        turn.assistant_limit = None
        if frame.error == "rate_limit":
            info = frame.api_error_params.rate_limit_info if frame.api_error_params else None
            blocking = info if info is not None and limit_blocks(info) else None
            turn.assistant_limit = (None, None)
            if blocking is not None:
                kind = blocking.rateLimitType or UNKNOWN_LIMIT
                turn.assistant_limit = (kind, blocking.resetsAt)
        for block in frame.message.content:
            if block.type == "text" and block.text:
                await self.emit(Message(turn_id=turn.id, text=block.text))
            elif block.type == "tool_use":
                call = ToolCall(turn_id=turn.id, name=block.name, summary=summary(block.input))
                await self.emit(call)

    def on_limit(self, info: LimitInfo) -> None:
        """T3 keeps each limit type's rejection until that type is allowed again."""
        kind = info.rateLimitType or UNKNOWN_LIMIT
        window = PlanWindow(
            window=kind,
            status=info.status,
            reset_at=info.resetsAt,
            overage=info.isUsingOverage or info.overageInUse,
        )
        self.plan_state = (*tuple(item for item in self.plan_state if item.window != kind), window)
        turn = self.wake or self.current()
        if turn is None:
            return
        if limit_blocks(info):
            turn.blocked[kind] = info.resetsAt
        else:
            turn.blocked.pop(kind, None)

    async def on_lifecycle(self, frame: LifecycleFrame) -> None:
        """A steer dropped after Claude queued it goes again as a plain message (T3 11344-11373)."""
        ack = self.acks.get(frame.command_uuid)
        if ack is not None and not ack.done():
            ack.set_result(frame.state)
        turn = self.owner((frame.command_uuid,))
        if frame.state not in DROPPED or turn is None:
            return
        turn.owed.discard(frame.command_uuid)
        text = turn.steers.pop(frame.command_uuid, None)
        if text is not None and ack is None and turn.stop is None:
            message_id = new_id()
            turn.owed.add(message_id)
            turn.steers[message_id] = text
            await self.send(text, message_id)
        elif not turn.owed:
            await self.finish(turn, turn.held)

    def count(self, result: ResultFrame) -> None:
        """Add a result's usage: the CLI's per-result figures, else its running totals' growth."""
        since = result.model_usage_since_last_result
        if since is not None:
            part = usage_of(since.values(), self.model, self.billing)
        else:
            totals = usage_of(result.modelUsage.values(), self.model, self.billing)
            part, self.totals = delta(totals, self.totals), totals
        models = since if since is not None else result.modelUsage
        part = replace(part, model_reported=next(iter(models)) if len(models) == 1 else None)
        self.spent = plus(self.spent, part)

    async def on_result(self, result: ResultFrame) -> None:
        self.count(result)
        wake, self.wake = self.wake, None
        answered = result.prompts
        if not answered and (wake is not None or not result.human):
            await self.finish(wake or Turn(new_id()), result)
            return
        current = self.current()
        if not answered and current is not None:
            answered = frozenset(current.owed)
        for turn in [turn for turn in self.turns.values() if turn.owed & answered]:
            turn.owed -= answered
            if turn.owed and turn.stop is None and not result.is_error:
                turn.held = result
                continue
            await self.finish(turn, result)

    async def finish(self, turn: Turn, result: ResultFrame | None) -> None:
        if turn.background and turn_outcome(turn, result) == "completed":
            turn.held = result
            return
        self.turns.pop(turn.id, None)
        usage, self.spent = self.spent, None
        if turn.stop == "auth":
            await self.emit(HarnessFailed(kind="auth"))
            return
        if result is not None and usage_limited(turn, result):
            await self.emit(HarnessFailed(kind="usage_limit", reset_at=reset_at(turn)))
            return
        outcome = turn_outcome(turn, result)
        if outcome == "completed" and turn.plan is not None:
            await self.emit(Message(turn_id=turn.id, text=turn.plan))
        await self.emit(TurnEnded(turn_id=turn.id, outcome=outcome, usage=usage))


def command(spec: SessionSpec, native_id: NativeSessionId) -> list[str]:
    """claude's argv: stream-json both ways, permission asks to the SDK, the user's settings."""
    mode = permission_mode(spec)
    session = f"--resume={spec.resume}" if spec.resume else f"--session-id={native_id}"
    argv = [BINARY, "--output-format", PROTOCOL, "--verbose", f"--model={spec.target.model}"]
    if spec.target.effort is not None:
        argv += [f"--effort={spec.target.effort}"]
    argv += ["--permission-prompt-tool=stdio", f"--permission-mode={mode}", session]
    argv += [f"--setting-sources={SETTING_SOURCES}"]
    argv += ["--allow-dangerously-skip-permissions"] if mode == BYPASS else []
    return [*argv, "--input-format", PROTOCOL]


@cache
def sdk_efforts() -> tuple[Effort, ...]:
    """Effort values declared on ClaudeAgentOptions.effort (T3 ClaudeAdapterV2.ts:1403-1553)."""
    try:
        import claude_agent_sdk as sdk

        hint = get_type_hints(sdk.ClaudeAgentOptions).get("effort")
    except (ImportError, AttributeError, NameError, TypeError):
        return ()
    found: list[Effort] = []
    for part in get_args(hint) or (hint,):
        if get_origin(part) is Literal:
            for item in get_args(part):
                if isinstance(item, str) or (isinstance(item, int) and not isinstance(item, bool)):
                    found.append(item)
    return tuple(found)


def route_env(spec: SessionSpec) -> SessionSpec:
    """The route's endpoint and key as the variables claude reads."""
    route = spec.route
    extra = {BASE_URL_ENV: route.base_url} if route.base_url else {}
    extra |= {API_KEY_ENV: route.api_key} if route.api_key else {}
    return replace(spec, env={**spec.env, **extra}) if extra else spec


@contextlib.asynccontextmanager
async def open_session(spec: SessionSpec, wire: WireFactory) -> AsyncGenerator[Session]:
    spec = route_env(spec)
    native_id = spec.resume or NativeSessionId(new_id())
    session = ClaudeSession(spec, native_id)
    split = Split(wire(command(spec, native_id), spec), session)
    client: ClaudeSDKClient | None = None
    try:
        try:
            import claude_agent_sdk as sdk

            effort = None if spec.target.effort is None else str(spec.target.effort)
            options = sdk.ClaudeAgentOptions(
                can_use_tool=session.can_use_tool,
                effort=cast("Any", effort),
            )
            client = sdk.ClaudeSDKClient(options, transport=cast("Transport", split))
            session.client = client
            await client.connect()
        except HarnessError:
            raise
        except SDK_DRIFT as error:
            raise HarnessError("protocol_drift", type(error).__name__) from error
        except Exception as error:
            raise HarnessError("crashed", type(error).__name__) from error
        session.pids = split.pids
        yield session
    finally:
        if client is not None:
            await client.disconnect()
        await split.close()


class ClaudeWorker(WorkerRole):
    credential_env = CREDENTIAL_ENV
    credential_names = CREDENTIAL_NAMES

    def __init__(self, wire: WireFactory = Spawned) -> None:
        self.wire = wire

    @override
    def login_status(
        self, route: RouteEnv, environ: Mapping[str, str], route_key: str | None = None
    ) -> LoginState:
        path = shutil.which(BINARY, path=environ.get("PATH"))
        if path is None:
            return "unknown"
        env = dict(environ)
        if route.base_url is not None:
            env[BASE_URL_ENV] = route.base_url
        if route.api_key is not None:
            env[API_KEY_ENV] = route.api_key
        try:
            run = subprocess.run(
                [path, "auth", "status"],
                capture_output=True,
                text=True,
                timeout=VERSION_TIMEOUT_S,
                check=False,
                env=env,
            )
        except (OSError, subprocess.SubprocessError):
            return "unknown"
        return parse_auth_status(run.stdout)

    @override
    def capabilities(self, version: str) -> WorkerCapabilities:
        return WorkerCapabilities(
            can_ask_questions=True,
            can_request_approval=True,
            can_resume=True,
            modes=RUNTIME_MODES,
            can_plan=True,
            can_steer="yes",
        )

    @override
    def open(self, spec: SessionSpec) -> contextlib.AbstractAsyncContextManager[Session]:
        return open_session(spec, self.wire)

    @override
    def list_models(self, route: RouteEnv) -> list[ModelInfo]:
        return []

    @override
    def effort_values(self, target: Target, route: RouteEnv) -> tuple[Effort, ...] | None:
        return sdk_efforts() or None

    @override
    def visible_skills(self) -> frozenset[str]:
        folder = Path(os.environ.get(CONFIG_ENV) or Path.home() / DOT_DIR) / SKILLS_DIR
        if not folder.is_dir():
            return frozenset()
        return frozenset(entry.name for entry in folder.iterdir() if (entry / SKILL_FILE).is_file())


def write_record(path: Path, record: Mapping[str, object]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(record))
    temporary.chmod(0o600)
    os.replace(temporary, path)


def read_record(path: Path) -> Mapping[str, object]:
    try:
        found = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


class ClaudeOrchestrator(OrchestratorRole):
    """The owner by argv[0] or CLAUDE_PID; live modes from the PreToolUse hook's records."""

    setup_hooks = (
        SetupHook(
            settings=".claude/settings.json",
            event="PreToolUse",
            matcher="*",
            argv=("dg", "hook", "claude", "pre-tool-use"),
        ),
    )
    skill_directories = (".claude/skills",)
    setup_advice = True

    session_env = SESSION_ENV

    def __init__(self, records: Path) -> None:
        self.records = records

    @override
    def capabilities(self, version: str) -> OrchestratorCapabilities:
        return OrchestratorCapabilities(
            runs_background_commands=True,
            shell_timeout_s=SHELL_TIMEOUT_S,
            sandboxed_shell=False,
            can_receive_push=False,
        )

    @override
    def is_me(self, proc: ProcInfo) -> bool:
        named = bool(proc.argv) and Path(proc.argv[0]).name == BINARY
        return named or os.environ.get(PID_ENV) == str(proc.pid)

    def record(self, session: str) -> Path | None:
        return self.records / f"{session}.json" if SESSION_ID.fullmatch(session) else None

    @override
    def modes(
        self, proc: ProcInfo, session: str | None
    ) -> tuple[RuntimeMode | None, InteractionMode | None]:
        path = self.record(session or "")
        found = read_record(path) if path is not None else {}
        value = found.get("runtime")
        runtime = cast("RuntimeMode", value) if value in RUNTIME_MODES else None
        if "interaction" not in found:
            return runtime, None
        return runtime, PLAN if found["interaction"] == PLAN else "default"

    @override
    async def push(self, owner: Owner, text: str) -> None:
        raise HarnessError("protocol")

    @override
    def on_hook(self, event: str, payload: Mapping[str, object]) -> None:
        """Record the session's permission mode before each tool call; plan keeps the last one."""
        session, mode = payload.get("session_id"), payload.get("permission_mode")
        path = self.record(session) if isinstance(session, str) else None
        if event != PRE_TOOL_USE or path is None or not isinstance(mode, str):
            return
        runtime = read_record(path).get("runtime") if mode == PLAN else LIVE_MODES.get(mode)
        interaction = PLAN if mode == PLAN else "default"
        write_record(path, {"runtime": runtime, "interaction": interaction})


def parse_auth_status(text: str) -> LoginState:
    """The login state claude's auth status reports, from its JSON body."""
    try:
        found = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return "unknown"
    logged = found.get("loggedIn") if isinstance(found, dict) else None
    if logged is True:
        return "logged_in"
    if logged is False:
        return "logged_out"
    return "unknown"


@cache
def cli_version() -> str:
    path = shutil.which(BINARY)
    if path is None:
        return ""
    try:
        found = subprocess.run(
            [path, "--version"],
            capture_output=True,
            text=True,
            timeout=VERSION_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return found.stdout.split(" ", 1)[0].strip()


class ClaudeHarness(Harness):
    name = NAME

    def __init__(self, state: Path) -> None:
        self.worker = ClaudeWorker()
        self.orchestrator = ClaudeOrchestrator(state / NAME)

    @override
    def binary(self, environ: Mapping[str, str]) -> str:
        return BINARY

    @override
    def version(self) -> str:
        return cli_version()
