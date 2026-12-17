"""Codex: worker role through codex app-server, and its orchestrator role."""

import asyncio
import contextlib
import itertools
import json
import os
import re
import shutil
import subprocess
import time
from collections.abc import AsyncGenerator, AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import IO, Any, Literal, TypeVar, assert_never

from typing_extensions import override

from delegate.config import Target
from delegate.harnesses import codex_protocol as wire
from delegate.harnesses.base import (
    Harness,
    ModelInfo,
    OrchestratorCapabilities,
    OrchestratorRole,
    ProcInfo,
    Session,
    SessionSpec,
    Steering,
    WorkerCapabilities,
    WorkerRole,
    end,
    spawn,
    unwrap_single,
    version_output,
    writable_roots,
    write_stdin,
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
    UsageUpdated,
)
from delegate.usage import delta

T = TypeVar("T")
NAME = "codex"
COMMAND = ("codex",)
APP_SERVER = ("app-server",)
CLIENT = wire.ClientInfo(name="dg", version="1")
HOME_ENV = "CODEX_HOME"
THREAD_ENV = "CODEX_THREAD_ID"
RECORD_ENV = "DG_RECORD_DIR"
ROUTE_KEY_ENV = "CODEX_ROUTE_API_KEY"
KEY_ENV = "OPENAI_API_KEY"
PROVIDER = "dg"
OPEN_TIMEOUT_S = 30.0
PUSH_TIMEOUT_S = 20.0
VERSION_TIMEOUT_S = 10.0
METHOD_NOT_FOUND = -32601
HTTP_TOO_MANY = 429
VERSION = re.compile(r"(\d+\.\d+\.\d+\S*)")
LOGGED_IN = re.compile(r"^Logged in\b")
LOGGED_OUT = re.compile(r"^Not logged in\b")
USER_AGENT = re.compile(r"^[^/\s]+/(\S+)")
QUIET = (
    "item/agentMessage/delta",
    "item/plan/delta",
    "item/reasoning/summaryTextDelta",
    "item/reasoning/summaryPartAdded",
    "item/reasoning/textDelta",
    "item/commandExecution/outputDelta",
    "item/fileChange/outputDelta",
    "turn/diff/updated",
)
USAGE_LIMITS = frozenset({"usageLimitExceeded", "rateLimitExceeded"})
UNAUTHORIZED = "unauthorized"
HTTP_ERROR = re.compile(r"unexpected status (\d{3})[^:\n]*:\s*", re.I)
REQUEST_ID = re.compile(r"(?:^|, )request id: (?!sk-)([a-z0-9_-]{1,128})(?=,|\n|$)", re.I)
PROVIDER_MESSAGE = re.compile(r'"message"\s*:\s*"([^"]+)"')
SAFE_MESSAGE = re.compile(r"[\w .,'()!?`/-]{1,200}")
CREDENTIAL = re.compile(r"bearer|token\b|key|secret|password|sk-|//|[\w-]{32}", re.I)
DECISIONS: Mapping[str, wire.Decision] = {
    "allow_once": "accept",
    "allow_session": "acceptForSession",
    "deny": "decline",
}
BILLING: Mapping[str, Billing] = {
    "chatgpt": "subscription",
    "apiKey": "metered",
    "amazonBedrock": "metered",
}
SKILL_FILE = "SKILL.md"
CONTEXT_MARKER = '"turn_context"'


@dataclass(frozen=True, kw_only=True, slots=True)
class Permissions:
    """One runtime mode as Codex's turn settings."""

    approval: wire.ApprovalPolicy
    reviewer: wire.Reviewer
    sandbox: wire.SandboxKind


PERMISSIONS: Mapping[RuntimeMode, Permissions] = {
    "approval-required": Permissions(approval="untrusted", reviewer="user", sandbox="readOnly"),
    "auto-accept-edits": Permissions(
        approval="on-request", reviewer="user", sandbox="workspaceWrite"
    ),
    "auto": Permissions(approval="on-request", reviewer="auto_review", sandbox="workspaceWrite"),
    "full-access": Permissions(approval="never", reviewer="user", sandbox="dangerFullAccess"),
}


@dataclass(frozen=True, kw_only=True, slots=True)
class PendingApproval:
    rpc_id: wire.RpcId
    turn_id: str


@dataclass(frozen=True, kw_only=True, slots=True)
class PendingQuestion:
    rpc_id: wire.RpcId
    turn_id: str
    question_id: str


Pending = PendingApproval | PendingQuestion


@dataclass(frozen=True, kw_only=True, slots=True)
class CodexTurn:
    requests: Mapping[RequestId, Pending] = field(default_factory=dict)
    answers: Mapping[wire.RpcId, Mapping[str, str | None]] = field(default_factory=dict)
    counts: tuple[wire.TokenBreakdown, wire.TokenBreakdown] | None = None
    error: wire.TurnError | None = None
    files: Mapping[str, str] = field(default_factory=dict)
    partial: bool = False


class RpcError(Exception):
    """A JSON-RPC error answer from codex app-server."""

    def __init__(self, error: object) -> None:
        super().__init__(error)
        self.error = error


def codex_home(environ: Mapping[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    return Path(env.get(HOME_ENV) or Path.home() / ".codex")


def installed_version(command: tuple[str, ...]) -> str:
    """The version the codex at command reports, or an empty string if it does not run."""
    found = VERSION.search(version_output(command, VERSION_TIMEOUT_S))
    return found.group(1) if found else ""


def parse_login_status(text: str) -> LoginState:
    """The login state codex's login status reports, from its first line."""
    line = text.strip()
    if LOGGED_IN.search(line):
        return "logged_in"
    if LOGGED_OUT.search(line):
        return "logged_out"
    return "unknown"


def launch(spec: SessionSpec, command: Sequence[str]) -> tuple[list[str], dict[str, str]]:
    """The app-server argv and environment, with the route's endpoint as a model provider."""
    argv = [*command, *APP_SERVER]
    env = dict(spec.env)
    route = spec.route
    if route.base_url:
        prefix = f"model_providers.{PROVIDER}"
        argv += ["-c", f"model_provider={json.dumps(PROVIDER)}"]
        argv += ["-c", f"{prefix}.name={json.dumps(PROVIDER)}"]
        argv += ["-c", f"{prefix}.base_url={json.dumps(route.base_url)}"]
        argv += ["-c", f'{prefix}.wire_api="responses"']
        if route.api_key:
            env[ROUTE_KEY_ENV] = route.api_key
            argv += ["-c", f"{prefix}.env_key={json.dumps(ROUTE_KEY_ENV)}"]
        if route.headers:
            headers = []
            for index, (name, value) in enumerate(route.headers.items()):
                variable = f"CODEX_ROUTE_HEADER_{index}"
                env[variable] = value
                headers.append(f'{json.dumps(name)}="{variable}"')
            argv += ["-c", f"{prefix}.env_http_headers={{{','.join(headers)}}}"]
    elif route.api_key:
        env[KEY_ENV] = route.api_key
    return argv, env


def recorder(env: Mapping[str, str]) -> IO[str] | None:
    """The stdio tee for record mode, when the worker's environment names a record folder."""
    folder = env.get(RECORD_ENV)
    if not folder:
        return None
    path = Path(folder)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    name = path / f"{NAME}-{time.time_ns()}-{os.getpid()}.jsonl"
    return os.fdopen(os.open(name, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a")


def effort_of(spec: SessionSpec) -> str | None:
    return None if spec.target.effort is None else str(spec.target.effort)


def thread_config(spec: SessionSpec) -> dict[str, object]:
    """Thread reasoning effort config (T3 CodexAdapterV2.ts:1014-1026)."""
    effort = effort_of(spec)
    config: dict[str, object] = {"model_reasoning_effort": effort} if effort else {}
    if roots := writable_roots(spec):
        config["sandbox_workspace_write.writable_roots"] = roots
    return config


def cached_models() -> list[dict[str, object]]:
    """Model entries from codex's models_cache.json (T3 CodexChatGptModels.ts:50-65)."""
    try:
        cached = json.loads((codex_home() / "models_cache.json").read_text())
    except (OSError, ValueError):
        return []
    models = cached.get("models", []) if isinstance(cached, dict) else []
    return [model for model in models if isinstance(model, dict) and model.get("slug")]


def model_efforts(entry: Mapping[str, object]) -> tuple[Effort, ...]:
    levels = entry.get("supported_reasoning_levels")
    if not isinstance(levels, list):
        return ()
    return tuple(
        level["effort"]
        for level in levels
        if isinstance(level, dict) and isinstance(level.get("effort"), str)
    )


def billing(account: wire.AccountResult, route: RouteEnv) -> Billing:
    if route.base_url or route.api_key is not None:
        return "metered"
    if account.account is None:
        return "unknown"
    return BILLING.get(account.account.type, "unknown")


def usage_of(
    tokens: wire.TokenBreakdown, model: str, billed: Billing, *, partial: bool = False
) -> Usage:
    """Codex's counts in dg's convention: input includes cache reads, output includes reasoning."""
    return Usage(
        harness=NAME,
        model=model,
        billing=billed,
        status="partial" if partial else "complete",
        input_tokens=tokens.inputTokens,
        cache_read_tokens=tokens.cachedInputTokens,
        cache_write_tokens=tokens.cacheWriteInputTokens,
        output_tokens=tokens.outputTokens,
        reasoning_tokens=tokens.reasoningOutputTokens,
        reported_cost_usd=None,
    )


def before(total: wire.TokenBreakdown, last: wire.TokenBreakdown) -> wire.TokenBreakdown:
    """The thread's totals before the model call that last reports."""
    return wire.TokenBreakdown(
        inputTokens=total.inputTokens - last.inputTokens,
        cachedInputTokens=total.cachedInputTokens - last.cachedInputTokens,
        outputTokens=total.outputTokens - last.outputTokens,
        reasoningOutputTokens=(
            total.reasoningOutputTokens - last.reasoningOutputTokens
            if total.reasoningOutputTokens is not None and last.reasoningOutputTokens is not None
            else None
        ),
        cacheWriteInputTokens=total.cacheWriteInputTokens - last.cacheWriteInputTokens,
    )


def error_code(error: wire.TurnError | None) -> str | None:
    """The codexErrorInfo variant name: a plain string, or the single key of an object."""
    info = None if error is None else error.codexErrorInfo
    if isinstance(info, str):
        return info
    if isinstance(info, Mapping) and len(info) == 1:
        return str(next(iter(info)))
    return None


def http_status(error: wire.TurnError | None) -> int | None:
    info = None if error is None else error.codexErrorInfo
    if not isinstance(info, Mapping):
        return None
    detail = next(iter(info.values()), None)
    status = detail.get("httpStatusCode") if isinstance(detail, Mapping) else None
    return status if isinstance(status, int) else None


def failure_detail(error: wire.TurnError) -> str | None:
    prefix = HTTP_ERROR.match(error.message)
    status = http_status(error) or (prefix and prefix[1])
    message = error.message[prefix.end() :] if prefix else error.message
    message = re.split(r", [\w -]+:|\n", message, maxsplit=1)[0]
    if provider := PROVIDER_MESSAGE.search(message):
        message = provider[1]
    parts = [f"HTTP {status}"] if status else []
    if SAFE_MESSAGE.fullmatch(message) and not CREDENTIAL.search(message):
        parts.append(message)
    if request := REQUEST_ID.search(error.message):
        parts.append(f"request_id={request[1]}")
    return " ".join(parts) or None


def is_usage_limit(error: wire.TurnError | None) -> bool:
    """T3's usage-limit codes and exhausted response attempts."""
    return error_code(error) in USAGE_LIMITS or (
        error_code(error) == "responseTooManyFailedAttempts" and http_status(error) == HTTP_TOO_MANY
    )


def reset_time(limits: wire.RateLimits | None) -> float | None:
    """When the exhausted rate-limit window resets, as T3's activeCodexUsageLimit picks it."""
    if limits is None:
        return None
    windows = [window for window in (limits.primary, limits.secondary) if window is not None]
    spent = [window.resetsAt for window in windows if window.usedPercent >= 100]
    if None in spent:
        return None
    known = [found for found in spent if found is not None]
    return float(max(known)) if known else None


def strict_schema(value: object) -> bool:
    if isinstance(value, Mapping):
        if value.get("type") == "object" or "properties" in value:
            properties = value.get("properties", {})
            if not isinstance(properties, Mapping):
                return False
            if value.get("additionalProperties") is not False:
                return False
            required = value.get("required", ())
            if not isinstance(required, (list, tuple)) or set(required) != set(properties):
                return False
        return all(strict_schema(child) for child in value.values())
    if isinstance(value, (list, tuple)):
        return all(strict_schema(child) for child in value)
    return True


def outcome(status: wire.TurnStatus) -> Literal["completed", "failed", "interrupted"]:
    match status:
        case "completed" | "failed" | "interrupted":
            return status
        case "inProgress":
            return "failed"
        case _:
            assert_never(status)


def change_paths(found: wire.FileChangeItem) -> str:
    return ", ".join(change.path for change in found.changes)


def item_event(turn_id: str, found: wire.Item) -> Message | ToolCall:
    match found:
        case wire.AgentMessageItem() | wire.PlanItem():
            return Message(turn_id=turn_id, text=found.text)
        case wire.CommandItem():
            return ToolCall(turn_id=turn_id, name=found.type, summary=found.command)
        case wire.FileChangeItem():
            return ToolCall(turn_id=turn_id, name=found.type, summary=change_paths(found))
        case wire.McpToolItem():
            summary = f"{found.server}.{found.tool}"
            return ToolCall(turn_id=turn_id, name=found.type, summary=summary)
        case wire.DynamicToolItem():
            return ToolCall(turn_id=turn_id, name=found.type, summary=found.tool)
        case wire.WebSearchItem():
            return ToolCall(turn_id=turn_id, name=found.type, summary=found.query)
        case _:
            assert_never(found)


class CodexSteering(Steering):
    def __init__(self, session: "CodexSession") -> None:
        self.session = session

    @override
    async def steer_turn(self, turn_id: str, text: str) -> None:
        session = self.session
        turn = session.turn
        if turn != turn_id or session.native_id is None or session.turn_state(turn_id).requests:
            raise HarnessError("steer_rejected")
        params = wire.TurnSteerParams(
            threadId=session.native_id, expectedTurnId=turn_id, input=(wire.TextInput(text=text),)
        )
        try:
            await session.request("turn/steer", params, wire.SteerResult)
        except RpcError as error:
            raise HarnessError("steer_rejected", str(error.error)) from error


class CodexSession(Session):
    """One codex app-server process holding one thread."""

    def __init__(
        self,
        process: asyncio.subprocess.Process,
        spec: SessionSpec,
        tee: IO[str] | None = None,
    ) -> None:
        self.process = process
        self.spec = spec
        self.tee = tee
        self.native_id: NativeSessionId | None = None
        self.steering = CodexSteering(self)
        self.pids = (process.pid,)
        self.ids = itertools.count(1)
        self.calls: dict[wire.RpcId, asyncio.Future[object]] = {}
        self.queue: asyncio.Queue[Event | None] = asyncio.Queue()
        self.turn: str | None = None
        self.ended: str | None = None
        self.turns: dict[str, CodexTurn] = {}
        self.commands: dict[tuple[str, str], wire.CommandItem] = {}
        self.held: wire.Turn | None = None
        self.model_reported: str | None = None
        self.background_results: list[wire.CommandItem] = []
        self.background_ready = asyncio.Event()
        self.output_schema: Mapping[str, object] | None = None
        self.interrupted = False
        self.limits: wire.RateLimits | None = None
        self.billing: Billing = "unknown"
        self.exited = False
        self.closed: HarnessFailed | None = None
        self.notices = {
            "turn/started": self.turn_started,
            "turn/completed": self.turn_completed,
            "item/started": self.item_started,
            "item/completed": self.item_completed,
            "thread/tokenUsage/updated": self.token_usage,
            "error": self.error,
            "account/rateLimits/updated": self.rate_limits,
        }

    def turn_state(self, turn_id: str) -> CodexTurn:
        return self.turns.setdefault(turn_id, CodexTurn())

    def record(self, entry: Mapping[str, object]) -> None:
        if self.tee is not None:
            self.tee.write(json.dumps(entry) + "\n")
            self.tee.flush()

    async def send(self, frame: Mapping[str, object]) -> None:
        if self.process.stdin is None or self.process.stdin.is_closing():
            raise HarnessError("crashed")
        self.record({"dir": "out", "frame": frame})
        await write_stdin(self.process, json.dumps(frame) + "\n")

    async def request(self, method: str, params: object, result: type[T] | None) -> T | None:
        """Send one request and return its parsed result; an error answer raises RpcError."""
        if self.closed is not None:
            raise HarnessError(self.closed.kind)
        call_id = next(self.ids)
        answer: asyncio.Future[object] = asyncio.get_running_loop().create_future()
        self.calls[call_id] = answer
        try:
            await self.send({"id": call_id, "method": method, "params": wire.encode(params)})
            raw = await answer
        finally:
            self.calls.pop(call_id, None)
        if result is None:
            return None
        try:
            return wire.parse(result, raw)
        except ValueError as error:
            raise HarnessError("protocol", method) from error

    async def must(self, method: str, params: object, result: type[T]) -> T:
        try:
            found = await self.request(method, params, result)
        except RpcError as error:
            raise HarnessError("protocol", method) from error
        if found is None:
            raise HarnessError("protocol", method)
        return found

    async def start(self, command: Sequence[str]) -> None:
        """Initialize, check the protocol, read the account, then start or resume the thread."""
        capabilities = wire.Capabilities(experimentalApi=True, optOutNotificationMethods=QUIET)
        params = wire.InitializeParams(clientInfo=CLIENT, capabilities=capabilities)
        init = await self.must("initialize", params, wire.InitializeResult)
        await self.send({"method": "initialized"})
        await check_protocol(init.userAgent, command)
        account = await self.must("account/read", wire.AccountParams(), wire.AccountResult)
        if account.account is None and account.requiresOpenaiAuth:
            raise HarnessError("auth")
        self.billing = (
            "metered" if self.spec.env.get(KEY_ENV) else billing(account, self.spec.route)
        )
        spec = self.spec
        if spec.resume is None:
            started = wire.ThreadStartParams(
                cwd=str(spec.cwd), model=spec.target.model, config=thread_config(spec)
            )
            thread = await self.must("thread/start", started, wire.ThreadResult)
        else:
            resumed = wire.ThreadResumeParams(
                threadId=spec.resume,
                cwd=str(spec.cwd),
                model=spec.target.model,
                config=thread_config(spec),
                excludeTurns=True,
            )
            thread = await self.must("thread/resume", resumed, wire.ThreadResult)
        self.native_id = NativeSessionId(thread.thread.id)
        self.model_reported = thread.model

    @override
    async def prompt(self, text: str, output_schema: Mapping[str, object] | None) -> None:
        spec = self.spec
        self.interrupted = False
        self.output_schema = output_schema
        if self.native_id is None:
            raise HarnessError("protocol")
        permissions = PERMISSIONS[spec.runtime_mode]
        effort = effort_of(spec)
        settings = wire.CollaborationSettings(model=spec.target.model, reasoning_effort=effort)
        params = wire.TurnStartParams(
            threadId=self.native_id,
            input=(wire.TextInput(text=text),),
            approvalPolicy=permissions.approval,
            approvalsReviewer=permissions.reviewer,
            sandboxPolicy=wire.SandboxPolicy(
                type=permissions.sandbox,
                writableRoots=writable_roots(spec)
                if permissions.sandbox == "workspaceWrite"
                else None,
            ),
            collaborationMode=wire.CollaborationMode(mode=spec.interaction_mode, settings=settings),
            effort=effort,
            outputSchema=output_schema if strict_schema(output_schema) else None,
        )
        started = await self.must("turn/start", params, wire.TurnResult)
        if started.turn.id != self.ended:
            self.turn = started.turn.id

    @override
    async def interrupt(self) -> None:
        self.interrupted = True
        self.background_ready.clear()
        held = self.held
        self.held = None
        self.commands.clear()
        self.background_results.clear()
        if held is not None:
            self.finish_turn(wire.Turn(id=held.id, status="interrupted", error=held.error))
        turn = self.turn
        if turn is None or self.native_id is None:
            await self.clean_terminals()
            return
        params = wire.TurnInterruptParams(threadId=self.native_id, turnId=turn)
        with contextlib.suppress(RpcError):
            await self.request("turn/interrupt", params, None)
        await self.clean_terminals()

    async def clean_terminals(self) -> None:
        if self.native_id is not None:
            with contextlib.suppress(RpcError):
                await self.request(
                    "thread/backgroundTerminals/clean",
                    wire.ThreadCleanParams(threadId=self.native_id),
                    None,
                )

    @override
    async def respond(self, reply: Reply) -> None:
        pending = next(
            (
                state.requests[reply.request_id]
                for state in self.turns.values()
                if reply.request_id in state.requests
            ),
            None,
        )
        if pending is None:
            return
        state = self.turn_state(pending.turn_id)
        requests = dict(state.requests)
        requests.pop(reply.request_id)
        state = replace(state, requests=requests)
        self.turns[pending.turn_id] = state
        result: wire.ApprovalResponse | wire.UserInputResponse
        match pending, reply:
            case PendingApproval(), Decision(verdict=verdict):
                result = wire.ApprovalResponse(decision=DECISIONS[verdict])
            case PendingQuestion(), Answer():
                group = dict(state.answers.get(pending.rpc_id, {}))
                group[pending.question_id] = reply.choice or reply.text or ""
                answers_by_request = dict(state.answers)
                answers_by_request[pending.rpc_id] = group
                if any(value is None for value in group.values()):
                    self.turns[pending.turn_id] = replace(state, answers=answers_by_request)
                    return
                answers_by_request.pop(pending.rpc_id, None)
                self.turns[pending.turn_id] = replace(state, answers=answers_by_request)
                answers = {
                    key: wire.UserInputAnswer(answers=(value or "",))
                    for key, value in group.items()
                }
                result = wire.UserInputResponse(answers=answers)
            case (PendingApproval(), Answer()) | (PendingQuestion(), Decision()):
                raise HarnessError("protocol")
            case _:
                assert_never((pending, reply))
        await self.send({"id": pending.rpc_id, "result": wire.encode(result)})

    @override
    async def events(self) -> AsyncIterator[Event]:
        while (event := await self.queue.get()) is not None:
            yield event

    async def read(self) -> None:
        """Read every frame until codex exits; a crash or a frame that breaks the schema ends it."""
        stdout = self.process.stdout
        assert stdout is not None
        failure = HarnessFailed(kind="crashed")
        try:
            while line := await stdout.readline():
                frame = json.loads(line)
                self.record({"dir": "in", "frame": frame})
                await self.dispatch(frame)
            code = await self.process.wait()
            self.exited = True
            self.record({"exit": code})
        except Exception as error:
            failure = HarnessFailed(
                kind=error.kind if isinstance(error, HarnessError) else "protocol"
            )
        self.closed = failure
        for answer in self.calls.values():
            if not answer.done():
                answer.set_exception(HarnessError(failure.kind))
        self.queue.put_nowait(failure)
        self.queue.put_nowait(None)

    async def dispatch(self, frame: Mapping[str, Any]) -> None:
        method = frame.get("method")
        if method is None:
            answer = self.calls.get(frame.get("id", ""))
            if answer is not None and not answer.done():
                if "error" in frame:
                    answer.set_exception(RpcError(frame["error"]))
                else:
                    answer.set_result(frame.get("result"))
            return
        params = frame.get("params") or {}
        if "id" in frame:
            await self.serve(frame["id"], str(method), params)
            return
        notice = self.notices.get(str(method))
        if notice is not None:
            notice(params)

    def ours(self, thread_id: str) -> bool:
        return thread_id == self.native_id

    def put(self, event: Event) -> None:
        self.queue.put_nowait(event)

    def turn_started(self, params: object) -> None:
        started = wire.parse(wire.TurnNotification, params)
        if not self.ours(started.threadId):
            return
        self.turn = started.turn.id
        self.turn_state(self.turn)
        self.put(TurnStarted(turn_id=started.turn.id, continuation=self.held is not None))
        if self.held is not None and self.held.id != started.turn.id:
            held = self.held
            self.held = None
            self.finish_turn(held)

    def turn_completed(self, params: object) -> None:
        completed = wire.parse(wire.TurnNotification, params)
        if not self.ours(completed.threadId):
            return
        turn = completed.turn
        if self.held is not None and self.held.id == turn.id:
            return
        if (
            turn.status == "completed"
            and not self.interrupted
            and any(turn_id == turn.id for turn_id, _ in self.commands)
        ):
            self.held = turn
            self.ended = turn.id
            self.turn = None
            return
        self.finish_turn(turn)

    def finish_turn(self, turn: wire.Turn) -> None:
        error = turn.error or self.turn_state(turn.id).error
        detail = None
        if turn.status == "failed" and is_usage_limit(error):
            self.put(HarnessFailed(kind="usage_limit", reset_at=reset_time(self.limits)))
        elif turn.status == "failed" and error_code(error) == UNAUTHORIZED:
            self.put(HarnessFailed(kind="auth"))
        elif turn.status == "failed" and error is not None:
            detail = failure_detail(error)
        self.put(
            TurnEnded(
                turn_id=turn.id,
                outcome=outcome(turn.status),
                usage=self.usage(turn.id),
                failure_detail=detail,
            )
        )
        self.ended = turn.id
        if self.turn == turn.id:
            self.turn = None
        self.turns.pop(turn.id, None)
        self.commands = {key: item for key, item in self.commands.items() if key[0] != turn.id}

    async def continue_background(self) -> None:
        while True:
            await self.background_ready.wait()
            self.background_ready.clear()
            if self.held is None or self.interrupted or self.closed is not None:
                continue
            results = self.background_results
            self.background_results = []
            texts = []
            for item in results:
                command = item.command[:200] + ("..." if len(item.command) > 200 else "")
                output = (item.aggregatedOutput or "").rstrip()
                output = ("..." + output[-1000:]) if len(output) > 1000 else output
                texts.append(
                    self.spec.background_completed.format(
                        exit="" if item.exitCode is None else f" (exit {item.exitCode})",
                        command=command,
                        output=("\n\n" + self.spec.background_output.format(output=output))
                        if output
                        else "",
                    ).rstrip()
                )
            try:
                async with asyncio.timeout(OPEN_TIMEOUT_S):
                    await self.prompt("\n\n".join(texts), self.output_schema)
                    if self.interrupted:
                        await self.interrupt()
            except (HarnessError, RpcError, TimeoutError) as error:
                self.put(
                    HarnessFailed(
                        kind=error.kind if isinstance(error, HarnessError) else "protocol"
                    )
                )

    def item_started(self, params: object) -> None:
        started = wire.parse(wire.ItemNotification, params)
        found = wire.item(started.item) if self.ours(started.threadId) else None
        if isinstance(found, wire.CommandItem):
            if found.status == "inProgress" and found.processId is not None:
                self.commands[(started.turnId, found.id)] = found
            self.put(item_event(started.turnId, found))
        if isinstance(found, wire.FileChangeItem):
            state = self.turn_state(started.turnId)
            paths = change_paths(found)
            self.turns[started.turnId] = replace(state, files={**state.files, found.id: paths})

    def item_completed(self, params: object) -> None:
        completed = wire.parse(wire.ItemNotification, params)
        found = wire.item(completed.item) if self.ours(completed.threadId) else None
        if found is not None:
            self.put(item_event(completed.turnId, found))
        if isinstance(found, wire.CommandItem):
            tracked = self.commands.pop((completed.turnId, found.id), None)
            if tracked is not None and self.held is not None and self.held.id == completed.turnId:
                self.background_results.append(found)
                if not any(turn_id == completed.turnId for turn_id, _ in self.commands):
                    self.background_ready.set()

    def token_usage(self, params: object) -> None:
        update = wire.parse(wire.TokenUsageNotification, params)
        if not self.ours(update.threadId):
            if self.turn is not None:
                self.turns[self.turn] = replace(self.turn_state(self.turn), partial=True)
            return
        if self.turn is None and self.spec.resume is not None and self.ended is None:
            return
        counts = update.tokenUsage
        state = self.turn_state(update.turnId)
        first = state.counts or (before(counts.total, counts.last), counts.total)
        self.turns[update.turnId] = replace(state, counts=(first[0], counts.total))
        usage = self.usage(update.turnId)
        if usage is not None and self.turn == update.turnId:
            self.put(UsageUpdated(turn_id=update.turnId, usage=usage))

    def usage(self, turn_id: str) -> Usage | None:
        """The turn's usage: the thread's totals at its last update less those before it began."""
        state = self.turn_state(turn_id)
        partial = state.partial
        counts = state.counts
        if counts is None:
            return None
        model, billed = self.spec.target.model, self.billing
        return replace(
            delta(
                usage_of(counts[1], model, billed, partial=partial),
                usage_of(counts[0], model, billed),
            ),
            model_reported=self.model_reported,
        )

    def error(self, params: object) -> None:
        failed = wire.parse(wire.ErrorNotification, params)
        if self.ours(failed.threadId) and not failed.willRetry:
            self.turns[failed.turnId] = replace(self.turn_state(failed.turnId), error=failed.error)

    def rate_limits(self, params: object) -> None:
        update = wire.parse(wire.RateLimitsNotification, params).rateLimits
        if update.limitId not in (None, "codex"):
            return
        known = self.limits or wire.RateLimits()
        self.limits = wire.RateLimits(
            primary=update.primary or known.primary, secondary=update.secondary or known.secondary
        )
        self.plan_state = tuple(
            PlanWindow(
                window=name,
                status="exhausted" if window.usedPercent >= 100 else "available",
                used_percent=window.usedPercent,
                window_minutes=window.windowDurationMins,
                reset_at=window.resetsAt,
            )
            for name, window in (
                ("primary", self.limits.primary),
                ("secondary", self.limits.secondary),
            )
            if window is not None
        )

    async def serve(self, rpc_id: wire.RpcId, method: str, params: object) -> None:
        """Turn a server request into Questions or an Approval; refuse kinds dg does not answer."""
        events: list[Question | Approval] = []
        if method == "item/commandExecution/requestApproval":
            command = wire.parse(wire.CommandApprovalParams, params)
            if self.ours(command.threadId):
                detail = command.command or command.reason or ""
                events.append(self.approval(rpc_id, command.turnId, "command", detail))
        elif method == "item/fileChange/requestApproval":
            change = wire.parse(wire.FileApprovalParams, params)
            if self.ours(change.threadId):
                detail = (
                    self.turn_state(change.turnId).files.get(change.itemId) or change.reason or ""
                )
                events.append(self.approval(rpc_id, change.turnId, "file_change", detail))
        elif method == "item/tool/requestUserInput":
            asked = wire.parse(wire.UserInputParams, params)
            if self.ours(asked.threadId):
                events += self.questions(rpc_id, asked)
        if not events:
            await self.send({"id": rpc_id, "error": {"code": METHOD_NOT_FOUND, "message": method}})
        for event in events:
            self.put(event)

    def approval(self, rpc_id: wire.RpcId, turn_id: str, action: str, detail: str) -> Approval:
        request_id = RequestId(f"a{rpc_id}")
        state = self.turn_state(turn_id)
        pending = PendingApproval(rpc_id=rpc_id, turn_id=turn_id)
        self.turns[turn_id] = replace(state, requests={**state.requests, request_id: pending})
        return Approval(request_id=request_id, turn_id=turn_id, action=action, detail=detail)

    def questions(self, rpc_id: wire.RpcId, asked: wire.UserInputParams) -> list[Question]:
        found = []
        state = self.turn_state(asked.turnId)
        answers = {**state.answers, rpc_id: {question.id: None for question in asked.questions}}
        requests = dict(state.requests)
        single = len(asked.questions) == 1
        for index, question in enumerate(asked.questions, 1):
            request_id = RequestId(f"q{rpc_id}" if single else f"q{rpc_id}.{index}")
            requests[request_id] = PendingQuestion(
                rpc_id=rpc_id, turn_id=asked.turnId, question_id=question.id
            )
            choices = tuple(option.label for option in question.options or ())
            found.append(
                Question(
                    request_id=request_id,
                    turn_id=asked.turnId,
                    text=question.question,
                    choices=choices,
                )
            )
        self.turns[asked.turnId] = replace(state, requests=requests, answers=answers)
        return found


async def check_protocol(user_agent: str, command: Sequence[str]) -> None:
    """Pass when codex is the stored version or its schema for dg's methods is unchanged."""
    found = USER_AGENT.match(user_agent)
    if found is not None and found.group(1) == wire.stored_version():
        return
    changed = await asyncio.to_thread(wire.drift, tuple(command))
    if changed:
        raise HarnessError("protocol_drift", ",".join(changed))


@contextlib.asynccontextmanager
async def open_session(
    spec: SessionSpec, command: Sequence[str] = COMMAND
) -> AsyncGenerator[Session]:
    argv, env = launch(spec, command)
    with contextlib.ExitStack() as resources:
        tee = recorder(spec.env)
        if tee is not None:
            resources.enter_context(tee)
        try:
            process = await spawn(argv, env=env, cwd=spec.cwd)
        except FileNotFoundError as error:
            raise HarnessError("not_installed") from error
        session = CodexSession(process, spec, tee)
        try:
            async with asyncio.TaskGroup() as group:
                reader = group.create_task(session.read())
                continuation = group.create_task(session.continue_background())
                try:
                    try:
                        await asyncio.wait_for(session.start(command), OPEN_TIMEOUT_S)
                    except TimeoutError as error:
                        raise HarnessError("protocol", "open") from error
                    yield session
                finally:
                    continuation.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await continuation
                    with contextlib.suppress(HarnessError, TimeoutError):
                        await asyncio.wait_for(session.clean_terminals(), 2.0)
                    reader.cancel()
        except BaseExceptionGroup as group_error:
            raise unwrap_single(group_error) from None
        finally:
            await end(process)
            if tee is not None and not session.exited:
                session.record({"exit": process.returncode})


class CodexWorker(WorkerRole):
    credential_env = (HOME_ENV,)
    credential_names = (KEY_ENV,)

    def __init__(self, command: Sequence[str] = COMMAND) -> None:
        self.command = tuple(command)

    @override
    def enforces_schema(self, schema: Mapping[str, object]) -> bool:
        return strict_schema(schema)

    @override
    def login_status(
        self, route: RouteEnv, environ: Mapping[str, str], route_key: str | None = None
    ) -> LoginState:
        path = shutil.which(self.command[0], path=environ.get("PATH"))
        if path is None:
            return "unknown"
        try:
            run = subprocess.run(
                [path, "login", "status"],
                capture_output=True,
                text=True,
                timeout=VERSION_TIMEOUT_S,
                check=False,
                env=dict(environ),
            )
        except (OSError, subprocess.SubprocessError):
            return "unknown"
        return parse_login_status(run.stdout + "\n" + run.stderr)

    @override
    def sandbox_probe(
        self, platform: str, environ: Mapping[str, str], timeout_s: float
    ) -> str | None:
        if not platform.startswith("linux"):
            return None
        path = shutil.which(self.command[0], path=environ.get("PATH"))
        if path is None:
            return None
        try:
            run = subprocess.run(
                [path, "sandbox", "--", "true"],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
                env=dict(environ),
            )
        except subprocess.TimeoutExpired:
            return "timeout"
        except OSError as error:
            return str(error) or type(error).__name__
        if run.returncode == 0:
            return None
        for stream in (run.stderr, run.stdout):
            for line in stream.splitlines():
                text = line.strip()
                if text:
                    return text
        return f"exit={run.returncode}"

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
        return open_session(spec, self.command)

    @override
    def list_models(self, route: RouteEnv) -> list[ModelInfo]:
        """The models listed in codex's own model cache for its login; none on another route."""
        if route.base_url:
            return []
        return [
            ModelInfo(id=str(model["slug"]))
            for model in cached_models()
            if model.get("visibility") == "list"
        ]

    @override
    def effort_values(self, target: Target, route: RouteEnv) -> tuple[Effort, ...] | None:
        if route.base_url:
            return None
        for model in cached_models():
            if str(model["slug"]) == target.model:
                return model_efforts(model) if "supported_reasoning_levels" in model else None
        return None

    @override
    def visible_skills(self) -> frozenset[str]:
        roots = (codex_home() / "skills", Path.home() / ".agents" / "skills")
        return frozenset(
            path.parent.name for root in roots for path in root.glob(f"*/{SKILL_FILE}")
        )


@dataclass(frozen=True, kw_only=True, slots=True)
class SandboxSetting:
    type: str


@dataclass(frozen=True, kw_only=True, slots=True)
class ModeSetting:
    mode: str


@dataclass(frozen=True, kw_only=True, slots=True)
class TurnContext:
    """The settings Codex logs at the start of each turn."""

    approval_policy: object = None
    approvals_reviewer: str | None = None
    sandbox_policy: SandboxSetting | None = None
    collaboration_mode: ModeSetting | None = None


def runtime_mode(context: TurnContext) -> RuntimeMode | None:
    """The inverse of T3's codexRuntimeModeTurnDefaults, for an orchestrator's live settings."""
    sandbox = context.sandbox_policy.type if context.sandbox_policy else None
    if sandbox == "danger-full-access":
        return "full-access"
    if sandbox == "read-only" or context.approval_policy == "untrusted":
        return "approval-required"
    if sandbox != "workspace-write":
        return None
    if context.approval_policy == "never":
        return "auto-accept-edits"
    if context.approvals_reviewer in ("auto_review", "guardian_subagent"):
        return "auto"
    return "auto-accept-edits"


def rollout(thread_id: str, home: Path) -> Path | None:
    return next((home / "sessions").glob(f"*/*/*/rollout-*-{thread_id}.jsonl"), None)


def latest_context(path: Path) -> TurnContext | None:
    last = None
    with path.open() as log:
        for line in log:
            if CONTEXT_MARKER in line:
                last = line
    if last is None:
        return None
    try:
        return wire.parse(TurnContext, json.loads(last).get("payload"))
    except (ValueError, AttributeError):
        return None


class CodexOrchestrator(OrchestratorRole):
    skill_directories = (".agents/skills",)
    setup_advice = True
    session_env = THREAD_ENV
    batch_completions = True

    @override
    def push_ready(self, owner: Owner) -> bool:
        path = rollout(owner.session, codex_home()) if owner.session else None
        if path is None:
            return True
        active = False
        with path.open() as log:
            for line in log:
                try:
                    frame = json.loads(line)
                except ValueError:
                    continue
                if frame.get("type") != "event_msg":
                    continue
                kind = frame.get("payload", {}).get("type")
                if kind == "task_started":
                    active = True
                elif kind in ("task_complete", "turn_aborted"):
                    active = False
        return not active

    def __init__(self, command: Sequence[str] = COMMAND) -> None:
        self.command = tuple(command)

    @override
    def capabilities(self, version: str) -> OrchestratorCapabilities:
        return OrchestratorCapabilities(
            runs_background_commands=False,
            shell_timeout_s=None,
            sandboxed_shell=True,
            can_receive_push=True,
        )

    @override
    def is_me(self, proc: ProcInfo) -> bool:
        names = (Path(proc.argv[0]).name if proc.argv else "", Path(proc.exe).name)
        return NAME in names

    @override
    def modes(
        self, proc: ProcInfo, session: str | None
    ) -> tuple[RuntimeMode | None, InteractionMode | None]:
        """From the latest turn_context in the log of the thread whose shell runs dg."""
        thread_id = session
        path = rollout(thread_id, codex_home()) if thread_id else None
        context = latest_context(path) if path is not None else None
        if context is None:
            return None, None
        mode = context.collaboration_mode.mode if context.collaboration_mode else None
        return runtime_mode(context), "plan" if mode == "plan" else "default"

    @override
    async def push(self, owner: Owner, text: str) -> None:
        """Queue text on the owner's thread with codex queue, which wakes an idle session."""
        if not owner.session:
            raise HarnessError("protocol")
        argv = [*self.command, "queue", "--thread", owner.session, f"--message={text}"]
        try:
            process = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except FileNotFoundError as error:
            raise HarnessError("not_installed") from error
        try:
            code = await asyncio.wait_for(process.wait(), PUSH_TIMEOUT_S)
        except TimeoutError as error:
            raise HarnessError("protocol", "queue") from error
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
        if code != 0:
            raise HarnessError("protocol", "queue")


class CodexHarness(Harness):
    name = NAME

    def __init__(self, command: Sequence[str] = COMMAND) -> None:
        self.command = tuple(command)
        self.worker = CodexWorker(command)
        self.orchestrator = CodexOrchestrator(command)

    @override
    def binary(self, environ: Mapping[str, str]) -> str:
        return self.command[0]

    @override
    def version(self) -> str:
        return installed_version(self.command)
