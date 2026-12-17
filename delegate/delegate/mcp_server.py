"""dg mcp: the delegation verbs as MCP tools."""

import asyncio
import signal
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import asdict, replace
from functools import wraps
from pathlib import Path
from typing import Annotated, Any, Literal, NotRequired, ParamSpec, TypeVar

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, InputRequiredResult, ToolAnnotations
from pydantic import Field
from typing_extensions import TypedDict, override

from delegate.config import NATIVE_ROUTE, ConfigIssue, Target, config_dir
from delegate.delegate import (
    DelegateRequest,
    Services,
    advice,
    available_targets,
    caller_key,
    cancel,
    config_issues,
    delegate,
    delivered,
    effective_mode,
    group_members,
    listed,
    may_request_approval,
    orchestrator_caps,
    outstanding,
    parent_modes,
    probe_targets_readiness,
    send,
    status,
    target_efforts,
    teardown,
    title_of,
    usage,
)
from delegate.delegate import answer as answer_task
from delegate.delegate import messages as task_messages
from delegate.delegate import wait as wait_tasks
from delegate.harnesses.base import EffortDiscoveryError
from delegate.model import TERMINAL, Failure, Owner, Role, Status, Task
from delegate.prompts.keys import PromptKey, Tool
from delegate.prompts.render import (
    render,
    render_guide,
    render_issue,
    render_notice,
    render_tool,
    render_tool_error,
    selected_fields,
)
from delegate.routes.base import RouteDown, RouteEnv
from delegate.state_version import UnsupportedVersion
from delegate.types import (
    Approval,
    Effort,
    InteractionMode,
    NestedNotice,
    NoticeKind,
    Question,
    Refusal,
    RequestId,
    RuntimeMode,
    SendDelivery,
    SendMode,
    TaskId,
)

NAME = "dg"
NOTES_ROOT = Path(__file__).resolve().parents[1] / "skills" / "delegate"
LOG_LEVEL = "WARNING"
WAIT_DEFAULT_MS = 30_000.0
WAIT_MAX_MS = 45_000.0
MS_PER_S = 1000.0
UNSETTLED: frozenset[Status] = frozenset({"starting", "running"})
INHERIT = "inherit"
WAIT_TOOL: Tool = "wait"
SIGNALS = (signal.SIGTERM, signal.SIGHUP)
Value = TypeVar("Value")

Text = Annotated[str, Field(pattern=r"\S")]
ClientRequestId = Annotated[str, Field(pattern=r"^[A-Za-z0-9._-]{1,64}$")]

READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True)
READ = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True)
DESTRUCTIVE = ToolAnnotations(destructive_hint=True)
OPEN_WORLD = ToolAnnotations(destructive_hint=True, open_world_hint=True)


class QuestionResult(TypedDict):
    requestId: str
    question: str
    choices: tuple[str, ...]


class ApprovalResult(TypedDict):
    requestId: str
    action: str


class TaskResult(TypedDict):
    depth: int
    maxDepth: int
    taskId: str
    childThreadId: str
    title: str
    status: Status
    summary: str | None
    messages: tuple[str, ...]
    output: Mapping[str, object] | None
    failure: Failure | None
    usage: Mapping[str, int | float | str]
    note: str | None
    silentSince: float | None
    hasPendingQuestion: bool
    questions: tuple[QuestionResult, ...]
    pendingApproval: ApprovalResult | None
    waitTimedOut: bool
    notice: str | None
    next: str | None


class CancelResult(TypedDict):
    taskId: str
    status: Status | Literal["cancel_requested"]


class SendResult(TypedDict):
    taskId: str
    delivery: SendDelivery | None
    status: Status | None
    next: str | None


class NestedNoticeResult(TypedDict):
    taskId: str
    threadId: str
    parentThreadId: str
    target: str
    kind: NoticeKind
    action: str
    requestId: str | None
    turnId: str | None
    note: str | None
    stallAt: float | None
    silentSince: float | None
    line: str


class WaitResult(TypedDict):
    tasks: tuple[TaskResult, ...]
    timedOut: bool
    next: str | None
    notices: NotRequired[tuple[NestedNoticeResult, ...]]


class OrchestratorResult(TypedDict):
    harness: str | None
    session: str | None
    mode: RuntimeMode | None
    push: bool
    notes: str | None


class TargetResult(TypedDict):
    canResume: bool
    name: str
    harness: str
    model: str
    route: str
    asksQuestions: bool
    mayRequestApproval: bool
    mode: RuntimeMode | None
    effectiveMode: RuntimeMode | None
    modeLimit: RuntimeMode
    ready: bool
    reason: str | None
    next: str | None
    effort: Effort | None
    acceptedEfforts: tuple[Effort, ...] | None
    note: str


class CapabilitiesResult(TypedDict):
    orchestratorScratch: str
    maxRunning: int
    plans: dict[str, Any]
    guide: str
    orchestrator: OrchestratorResult
    targets: tuple[TargetResult, ...]
    harnesses: tuple[str, ...]
    unavailable: tuple[str, ...]
    configDir: str
    configReadme: str | None


class DigestResult(TypedDict):
    tasks: tuple[TaskResult, ...]


class UsageResult(TypedDict):
    plans: dict[str, Any]
    total: dict[str, Any]
    buckets: tuple[dict[str, Any], ...]


class ModelsResult(TypedDict):
    models: tuple[dict[str, Any], ...]


Parameters = ParamSpec("Parameters")


def version_errors(
    function: Callable[Parameters, Awaitable[Value]],
) -> Callable[Parameters, Awaitable[Value]]:
    @wraps(function)
    async def checked(*args: Parameters.args, **kwargs: Parameters.kwargs) -> Value:
        try:
            return await function(*args, **kwargs)
        except UnsupportedVersion as error:
            refusal = Refusal(kind="state_version", fields={"detail": str(error)})
            raise ToolError(
                render_tool_error(refusal, audience_harness=None, prompts_dir=None)
            ) from error

    return checked


def seconds(timeout_ms: float | None) -> float:
    """T3's wait bound: 30 s by default, never under 1 ms or over 45 s."""
    return (
        min(max(WAIT_DEFAULT_MS if timeout_ms is None else timeout_ms, 1.0), WAIT_MAX_MS) / MS_PER_S
    )


def working_dir(cwd: str | None) -> Path:
    return Path(cwd).expanduser().resolve() if cwd else Path.cwd()


def note_visible(task: Task) -> bool:
    """Whether a delivery for task should carry its latest progress note."""
    stalled = task.stall_at is not None and task.last_event_at is not None
    return task.status == "failed" or (task.status == "running" and stalled) or bool(task.pending)


class Tools:
    """The tools, acting for the server's owner with the session each call's _meta names."""

    def __init__(self, services: Services, owner: Owner) -> None:
        self.services = services
        self.owner = owner
        self.audience = owner.harness
        self.prompts_dir = services.config.prompts_dir

    def refused(self, refusal: Refusal) -> ToolError:
        harness = self.services.harnesses.get(self.owner.harness or "")
        caps = None if harness is None else harness.orchestrator.capabilities(harness.version())
        text = render_tool_error(
            refusal,
            audience_harness=self.audience,
            prompts_dir=self.prompts_dir,
            wake=caps is not None and caps.can_receive_push,
        )
        return ToolError(text)

    def ok(self, found: Value | Refusal) -> Value:
        if isinstance(found, Refusal):
            raise self.refused(found)
        return found

    def caller(self, ctx: Context) -> Owner:
        owner = self.owner
        if owner.parent_thread is not None:
            return owner
        harness = self.services.harnesses.get(owner.harness or "")
        meta = ctx.request_context.meta or {}
        session = None if harness is None else harness.orchestrator.meta_session(meta)
        return owner if session is None else replace(owner, session=session)

    def advice(self, owner: Owner, task_ids: Sequence[str]) -> str | None:
        """T3's next for unsettled tasks: completion wakes you, or call wait."""
        if not task_ids:
            return None
        return advice(
            owner,
            self.services.harnesses,
            task_ids,
            self.services.config,
            template=PromptKey.TOOL_WAIT_ADVICE,
            command=WAIT_TOOL,
        )

    def notice_result(self, notice: NestedNotice) -> NestedNoticeResult:
        return NestedNoticeResult(
            taskId=notice.task_id,
            threadId=notice.thread_id,
            parentThreadId=notice.parent_thread,
            target=notice.target,
            kind=notice.kind,
            action=notice.action,
            requestId=notice.request_id,
            turnId=notice.turn_id,
            note=notice.note,
            stallAt=notice.stall_at,
            silentSince=notice.silent_since,
            line=render_notice(
                notice, audience_harness=self.audience, prompts_dir=self.prompts_dir
            ),
        )

    def task_result(
        self, owner: Owner, task: Task, timed_out: bool, *, note: bool = True
    ) -> TaskResult:
        questions = tuple(
            QuestionResult(
                requestId=request.request_id, question=request.text, choices=request.choices
            )
            for request in task.pending
            if isinstance(request, Question)
        )
        approvals = (
            ApprovalResult(requestId=request.request_id, action=request.action)
            for request in task.pending
            if isinstance(request, Approval)
        )
        thread = self.services.store.thread(task.thread_id)
        return TaskResult(
            depth=thread.depth,
            maxDepth=thread.max_depth,
            taskId=task.id,
            childThreadId=task.thread_id,
            title=task.title,
            status=task.status,
            summary=task.result,
            messages=(),
            output=task.result_json,
            failure=task.failure,
            usage=asdict(task.usage),
            note=self.services.store.latest_note(task) if note else None,
            silentSince=task.last_event_at
            if task.stall_at is not None and task.status == "running"
            else None,
            hasPendingQuestion=bool(questions),
            questions=questions,
            pendingApproval=next(approvals, None),
            waitTimedOut=timed_out,
            notice=render(
                PromptKey.EARLIER_REPORT_TOOL,
                audience_harness=owner.harness,
                prompts_dir=self.prompts_dir,
                task_id=task.id,
            )
            if task.earlier_report
            else None,
            next=self.advice(owner, [task.id] if task.status in UNSETTLED else []),
        )

    def checked_schema(self, schema: Mapping[str, object] | None) -> Mapping[str, object] | None:
        from jsonschema import Draft202012Validator
        from jsonschema.exceptions import SchemaError

        if schema is None:
            return None
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError as error:
            detail = str(error).splitlines()[0]
            raise self.refused(Refusal(kind="bad_arguments", fields={"detail": detail})) from error
        return schema

    @version_errors
    async def delegate_task(
        self,
        ctx: Context,
        task: Text,
        target: str | None = None,
        harness: str | None = None,
        model: str | None = None,
        title: Text | None = None,
        role: Role = "general",
        mode: Literal["async", "wait"] = "async",
        timeoutMs: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None,
        runtimeMode: RuntimeMode | Literal["inherit"] | None = None,
        interactionMode: InteractionMode | Literal["inherit"] | None = None,
        effort: Effort | None = None,
        cwd: Text | None = None,
        maxDepth: Annotated[int, Field(ge=1)] | None = None,
        skills: tuple[str, ...] = (),
        outputSchema: Mapping[str, object] | None = None,
        clientRequestId: ClientRequestId | None = None,
        group: str | None = None,
        after: tuple[str, ...] = (),
        taskTimeoutMs: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None,
    ) -> TaskResult:
        if isinstance(effort, bool) or (isinstance(effort, str) and not effort.strip()):
            raise self.refused(Refusal(kind="bad_arguments", fields={"detail": "effort"}))
        owner = self.caller(ctx)
        request = DelegateRequest(
            brief=task,
            group=group,
            timeout_s=taskTimeoutMs / MS_PER_S if taskTimeoutMs is not None else None,
            after=tuple(TaskId(task_id) for task_id in after),
            title=title or title_of(task),
            cwd=working_dir(cwd),
            target=target,
            harness=owner.harness if target is None and harness is None else harness,
            model=model,
            role=role,
            mode=None if runtimeMode is None or runtimeMode == INHERIT else runtimeMode,
            interaction_mode=None if interactionMode in (None, INHERIT) else interactionMode,
            effort=effort,
            max_depth=maxDepth,
            skills=skills,
            output_schema=self.checked_schema(outputSchema),
            request_id=RequestId(clientRequestId) if clientRequestId else None,
        )
        services = self.services
        started = self.ok(await delegate(request, owner=owner, services=services))
        if mode == "async" or started.status in TERMINAL:
            return self.task_result(owner, started, timed_out=False)
        waited = self.ok(
            await wait_tasks(
                services.store,
                [started.id],
                any_=False,
                timeout_s=seconds(timeoutMs),
                services=services,
            )
        )
        return self.task_result(
            owner,
            delivered(waited.tasks[0]),
            timed_out=waited.timed_out,
            note=note_visible(waited.tasks[0]),
        )

    @version_errors
    async def task_status(
        self, ctx: Context, taskId: str, messages: str | None = None
    ) -> TaskResult:
        if messages is not None:
            self.ok(task_messages((), messages))
        task = self.ok(status(self.services.store, taskId))
        result = self.task_result(self.caller(ctx), task, timed_out=False)
        if messages is not None:
            result["messages"] = self.ok(
                task_messages(self.services.store.task_events(task), messages)
            )
        return result

    @version_errors
    async def task_cancel(self, ctx: Context, taskId: str) -> CancelResult:
        reply = self.ok(
            await cancel(
                self.services.store, taskId, include_followups=True, services=self.services
            )
        )
        if isinstance(reply, Task):
            return CancelResult(taskId=reply.id, status=reply.status)
        return CancelResult(taskId=reply.task_id, status="cancel_requested")

    @version_errors
    async def thread_send(
        self,
        ctx: Context,
        taskId: str,
        message: Text,
        mode: SendMode = "auto",
        outputSchema: Mapping[str, object] | None = None,
    ) -> SendResult:
        owner = self.caller(ctx)
        services = self.services
        reply = self.ok(
            await send(
                taskId,
                message,
                mode,
                owner=owner,
                services=services,
                output_schema=self.checked_schema(outputSchema),
            )
        )
        task_ids = (
            ([reply.id] if reply.status in UNSETTLED else [])
            if isinstance(reply, Task)
            else [reply.task_id]
        )
        after = self.advice(owner, task_ids)
        if isinstance(reply, Task):
            return SendResult(
                taskId=reply.id,
                delivery=None,
                status=reply.status,
                next=after,
            )
        return SendResult(
            taskId=reply.task_id,
            delivery=reply.delivery,
            status=None,
            next=after,
        )

    @version_errors
    async def wait(
        self,
        ctx: Context,
        taskIds: tuple[str, ...] = (),
        any: bool | None = None,
        timeoutMs: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None,
        fields: tuple[Text, ...] | None = None,
        tree: bool = False,
    ) -> WaitResult:
        if fields is not None and not all(fields):
            raise self.refused(Refusal(kind="bad_arguments", fields={"detail": "fields"}))
        owner = self.caller(ctx)
        waited = self.ok(
            await wait_tasks(
                self.services.store,
                taskIds or outstanding(self.services.store, owner),
                caller=caller_key(owner) if not taskIds else None,
                any_=True if any is None else any,
                timeout_s=seconds(timeoutMs),
                services=self.services,
                observer=owner if tree else None,
            )
        )
        tasks = tuple(
            self.task_result(
                owner,
                replace(
                    delivered(task),
                    result=None,
                    result_json=selected_fields(task, fields)
                    if task.result_json is not None
                    else None,
                )
                if fields is not None and task.status in TERMINAL
                else delivered(task),
                timed_out=False,
                note=note_visible(task),
            )
            for task in waited.tasks
        )
        unsettled = [task.id for task in waited.tasks if task.status in UNSETTLED]
        after = self.advice(owner, unsettled)
        direct = next((task for task in waited.tasks if task.pending), None)
        if direct is not None:
            request = direct.pending[0]
            if isinstance(request, Question):
                after = render(
                    PromptKey.NEXT_ANSWER,
                    audience_harness=self.audience,
                    prompts_dir=self.prompts_dir,
                    task_id=direct.id,
                    request_id=request.request_id,
                )
            else:
                after = render(
                    PromptKey.NEXT_STATUS,
                    audience_harness=self.audience,
                    prompts_dir=self.prompts_dir,
                    task_id=direct.id,
                )
        elif waited.notices:
            for notice in waited.notices:
                if notice.kind == "approval":
                    after = render(
                        PromptKey.NEXT_STATUS,
                        audience_harness=self.audience,
                        prompts_dir=self.prompts_dir,
                        task_id=notice.task_id,
                    )
                    break
        result = WaitResult(tasks=tasks, timedOut=waited.timed_out, next=after)
        if waited.notices is not None:
            result["notices"] = tuple(self.notice_result(notice) for notice in waited.notices)
        return result

    @version_errors
    async def answer(
        self,
        ctx: Context,
        taskId: str,
        text: Text | None = None,
        option: str | None = None,
        requestId: str | None = None,
    ) -> TaskResult:
        if text is None and option is None:
            raise self.refused(Refusal(kind="input_required", fields={"command": "answer"}))
        store = self.services.store
        reply = self.ok(
            await answer_task(store, taskId, requestId, text, option, services=self.services)
        )
        task = reply if isinstance(reply, Task) else self.ok(status(store, reply.task_id))
        return self.task_result(self.caller(ctx), task, timed_out=False)

    @version_errors
    async def capabilities(self, ctx: Context) -> CapabilitiesResult:
        owner = self.caller(ctx)
        services = self.services
        config = services.config
        caps = orchestrator_caps(owner, services.harnesses)
        parent = services.store.thread(owner.parent_thread) if owner.parent_thread else None
        runtime_mode, _ = parent_modes(owner, parent, services.harnesses)
        orchestrator = OrchestratorResult(
            harness=owner.harness,
            session=owner.session,
            mode=runtime_mode,
            push=caps is not None and caps.can_receive_push,
            notes=str(notes)
            if (notes := NOTES_ROOT / (owner.harness or "") / "NOTES.md").is_file()
            else None,
        )
        issues = list(config_issues(config, services.harnesses))
        parent_thread = services.store.thread(owner.parent_thread) if owner.parent_thread else None
        resolved_targets = [
            (
                target,
                effective_mode(
                    target,
                    services.harnesses,
                    limits=config.limits,
                    owner=owner,
                    parent=parent_thread,
                ),
            )
            for target in available_targets(config, services.harnesses)
        ]
        readiness_map = await probe_targets_readiness(
            resolved_targets,
            config,
            services.harnesses,
            services.routes,
            services.environ,
        )
        targets = []
        for target, resolved_mode in resolved_targets:
            try:
                accepted = await asyncio.to_thread(
                    target_efforts, target, services.harnesses, services.routes
                )
            except EffortDiscoveryError as error:
                accepted = None
                issues.append(
                    ConfigIssue(
                        kind="invalid_value",
                        where=f"targets.{target.name}.effort",
                        detail=error.detail,
                    )
                )
            readiness = readiness_map[target.name]
            targets.append(
                TargetResult(
                    name=target.name,
                    harness=target.harness,
                    model=target.model,
                    route=target.route,
                    mode=target.mode,
                    effectiveMode=resolved_mode,
                    canResume=services.harnesses[target.harness]
                    .worker.capabilities(services.harnesses[target.harness].version())
                    .can_resume,
                    asksQuestions=services.harnesses[target.harness]
                    .worker.capabilities(services.harnesses[target.harness].version())
                    .can_ask_questions,
                    mayRequestApproval=may_request_approval(
                        target,
                        services.harnesses,
                        limits=config.limits,
                        owner=owner,
                        parent=parent_thread,
                    ),
                    modeLimit=target.mode_limit,
                    ready=readiness.ready,
                    reason=readiness.reason,
                    next=readiness.next,
                    effort=target.effort,
                    acceptedEfforts=accepted,
                    note=target.note,
                )
            )
        return CapabilitiesResult(
            maxRunning=config.limits.max_running,
            orchestratorScratch=str(services.store.orchestrator_scratch(owner)),
            plans=services.store.plans(),
            guide=render_guide(),
            orchestrator=orchestrator,
            targets=tuple(targets),
            harnesses=tuple(sorted(services.harnesses)),
            unavailable=tuple(
                render_issue(issue, audience_harness=self.audience, prompts_dir=self.prompts_dir)
                for issue in issues
            ),
            configDir=str(config_dir(services.environ)),
            configReadme=str(readme)
            if (readme := config_dir(services.environ) / "README.md").is_file()
            else None,
        )

    @version_errors
    async def group_digest(
        self, ctx: Context, group: Text, fields: tuple[Text, ...] | None = None
    ) -> DigestResult:
        from delegate.prompts.render import bounded_field

        owner = self.caller(ctx)
        members = self.ok(group_members(self.services.store, owner, group))
        entries, _ = listed(self.services.store, owner, members)
        if fields is not None:
            accepted = set()
            for task, _ in entries:
                accepted.update(task.result_json or {})
                properties = (self.services.store.schema(task.id) or {}).get("properties", {})
                if isinstance(properties, dict):
                    accepted.update(properties)
            if not fields or set(fields) - accepted:
                raise self.refused(
                    Refusal(kind="bad_arguments", fields={"detail": ", ".join(fields)})
                )
        results = []
        for task, _ in entries:
            result = self.task_result(owner, task, False)
            if fields is not None:
                result["output"] = {
                    key: bounded_field((task.result_json or {}).get(key)) for key in fields
                }
                result["summary"] = None
            results.append(result)
        return DigestResult(tasks=tuple(results))

    @version_errors
    async def usage(self, ctx: Context, group: Text | None = None) -> UsageResult:
        owner = self.caller(ctx)
        members = (
            None if group is None else self.ok(group_members(self.services.store, owner, group))
        )
        total, buckets = usage(self.services.store, owner, members, config=self.services.config)
        return UsageResult(
            total=asdict(total),
            buckets=tuple(asdict(bucket) for bucket in buckets),
            plans=self.services.store.plans(),
        )

    @version_errors
    async def models(
        self, ctx: Context, harness: str | None = None, search: str | None = None
    ) -> ModelsResult:
        self.caller(ctx)
        services = self.services
        if harness is not None and harness not in services.harnesses:
            raise self.refused(Refusal(kind="bad_arguments", fields={"detail": harness}))
        found = []
        for name, candidate in sorted(services.harnesses.items()):
            if harness is not None and name != harness:
                continue
            defaults = services.config.harnesses.get(name)
            route = services.routes.get(defaults.route if defaults else NATIVE_ROUTE)
            if route is None:
                continue
            probe = Target(name=name, harness=name, model=defaults.model or "" if defaults else "")
            try:
                env = route.env(probe)
            except RouteDown:
                env = RouteEnv()
            models = await asyncio.to_thread(candidate.worker.list_models, env)
            found.extend(
                {"harness": name, **asdict(model)}
                for model in models
                if not search or search.lower() in model.id.lower()
            )
        return ModelsResult(models=tuple(found))


class Server(MCPServer):
    refresh: Callable[[], None] | None = None

    @override
    @version_errors
    async def call_tool(
        self, name: str, arguments: dict[str, Any], context: Context | None = None
    ) -> CallToolResult | InputRequiredResult:
        from jsonschema import Draft202012Validator
        from jsonschema.exceptions import ValidationError

        if self.refresh is not None:
            self.refresh()
        registered = next((tool for tool in await self.list_tools() if tool.name == name), None)
        if registered is not None:
            schema = {**registered.input_schema, "additionalProperties": False}
            try:
                Draft202012Validator(schema).validate(arguments)
            except ValidationError as error:
                refusal = Refusal(kind="bad_arguments", fields={"detail": error.message})
                raise ToolError(
                    render_tool_error(refusal, audience_harness=None, prompts_dir=None)
                ) from error
        return await super().call_tool(name, arguments, context)


def build(
    services: Services, owner: Owner, reload: Callable[[], Services | Refusal] | None = None
) -> MCPServer:
    """The server with every tool, each described by its template in prompts/."""
    tools = Tools(services, owner)
    server = Server(NAME, log_level=LOG_LEVEL)

    def refresh() -> None:
        if reload is not None:
            tools.services = tools.ok(reload())
            tools.prompts_dir = tools.services.config.prompts_dir

    server.refresh = refresh
    registered: tuple[tuple[Tool, Callable[..., object], ToolAnnotations], ...] = (
        ("delegate_task", tools.delegate_task, OPEN_WORLD),
        ("task_status", tools.task_status, READ_ONLY),
        ("task_cancel", tools.task_cancel, DESTRUCTIVE),
        ("thread_send", tools.thread_send, OPEN_WORLD),
        ("wait", tools.wait, READ_ONLY),
        ("answer", tools.answer, OPEN_WORLD),
        ("capabilities", tools.capabilities, READ_ONLY),
        ("group_digest", tools.group_digest, READ_ONLY),
        ("usage", tools.usage, READ_ONLY),
        ("models", tools.models, READ_ONLY),
    )
    for name, function, annotations in registered:
        description = render_tool(
            name, audience_harness=tools.audience, prompts_dir=tools.prompts_dir
        )
        server.add_tool(function, name=name, description=description, annotations=annotations)
    return server


async def serve(
    services: Services, owner: Owner, reload: Callable[[], Services | Refusal] | None = None
) -> None:
    """Serve the tools over stdio until stdin closes, then end every thread the owner started."""
    current = asyncio.current_task()
    assert current is not None
    loop = asyncio.get_running_loop()

    def cancel_once() -> None:
        for signum in SIGNALS:
            loop.add_signal_handler(signum, lambda: None)
        current.cancel()

    for signum in SIGNALS:
        loop.add_signal_handler(signum, cancel_once)
    try:
        await build(services, owner, reload).run_stdio_async()
    finally:
        for signum in SIGNALS:
            loop.add_signal_handler(signum, lambda: None)
        try:
            await teardown(services.store, owner, services.environ)
        finally:
            for signum in SIGNALS:
                loop.remove_signal_handler(signum)
