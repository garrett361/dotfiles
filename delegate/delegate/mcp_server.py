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
from mcp.types import (
    CallToolResult,
    InputRequiredResult,
    ListToolsResult,
    TextContent,
    ToolAnnotations,
)
from mcp.types import Tool as MCPTool
from mcp_types import SERVER_INFO_META_KEY
from mcp_types.version import MODERN_PROTOCOL_VERSIONS
from pydantic import Field
from typing_extensions import TypedDict, override

from delegate.config import NATIVE_ROUTE, ConfigIssue, Target, config_dir
from delegate.delegate import (
    OUTPUT_COMMANDS_LIMIT,
    DelegateRequest,
    Services,
    advice,
    caller_key,
    cancel,
    close_thread,
    config_issues,
    dead_owners,
    delegate,
    delivered,
    doctor_next,
    group_fields,
    group_members,
    listed,
    may_request_approval,
    orchestrator_caps,
    output_summary,
    outstanding,
    parent_modes,
    probe_targets_readiness,
    select_entries,
    send,
    spill_payload,
    status,
    target_efforts,
    target_policies,
    task_metadata,
    teardown,
    title_of,
    usage,
    validate_send,
    wait_seconds,
)
from delegate.delegate import answer as answer_task
from delegate.delegate import messages as task_messages
from delegate.delegate import wait as wait_tasks
from delegate.harnesses.base import EffortDiscoveryError
from delegate.metrics import metrics_dir, record_output
from delegate.model import TERMINAL, Failure, Owner, Status, Task
from delegate.prompts.keys import TOOLS, Migration, PromptKey, Tool
from delegate.prompts.render import (
    render,
    render_guide,
    render_issue,
    render_migration,
    render_notice,
    render_tool,
    render_tool_error,
    selected_fields,
)
from delegate.routes.base import RouteDown, RouteEnv
from delegate.state_version import UnsupportedVersion
from delegate.types import (
    Approval,
    BoundBy,
    Effort,
    NestedNotice,
    NoticeKind,
    Permissions,
    Question,
    Refusal,
    RequestId,
    SendDelivery,
    SendOutcome,
    SteeringAvailability,
    TaskId,
)

NAME = "dg"
NOTES_ROOT = Path(__file__).resolve().parents[1] / "skills" / "delegate"
LOG_LEVEL = "WARNING"
MS_PER_S = 1000.0
UNSETTLED: frozenset[Status] = frozenset({"starting", "running"})
WAIT_TOOL: Tool = "wait"
SIGNALS = (signal.SIGTERM, signal.SIGHUP)
Value = TypeVar("Value")

Text = Annotated[str, Field(pattern=r"\S")]
ClientRequestId = Annotated[str, Field(pattern=r"^[A-Za-z0-9._-]{1,64}$")]

READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True)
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
    metadata: NotRequired[Mapping[str, object]]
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
    failureDetail: str | None
    usage: Mapping[str, int | float | str]
    note: str | None
    silentSince: float | None
    hasPendingQuestion: bool
    questions: tuple[QuestionResult, ...]
    pendingApproval: ApprovalResult | None
    notice: str | None
    next: str | None
    resultPath: NotRequired[str | None]
    preview: NotRequired[str | None]


class CancelResult(TypedDict):
    taskId: str
    status: Status | Literal["cancel_requested"]


class SendResult(TypedDict):
    taskId: str
    delivery: SendDelivery
    outcome: SendOutcome
    next: str | None


class NestedNoticeResult(TypedDict):
    taskId: str
    threadId: str
    parentThreadId: str
    target: str
    kind: NoticeKind
    resultPath: str | None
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
    permissions: Permissions | None
    depth: int
    maxDepth: int
    push: bool
    notes: str | None


class PermissionResult(TypedDict):
    effective: Permissions | None
    ceiling: Permissions
    boundBy: BoundBy
    supported: tuple[Permissions, ...]


class TargetResult(TypedDict):
    canResume: bool
    name: str
    harness: str
    model: str
    route: str
    asksQuestions: bool
    mayRequestApproval: bool
    permissions: PermissionResult
    canPlan: bool
    canSteer: SteeringAvailability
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
    omitted: int
    overflowActionable: int


class UsageResult(TypedDict):
    plans: dict[str, Any]
    total: dict[str, Any]
    buckets: tuple[dict[str, Any], ...]
    dgOutput: NotRequired[Mapping[str, Any]]
    omitted: int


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
            resultPath=notice.result_path,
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
        self,
        owner: Owner,
        task: Task,
        *,
        fields: Sequence[str] | None = None,
        verbose: bool = False,
        note: bool = True,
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
        data = task.result_json
        if fields is not None and data is not None:
            data = selected_fields(task, fields)
        result = TaskResult(
            depth=thread.depth,
            maxDepth=thread.max_depth,
            taskId=task.id,
            childThreadId=task.thread_id,
            title=task.title,
            status=task.status,
            summary=task.result if fields is None else None,
            messages=(),
            output=data,
            failure=task.failure,
            failureDetail=task.failure_detail,
            usage=asdict(task.usage),
            note=self.services.store.latest_note(task) if note else None,
            silentSince=task.last_event_at
            if task.stall_at is not None and task.status == "running"
            else None,
            hasPendingQuestion=bool(questions),
            questions=questions,
            pendingApproval=next(approvals, None),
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

        if task.failure == "supervisor_lost":
            result["next"] = doctor_next(self.services.config, thread.target.name, owner.harness)
        if verbose:
            result["metadata"] = task_metadata(task)
        return result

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
        permissions: Permissions | None = None,
        plan: bool = False,
        effort: Effort | None = None,
        cwd: Text | None = None,
        maxDepth: Annotated[int, Field(ge=1)] | None = None,
        skills: tuple[str, ...] = (),
        outputSchema: Mapping[str, object] | None = None,
        clientRequestId: ClientRequestId | None = None,
        group: str | None = None,
        after: tuple[str, ...] = (),
        deadlineMs: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None,
    ) -> TaskResult:
        if isinstance(effort, bool) or (isinstance(effort, str) and not effort.strip()):
            raise self.refused(Refusal(kind="bad_arguments", fields={"detail": "effort"}))
        owner = self.caller(ctx)
        request = DelegateRequest(
            brief=task,
            group=group,
            deadline_s=deadlineMs / MS_PER_S if deadlineMs is not None else None,
            after=tuple(TaskId(task_id) for task_id in after),
            title=title or title_of(task),
            cwd=working_dir(cwd),
            target=target,
            harness=harness,
            model=model,
            permissions=permissions,
            plan=plan,
            effort=effort,
            max_depth=maxDepth,
            skills=skills,
            output_schema=self.checked_schema(outputSchema),
            request_id=RequestId(clientRequestId) if clientRequestId else None,
        )
        services = self.services
        started = self.ok(await delegate(request, owner=owner, services=services))
        return self.task_result(owner, started)

    @version_errors
    async def task_status(
        self,
        ctx: Context,
        taskId: str,
        messages: str | None = None,
        fields: tuple[Text, ...] | None = None,
        verbose: bool = False,
    ) -> TaskResult:
        if messages is not None:
            self.ok(task_messages((), messages))
        task = self.ok(status(self.services.store, taskId))
        result = self.task_result(self.caller(ctx), task, fields=fields, verbose=verbose)
        if messages is not None:
            result["messages"] = self.ok(
                task_messages(self.services.store.task_events(task), messages)
            )
        return result

    @version_errors
    async def task_cancel(self, ctx: Context, taskId: str) -> CancelResult:
        reply = self.ok(await cancel(self.services.store, taskId, services=self.services))
        if isinstance(reply, Task):
            return CancelResult(taskId=reply.id, status=reply.status)
        return CancelResult(taskId=reply.task_id, status="cancel_requested")

    @version_errors
    async def thread_close(self, ctx: Context, taskId: str) -> CancelResult:
        task = self.ok(await close_thread(self.services.store, taskId, services=self.services))
        return CancelResult(taskId=task.id, status=task.status)

    @version_errors
    async def thread_send(
        self,
        ctx: Context,
        taskId: str,
        message: Text,
        delivery: SendDelivery = "queue",
        outputSchema: Mapping[str, object] | None = None,
    ) -> SendResult:
        self.ok(validate_send(delivery, outputSchema))
        owner = self.caller(ctx)
        services = self.services
        reply = self.ok(
            await send(
                taskId,
                message,
                delivery,
                owner=owner,
                services=services,
                output_schema=self.checked_schema(outputSchema),
            )
        )
        if isinstance(reply, Task):
            raise self.refused(Refusal(kind="internal", fields={"error": "thread_send"}))
        return SendResult(
            taskId=reply.task_id,
            delivery=reply.delivery,
            outcome=reply.outcome,
            next=self.advice(owner, [reply.task_id]),
        )

    @version_errors
    async def wait(
        self,
        ctx: Context,
        taskIds: tuple[str, ...] = (),
        group: Text | None = None,
        all: bool = False,
        timeoutMs: float = 30000,
        fields: tuple[Text, ...] | None = None,
        verbose: bool = False,
        tree: bool = False,
    ) -> WaitResult:
        timeout = self.ok(wait_seconds(timeoutMs))
        if group is not None and taskIds:
            raise self.refused(Refusal(kind="bad_arguments", fields={"detail": "taskIds, group"}))
        owner = self.caller(ctx)
        store = self.services.store
        ids = (
            self.ok(group_members(store, owner, group))
            if group is not None
            else taskIds or outstanding(store, owner)
        )
        waited = self.ok(
            await wait_tasks(
                store,
                ids,
                caller=caller_key(owner) if not taskIds else None,
                any_=not all,
                timeout_s=timeout,
                services=self.services,
                observer=owner if tree else None,
            )
        )
        tasks = tuple(
            self.task_result(
                owner,
                delivered(task),
                verbose=verbose,
                fields=fields if task.status in TERMINAL else None,
                note=note_visible(task),
            )
            for task in waited.tasks
        )
        direct = next((task for task in waited.tasks if task.pending), None)
        approval = (
            direct.id
            if direct
            else next((n.task_id for n in waited.notices or () if n.kind == "approval"), None)
        )
        if direct and isinstance(request := direct.pending[0], Question):
            after = render(
                PromptKey.NEXT_ANSWER,
                audience_harness=self.audience,
                prompts_dir=self.prompts_dir,
                task_id=direct.id,
                request_id=request.request_id,
            )
        elif approval:
            after = render(
                PromptKey.NEXT_STATUS,
                audience_harness=self.audience,
                prompts_dir=self.prompts_dir,
                task_id=approval,
            )
        else:
            after = self.advice(
                owner, [task.id for task in waited.tasks if task.status in UNSETTLED]
            )
            if not after:
                after = next((t["next"] for t in tasks if t["failure"] == "supervisor_lost"), None)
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
        return self.task_result(self.caller(ctx), task)

    @version_errors
    async def capabilities(
        self,
        ctx: Context,
        target: Text | None = None,
        fields: tuple[Text, ...] | None = None,
        verbose: bool = False,
    ) -> CapabilitiesResult:
        owner = self.caller(ctx)
        services = self.services
        config = services.config
        caps = orchestrator_caps(owner, services.harnesses)
        parent = services.store.thread(owner.parent_thread) if owner.parent_thread else None
        live = parent_modes(owner, parent, services.harnesses)
        orchestrator = OrchestratorResult(
            harness=owner.harness,
            session=owner.session,
            permissions=live[0],
            depth=parent.depth if parent is not None else 0,
            maxDepth=parent.max_depth if parent is not None else config.limits.max_depth,
            push=caps is not None and caps.can_receive_push,
            notes=str(notes)
            if (notes := NOTES_ROOT / (owner.harness or "") / "NOTES.md").is_file()
            else None,
        )
        issues = list(config_issues(config, services.harnesses))
        resolved_targets = target_policies(
            config, services.harnesses, live, parent.limits if parent else config.limits, target
        )
        readiness_map = await probe_targets_readiness(
            resolved_targets,
            config,
            services.harnesses,
            services.routes,
            services.environ,
        )
        targets = []
        for candidate, policy in resolved_targets:
            try:
                accepted = await asyncio.to_thread(
                    target_efforts, candidate, services.harnesses, services.routes
                )
            except EffortDiscoveryError as error:
                accepted = None
                issues.append(
                    ConfigIssue(
                        kind="invalid_value",
                        where=f"targets.{candidate.name}.effort",
                        detail=error.detail,
                    )
                )
            readiness = readiness_map[candidate.name]
            targets.append(
                TargetResult(
                    name=candidate.name,
                    harness=candidate.harness,
                    model=candidate.model,
                    route=candidate.route,
                    permissions=PermissionResult(
                        effective=policy.effective,
                        ceiling=policy.ceiling,
                        boundBy=policy.bound_by,
                        supported=policy.supported,
                    ),
                    canPlan=policy.can_plan,
                    canSteer=policy.can_steer,
                    canResume=policy.can_resume,
                    asksQuestions=services.harnesses[candidate.harness]
                    .worker.capabilities(services.harnesses[candidate.harness].version())
                    .can_ask_questions,
                    mayRequestApproval=may_request_approval(
                        candidate,
                        services.harnesses,
                        limits=config.limits,
                        owner=owner,
                        parent=parent,
                    ),
                    ready=readiness.ready,
                    reason=readiness.reason,
                    next=readiness.next,
                    effort=candidate.effort,
                    acceptedEfforts=accepted,
                    note=candidate.note,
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
        self,
        ctx: Context,
        group: Text,
        fields: tuple[Text, ...] | None = None,
        limit: int | None = None,
        verbose: bool = False,
    ) -> DigestResult:
        owner = self.caller(ctx)
        members = self.ok(group_members(self.services.store, owner, group))
        entries, _ = listed(self.services.store, owner, members)
        if fields is not None:
            accepted = group_fields(self.services.store, entries)
            if not fields or set(fields) - accepted:
                raise self.refused(
                    Refusal(kind="bad_arguments", fields={"detail": ", ".join(fields)})
                )
        if limit is not None and limit < 1:
            raise self.refused(Refusal(kind="bad_arguments", fields={"detail": f"limit={limit}"}))
        selection = select_entries(
            entries, owner_dead=dead_owners(entries), limit=limit, verbose=verbose
        )
        results = [self.task_result(owner, task, fields=fields) for task, _ in selection.shown]
        return DigestResult(
            tasks=tuple(results),
            omitted=selection.omitted_history,
            overflowActionable=selection.overflow_actionable,
        )

    @version_errors
    async def usage(
        self, ctx: Context, group: Text | None = None, verbose: bool = False
    ) -> UsageResult:
        owner = self.caller(ctx)
        members = (
            None if group is None else self.ok(group_members(self.services.store, owner, group))
        )
        total, buckets = usage(self.services.store, owner, members, config=self.services.config)
        dg_output = output_summary(
            self.services.config,
            self.services.store,
            self.services.environ,
            owner=owner,
            verbose=verbose,
        )
        shown = buckets if verbose else buckets[:OUTPUT_COMMANDS_LIMIT]
        return UsageResult(
            omitted=len(buckets) - len(shown),
            total=asdict(total),
            buckets=tuple(asdict(bucket) for bucket in shown),
            plans=self.services.store.plans(),
            dgOutput=dg_output,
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


CAPABILITIES_OMIT_TOP = frozenset({"guide", "orchestratorScratch", "configDir", "configReadme"})


def prune_structured(data: Mapping[str, Any], *, top: bool = True) -> dict[str, Any]:
    result = {}
    for key, value in data.items():
        if value is None or (not top and key != "output" and value in ([], {}, ())):
            continue
        if key != "output":
            if isinstance(value, dict):
                value = prune_structured(value, top=False)
            elif isinstance(value, list):
                value = [
                    prune_structured(item, top=False) if isinstance(item, dict) else item
                    for item in value
                ]
        result[key] = value
    return result


def one_line_summary(name: str, data: Mapping[str, Any]) -> str:
    parts: list[str] = [name]
    tasks = data.get("tasks", [])
    single = tasks[0] if len(tasks) == 1 else data
    if "tasks" in data:
        parts.append(f"tasks={len(tasks)}")
    if data.get("omitted") or data.get("overflowActionable"):
        parts.append("verbose=true")
    for key, label in (
        ("taskId", "id"),
        ("status", "status"),
        ("failure", "failure"),
        ("failureDetail", "detail"),
        ("delivery", "delivery"),
        ("outcome", "outcome"),
        ("resultPath", "resultPath"),
    ):
        if key in single:
            parts.append(f"{label}={single[key]}")
    if len(tasks) > 1:
        ids = [
            f"{t['taskId']}:{t.get('status', '')}"
            + (f"({t['resultPath']})" if t.get("resultPath") else "")
            for t in tasks[:5]
        ]
        parts.extend(ids)
    for notice in data.get("notices", []):
        parts.append(f"{notice['kind']}={notice['taskId']}")
        if notice.get("resultPath"):
            parts.append(f"resultPath={notice['resultPath']}")
    targets = data.get("targets")
    if isinstance(targets, list):
        parts.append(f"targets={len(targets)}")
    if data.get("timedOut"):
        parts.append("timedOut=true")
    if data.get("next"):
        parts.append(f"next={data['next']}")
    return " ".join(parts)


def shape_tool_result(
    name: str,
    result: CallToolResult | InputRequiredResult,
    arguments: Mapping[str, Any],
    tools: Tools,
) -> CallToolResult | InputRequiredResult:
    if not isinstance(result, CallToolResult) or result.structured_content is None:
        return result
    compact = result.structured_content
    fields = arguments.get("fields")
    if name == "capabilities":
        if fields is not None and (not fields or set(fields) - TargetResult.__annotations__.keys()):
            raise tools.refused(Refusal(kind="bad_arguments", fields={"detail": "fields"}))
        target = arguments.get("target")
        targets = [row for row in compact.pop("targets") if target is None or row["name"] == target]
        if not arguments.get("verbose"):
            for key in CAPABILITIES_OMIT_TOP:
                compact.pop(key, None)
            compact["orchestrator"].pop("notes", None)
            compact = prune_structured(compact, top=False)
            if not fields:
                for row in targets:
                    for key in (
                        "note",
                        "route",
                        "harness",
                        "model",
                        "asksQuestions",
                        "mayRequestApproval",
                        "acceptedEfforts",
                    ):
                        row.pop(key, None)
                targets = [prune_structured(row, top=False) for row in targets]
        compact["targets"] = (
            [{key: row.get(key) for key in fields} for row in targets] if fields else targets
        )
    else:
        compact = prune_structured(compact)

    def reply() -> CallToolResult:
        return CallToolResult(
            content=[TextContent(type="text", text=one_line_summary(name, compact))],
            structured_content=compact,
            is_error=result.is_error,
        )

    shaped = reply()
    rows = [row for row in compact.get("tasks", [compact]) if "summary" in row or "output" in row]
    if not rows:
        return shaped
    force = len(shaped.model_dump_json(by_alias=True, exclude_none=True)) > 2400
    spilled = False
    for row in rows:
        pointer = spill_payload(
            tools.services.store,
            row["taskId"],
            row.get("summary"),
            row.get("output"),
            fields,
            force_spill=force,
        )
        if pointer:
            spilled = True
            path, preview = pointer
            row.pop("summary", None)
            row.pop("output", None)
            row.update(resultPath=path, preview=preview)
    return reply() if spilled else shaped


def structured_counts(content: Mapping[str, object] | None) -> tuple[int | None, int | None]:
    if not isinstance(content, Mapping):
        return None, None
    if isinstance(tasks := content.get("tasks"), (list, tuple)):
        if isinstance(notices := content.get("notices"), (list, tuple)):
            tasks = (*tasks, *notices)
        spilled = sum(1 for row in tasks if isinstance(row, dict) and "resultPath" in row)
        return len(tasks), spilled
    if "taskId" in content:
        return 1, int("resultPath" in content)
    if isinstance(targets := content.get("targets"), (list, tuple)):
        return len(targets), None
    return None, None


class Server(MCPServer):
    refresh: Callable[[], None] | None = None
    tools_ref: Tools

    def reply_size(
        self,
        reply: CallToolResult | InputRequiredResult | ListToolsResult,
        context: Context | None = None,
    ) -> int:
        if context is None or context.request_context.protocol_version in MODERN_PROTOCOL_VERSIONS:
            meta = {SERVER_INFO_META_KEY: self._lowlevel_server.server_info_stamp}
            reply = reply.model_copy(update={"meta": meta})
        return len(reply.model_dump_json(by_alias=True, exclude_none=True))

    @override
    async def list_tools(self) -> list[MCPTool]:
        tools = await super().list_tools()

        def strip_titles(obj: object) -> object:
            if isinstance(obj, dict):
                return {
                    k: strip_titles(v)
                    for k, v in obj.items()
                    if not (k == "title" and isinstance(v, str))
                }
            if isinstance(obj, list):
                return [strip_titles(v) for v in obj]
            return obj

        return [
            tool.model_copy(
                update={"output_schema": None, "input_schema": strip_titles(tool.input_schema)}
            )
            for tool in tools
        ]

    @override
    async def call_tool(
        self, name: str, arguments: dict[str, Any], context: Context | None = None
    ) -> CallToolResult | InputRequiredResult:
        tools = self.tools_ref
        outcome: Literal["ok", "error", "timeout", "refused"] = "ok"
        try:
            result = await self.dispatch_tool(name, arguments, context)
            reply = shape_tool_result(name, result, arguments, tools)
            if isinstance(reply, CallToolResult):
                if reply.is_error:
                    outcome = "error"
                elif (
                    isinstance(reply.structured_content, Mapping)
                    and reply.structured_content.get("timedOut") is True
                ):
                    outcome = "timeout"
        except BaseException as error:
            outcome = "refused" if isinstance(error, ToolError) else "error"
            reply = CallToolResult(
                content=[TextContent(type="text", text=str(error))], is_error=True
            )
            raise
        finally:
            services = tools.services
            owner = tools.caller(context) if context is not None else tools.owner
            items, spilled = structured_counts(
                reply.structured_content if isinstance(reply, CallToolResult) else None
            )
            record_output(
                metrics_dir(services.config, services.store.root, services.environ),
                surface="mcp",
                kind="call",
                command=name if name in TOOLS else "unknown",
                chars=self.reply_size(reply, context),
                owner=owner.harness,
                session=owner.session,
                outcome=outcome,
                items=items,
                spilled=spilled,
                fmt="mcp",
            )
        return reply

    @version_errors
    async def dispatch_tool(
        self, name: str, arguments: dict[str, Any], context: Context | None = None
    ) -> CallToolResult | InputRequiredResult:
        from jsonschema import Draft202012Validator
        from jsonschema.exceptions import ValidationError

        retired: dict[str, dict[str, Migration]] = {
            "delegate_task": {
                "runtimeMode": "runtimeMode",
                "interactionMode": "interactionMode",
                "mode": "launch_mode",
                "role": "role",
                "taskTimeoutMs": "taskTimeoutMs",
                "timeoutMs": "timeoutMs",
            },
            "thread_send": {"mode": "thread_send_mode"},
            "wait": {"any": "any"},
        }
        key = next((key for arg, key in retired.get(name, {}).items() if arg in arguments), None)
        if key is None and name == "delegate_task" and arguments.get("permissions") == "inherit":
            key = "inherit"
        if name == "thread_send":
            delivery = arguments.get("mode", arguments.get("delivery"))
            if delivery in ("auto", "restart"):
                key = "auto" if delivery == "auto" else "restart"
        if key is not None:
            refusal = Refusal(kind="bad_arguments", fields={"detail": render_migration(key)})
            raise ToolError(
                render_tool_error(refusal, audience_harness=None, prompts_dir=None, next_tool=name)
            )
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
) -> Server:
    """The server with every tool, each described by its template in prompts/."""
    tools = Tools(services, owner)
    server = Server(NAME, log_level=LOG_LEVEL)

    def refresh() -> None:
        if reload is not None:
            tools.services = tools.ok(reload())
            tools.prompts_dir = tools.services.config.prompts_dir

    server.refresh = refresh
    server.tools_ref = tools
    registered: tuple[tuple[Tool, Callable[..., object], ToolAnnotations], ...] = (
        ("delegate_task", tools.delegate_task, OPEN_WORLD),
        ("task_status", tools.task_status, READ_ONLY),
        ("task_cancel", tools.task_cancel, DESTRUCTIVE),
        ("thread_close", tools.thread_close, DESTRUCTIVE),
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
        server = build(services, owner, reload)
        listing = ListToolsResult(tools=await server.list_tools())
        record_output(
            metrics_dir(services.config, services.store.root, services.environ),
            surface="mcp",
            kind="discovery",
            command="list_tools",
            chars=server.reply_size(listing),
            owner=owner.harness,
            session=owner.session,
        )
        await server.run_stdio_async()
    finally:
        for signum in SIGNALS:
            loop.add_signal_handler(signum, lambda: None)
        try:
            await teardown(services.store, owner, services.environ)
        finally:
            for signum in SIGNALS:
                loop.remove_signal_handler(signum)
