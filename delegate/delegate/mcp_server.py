"""dg mcp: the delegation verbs as MCP tools."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Literal, TypeVar

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field
from typing_extensions import TypedDict

from delegate.config import ConfigIssue, config_dir
from delegate.delegate import (
    DelegateRequest,
    Services,
    cancel,
    delegate,
    delivered,
    orchestrator_caps,
    send,
    status,
    teardown,
)
from delegate.delegate import answer as answer_task
from delegate.delegate import wait as wait_tasks
from delegate.model import TERMINAL, Failure, Owner, Role, Status, Task
from delegate.prompts.keys import PromptKey, Tool
from delegate.prompts.render import render, render_issue, render_tool, render_tool_error
from delegate.types import (
    Approval,
    InteractionMode,
    Question,
    Refusal,
    RequestId,
    RuntimeMode,
    SendDelivery,
    SendMode,
)

NAME = "dg"
LOG_LEVEL = "WARNING"
TITLE_CHARS = 60
WAIT_DEFAULT_MS = 30_000.0
WAIT_MAX_MS = 45_000.0
MS_PER_S = 1000.0
UNSETTLED: frozenset[Status] = frozenset({"starting", "running"})
INHERIT = "inherit"
WAIT_TOOL: Tool = "wait"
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
    taskId: str
    childThreadId: str
    title: str
    status: Status
    summary: str | None
    output: Mapping[str, object] | None
    failure: Failure | None
    hasPendingQuestion: bool
    questions: tuple[QuestionResult, ...]
    pendingApproval: ApprovalResult | None
    waitTimedOut: bool
    next: str | None


class CancelResult(TypedDict):
    taskId: str
    status: Status | Literal["cancel_requested"]


class SendResult(TypedDict):
    taskId: str
    delivery: SendDelivery | None
    status: Status | None
    next: str | None


class WaitResult(TypedDict):
    tasks: tuple[TaskResult, ...]
    timedOut: bool
    next: str | None


class OrchestratorResult(TypedDict):
    harness: str | None
    session: str | None
    push: bool


class TargetResult(TypedDict):
    name: str
    harness: str
    model: str
    route: str
    modeLimit: RuntimeMode
    ignoreModeCeiling: bool
    note: str


class CapabilitiesResult(TypedDict):
    orchestrator: OrchestratorResult | None
    targets: tuple[TargetResult, ...]
    harnesses: tuple[str, ...]
    unavailable: tuple[str, ...]
    configDir: str


def seconds(timeout_ms: float | None) -> float:
    """T3's wait bound: 30 s by default, never under 1 ms or over 45 s."""
    return min(max(timeout_ms or WAIT_DEFAULT_MS, 1.0), WAIT_MAX_MS) / MS_PER_S


def title_of(brief: str) -> str:
    return brief.strip().splitlines()[0][:TITLE_CHARS]


def working_dir(cwd: str | None) -> Path:
    return Path(cwd).expanduser().resolve() if cwd else Path.cwd()


class Tools:
    """The tools, acting for the server's owner with the session each call's _meta names."""

    def __init__(self, services: Services, owner: Owner | Refusal) -> None:
        self.services = services
        self.owner = owner
        self.audience = owner.harness if isinstance(owner, Owner) else None
        self.prompts_dir = services.config.prompts_dir

    def refused(self, refusal: Refusal) -> ToolError:
        text = render_tool_error(
            refusal, audience_harness=self.audience, prompts_dir=self.prompts_dir
        )
        return ToolError(text)

    def ok(self, found: Value | Refusal) -> Value:
        if isinstance(found, Refusal):
            raise self.refused(found)
        return found

    def caller(self, ctx: Context) -> Owner | Refusal:
        owner = self.owner
        if isinstance(owner, Refusal) or owner.parent_thread is not None:
            return owner
        harness = self.services.harnesses.get(owner.harness or "")
        meta = ctx.request_context.meta or {}
        session = None if harness is None else harness.orchestrator.meta_session(meta)
        return owner if session is None else replace(owner, session=session)

    def agent(self, ctx: Context) -> Owner | None:
        found = self.caller(ctx)
        return None if isinstance(found, Refusal) else found

    def advice(self, owner: Owner | None, task_ids: Sequence[str]) -> str | None:
        """T3's next for unsettled tasks: completion wakes you, or call wait."""
        if not task_ids:
            return None
        caps = orchestrator_caps(owner, self.services.harnesses)
        if caps is not None and caps.can_receive_push:
            key, fields = PromptKey.WAKE_ADVICE, {"wait_command": WAIT_TOOL}
        else:
            key, fields = PromptKey.TOOL_WAIT_ADVICE, {"task_ids": ", ".join(task_ids)}
        return render(key, audience_harness=self.audience, prompts_dir=self.prompts_dir, **fields)

    def task_result(self, owner: Owner | None, task: Task, timed_out: bool) -> TaskResult:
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
        return TaskResult(
            taskId=task.id,
            childThreadId=task.thread_id,
            title=task.title,
            status=task.status,
            summary=task.result,
            output=task.result_json,
            failure=task.failure,
            hasPendingQuestion=bool(questions),
            questions=questions,
            pendingApproval=next(approvals, None),
            waitTimedOut=timed_out,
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

    async def delegate_task(
        self,
        ctx: Context,
        task: Text,
        target: str | None = None,
        harness: str | None = None,
        model: str | None = None,
        title: str | None = None,
        role: Role = "general",
        mode: Literal["async", "wait"] = "async",
        timeoutMs: float | None = None,
        runtimeMode: RuntimeMode | Literal["inherit"] | None = None,
        interactionMode: InteractionMode | Literal["inherit"] | None = None,
        cwd: str | None = None,
        maxDepth: Annotated[int, Field(ge=1)] | None = None,
        skills: tuple[str, ...] = (),
        outputSchema: Mapping[str, object] | None = None,
        clientRequestId: ClientRequestId | None = None,
    ) -> TaskResult:
        owner = self.ok(self.caller(ctx))
        request = DelegateRequest(
            brief=task,
            title=title or title_of(task),
            cwd=working_dir(cwd),
            target=target,
            harness=owner.harness if target is None and harness is None else harness,
            model=model,
            role=role,
            mode=None if runtimeMode is None or runtimeMode == INHERIT else runtimeMode,
            plan=interactionMode == "plan",
            max_depth=maxDepth,
            skills=skills,
            output_schema=self.checked_schema(outputSchema),
            request_id=RequestId(clientRequestId) if clientRequestId else None,
        )
        services = self.services
        started = self.ok(
            await delegate(
                request,
                owner=owner,
                config=services.config,
                store=services.store,
                harnesses=services.harnesses,
                routes=services.routes,
                spawn=services.spawn,
                environ=services.environ,
                config_dir=services.config_dir,
            )
        )
        if mode == "async" or started.status in TERMINAL:
            return self.task_result(owner, started, timed_out=False)
        waited = self.ok(
            await wait_tasks(services.store, [started.id], any_=False, timeout_s=seconds(timeoutMs))
        )
        return self.task_result(owner, delivered(waited.tasks[0]), timed_out=waited.timed_out)

    async def task_status(self, ctx: Context, taskId: str) -> TaskResult:
        task = self.ok(status(self.services.store, taskId))
        return self.task_result(self.agent(ctx), task, timed_out=False)

    async def task_cancel(self, ctx: Context, taskId: str) -> CancelResult:
        reply = self.ok(await cancel(self.services.store, taskId))
        if isinstance(reply, Task):
            return CancelResult(taskId=reply.id, status=reply.status)
        return CancelResult(taskId=reply.task_id, status="cancel_requested")

    async def thread_send(
        self, ctx: Context, taskId: str, message: Text, mode: SendMode = "auto"
    ) -> SendResult:
        owner = self.agent(ctx)
        services = self.services
        reply = self.ok(
            await send(
                services.store,
                taskId,
                message,
                mode,
                owner=owner,
                harnesses=services.harnesses,
                config=services.config,
                spawn=services.spawn,
            )
        )
        if isinstance(reply, Task):
            unsettled = [reply.id] if reply.status in UNSETTLED else []
            return SendResult(
                taskId=reply.id,
                delivery=None,
                status=reply.status,
                next=self.advice(owner, unsettled),
            )
        return SendResult(
            taskId=reply.task_id,
            delivery=reply.delivery,
            status=None,
            next=self.advice(owner, [reply.task_id]),
        )

    async def wait(
        self,
        ctx: Context,
        taskIds: Annotated[tuple[str, ...], Field(min_length=1)],
        any: bool = False,
        timeoutMs: float | None = None,
    ) -> WaitResult:
        owner = self.agent(ctx)
        waited = self.ok(
            await wait_tasks(self.services.store, taskIds, any_=any, timeout_s=seconds(timeoutMs))
        )
        tasks = tuple(
            self.task_result(owner, delivered(task), timed_out=False) for task in waited.tasks
        )
        unsettled = [task.id for task in waited.tasks if task.status in UNSETTLED]
        return WaitResult(
            tasks=tasks, timedOut=waited.timed_out, next=self.advice(owner, unsettled)
        )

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
        reply = self.ok(await answer_task(store, taskId, requestId, text, option))
        task = reply if isinstance(reply, Task) else self.ok(status(store, reply.task_id))
        return self.task_result(self.agent(ctx), task, timed_out=False)

    async def capabilities(self, ctx: Context) -> CapabilitiesResult:
        owner = self.agent(ctx)
        services = self.services
        config = services.config
        orchestrator = None
        if owner is not None:
            caps = orchestrator_caps(owner, services.harnesses)
            orchestrator = OrchestratorResult(
                harness=owner.harness,
                session=owner.session,
                push=caps is not None and caps.can_receive_push,
            )
        issues = [
            ConfigIssue(kind="unavailable", where=entry, detail=variable)
            for entry, variable in config.unavailable.items()
        ]
        issues += [
            ConfigIssue(kind="unknown_harness", where=f"targets.{name}", detail=target.harness)
            for name, target in config.targets.items()
            if target.harness not in services.harnesses
        ]
        targets = tuple(
            TargetResult(
                name=target.name,
                harness=target.harness,
                model=target.model,
                route=target.route,
                modeLimit=target.mode_limit,
                ignoreModeCeiling=target.ignore_mode_ceiling,
                note=target.note,
            )
            for target in config.targets.values()
            if target.harness in services.harnesses
        )
        return CapabilitiesResult(
            orchestrator=orchestrator,
            targets=targets,
            harnesses=tuple(sorted(services.harnesses)),
            unavailable=tuple(
                render_issue(issue, audience_harness=self.audience, prompts_dir=self.prompts_dir)
                for issue in issues
            ),
            configDir=str(config_dir(services.environ)),
        )


def build(services: Services, owner: Owner | Refusal) -> MCPServer:
    """The server with every tool, each described by its template in prompts/."""
    tools = Tools(services, owner)
    server = MCPServer(NAME, log_level=LOG_LEVEL)
    registered: tuple[tuple[Tool, Callable[..., object], ToolAnnotations], ...] = (
        ("delegate_task", tools.delegate_task, OPEN_WORLD),
        ("task_status", tools.task_status, READ),
        ("task_cancel", tools.task_cancel, DESTRUCTIVE),
        ("thread_send", tools.thread_send, OPEN_WORLD),
        ("wait", tools.wait, READ_ONLY),
        ("answer", tools.answer, OPEN_WORLD),
        ("capabilities", tools.capabilities, READ_ONLY),
    )
    for name, function, annotations in registered:
        description = render_tool(
            name, audience_harness=tools.audience, prompts_dir=tools.prompts_dir
        )
        server.add_tool(function, name=name, description=description, annotations=annotations)
    return server


async def serve(services: Services, owner: Owner | Refusal) -> None:
    """Serve the tools over stdio until stdin closes, then end every thread the owner started."""
    try:
        await build(services, owner).run_stdio_async()
    finally:
        if isinstance(owner, Owner):
            await teardown(services.store, owner)
