"""dg mcp: the delegation verbs as MCP tools."""

import asyncio
import signal
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Annotated, Any, Literal, NotRequired, TypeVar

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

from delegate.delegate import (
    LS_FIELDS,
    DelegateRequest,
    Launch,
    Services,
    act_on_tasks,
    advice,
    caller_key,
    capabilities_snapshot,
    dead_owners,
    delegate,
    delivered,
    doctor_next,
    fanout,
    group_fields,
    group_members,
    list_models,
    listed,
    listing_row,
    outstanding,
    select_entries,
    send,
    spill_payload,
    status,
    task_metadata,
    teardown,
    title_of,
    usage_snapshot,
    validate_output_schema,
    validate_send,
    wait_seconds,
)
from delegate.delegate import answer as answer_task
from delegate.delegate import messages as task_messages
from delegate.delegate import wait as wait_tasks
from delegate.metrics import metrics_dir, record_output
from delegate.model import TERMINAL, Failure, Owner, Status, Task
from delegate.prompts.keys import TOOLS, PromptKey, Tool
from delegate.prompts.render import (
    render,
    render_guide,
    render_issue,
    render_notice,
    render_tool,
    render_tool_error,
    selected_fields,
)
from delegate.types import (
    Approval,
    BadArguments,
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
    task_duration,
)

NAME = "dg"
NOTES_ROOT = Path(__file__).resolve().parents[1] / "skills" / "delegate"
LOG_LEVEL = "WARNING"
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
    request_id: str
    question: str
    choices: tuple[str, ...]


class ApprovalResult(TypedDict):
    request_id: str
    action: str


class TaskResult(TypedDict):
    metadata: NotRequired[Mapping[str, object]]
    depth: int
    max_depth: int
    task_id: str
    thread_id: str
    title: str
    status: Status
    summary: str | None
    messages: tuple[str, ...]
    output: Mapping[str, object] | None
    failure: Failure | None
    failure_detail: str | None
    usage: Mapping[str, int | float | str]
    note: str | None
    silent_since: float | None
    has_pending_question: bool
    questions: tuple[QuestionResult, ...]
    pending_approval: ApprovalResult | None
    notice: str | None
    next: str | None
    result_path: NotRequired[str | None]
    preview: NotRequired[str | None]


class LaunchResult(TypedDict, total=False):
    task_id: str
    thread_id: str
    depth: int
    max_depth: int
    status: Status
    next: str | None
    failure: Failure | None
    failure_detail: str | None
    group: str
    task_ids: tuple[str, ...]
    tasks: tuple[Launch, ...]


class CancelResult(TypedDict, total=False):
    tasks: tuple[dict[str, object], ...]
    task_id: str
    status: Status


class SendResult(TypedDict):
    task_id: str
    delivery: SendDelivery
    outcome: SendOutcome
    next: str | None


class NestedNoticeResult(TypedDict):
    task_id: str
    thread_id: str
    parent_thread: str
    target: str
    kind: NoticeKind
    result_path: str | None
    action: str
    request_id: str | None
    turn_id: str | None
    note: str | None
    stall_at: float | None
    silent_since: float | None
    line: str


class WaitResult(TypedDict):
    tasks: tuple[TaskResult, ...]
    timed_out: bool
    next: str | None
    notices: NotRequired[tuple[NestedNoticeResult, ...]]


class OrchestratorResult(TypedDict):
    harness: str | None
    session: str | None
    permissions: Permissions | None
    depth: int
    max_depth: int
    push: bool
    notes: str | None


class PermissionResult(TypedDict):
    effective: Permissions | None
    ceiling: Permissions
    bound_by: BoundBy
    supported: tuple[Permissions, ...]


class TargetResult(TypedDict):
    can_resume: bool
    name: str
    harness: str
    model: str
    route: str
    asks_questions: bool
    may_request_approval: bool
    permissions: PermissionResult
    can_plan: bool
    can_steer: SteeringAvailability
    ready: bool
    reason: str | None
    next: str | None
    effort: Effort | None
    accepted_efforts: tuple[Effort, ...] | None
    effort_error: str | None
    note: str


class CapabilitiesResult(TypedDict):
    orchestrator_scratch: str
    max_running: int
    plans: dict[str, Any]
    guide: str
    orchestrator: OrchestratorResult
    targets: tuple[TargetResult, ...]
    harnesses: tuple[str, ...]
    unavailable: tuple[str, ...]
    config_dir: str
    config_readme: str | None


class DigestResult(TypedDict):
    tasks: tuple[Mapping[str, object], ...]
    omitted: int
    overflow_actionable: int


class UsageResult(TypedDict):
    plans: dict[str, Any]
    total: dict[str, Any]
    buckets: tuple[dict[str, Any], ...]
    dg_output: NotRequired[Mapping[str, Any]]
    omitted: int


class ModelsResult(TypedDict):
    models: tuple[dict[str, Any], ...]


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
            task_id=notice.task_id,
            thread_id=notice.thread_id,
            parent_thread=notice.parent_thread,
            target=notice.target,
            kind=notice.kind,
            action=notice.action,
            result_path=notice.result_path,
            request_id=notice.request_id,
            turn_id=notice.turn_id,
            note=notice.note,
            stall_at=notice.stall_at,
            silent_since=notice.silent_since,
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
                request_id=request.request_id, question=request.text, choices=request.choices
            )
            for request in task.pending
            if isinstance(request, Question)
        )
        approvals = (
            ApprovalResult(request_id=request.request_id, action=request.action)
            for request in task.pending
            if isinstance(request, Approval)
        )
        thread = self.services.store.thread(task.thread_id)
        data = task.result_json
        if fields is not None and data is not None:
            data = selected_fields(task, fields)
        result = TaskResult(
            depth=thread.depth,
            max_depth=thread.max_depth,
            task_id=task.id,
            thread_id=task.thread_id,
            title=task.title,
            status=task.status,
            summary=task.result if fields is None else None,
            messages=(),
            output=data,
            failure=task.failure,
            failure_detail=task.failure_detail,
            usage=asdict(task.usage),
            note=self.services.store.latest_note(task) if note else None,
            silent_since=task.last_event_at
            if task.stall_at is not None and task.status == "running"
            else None,
            has_pending_question=bool(questions),
            questions=questions,
            pending_approval=next(approvals, None),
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
        if schema is None:
            return None
        if (detail := validate_output_schema(schema)) is not None:
            raise self.refused(Refusal(kind="bad_arguments", fields={"detail": detail}))
        return schema

    async def delegate(
        self,
        ctx: Context,
        brief: Text,
        targets: tuple[Text, ...] = (),
        harness: str | None = None,
        model: str | None = None,
        title: Text | None = None,
        permissions: Permissions | None = None,
        plan: bool = False,
        effort: Effort | None = None,
        cwd: Text | None = None,
        max_depth: Annotated[int, Field(ge=1)] | None = None,
        skill: tuple[str, ...] = (),
        output_schema: Mapping[str, object] | None = None,
        request_id: ClientRequestId | None = None,
        group: str | None = None,
        after: tuple[str, ...] = (),
        deadline: Text | None = None,
    ) -> LaunchResult:
        if isinstance(effort, bool) or (isinstance(effort, str) and not effort.strip()):
            raise self.refused(Refusal(kind="bad_arguments", fields={"detail": "effort"}))
        owner = self.caller(ctx)
        try:
            deadline_s = task_duration(deadline) if deadline is not None else None
        except BadArguments as error:
            raise self.refused(
                Refusal(kind="bad_arguments", fields={"detail": error.detail})
            ) from error
        request = DelegateRequest(
            brief=brief,
            group=group,
            deadline_s=deadline_s,
            after=tuple(TaskId(task_id) for task_id in after),
            title=title or title_of(brief),
            cwd=working_dir(cwd),
            target=targets[0] if targets else None,
            harness=harness,
            model=model,
            permissions=permissions,
            plan=plan,
            effort=effort,
            max_depth=max_depth,
            skills=skill,
            output_schema=self.checked_schema(output_schema),
            request_id=RequestId(request_id) if request_id else None,
        )
        services = self.services
        if len(targets) > 1:
            name = group if group is not None else request.title
            tasks = self.ok(
                await fanout(replace(request, group=name), targets, owner=owner, services=services)
            )
            ids = tuple(row["task_id"] for row in tasks)
            return LaunchResult(group=name, task_ids=ids, next=self.advice(owner, ids), tasks=tasks)
        started = self.ok(await delegate(request, owner=owner, services=services))
        result = self.task_result(owner, started)
        return LaunchResult(
            task_id=started.id,
            thread_id=started.thread_id,
            depth=result["depth"],
            max_depth=result["max_depth"],
            status=started.status,
            next=result["next"],
            failure=started.failure,
            failure_detail=started.failure_detail,
        )

    async def status(
        self,
        ctx: Context,
        task_id: str,
        messages: str | None = None,
        fields: tuple[Text, ...] | None = None,
        verbose: bool = False,
    ) -> TaskResult:
        if messages is not None:
            self.ok(task_messages((), messages))
        task = self.ok(status(self.services.store, task_id))
        result = self.task_result(self.caller(ctx), task, fields=fields, verbose=verbose)
        if messages is not None:
            result["messages"] = self.ok(
                task_messages(self.services.store.task_events(task), messages)
            )
        return result

    async def cancel(
        self, ctx: Context, task_id: Text | None = None, group: Text | None = None
    ) -> CancelResult:
        return await self.action(ctx, task_id, group, close=False)

    async def close(
        self, ctx: Context, task_id: Text | None = None, group: Text | None = None
    ) -> CancelResult:
        return await self.action(ctx, task_id, group, close=True)

    async def action(
        self, ctx: Context, task_id: str | None, group: str | None, *, close: bool
    ) -> CancelResult:
        if (task_id is None) == (group is None):
            raise self.refused(Refusal(kind="bad_arguments", fields={"detail": "task_id, group"}))
        members = (
            (task_id,)
            if task_id is not None
            else self.ok(group_members(self.services.store, self.caller(ctx), group or ""))
        )
        replies = self.ok(await act_on_tasks(self.services, members, close=close))
        if group is not None:
            return CancelResult(
                tasks=tuple(dict(task_id=task.id, status=task.status) for task in replies)
            )
        return CancelResult(task_id=replies[0].id, status=replies[0].status)

    async def send(
        self,
        ctx: Context,
        task_id: str,
        message: Text,
        delivery: SendDelivery = "queue",
        output_schema: Mapping[str, object] | None = None,
    ) -> SendResult:
        self.ok(validate_send(delivery, output_schema))
        owner = self.caller(ctx)
        services = self.services
        reply = self.ok(
            await send(
                task_id,
                message,
                delivery,
                owner=owner,
                services=services,
                output_schema=self.checked_schema(output_schema),
            )
        )
        if isinstance(reply, Task):
            raise self.refused(Refusal(kind="internal", fields={"error": "send"}))
        return SendResult(
            task_id=reply.task_id,
            delivery=reply.delivery,
            outcome=reply.outcome,
            next=self.advice(owner, [reply.task_id]),
        )

    async def wait(
        self,
        ctx: Context,
        task_ids: tuple[str, ...] = (),
        group: Text | None = None,
        all: bool = False,
        duration: Annotated[Text, Field(validation_alias="timeout")] = "30s",
        fields: tuple[Text, ...] | None = None,
        verbose: bool = False,
        tree: bool = False,
    ) -> WaitResult:
        seconds = self.ok(wait_seconds(duration))
        if group is not None and task_ids:
            raise self.refused(Refusal(kind="bad_arguments", fields={"detail": "task_ids, group"}))
        owner = self.caller(ctx)
        store = self.services.store
        ids = (
            self.ok(group_members(store, owner, group))
            if group is not None
            else task_ids or outstanding(store, owner)
        )
        waited = self.ok(
            await wait_tasks(
                store,
                ids,
                caller=caller_key(owner) if not task_ids else None,
                any_=not all,
                timeout_s=seconds,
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
        result = WaitResult(tasks=tasks, timed_out=waited.timed_out, next=after)
        if waited.notices is not None:
            result["notices"] = tuple(self.notice_result(notice) for notice in waited.notices)
        return result

    async def answer(
        self,
        ctx: Context,
        task_id: str,
        text: Text | None = None,
        option: str | None = None,
        request: Text | None = None,
    ) -> TaskResult:
        if text is None and option is None:
            raise self.refused(Refusal(kind="input_required", fields={"command": "answer"}))
        store = self.services.store
        reply = self.ok(
            await answer_task(store, task_id, request, text, option, services=self.services)
        )
        task = reply if isinstance(reply, Task) else self.ok(status(store, reply.task_id))
        return self.task_result(self.caller(ctx), task)

    async def capabilities(
        self,
        ctx: Context,
        target: Text | None = None,
        fields: tuple[Text, ...] | None = None,
        verbose: bool = False,
    ) -> CapabilitiesResult:
        owner = self.caller(ctx)
        services = self.services
        snap = await capabilities_snapshot(services, owner, target=target)
        orchestrator = OrchestratorResult(
            harness=owner.harness,
            session=owner.session,
            permissions=snap.permissions,
            depth=snap.depth,
            max_depth=snap.max_depth,
            push=snap.push,
            notes=str(notes)
            if (notes := NOTES_ROOT / (owner.harness or "") / "NOTES.md").is_file()
            else None,
        )
        targets = tuple(
            TargetResult(
                name=item.target.name,
                harness=item.target.harness,
                model=item.target.model,
                route=item.target.route,
                permissions=PermissionResult(
                    effective=item.policy.effective,
                    ceiling=item.policy.ceiling,
                    bound_by=item.policy.bound_by,
                    supported=item.policy.supported,
                ),
                can_plan=item.policy.can_plan,
                can_steer=item.policy.can_steer,
                can_resume=item.policy.can_resume,
                asks_questions=item.asks_questions,
                may_request_approval=item.may_request_approval,
                ready=item.readiness.ready,
                reason=item.readiness.reason,
                next=item.readiness.next,
                effort=item.target.effort,
                accepted_efforts=item.accepted_efforts,
                effort_error=item.effort_error,
                note=item.target.note,
            )
            for item in snap.targets
        )
        return CapabilitiesResult(
            max_running=snap.max_running,
            orchestrator_scratch=str(snap.orchestrator_scratch),
            plans=services.store.plans(),
            guide=render_guide(),
            orchestrator=orchestrator,
            targets=targets,
            harnesses=snap.harnesses,
            unavailable=tuple(
                render_issue(issue, audience_harness=self.audience, prompts_dir=self.prompts_dir)
                for issue in snap.issues
            ),
            config_dir=str(snap.config_dir),
            config_readme=str(snap.config_readme) if snap.config_readme is not None else None,
        )

    async def ls(
        self,
        ctx: Context,
        group: Text | None = None,
        all: bool = False,
        pending: bool = False,
        status: Status | None = None,
        target: Text | None = None,
        fields: tuple[Text, ...] | None = None,
        limit: Annotated[int, Field(ge=1)] | None = None,
        verbose: bool = False,
    ) -> DigestResult:
        owner = self.caller(ctx)
        if all and group is not None:
            raise self.refused(Refusal(kind="bad_arguments", fields={"detail": "all, group"}))
        members = (
            None if group is None else self.ok(group_members(self.services.store, owner, group))
        )
        store = self.services.store
        if group is None and fields is not None and (not fields or set(fields) - LS_FIELDS):
            raise self.refused(Refusal(kind="bad_arguments", fields={"detail": "fields"}))
        entries, _ = listed(store, None if all else owner, members)
        if group is not None and fields is not None:
            accepted = group_fields(store, entries)
            if not fields or set(fields) - accepted:
                raise self.refused(
                    Refusal(
                        kind="fields_unknown",
                        fields={
                            "group": group,
                            "fields": ", ".join(sorted(set(fields) - accepted)),
                            "accepted": ", ".join(sorted(accepted)) or "none",
                        },
                    )
                )
        if pending:
            entries = [
                (task, thread)
                for task, thread in entries
                if caller_key(thread.owner) == caller_key(owner)
                and (task.status not in TERMINAL or task.pending or task.delivery == "pending")
            ]
        dead = dead_owners(entries)
        selection = select_entries(
            entries,
            owner_dead=dead,
            status=status,
            target=target,
            limit=limit,
            verbose=verbose,
        )
        results: list[Mapping[str, object]] = []
        now = time.time()
        for task, thread in selection.shown:
            if group is not None or (pending and fields is None):
                results.append(self.task_result(owner, task, fields=fields, verbose=verbose))
            else:
                row = listing_row(store, self.services.config, task, thread, dead[task.id], now)
                keys = fields or (
                    ()
                    if verbose
                    else ("task_id", "target", "status", "age_s", "title", "asks", "note")
                )
                results.append({key: row[key] for key in keys} if keys else row)
        return DigestResult(
            tasks=tuple(results),
            omitted=selection.omitted_history,
            overflow_actionable=selection.overflow_actionable,
        )

    async def usage(
        self,
        ctx: Context,
        group: Text | None = None,
        all: bool = False,
        session: bool = False,
        verbose: bool = False,
    ) -> UsageResult:
        if sum((group is not None, all, session)) > 1:
            raise self.refused(
                Refusal(kind="bad_arguments", fields={"detail": "all,session,group"})
            )
        owner = None if all else self.caller(ctx)
        members = (
            None if group is None else self.ok(group_members(self.services.store, owner, group))
        )
        total, shown, omitted, dg_output, _ = self.ok(
            usage_snapshot(self.services, owner, members, session=session, verbose=verbose)
        )
        return UsageResult(
            omitted=omitted,
            total=asdict(total),
            buckets=tuple(asdict(bucket) for bucket in shown),
            plans=self.services.store.plans(),
            dg_output=dg_output,
        )

    async def models(
        self, ctx: Context, harness: str | None = None, search: str | None = None
    ) -> ModelsResult:
        self.caller(ctx)
        services = self.services
        if harness is not None and harness not in services.harnesses:
            raise self.refused(Refusal(kind="bad_arguments", fields={"detail": harness}))
        found, _ = await asyncio.to_thread(list_models, services, harness, search)
        return ModelsResult(
            models=tuple({"harness": name, **asdict(model)} for name, model in found)
        )


CAPABILITIES_OMIT_TOP = frozenset({"guide", "orchestrator_scratch", "config_dir", "config_readme"})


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
    if data.get("omitted") or data.get("overflow_actionable"):
        parts.append("verbose=true")
    for key, label in (
        ("task_id", "id"),
        ("status", "status"),
        ("failure", "failure"),
        ("failure_detail", "detail"),
        ("delivery", "delivery"),
        ("outcome", "outcome"),
        ("result_path", "result_path"),
    ):
        if key in single:
            parts.append(f"{label}={single[key]}")
    if len(tasks) > 1:
        ids = [
            f"{t['task_id']}:{t.get('status', '')}"
            + (f"({t['result_path']})" if t.get("result_path") else "")
            for t in tasks[:5]
            if "task_id" in t
        ]
        parts.extend(ids)
    for notice in data.get("notices", []):
        parts.append(f"{notice['kind']}={notice['task_id']}")
        if notice.get("result_path"):
            parts.append(f"result_path={notice['result_path']}")
    targets = data.get("targets")
    if isinstance(targets, list):
        parts.append(f"targets={len(targets)}")
    if data.get("timed_out"):
        parts.append("timed_out=true")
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
        targets = compact.pop("targets")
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
                        "asks_questions",
                        "may_request_approval",
                        "accepted_efforts",
                    ):
                        row.pop(key, None)
                targets = [prune_structured(row, top=False) for row in targets]
        compact["targets"] = (
            [{key: row.get(key) for key in fields} for row in targets] if fields else targets
        )
    elif name != "ls" or not fields or arguments.get("group") is not None:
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
            row["task_id"],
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
            row.update(result_path=path, preview=preview)
    return reply() if spilled else shaped


def structured_counts(content: Mapping[str, object] | None) -> tuple[int | None, int | None]:
    if not isinstance(content, Mapping):
        return None, None
    if isinstance(tasks := content.get("tasks"), (list, tuple)):
        if isinstance(notices := content.get("notices"), (list, tuple)):
            tasks = (*tasks, *notices)
        spilled = sum(1 for row in tasks if isinstance(row, dict) and "result_path" in row)
        return len(tasks), spilled
    if "task_id" in content:
        return 1, int("result_path" in content)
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
                    and reply.structured_content.get("timed_out") is True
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

    async def dispatch_tool(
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
        ("delegate", tools.delegate, OPEN_WORLD),
        ("status", tools.status, READ_ONLY),
        ("cancel", tools.cancel, DESTRUCTIVE),
        ("close", tools.close, DESTRUCTIVE),
        ("send", tools.send, OPEN_WORLD),
        ("wait", tools.wait, READ_ONLY),
        ("answer", tools.answer, OPEN_WORLD),
        ("capabilities", tools.capabilities, READ_ONLY),
        ("ls", tools.ls, READ_ONLY),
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
