import asyncio
import contextlib
import hashlib
import json
import os
import shutil
import signal
import threading
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cache, partial
from pathlib import Path
from typing import Literal

from delegate.config import Config, Limits
from delegate.control import (
    CancelRequest,
    CloseRequest,
    NoteRequest,
    ReownRequest,
    ReplyRequest,
    Request,
    Response,
    SendRequest,
    Unreachable,
    build_id,
    call,
    replay_send,
    socket_path,
)
from delegate.harnesses.base import Harnesses
from delegate.machine import Sent, lost, replay_answer
from delegate.model import TERMINAL, Owner, Task, Thread
from delegate.modes import permission_bound, resolve_permissions, resolve_plan, runtime_rank
from delegate.owner import parent_modes
from delegate.procs import stop, wait_gone
from delegate.prompts.keys import PromptKey
from delegate.prompts.render import render
from delegate.routes.base import Route
from delegate.store import (
    REQUEST,
    Corrupt,
    NotFound,
    Store,
    hostname,
    is_running,
    owner_key,
    provably_dead,
    task_adapter,
)
from delegate.types import (
    Answer,
    Approval,
    ProcRef,
    Question,
    Refusal,
    RequestId,
    SendDelivery,
    TaskId,
    ThreadId,
)

CONNECT_TRIES = 50
RETRY_S = 0.1
RESUMES = 3
SEPARATOR = "\n\n"
TEARDOWN_TIMEOUT_S = 1.0
NOTE_TIMEOUT_S = 3.0
NOTE_GRACE_S = 0.25
Spawner = Callable[[ThreadId], bool]
Upgrader = Callable[[], Spawner | None]
Verdict = Literal["allow_once", "deny"]


@dataclass(frozen=True, kw_only=True, slots=True)
class Services:
    """What the operations reach besides their arguments, built by the composition root."""

    config: Config
    store: Store
    harnesses: Harnesses
    routes: Mapping[str, Route]
    spawn: Spawner
    environ: Mapping[str, str] = field(repr=False)
    config_dir: Path | None = None


def validate_send(delivery: SendDelivery, schema: Mapping[str, object] | None) -> Refusal | None:
    if delivery == "steer" and schema is not None:
        detail = render(PromptKey.STEER_SCHEMA, audience_harness=None, prompts_dir=None)
        return Refusal(kind="bad_arguments", fields={"detail": detail})
    return None


def root_owner(store: Store, owner: Owner) -> Owner:
    """The orchestrator at the top of owner's delegation tree, from the thread records."""
    seen: set[ThreadId] = set()
    while owner.parent_thread is not None and owner.parent_thread not in seen:
        seen.add(owner.parent_thread)
        owner = store.thread(owner.parent_thread).owner
    return owner


def tree(store: Store, root: Owner) -> list[Task]:
    """Every task whose thread descends from root."""
    tasks = store.tasks().tasks
    roots = {
        thread_id: root_owner(store, store.thread(thread_id).owner)
        for thread_id in {t.thread_id for t in tasks}
    }
    key = owner_key(root)
    return [task for task in tasks if owner_key(roots[task.thread_id]) == key]


@contextlib.contextmanager
def tree_locks(store: Store, root: Owner, owner: Owner) -> Generator[None, None, None]:
    """The root's lock, which serializes the tree's checks, then the owner's if it differs."""
    with contextlib.ExitStack() as stack:
        stack.enter_context(store.lock(root))
        if owner_key(owner) != owner_key(root):
            stack.enter_context(store.lock(owner))
        yield


def append_schema(
    text: str,
    output_schema: Mapping[str, object] | None,
    *,
    audience: str | None,
    prompts_dir: Path | None,
    harnesses: Harnesses | None = None,
) -> str:
    if output_schema is None:
        return text
    harness = harnesses.get(audience or "") if harnesses is not None else None
    if (
        harness is not None
        and harness.worker is not None
        and harness.worker.enforces_schema(output_schema)
    ):
        return text
    schema = render(
        PromptKey.OUTPUT_SCHEMA,
        audience_harness=audience,
        prompts_dir=prompts_dir,
        schema=json.dumps(output_schema, indent=2),
    )
    return text + SEPARATOR + schema


def running_refusal(running: int, requested: int, limit: int) -> Refusal:
    fields = {
        "running": str(running),
        "requested": str(requested),
        "limit": str(limit),
        "free": str(max(limit - running, 0)),
    }
    return Refusal(kind="running_limit", fields=fields)


def settle_lost(store: Store, task: Task) -> Task:
    """A task whose supervisor is provably dead here: stop its processes and mark it lost."""
    if task.status in TERMINAL or not provably_dead(task.supervisor):
        return task
    stop(store.procs(task.thread_id))
    if owner_key(store.thread(task.thread_id).owner) in store.held:
        return store.lose_if_dead(task.id, lost)
    return store.mark_lost(task.id, lost)


def find_task(store: Store, task_id: str) -> Task | Refusal:
    try:
        return store.task(TaskId(task_id))
    except NotFound:
        return Refusal(kind="unknown_task", fields={"task_id": task_id})


def status(store: Store, task_id: str) -> Task | Refusal:
    """The task as recorded, marked lost first if its supervisor provably died here."""
    task = find_task(store, task_id)
    return task if isinstance(task, Refusal) else settle_lost(store, task)


def delivered(task: Task) -> Task:
    """The task as a reader gets it: a result already pushed is a pointer, never sent twice."""
    return replace(task, result=None, result_json=None) if task.delivery == "pushed" else task


def supervisor_alive(store: Store, thread_id: ThreadId) -> bool:
    supervisor = store.latest(thread_id).supervisor
    return supervisor is not None and is_running(supervisor)


@cache
def own_build_id() -> str:
    """This process's build id, hashed once so polling loops never rehash the package."""
    return build_id()


def upgrade_spawn(services: Services | None, thread: Thread) -> Spawner | None:
    """The spawner that may replace a stale supervisor, when the harness can resume the thread."""
    if services is None:
        return None
    harness = services.harnesses.get(thread.target.harness)
    if harness is None or thread.native_id is None:
        return None
    caps = harness.worker.capabilities(harness.version())
    return services.spawn if caps.can_resume else None


def retirable(store: Store, records: list[Task], own: str) -> ProcRef | None:
    """The supervisor a settled thread should have replaced, or None when it should not."""
    if not records or not all(record.status in TERMINAL for record in records):
        return None
    latest = max(records, key=lambda record: record.created)
    supervisor = latest.supervisor
    if (
        latest.thread_phase == "ended"
        or supervisor is None
        or supervisor.host != hostname()
        or supervisor.pid == os.getpid()
        or store.build_of(latest.thread_id, supervisor) == own
    ):
        return None
    return supervisor


def upgrade_supervisor(store: Store, thread_id: ThreadId, spawn: Spawner, own: str) -> None:
    owner = store.thread(thread_id).owner
    if store.held.get(owner_key(owner)) == threading.get_ident():
        return
    with store.lock(owner):
        records = [record for record in store.tasks().tasks if record.thread_id == thread_id]
        supervisor = retirable(store, records, own)
        if supervisor is None:
            return
        retire_supervisor(store, thread_id, supervisor)
    spawn(thread_id)


def retire_supervisor(store: Store, thread_id: ThreadId, supervisor: ProcRef) -> None:
    """SIGTERM the supervisor once its pid and start key check out, then stop what outlives it."""
    stubborn: list[ProcRef] = []
    if supervisor.host == hostname() and supervisor.pid != os.getpid() and is_running(supervisor):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(supervisor.pid, signal.SIGTERM)
        stubborn = wait_gone([supervisor], TEARDOWN_TIMEOUT_S)
    recorded = [proc for proc in store.procs(thread_id) if proc.host == hostname()]
    stop((*stubborn, *recorded))


async def resolve_upgrade(upgrade: Upgrader | None) -> Spawner | None:
    """The spawner an upgrader resolves, off the loop because it may probe a harness binary."""
    return await asyncio.to_thread(upgrade) if upgrade is not None else None


async def ask(
    store: Store,
    task: Task,
    message: Request,
    *,
    resume: Spawner | None = None,
    timeout_s: float | None = None,
    upgrade: Upgrader | None = None,
) -> Response | Refusal | None:
    """One request to the task's supervisor; None when none runs and resume is not given."""
    records = [record for record in store.tasks().tasks if record.thread_id == task.thread_id]
    latest = max(records, key=lambda record: record.created) if records else None
    supervisor = latest.supervisor if latest is not None else None
    if supervisor is not None and supervisor.host != hostname():
        return Refusal(kind="remote_host", fields={"task_id": task.id, "host": supervisor.host})
    own = own_build_id()
    if isinstance(message, SendRequest) and message.delivery == "steer":
        try:
            return await call(socket_path(store.root, task.thread_id), message, timeout_s)
        except Unreachable:
            return Refusal(kind="no_running_turn", fields={"task_id": task.id})
    stale_one = retirable(store, records, own)
    if stale_one is not None and not isinstance(message, ReownRequest):
        spawn = await resolve_upgrade(upgrade)
        if spawn is not None:
            await asyncio.to_thread(upgrade_supervisor, store, task.thread_id, spawn, own)
        elif isinstance(message, SendRequest) and is_running(stale_one):
            return Refusal(
                kind="unresumable", fields={"thread_id": task.thread_id, "task_id": task.id}
            )
    path = socket_path(store.root, task.thread_id)
    resumes = 0
    for _ in range(CONNECT_TRIES):
        with contextlib.suppress(Unreachable):
            reply = await call(path, message, timeout_s)
            if resume is not None and ending(reply):
                await asyncio.sleep(RETRY_S)
                continue
            return reply
        if not supervisor_alive(store, task.thread_id):
            current = [
                record for record in store.tasks().tasks if record.thread_id == task.thread_id
            ]
            if retirable(store, current, own) is not None:
                spawn = await resolve_upgrade(upgrade)
                if spawn is not None:
                    await asyncio.to_thread(upgrade_supervisor, store, task.thread_id, spawn, own)
                    continue
            if resume is None or resumes >= RESUMES:
                return None
            resumes += 1
            await asyncio.to_thread(resume, task.thread_id)
            continue
        await asyncio.sleep(RETRY_S)
    return None


def ending(reply: Response) -> bool:
    """A supervisor answering from its last moments; a fresh one can resume the thread."""
    return reply.refusal is not None and reply.refusal.kind == "thread_ended"


def outcome(store: Store, task: Task, reply: Response | Refusal | None) -> Sent | Task | Refusal:
    """What a supervisor answered; with none, the thread has ended or its supervisor is lost."""
    if reply is None:
        current = settle_lost(store, store.task(task.id))
        if current.status in TERMINAL:
            return Refusal(kind="thread_ended", fields={"thread_id": task.thread_id})
        return Refusal(kind="supervisor_lost", fields={"task_id": task.id})
    if isinstance(reply, Refusal):
        return reply
    return reply.refusal or reply.sent or reply.task or task


async def adopt(
    store: Store, thread: Thread, owner: Owner | None, limits: Limits | None = None
) -> Thread | Refusal:
    if owner is None or owner_key(owner) == owner_key(thread.owner):
        return thread
    return await asyncio.to_thread(adopt_locked, store, thread, owner, limits or thread.limits)


def adopt_locked(
    store: Store, thread: Thread, owner: Owner, limits: Limits, harnesses: Harnesses | None = None
) -> Thread | Refusal:
    ancestor = owner
    seen: set[ThreadId] = {thread.id}
    while ancestor.parent_thread is not None:
        if ancestor.parent_thread in seen:
            return Refusal(kind="lineage_mismatch", fields={"thread_id": thread.id})
        seen.add(ancestor.parent_thread)
        ancestor = store.thread(ancestor.parent_thread).owner
    root = ancestor
    while True:
        old_lock = (
            contextlib.nullcontext()
            if owner_key(thread.owner) in (owner_key(root), owner_key(owner))
            else store.lock(thread.owner)
        )
        with tree_locks(store, root, owner), old_lock:
            current = store.thread(thread.id)
            if owner_key(current.owner) != owner_key(thread.owner):
                thread = current
                continue
            if owner_key(current.owner) == owner_key(owner):
                return current
            if not provably_dead(current.owner.proc):
                return Refusal(kind="owner_alive", fields={"thread_id": thread.id})
            parent = store.thread(owner.parent_thread) if owner.parent_thread else None
            inherited = parent.limits if parent is not None else limits
            depth = parent.depth + 1 if parent is not None else 1
            max_depth = parent.max_depth if parent is not None else inherited.max_depth
            if depth > max_depth:
                return Refusal(
                    kind="depth_limit", fields={"depth": str(depth), "max_depth": str(max_depth)}
                )
            running = sum(task.status not in TERMINAL for task in tree(store, root))
            if running >= inherited.max_running:
                return running_refusal(running, 1, inherited.max_running)
            runtime, interaction = parent_modes(owner, parent, harnesses or {})
            ceiling, bound = permission_bound(
                runtime,
                inherited.unknown_parent_permissions,
                inherited.max_permissions,
                None,
            )
            mode = min(current.runtime_mode, ceiling, key=runtime_rank)
            plan = current.interaction_mode == "plan" or interaction == "plan"
            if harnesses is not None:
                harness = harnesses[current.target.harness]
                caps = harness.worker.capabilities(harness.version())
                permissions = resolve_permissions(mode, ceiling, bound, caps.modes)
                if isinstance(permissions, Refusal):
                    return permissions
                supported = resolve_plan(plan, False, caps.can_plan, current.target.name)
                if isinstance(supported, Refusal):
                    return supported
            adopted = replace(
                current,
                owner=owner,
                depth=depth,
                max_depth=max_depth,
                limits=inherited,
                runtime_mode=mode,
                interaction_mode="plan" if plan else "default",
                config_dir=parent.config_dir if parent is not None else current.config_dir,
            )
            latest = store.latest(thread.id)
            supervisor = latest.supervisor
            if supervisor and is_running(supervisor):
                if (
                    mode != current.runtime_mode
                    or adopted.interaction_mode != current.interaction_mode
                ):
                    retire_supervisor(store, thread.id, supervisor)
                else:
                    result = asyncio.run(ask(store, latest, ReownRequest(thread=adopted)))
                    if isinstance(result, Response) and result.refusal is None:
                        return store.thread(thread.id)
                    asyncio.run(end_thread(store, thread.id))
            store.save(adopted)
            return adopted


async def note(
    store: Store, thread: Thread, text: str, *, environ: Mapping[str, str]
) -> Task | Refusal:
    """Record a worker's progress note on its thread's active task, best effort."""
    path = socket_path(store.root, thread.id, environ)
    expires_at = time.monotonic() + NOTE_TIMEOUT_S
    try:
        async with asyncio.timeout_at(expires_at + NOTE_GRACE_S):
            reply = await call(path, NoteRequest(text=text, expires_at=expires_at))
    except (Unreachable, TimeoutError):
        return Refusal(kind="note_unrecorded", fields={})
    if reply.refusal is not None:
        return reply.refusal
    if reply.task is None:
        return Refusal(kind="note_unrecorded", fields={})
    return reply.task


async def send(
    task_id: str,
    text: str,
    delivery: SendDelivery,
    *,
    owner: Owner | None,
    services: Services,
    output_schema: Mapping[str, object] | None = None,
    adopt: bool = False,
    request_id: RequestId | None = None,
) -> Sent | Task | Refusal:
    """Message a task's thread; resume if it can."""
    if refusal := validate_send(delivery, output_schema):
        return refusal
    store, config = services.store, services.config
    task = find_task(store, task_id)
    if isinstance(task, Refusal):
        return task
    thread = store.thread(task.thread_id)
    receipt = None
    if request_id is not None:
        if not REQUEST.fullmatch(request_id):
            return Refusal(kind="bad_arguments", fields={"detail": request_id})
        payload = json.dumps((task.id, delivery, text, output_schema), sort_keys=True)
        receipt = (request_id, hashlib.sha256(payload.encode()).hexdigest())
        if prior := replay_send(store, thread.id, receipt):
            return prior
    if store.latest(thread.id).thread_phase == "ended":
        return Refusal(kind="thread_ended", fields={"thread_id": thread.id})
    adopting = owner is not None and owner_key(owner) != owner_key(thread.owner)
    if delivery == "steer" and (task.status in TERMINAL or adopting):
        return Refusal(kind="no_running_turn", fields={"task_id": task.id})
    if adopting and not adopt:
        if not provably_dead(thread.owner.proc):
            return Refusal(kind="owner_alive", fields={"thread_id": thread.id})
        return Refusal(kind="adopt_required", fields={"task_id": task.id})
    upgrade = upgrade_spawn(services, thread) if delivery == "queue" else None
    if adopting and owner is not None:
        if upgrade is None:
            return Refusal(kind="thread_ended", fields={"thread_id": thread.id})
        return await asyncio.to_thread(
            adopt_and_send, task, thread, text, owner, services, output_schema, request_id
        )
    task = settle_lost(store, task)
    text = append_schema(
        text,
        output_schema,
        audience=thread.target.harness,
        prompts_dir=config.prompts_dir,
        harnesses=services.harnesses,
    )
    reply = await ask(
        store,
        task,
        SendRequest(
            task_id=task.id, text=text, delivery=delivery, schema=output_schema, receipt=receipt
        ),
        resume=upgrade,
        upgrade=lambda: upgrade,
    )
    return outcome(store, task, reply)


def adopt_and_send(
    task: Task,
    thread: Thread,
    text: str,
    owner: Owner,
    services: Services,
    output_schema: Mapping[str, object] | None = None,
    request_id: RequestId | None = None,
) -> Sent | Task | Refusal:
    store = services.store
    root = root_owner(store, owner)
    with store.lock(root, admission=True):
        adopted = adopt_locked(store, thread, owner, services.config.limits, services.harnesses)
        if isinstance(adopted, Refusal):
            return adopted
        return asyncio.run(
            send(
                task.id,
                text,
                "queue",
                owner=owner,
                services=services,
                output_schema=output_schema,
                request_id=request_id,
            )
        )


def pick_request(task: Task, named: str | None) -> Question | Approval | Refusal:
    """The open request named, or the only one; several need a name, none is refused."""
    if not task.pending:
        return Refusal(kind="no_request", fields={"task_id": task.id})
    if named is None and len(task.pending) > 1:
        ids = ", ".join(request.request_id for request in task.pending)
        return Refusal(kind="request_required", fields={"task_id": task.id, "request_ids": ids})
    found = next((r for r in task.pending if named is None or r.request_id == named), None)
    if found is None:
        fields = {"task_id": task.id, "request_id": named or ""}
        return Refusal(kind="request_unknown", fields=fields)
    return found


def answered(reply: Sent | Task, after: str) -> tuple[dict[str, object], str]:
    envelope: dict[str, object]
    if isinstance(reply, Sent):
        envelope = {
            "ok": True,
            "delivery": reply.delivery,
            "outcome": reply.outcome,
            "task_id": reply.task_id,
            "next": after,
        }
        text = f"{reply.outcome} {reply.task_id}"
    else:
        envelope = {
            "ok": True,
            "task": task_adapter().dump_python(reply, mode="json"),
            "next": after,
        }
        text = f"{reply.id} {reply.status}"
    return envelope, text + (f"\nnext: {after}" if after else "")


async def answer(
    store: Store,
    task_id: str,
    request_id: str | None,
    text: str | None,
    choice: str | None,
    *,
    services: Services | None = None,
) -> Sent | Task | Refusal:
    """Answer a worker's question; a choice must be one the question offers."""
    task = find_task(store, task_id)
    if isinstance(task, Refusal):
        return task
    if request_id is not None:
        reply = Answer(request_id=RequestId(request_id), text=text, choice=choice)
        if prior := replay_answer(task, reply):
            return prior
    request = pick_request(task, request_id)
    if isinstance(request, Refusal):
        return request
    if isinstance(request, Approval):
        return Refusal(
            kind="cannot_approve", fields={"task_id": task.id, "request_id": request.request_id}
        )
    if isinstance(request, Question) and choice is not None:
        choice = next(
            (option for option in request.choices if option.casefold() == choice.casefold()), choice
        )
    if isinstance(request, Question) and choice is not None and choice not in request.choices:
        fields = {
            "task_id": task.id,
            "request_id": request.request_id,
            "choice": choice,
            "choices": ", ".join(request.choices),
        }
        return Refusal(kind="invalid_choice", fields=fields)
    message = ReplyRequest(task_id=task.id, request_id=request.request_id, text=text, choice=choice)
    upgrade = partial(upgrade_spawn, services, store.thread(task.thread_id))
    return outcome(store, task, await ask(store, task, message, upgrade=upgrade))


async def decide(
    store: Store,
    task_id: str,
    request_id: str | None,
    verdict: Verdict,
    *,
    services: Services | None = None,
) -> Sent | Task | Refusal:
    """The user's decision on a permission request; the supervisor checks it came from them."""
    task = find_task(store, task_id)
    if isinstance(task, Refusal):
        return task
    request = pick_request(task, request_id)
    if isinstance(request, Refusal):
        return request
    if isinstance(request, Question):
        return Refusal(
            kind="request_unknown", fields={"task_id": task.id, "request_id": request.request_id}
        )
    message = ReplyRequest(task_id=task.id, request_id=request.request_id, verdict=verdict)
    upgrade = partial(upgrade_spawn, services, store.thread(task.thread_id))
    return outcome(store, task, await ask(store, task, message, upgrade=upgrade))


async def act_on_tasks(
    services: Services, task_ids: Sequence[str], *, close: bool
) -> list[Task] | Refusal:
    operation = close_thread if close else cancel
    replies = await asyncio.gather(
        *(operation(services.store, task_id, services=services) for task_id in task_ids)
    )
    tasks = []
    for reply in replies:
        if isinstance(reply, Refusal):
            return reply
        tasks.append(reply if isinstance(reply, Task) else services.store.task(reply.task_id))
    return tasks


async def cancel(
    store: Store,
    task_id: str,
    *,
    services: Services | None = None,
) -> Sent | Task | Refusal:
    """Cancel only the named task, preserving any settled result."""
    task = status(store, task_id)
    if isinstance(task, Refusal):
        return task
    if task.status in TERMINAL:
        return task
    upgrade = partial(upgrade_spawn, services, store.thread(task.thread_id))
    reply = await ask(
        store,
        task,
        CancelRequest(task_id=task.id),
        upgrade=upgrade,
    )
    if isinstance(reply, Response) and reply.refusal and reply.refusal.kind == "task_settled":
        return status(store, task_id)
    if reply is None:
        current = status(store, task_id)
        if isinstance(current, Refusal) or current.status in TERMINAL:
            return current
    return outcome(store, task, reply)


async def close_thread(
    store: Store, task_id: str, *, services: Services | None = None
) -> Task | Refusal:
    task = status(store, task_id)
    if isinstance(task, Refusal):
        return task
    if store.latest(task.thread_id).thread_phase == "ended":
        return task
    upgrade = partial(upgrade_spawn, services, store.thread(task.thread_id))
    reply = await ask(store, task, CloseRequest(), upgrade=upgrade)
    if isinstance(reply, Refusal):
        return reply
    if reply is not None and reply.refusal is not None:
        return reply.refusal
    if reply is None:
        await asyncio.to_thread(close_dead, store, task.thread_id)
    await end_thread(store, task.thread_id)
    return store.task(task.id)


def close_dead(store: Store, thread_id: ThreadId) -> None:
    with store.lock(store.thread(thread_id).owner):
        latest = store.latest(thread_id)
        if not supervisor_alive(store, thread_id):
            store.save(replace(lost(latest), thread_phase="ended"))


async def end_thread(
    store: Store, thread_id: ThreadId, environ: Mapping[str, str] | None = None
) -> None:
    """Cancel the thread and wait briefly for cleanup before stopping surviving processes."""
    supervisor = None
    with contextlib.suppress(NotFound, Corrupt):
        supervisor = store.latest(thread_id).supervisor
    if supervisor is not None and (supervisor.pid == os.getpid() or supervisor.host != hostname()):
        supervisor = None
    procs = [
        proc
        for proc in store.procs(thread_id)
        if proc.pid != os.getpid() and proc.host == hostname()
    ]
    if supervisor is not None:
        procs.append(supervisor)
        if is_running(supervisor):
            path = socket_path(store.root, thread_id, environ)
            with contextlib.suppress(Unreachable, TimeoutError):
                await call(path, CloseRequest(), TEARDOWN_TIMEOUT_S)
                await asyncio.to_thread(wait_gone, procs, TEARDOWN_TIMEOUT_S)
    await asyncio.to_thread(stop, procs)


async def teardown(
    store: Store, owner: Owner, environ: Mapping[str, str] | None = None
) -> list[ThreadId]:
    """Cancel every readable thread owner started; nested threads follow their owners."""
    key = owner_key(owner)
    threads = sorted({task.thread_id for task in store.tasks().tasks})
    mine = []
    for thread_id in threads:
        with contextlib.suppress(NotFound, Corrupt):
            if owner_key(store.thread(thread_id).owner) == key:
                mine.append(thread_id)
    async with asyncio.TaskGroup() as group:
        for thread_id in mine:
            group.create_task(end_thread(store, thread_id, environ))
    return mine


def is_outstanding(task: Task) -> bool:
    return task.status not in TERMINAL or task.delivery == "pending"


def remove_group_scratch(store: Store, task_id: TaskId) -> None:
    path = store.scratch(task_id)
    if path.is_relative_to((store.root / "groups").resolve()) and path.name == task_id:
        shutil.rmtree(path, ignore_errors=True)
