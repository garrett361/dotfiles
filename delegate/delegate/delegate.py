import asyncio
import math
import os
import select
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

from typing_extensions import TypedDict

from delegate.config import Config, Limits, Target, config_label
from delegate.harnesses.base import EffortDiscoveryError, Harnesses
from delegate.machine import lost, new_task
from delegate.model import TERMINAL, Owner, Task, Thread
from delegate.owner import SUPERVISE
from delegate.procs import stop
from delegate.prompts.keys import PromptKey
from delegate.prompts.render import override_issues, render, render_issue
from delegate.store import REQUEST, Store, proc_ref
from delegate.targets import (
    DelegateRequest,
    mapped_model,
    parent_modes,
    resolve_effort,
    resolve_modes,
    resolve_target,
    route_up,
    target_efforts,
    target_option_issues,
)
from delegate.tasks import (
    SEPARATOR,
    Services,
    append_schema,
    find_task,
    remove_group_scratch,
    root_owner,
    running_refusal,
    settle_lost,
    tree,
    tree_locks,
)
from delegate.types import InteractionMode, Refusal, RuntimeMode, TaskId, ThreadId
from delegate.usage import UsageTotals, load_prices, over_budget

READY_TIMEOUT_S = 15.0
TITLE_CHARS = 60


def start_supervisor(
    thread_id: ThreadId, *, environ: Mapping[str, str], timeout_s: float = READY_TIMEOUT_S
) -> bool:
    """Start `python -m delegate supervise ID` in a new session; True once it reports ready."""
    read_fd, write_fd = os.pipe()
    argv = [sys.executable, *SUPERVISE, thread_id, "--ready-fd", str(write_fd)]
    process = subprocess.Popen(
        argv,
        pass_fds=(write_fd,),
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=dict(environ),
    )
    os.close(write_fd)
    try:
        readable, _, _ = select.select([read_fd], [], [], timeout_s)
        ready = bool(readable) and bool(os.read(read_fd, 64))
    finally:
        os.close(read_fd)
    if not ready and process.poll() is None:
        process.kill()
        process.wait()
    if ready:
        threading.Thread(target=process.wait, daemon=True).start()
    return ready


def title_of(brief: str) -> str:
    return brief.strip().splitlines()[0][:TITLE_CHARS]


def depths(req: DelegateRequest, parent: Thread | None, limits: Limits) -> tuple[int, int]:
    """The new thread's depth and the deepest its tree may reach, from the records alone."""
    if parent is None:
        return 1, req.max_depth or limits.max_depth
    return parent.depth + 1, min(req.max_depth or parent.max_depth, parent.max_depth)


def first_prompt(
    req: DelegateRequest,
    target: Target,
    config: Config,
    *,
    harnesses: Harnesses | None = None,
) -> str:
    """The brief as the worker first reads it: skill, brief and fallback schema."""
    audience, prompts_dir = target.harness, config.prompts_dir
    text = req.brief
    if req.skills:
        first, *others = req.skills
        lead = render(
            PromptKey.SKILL_REFERENCE,
            audience_harness=audience,
            prompts_dir=prompts_dir,
            skill=first,
        )
        named = [
            render(
                PromptKey.SKILL_REFERENCE,
                audience_harness=None,
                prompts_dir=prompts_dir,
                skill=skill,
            )
            for skill in others
        ]
        text = SEPARATOR.join([lead, *named, text])
    return append_schema(
        text,
        req.output_schema,
        audience=audience,
        prompts_dir=prompts_dir,
        harnesses=harnesses,
    )


@dataclass(frozen=True, kw_only=True, slots=True)
class Prepared:
    target: Target
    parent: Thread | None
    limits: Limits
    modes: tuple[RuntimeMode, InteractionMode]
    depth: int
    max_depth: int


async def prepare(req: DelegateRequest, *, owner: Owner, services: Services) -> Prepared | Refusal:
    """Validate every option before allocating task or thread records."""
    config, store, harnesses = services.config, services.store, services.harnesses
    if req.target is not None and (req.harness is not None or req.model is not None):
        return Refusal(
            kind="bad_arguments",
            fields={"detail": f"{req.target}: --harness={req.harness}, --model={req.model}"},
        )
    routes, environ = services.routes, services.environ
    problems = override_issues(config.prompts_dir)
    if problems:
        problem = render_issue(problems[0], audience_harness=None, prompts_dir=None)
        return Refusal(
            kind="config_invalid",
            fields={"path": config_label(environ=environ), "problem": problem},
        )
    if not req.title.strip():
        return Refusal(kind="bad_arguments", fields={"detail": f"--title={req.title!r}"})
    if not req.cwd.is_dir():
        return Refusal(kind="bad_arguments", fields={"detail": str(req.cwd)})
    if req.max_depth is not None and req.max_depth <= 0:
        return Refusal(kind="bad_arguments", fields={"detail": str(req.max_depth)})
    if req.request_id is not None and not REQUEST.fullmatch(req.request_id):
        return Refusal(kind="bad_arguments", fields={"detail": req.request_id})
    if req.deadline_s is not None and (not math.isfinite(req.deadline_s) or req.deadline_s <= 0):
        return Refusal(kind="bad_arguments", fields={"detail": str(req.deadline_s)})
    if req.group is not None and (not req.group.strip() or len(req.group) > 128):
        return Refusal(kind="bad_arguments", fields={"detail": req.group})
    for task_id in req.after:
        found = find_task(store, task_id)
        if isinstance(found, Refusal):
            return found
    target = resolve_target(req, config, harnesses, routes, environ)
    if isinstance(target, Refusal):
        return target
    if not await route_up(routes.get(target.route)):
        return Refusal(kind="route_down", fields={"route": target.route})
    route_config = config.routes.get(target.route)
    if (
        route_config is not None
        and route_config.key_env is not None
        and not environ.get(route_config.key_env)
    ):
        return Refusal(kind="bad_arguments", fields={"detail": route_config.key_env})
    if route_config is not None and route_config.prices not in (None, "upstream"):
        price_path = Path(route_config.prices)
        try:
            await asyncio.to_thread(lambda: load_prices(price_path.expanduser()))
        except (OSError, ValueError):
            return Refusal(kind="bad_arguments", fields={"detail": f"routes.{target.route}.prices"})
    harness = harnesses[target.harness]
    option_issues = target_option_issues(target, harnesses)
    if option_issues:
        problem = render_issue(
            option_issues[0], audience_harness=None, prompts_dir=config.prompts_dir
        )
        return Refusal(
            kind="config_invalid",
            fields={"path": config_label(environ=environ), "problem": problem},
        )
    caps = harness.worker.capabilities(harness.version())
    parent = store.thread(owner.parent_thread) if owner.parent_thread else None
    limits = config.limits if parent is None else parent.limits
    modes = resolve_modes(req, target, parent_modes(owner, parent, harnesses), limits, caps)
    if isinstance(modes, Refusal):
        return modes
    wanted_effort = target.effort if req.effort is None else req.effort
    if wanted_effort is not None:
        try:
            accepted = await asyncio.to_thread(target_efforts, target, harnesses, routes)
        except EffortDiscoveryError as error:
            return Refusal(
                kind="effort_unchecked",
                fields={"target": target.name, "detail": error.detail},
            )
        effort = resolve_effort(wanted_effort, target, accepted)
        if isinstance(effort, Refusal):
            return effort
        target = replace(target, effort=effort)
    depth, max_depth = depths(req, parent, limits)
    if depth > max_depth:
        fields = {"depth": str(depth), "max_depth": str(max_depth)}
        return Refusal(kind="depth_limit", fields=fields)
    missing = [skill for skill in req.skills if skill not in harness.worker.visible_skills()]
    if missing:
        return Refusal(
            kind="skill_unavailable", fields={"skill": missing[0], "harness": harness.name}
        )
    return Prepared(
        target=target, parent=parent, limits=limits, modes=modes, depth=depth, max_depth=max_depth
    )


async def delegate(req: DelegateRequest, *, owner: Owner, services: Services) -> Task | Refusal:
    checked = await prepare(req, owner=owner, services=services)
    if isinstance(checked, Refusal):
        return checked
    limits, store = checked.limits, services.store
    root = root_owner(store, owner)
    with store.lock(root, admission=True), tree_locks(store, root, owner):
        thread_id, task_id = store.new_thread_id(), store.new_task_id()
        if req.request_id is not None:
            earlier = store.claim_request(owner, req.request_id, task_id)
            if earlier != task_id:
                discard(store, thread_id, task_id)
                return store.task(earlier)
        refusal = admit(store, root, limits, 1)
        if refusal is not None:
            discard(store, thread_id, task_id)
            return refusal
        task = create_prepared(req, checked, owner, services, thread_id, task_id)
    return await launch(task, services)


def admit(store: Store, root: Owner, limits: Limits, requested: int) -> Refusal | None:
    mine = [settle_lost(store, task) for task in tree(store, root)]
    running = sum(task.status not in TERMINAL for task in mine)
    spent = sum((task.usage for task in mine), UsageTotals())
    refusal = over_budget(spent, limits.max_cost_usd)
    if running + requested > limits.max_running:
        return running_refusal(running, requested, limits.max_running)
    return refusal


def create_prepared(
    req: DelegateRequest,
    checked: Prepared,
    owner: Owner,
    services: Services,
    thread_id: ThreadId,
    task_id: TaskId,
) -> Task:
    target, parent, limits = checked.target, checked.parent, checked.limits
    modes, depth, max_depth = checked.modes, checked.depth, checked.max_depth
    config, store, config_dir = services.config, services.store, services.config_dir
    now = time.time()
    thread = Thread(
        id=thread_id,
        target=target,
        cwd=req.cwd,
        owner=owner,
        runtime_mode=modes[0],
        interaction_mode=modes[1],
        depth=depth,
        max_depth=max_depth,
        created=now,
        usage_model=mapped_model(target, config),
        limits=limits,
        config_dir=config_dir if parent is None else parent.config_dir,
    )
    created = new_task(task_id=task_id, thread_id=thread_id, title=req.title, created=now)
    task = replace(created, supervisor=proc_ref(), after=req.after, timeout_s=req.deadline_s)
    prompt = first_prompt(req, target, config, harnesses=services.harnesses)
    store.create(thread, task, req.brief, prompt, req.output_schema)
    if req.group is not None:
        store.join_group(owner, req.group, task.id)
    return task


async def launch(task: Task, services: Services) -> Task:
    store, spawn = services.store, services.spawn
    try:
        started = await asyncio.to_thread(spawn, task.thread_id)
    except OSError:
        started = False
    if not started:
        stop(store.procs(task.thread_id))
        settled = replace(lost(store.task(task.id)), supervisor=None)
        store.save(settled)
        return settled
    return store.task(task.id)


class Launch(TypedDict):
    target: str
    task_id: TaskId
    depth: int
    max_depth: int


async def fanout(
    request: DelegateRequest, targets: Sequence[str], *, owner: Owner, services: Services
) -> tuple[str, tuple[Launch, ...]] | Refusal:
    group = request.group if request.group is not None else request.title
    requests = tuple(replace(request, target=target, group=group) for target in targets)
    tasks = await delegate_many(requests, owner=owner, services=services)
    if isinstance(tasks, Refusal):
        return tasks
    rows = []
    for target, task in zip(targets, tasks, strict=True):
        thread = services.store.thread(task.thread_id)
        rows.append(
            Launch(target=target, task_id=task.id, depth=thread.depth, max_depth=thread.max_depth)
        )
    return group, tuple(rows)


async def delegate_many(
    requests: Sequence[DelegateRequest], *, owner: Owner, services: Services
) -> tuple[Task, ...] | Refusal:
    prepared = []
    for request in requests:
        if request.request_id is not None:
            return Refusal(kind="bad_arguments", fields={"detail": "--request-id"})
        checked = await prepare(request, owner=owner, services=services)
        if isinstance(checked, Refusal):
            return checked
        prepared.append(checked)
    store = services.store
    root = root_owner(store, owner)
    with store.lock(root, admission=True), tree_locks(store, root, owner):
        if not prepared:
            for task in tree(store, root):
                settle_lost(store, task)
            return ()
        refusal = admit(store, root, prepared[0].limits, len(requests))
        if refusal is not None:
            return refusal
        tasks = tuple(
            create_prepared(
                request, checked, owner, services, store.new_thread_id(), store.new_task_id()
            )
            for request, checked in zip(requests, prepared, strict=True)
        )
    return tuple(await asyncio.gather(*(launch(task, services) for task in tasks)))


def discard(store: Store, thread_id: ThreadId, task_id: TaskId) -> None:
    shutil.rmtree(store.thread_dir(thread_id), ignore_errors=True)
    remove_group_scratch(store, task_id)
    shutil.rmtree(store.task_dir(task_id), ignore_errors=True)


def validate_output_schema(schema: object) -> str | None:
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import SchemaError

    try:
        Draft202012Validator.check_schema(cast("Mapping[str, object] | bool", schema))
    except SchemaError as error:
        return str(error).splitlines()[0]
    return None
