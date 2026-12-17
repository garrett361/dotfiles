"""delegate(), wait() and the other operations the commands and MCP tools call."""

import asyncio
import contextlib
import difflib
import fcntl
import hashlib
import json
import math
import os
import select
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from functools import cache, partial
from pathlib import Path
from typing import Literal, cast

from typing_extensions import TypedDict

from delegate.config import (
    NATIVE_ROUTE,
    Config,
    ConfigIssue,
    Limits,
    RouteConfig,
    Target,
    config_dir,
    config_label,
)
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
    WaitRequest,
    build_id,
    call,
    replay_send,
    socket_path,
)
from delegate.harnesses.base import (
    EffortDiscoveryError,
    Harnesses,
    ModelInfo,
    OrchestratorCapabilities,
    WorkerCapabilities,
    WorkerRole,
)
from delegate.machine import Sent, lost, new_task, replay_answer, unseen
from delegate.model import TERMINAL, Owner, Task, Thread, WatchItem
from delegate.modes import (
    permission_bound,
    resolve_permissions,
    resolve_plan,
    runtime_rank,
)
from delegate.owner import SUPERVISE, info
from delegate.procs import stop, wait_gone
from delegate.prompts.keys import PromptKey
from delegate.prompts.render import (
    override_issues,
    render,
    render_error,
    render_issue,
)
from delegate.routes.base import Route, RouteDown, RouteEnv
from delegate.stats import OutputSummary
from delegate.store import (
    REQUEST,
    Corrupt,
    NotFound,
    Store,
    hostname,
    is_running,
    owner_key,
    proc_ref,
    provably_dead,
    task_adapter,
    write_atomic,
)
from delegate.types import (
    Answer,
    Approval,
    BadArguments,
    BoundBy,
    Effort,
    InteractionMode,
    NestedNotice,
    Permissions,
    ProcRef,
    Question,
    Refusal,
    RequestId,
    RuntimeMode,
    SendDelivery,
    SteeringAvailability,
    TaskId,
    ThreadId,
    task_duration,
)
from delegate.usage import UsageTotals, load_prices, over_budget

READY_TIMEOUT_S = 15.0
CONNECT_TRIES = 50
RETRY_S = 0.1
RESUMES = 3
SHELL_MARGIN_S = 10
CANDIDATES = 5
SEPARATOR = "\n\n"
TEARDOWN_TIMEOUT_S = 1.0
TITLE_CHARS = 60
PANE_TIMEOUT_S = 5.0
NOTE_TIMEOUT_S = 3.0
NOTE_GRACE_S = 0.25
TREE_POLL_S = 1.0
RECEIPTS_FILE = "tree-receipts.json"

Spawner = Callable[[ThreadId], bool]
Upgrader = Callable[[], Spawner | None]
Verdict = Literal["allow_once", "deny"]


@dataclass(frozen=True, kw_only=True, slots=True)
class DelegateRequest:
    brief: str
    title: str
    cwd: Path
    target: str | None = None
    harness: str | None = None
    model: str | None = None
    permissions: Permissions | None = None
    plan: bool = False
    deadline_s: float | None = None
    effort: Effort | None = None
    max_depth: int | None = None
    skills: tuple[str, ...] = ()
    output_schema: Mapping[str, object] | None = None
    request_id: RequestId | None = None
    group: str | None = None
    after: tuple[TaskId, ...] = ()


@dataclass(frozen=True, kw_only=True, slots=True)
class TargetPolicy:
    ceiling: Permissions
    bound_by: BoundBy
    supported: tuple[Permissions, ...]
    effective: Permissions | None
    plan: bool
    can_plan: bool
    can_steer: SteeringAvailability
    can_resume: bool
    refusal: Refusal | None


@dataclass(frozen=True, kw_only=True, slots=True)
class WaitResult:
    tasks: tuple[Task, ...]
    timed_out: bool
    notices: tuple[NestedNotice, ...] | None = None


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


def config_issues(config: Config, harnesses: Harnesses) -> tuple[ConfigIssue, ...]:
    return (
        *(
            ConfigIssue(kind="unavailable", where=entry, detail=variable)
            for entry, variable in config.unavailable.items()
        ),
        *(
            ConfigIssue(kind="unknown_harness", where=f"targets.{name}", detail=target.harness)
            for name, target in config.targets.items()
            if target.harness not in harnesses
        ),
        *(
            issue
            for target in config.targets.values()
            for issue in target_option_issues(target, harnesses)
        ),
    )


def target_option_issues(target: Target, harnesses: Harnesses) -> tuple[ConfigIssue, ...]:
    harness = harnesses.get(target.harness)
    if harness is None:
        return ()
    return tuple(
        ConfigIssue(
            kind="invalid_value", where=f"targets.{target.name}.options.{name}", detail=name
        )
        for name in target.options
        if not harness.worker.accepts_option(name)
    )


def available_targets(config: Config, harnesses: Harnesses) -> tuple[Target, ...]:
    return tuple(target for target in config.targets.values() if target.harness in harnesses)


def target_route_env(target: Target, routes: Mapping[str, Route]) -> RouteEnv:
    route = routes.get(target.route)
    if route is None:
        return RouteEnv()
    try:
        return route.env(target)
    except RouteDown:
        return RouteEnv()


def target_efforts(
    target: Target, harnesses: Harnesses, routes: Mapping[str, Route]
) -> tuple[Effort, ...] | None:
    """Accepted effort values for target from its worker role, or None when not advertised."""
    harness = harnesses.get(target.harness)
    if harness is None:
        return None
    return harness.worker.effort_values(target, target_route_env(target, routes))


def resolve_effort(
    wanted: Effort, target: Target, accepted: tuple[Effort, ...] | None
) -> Effort | Refusal:
    """Pass through the effective effort unchanged, refusing if not in advertised values."""
    if accepted is None:
        return wanted
    for choice in accepted:
        if type(choice) is type(wanted) and choice == wanted:
            return choice
    for choice in accepted:
        if {type(choice), type(wanted)} == {str, int} and str(choice) == str(wanted):
            return choice
    listed = ", ".join(str(value) for value in accepted) or "none"
    return Refusal(
        kind="effort_unsupported",
        fields={"effort": str(wanted), "target": target.name, "accepted": listed},
    )


def discover_target_efforts(
    target: Target, harnesses: Harnesses, routes: Mapping[str, Route], *, check_default: bool
) -> tuple[tuple[Effort, ...] | None, ConfigIssue | None]:
    try:
        accepted = target_efforts(target, harnesses, routes)
    except EffortDiscoveryError as error:
        accepted, detail = None, error.detail
    else:
        if not check_default or target.effort is None:
            return accepted, None
        checked = resolve_effort(target.effort, target, accepted)
        if not isinstance(checked, Refusal):
            return accepted, None
        detail = f"{target.effort} not in {checked.fields['accepted']}"
    return accepted, ConfigIssue(
        kind="invalid_value", where=f"targets.{target.name}.effort", detail=detail
    )


def target_effort_issues(
    config: Config, harnesses: Harnesses, routes: Mapping[str, Route]
) -> tuple[ConfigIssue, ...]:
    found = []
    for target in available_targets(config, harnesses):
        if target.effort is not None:
            _, issue = discover_target_efforts(target, harnesses, routes, check_default=True)
            if issue is not None:
                found.append(issue)
    return tuple(found)


def match_model(model: str, known: Sequence[str], harness: str) -> str | Refusal:
    """The id that is model, or the one id containing it; refusing rather than guessing."""
    if not known or model in known:
        return model
    containing = [found for found in known if model.lower() in found.lower()]
    if len(containing) == 1:
        return containing[0]
    fields = {"model": model, "harness": harness}
    if containing:
        return Refusal(
            kind="model_ambiguous", fields={**fields, "candidates": ", ".join(containing)}
        )
    close = difflib.get_close_matches(model, known, n=CANDIDATES, cutoff=0.0)
    return Refusal(kind="model_unknown", fields={**fields, "candidates": ", ".join(close)})


def unavailable(config: Config, entry: str, environ: Mapping[str, str]) -> Refusal | None:
    """config_invalid when entry uses an environment variable that is not set here."""
    variable = config.unavailable.get(entry)
    if variable is None:
        return None
    issue = ConfigIssue(kind="unavailable", where=entry, detail=variable)
    problem = render_issue(issue, audience_harness=None, prompts_dir=config.prompts_dir)
    fields = {"path": config_label(environ=environ), "problem": problem}
    return Refusal(kind="config_invalid", fields=fields)


def resolve_target(
    req: DelegateRequest,
    config: Config,
    harnesses: Harnesses,
    routes: Mapping[str, Route],
    environ: Mapping[str, str],
) -> Target | Refusal:
    """The configured target, or an ad hoc one from --harness and --model with its defaults."""
    if (req.target is None) == (req.harness is None) or (
        req.model is not None and req.harness is None
    ):
        detail = render(PromptKey.TARGET_REQUIRED, audience_harness=None, prompts_dir=None)
        return Refusal(kind="bad_arguments", fields={"detail": detail})
    entry = f"targets.{req.target}" if req.target is not None else f"harnesses.{req.harness}"
    missing = unavailable(config, entry, environ)
    if missing is not None:
        return missing
    if req.target is not None:
        target = config.targets.get(req.target)
        if target is None:
            return Refusal(
                kind="unknown_target",
                fields={"target": req.target, "targets": ", ".join(config.targets)},
            )
        if target.harness not in harnesses:
            issue = ConfigIssue(kind="unknown_harness", where=entry, detail=target.harness)
            problem = render_issue(issue, audience_harness=None, prompts_dir=config.prompts_dir)
            fields = {"path": config_label(environ=environ), "problem": problem}
            return Refusal(kind="config_invalid", fields=fields)
        return target
    name = req.harness or ""
    defaults = config.harnesses.get(name)
    model = req.model or (defaults.model if defaults else None)
    if name not in harnesses or model is None:
        return Refusal(
            kind="unknown_target", fields={"target": name, "targets": ", ".join(harnesses)}
        )
    route_name = defaults.route if defaults else NATIVE_ROUTE
    options = defaults.options if defaults else {}
    target = Target(name=name, harness=name, route=route_name, model=model, options=options)
    route = routes.get(route_name)
    if route is None:
        return Refusal(kind="route_down", fields={"route": route_name})
    known = [found.id for found in harnesses[name].worker.list_models(route.env(target))]
    resolved = match_model(model, known, name)
    if isinstance(resolved, Refusal):
        return resolved
    return Target(name=name, harness=name, route=route_name, model=resolved, options=options)


def parent_modes(
    owner: Owner, parent: Thread | None, harnesses: Harnesses
) -> tuple[RuntimeMode | None, InteractionMode]:
    """The orchestrator's live modes, or the parent thread's inside a worker."""
    if parent is not None:
        return parent.runtime_mode, parent.interaction_mode
    harness = harnesses.get(owner.harness or "")
    if harness is None:
        return None, "default"
    import psutil

    try:
        proc = info(psutil.Process(owner.proc.pid))
    except psutil.Error:
        proc = None
    if proc is None:
        return None, "default"
    runtime, interaction = harness.orchestrator.modes(proc, owner.session)
    return runtime, interaction or "default"


def validate_send(delivery: SendDelivery, schema: Mapping[str, object] | None) -> Refusal | None:
    if delivery == "steer" and schema is not None:
        detail = render(PromptKey.STEER_SCHEMA, audience_harness=None, prompts_dir=None)
        return Refusal(kind="bad_arguments", fields={"detail": detail})
    return None


def wait_seconds(timeout: str = "30s") -> float | Refusal:
    try:
        seconds = task_duration(timeout)
    except BadArguments:
        seconds = 0
    if not 0 < seconds <= 45:
        detail = render(PromptKey.WAIT_RANGE, audience_harness=None, prompts_dir=None)
        return Refusal(kind="bad_arguments", fields={"detail": detail})
    return seconds


def target_policy(
    request: DelegateRequest,
    target: Target,
    parent: tuple[Permissions | None, bool],
    limits: Limits,
    caps: WorkerCapabilities,
) -> TargetPolicy:
    ceiling, bound_by = permission_bound(
        parent[0], limits.unknown_parent_permissions, limits.max_permissions, target.permissions
    )
    effective = resolve_permissions(request.permissions, ceiling, bound_by, caps.modes)
    plan = resolve_plan(request.plan, parent[1], caps.can_plan, target.name)
    refusal = (
        effective
        if isinstance(effective, Refusal)
        else (plan if isinstance(plan, Refusal) else None)
    )
    return TargetPolicy(
        ceiling=ceiling,
        bound_by=bound_by,
        supported=caps.modes,
        effective=None if isinstance(effective, Refusal) else effective,
        plan=request.plan or parent[1],
        can_plan=caps.can_plan,
        can_steer=caps.can_steer,
        can_resume=caps.can_resume,
        refusal=refusal,
    )


def target_policies(
    config: Config,
    harnesses: Harnesses,
    parent: tuple[Permissions | None, InteractionMode],
    limits: Limits,
    name: str | None = None,
) -> list[tuple[Target, TargetPolicy]]:
    request = DelegateRequest(brief="", title="", cwd=Path("."))
    live = (parent[0], parent[1] == "plan")
    targets = []
    for target in available_targets(config, harnesses):
        if name is None or target.name == name:
            harness = harnesses[target.harness]
            caps = harness.worker.capabilities(harness.version())
            targets.append((target, target_policy(request, target, live, limits, caps)))
    return targets


def resolve_modes(
    req: DelegateRequest,
    target: Target,
    parent: tuple[RuntimeMode | None, InteractionMode],
    limits: Limits,
    caps: WorkerCapabilities,
) -> tuple[RuntimeMode, InteractionMode] | Refusal:
    """Resolve effective permissions and plan mode through target_policy."""
    policy = target_policy(req, target, (parent[0], parent[1] == "plan"), limits, caps)
    if policy.refusal is not None:
        return policy.refusal
    assert policy.effective is not None
    return policy.effective, "plan" if policy.plan else "default"


def depths(req: DelegateRequest, parent: Thread | None, limits: Limits) -> tuple[int, int]:
    """The new thread's depth and the deepest its tree may reach, from the records alone."""
    if parent is None:
        return 1, req.max_depth or limits.max_depth
    return parent.depth + 1, min(req.max_depth or parent.max_depth, parent.max_depth)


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


def running_refusal(running: int, requested: int, limit: int) -> Refusal:
    fields = {
        "running": str(running),
        "requested": str(requested),
        "limit": str(limit),
        "free": str(max(limit - running, 0)),
    }
    return Refusal(kind="running_limit", fields=fields)


def mapped_model(target: Target, config: Config) -> str:
    route = config.routes.get(target.route)
    return route.models.get(target.model, target.model) if route is not None else target.model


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


async def route_up(route: Route | None) -> bool:
    """Whether the target's route can serve a worker now: its translator, if any, answers."""
    if route is None:
        return False
    try:
        await route.health()
    except RouteDown:
        return False
    return True


def discard(store: Store, thread_id: ThreadId, task_id: TaskId) -> None:
    shutil.rmtree(store.thread_dir(thread_id), ignore_errors=True)
    remove_group_scratch(store, task_id)
    shutil.rmtree(store.task_dir(task_id), ignore_errors=True)


def orchestrator_caps(owner: Owner | None, harnesses: Harnesses) -> OrchestratorCapabilities | None:
    if owner is None or owner.parent_thread is not None:
        return None
    harness = harnesses.get(owner.harness or "")
    return None if harness is None else harness.orchestrator.capabilities(harness.version())


def wait_command(
    task_ids: Sequence[str], caps: OrchestratorCapabilities | None, config: Config
) -> str:
    """How this orchestrator should wait: in the background, or under its shell's time limit."""
    ids = " ".join(task_ids)
    if caps is None or caps.runs_background_commands or caps.shell_timeout_s is None:
        command = render(
            PromptKey.NEXT_WAIT, audience_harness=None, prompts_dir=config.prompts_dir, task_ids=ids
        )
    else:
        command = render(
            PromptKey.NEXT_WAIT_TIMEOUT,
            audience_harness=None,
            prompts_dir=config.prompts_dir,
            task_ids=ids,
            timeout_s=str(max(caps.shell_timeout_s - SHELL_MARGIN_S, 1)),
        )
    return " ".join(command.split())


def advice(
    owner: Owner | None,
    harnesses: Harnesses,
    task_ids: Sequence[str],
    config: Config,
    *,
    template: PromptKey = PromptKey.WAIT_ADVICE,
    command: str | None = None,
) -> str:
    """T3's line after a delegation: completion wakes you, or how to wait for it."""
    caps = orchestrator_caps(owner, harnesses)
    pushed = caps is not None and caps.can_receive_push
    key = PromptKey.WAKE_ADVICE if pushed else template
    fields = (
        {"task_ids": ", ".join(task_ids)}
        if key == PromptKey.TOOL_WAIT_ADVICE
        else {"wait_command": command if command is not None else wait_command((), caps, config)}
    )
    return render(
        key,
        audience_harness=owner.harness if owner else None,
        prompts_dir=config.prompts_dir,
        **fields,
    )


def doctor_next(config: Config, target: str, audience: str | None = None) -> str:
    return render(
        PromptKey.NEXT_DOCTOR_TARGET,
        audience_harness=audience,
        prompts_dir=config.prompts_dir,
        target=target if target in config.targets else "",
    ).rstrip()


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


@dataclass(frozen=True, kw_only=True, slots=True)
class Activity:
    kind: str
    text: str
    age_s: float


ACTIVITY_KINDS = {
    "TurnStarted": "started",
    "Message": "message",
    "ToolCall": "tool",
    "UsageUpdated": "usage",
    "Question": "question",
    "Approval": "approval",
}
MESSAGE_OR_TOOL_KINDS = {"Message": "message", "ToolCall": "tool"}


def event_activity(events: Sequence[Mapping], kinds: Mapping[str, str]) -> Activity | None:
    for event in reversed(events):
        kind = kinds.get(event["type"])
        if kind is not None:
            text = (
                f"{event['name']}: {event['summary']}"
                if event["type"] == "ToolCall"
                else event.get("text", event.get("action", kind))
            )
            return Activity(kind=kind, text=text[:240], age_s=max(0, time.time() - event["at"]))
    return None


def last_activity(events: Sequence[Mapping]) -> Activity | None:
    return event_activity(events, ACTIVITY_KINDS)


def last_message_or_tool(events: Sequence[Mapping]) -> Activity | None:
    return event_activity(events, MESSAGE_OR_TOOL_KINDS)


def activity(events: Sequence[Mapping], task: Task) -> Activity | None:
    if task.status in TERMINAL:
        return None
    return last_activity(events)


def empty_result(store: Store, task: Task) -> bool:
    """Whether a settled task kept no final message, read from its record."""
    return task.status in TERMINAL and store.task(task.id).result is None


def messages(events: Sequence[Mapping], selection: str) -> tuple[str, ...] | Refusal:
    texts = tuple(event["text"] for event in events if event["type"] == "Message")
    try:
        if ":" not in selection:
            index = int(selection)
            return (texts[index],) if -len(texts) <= index < len(texts) else ()
        parts = selection.split(":")
        if len(parts) > 3:
            raise ValueError(selection)
        return texts[slice(*(int(part) if part else None for part in parts))]
    except ValueError:
        return Refusal(kind="bad_arguments", fields={"detail": selection})


def watch_item(record: Mapping) -> WatchItem | None:
    """One recorded event as the live view shows it, or None for an event it skips."""
    at = record.get("at")
    if not isinstance(at, (int, float)) or isinstance(at, bool):
        return None
    kind = record.get("type")
    if kind == "TurnStarted":
        return WatchItem(at=at, kind="turn_started")
    if kind == "TurnEnded":
        return WatchItem(at=at, kind="turn_ended", text=str(record.get("outcome") or ""))
    if kind == "ToolCall":
        return WatchItem(
            at=at,
            kind="tool",
            name=str(record.get("name") or ""),
            text=str(record.get("summary") or ""),
        )
    if kind == "Message":
        return WatchItem(at=at, kind="message", text=str(record.get("text") or ""))
    if kind == "Note":
        return WatchItem(at=at, kind="note", text=str(record.get("text") or ""))
    if kind == "Send":
        delivery = record.get("delivery")
        return WatchItem(
            at=at,
            kind="steer" if delivery in ("steered", "prompt", "restarted") else "followup",
            text=str(record.get("text") or ""),
        )
    if kind == "Question":
        return WatchItem(at=at, kind="question", text=str(record.get("text") or ""))
    if kind == "Approval":
        return WatchItem(
            at=at,
            kind="approval",
            name=str(record.get("action") or ""),
            text=str(record.get("detail") or ""),
        )
    if kind == "HarnessFailed":
        return WatchItem(at=at, kind="failed", text=str(record.get("kind") or ""))
    return None


def watch_pane(
    task_id: TaskId,
    *,
    environ: Mapping[str, str],
    config_dir: Path | None,
    json_output: bool,
) -> Refusal | None:
    """Open the same view in a tmux pane split beside this one, or refuse outside tmux."""
    refused = Refusal(kind="pane_unavailable", fields={"task_id": task_id})
    if not environ.get("TMUX"):
        return refused
    argv = [sys.executable, "-m", "delegate"]
    if config_dir is not None:
        argv += ["--config-dir", str(config_dir.expanduser().resolve())]
    argv += ["watch", task_id, "--pane-child"]
    if json_output:
        argv.append("--json")
    command = ["tmux", "split-window", "-h"]
    pane = environ.get("TMUX_PANE")
    if pane:
        command += ["-t", pane]
    for name in ("DG_STATE_DIR", "DG_CONFIG_DIR"):
        value = environ.get(name)
        if value:
            command += ["-e", f"{name}={Path(value).expanduser().resolve()}"]
    try:
        subprocess.run(
            [*command, *argv],
            check=True,
            timeout=PANE_TIMEOUT_S,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return refused
    return None


def watch_lost(store: Store, task: Task) -> bool:
    """Whether the task's thread is provably lost here, without status's writes or cleanup."""
    if task.status in TERMINAL or not provably_dead(task.supervisor):
        return False
    latest = store.latest(task.thread_id)
    return latest.supervisor is None or provably_dead(latest.supervisor)


TASK_METADATA = {
    "created",
    "finished_at",
    "last_event_at",
    "timeout_s",
    "supervisor",
    "seen_requests",
    "seen_stalls",
    "dropped_sends",
}


def task_metadata(task: Task) -> dict[str, object]:
    data = task_adapter().dump_python(task, mode="json", include=TASK_METADATA, exclude_none=True)
    supervisor = data.get("supervisor")
    if isinstance(supervisor, dict) and supervisor.get("host") == hostname():
        supervisor.pop("host")
    return data


def delivered(task: Task) -> Task:
    """The task as a reader gets it: a result already pushed is a pointer, never sent twice."""
    return replace(task, result=None) if task.delivery == "pushed" else task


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


def adopt_locked(store: Store, thread: Thread, owner: Owner, limits: Limits) -> Thread | Refusal:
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
            ceiling, _ = permission_bound(
                parent.runtime_mode if parent is not None else None,
                inherited.unknown_parent_permissions,
                inherited.max_permissions,
                None,
            )
            adopted = replace(
                current,
                owner=owner,
                depth=depth,
                max_depth=max_depth,
                limits=inherited,
                runtime_mode=min(current.runtime_mode, ceiling, key=runtime_rank),
                config_dir=parent.config_dir if parent is not None else current.config_dir,
            )
            if supervisor_alive(store, thread.id):
                result = asyncio.run(
                    ask(store, store.latest(thread.id), ReownRequest(thread=adopted))
                )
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
        adopted = adopt_locked(store, thread, owner, services.config.limits)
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


def effective_mode(
    target: Target,
    harnesses: Harnesses,
    *,
    limits: Limits | None = None,
    owner: Owner | None = None,
    parent: Thread | None = None,
) -> RuntimeMode | None:
    harness = harnesses[target.harness]
    caps = harness.worker.capabilities(harness.version())
    modes = resolve_modes(
        DelegateRequest(brief="", title="", cwd=Path(".")),
        target,
        parent_modes(owner, parent, harnesses) if owner else (None, "default"),
        parent.limits if parent else limits or Limits(),
        caps,
    )
    return None if isinstance(modes, Refusal) else modes[0]


def may_request_approval(
    target: Target,
    harnesses: Harnesses,
    *,
    limits: Limits | None = None,
    owner: Owner | None = None,
    parent: Thread | None = None,
) -> bool:
    harness = harnesses[target.harness]
    caps = harness.worker.capabilities(harness.version())
    mode = effective_mode(target, harnesses, limits=limits, owner=owner, parent=parent)
    return caps.can_request_approval and mode in caps.approval_modes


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


def ready(task: Task) -> bool:
    return task.status in TERMINAL or task.status == "waiting"


def claim_dead(store: Store, task_id: TaskId) -> Task | None:
    with store.lock(store.thread(store.task(task_id).thread_id).owner):
        task = store.task(task_id)
        if supervisor_alive(store, task.thread_id):
            return None
        task = lost(task)
        if task.delivery == "read":
            return replace(task, result=None, result_json=None)
        if task.delivery == "pending":
            store.save(replace(task, delivery="read"))
        return task


def thread_upgrade(store: Store, task_id: TaskId, services: Services | None) -> Upgrader:
    """A waited task's spawner, resolved only once its supervisor turns out stale."""

    def resolve() -> Spawner | None:
        return upgrade_spawn(services, store.thread(store.task(task_id).thread_id))

    return resolve


async def wait_one(
    store: Store, task_id: TaskId, caller: str | None = None, *, upgrade: Upgrader | None = None
) -> Task | Refusal:
    while True:
        task = store.task(task_id)
        reply = await ask(store, task, WaitRequest(task_id=task_id, caller=caller), upgrade=upgrade)
        if isinstance(reply, Refusal):
            return reply
        if reply is not None:
            if reply.refusal is not None:
                return reply.refusal
            if reply.task is not None:
                return reply.task
        claimed = await asyncio.to_thread(claim_dead, store, task_id)
        if claimed is not None:
            return claimed
        await asyncio.sleep(RETRY_S)


def task_notices(
    store: Store, task: Task, thread: Thread, *, running: bool | None = None
) -> tuple[NestedNotice, ...]:
    """The events a tree wait wakes on for one nested task, read from its records alone."""
    parent = thread.owner.parent_thread
    if parent is None:
        return ()
    approvals = tuple(
        NestedNotice(
            task_id=task.id,
            thread_id=thread.id,
            parent_thread=parent,
            target=thread.target.name,
            kind="approval",
            action=request.action,
            request_id=request.request_id,
            turn_id=request.turn_id,
        )
        for request in task.pending
        if isinstance(request, Approval)
    )
    if approvals:
        return approvals
    if (
        task.stall_at is not None
        and task.last_event_at is not None
        and task.status == "running"
        and not (store.delegated_running(task.thread_id) if running is None else running)
    ):
        return (
            NestedNotice(
                task_id=task.id,
                thread_id=thread.id,
                parent_thread=parent,
                target=thread.target.name,
                kind="stall",
                stall_at=task.stall_at,
                silent_since=task.last_event_at,
            ),
        )
    return ()


class TreeWatch:
    """One wait's cache of the thread records and task locations under its roots."""

    def __init__(self, *, store: Store, roots: frozenset[ThreadId]) -> None:
        self.store = store
        self.roots = roots
        self.threads: dict[ThreadId, tuple[tuple[int, int, int], Thread]] = {}
        self.task_threads: dict[TaskId, ThreadId] = {}

    def scan(self) -> tuple[NestedNotice, ...]:
        """Refresh changed records and return the pending notices of the watched subtree."""
        self.refresh_threads()
        watched = self.watched_threads()
        records = self.read_tasks(watched)
        running = self.running_parents(records)
        found: list[NestedNotice] = []
        for thread_id, tasks in records.items():
            thread = self.threads[thread_id][1]
            for task in tasks:
                found.extend(task_notices(self.store, task, thread, running=thread_id in running))
        return tuple(found)

    def refresh_threads(self) -> None:
        fresh: dict[ThreadId, tuple[tuple[int, int, int], Thread]] = {}
        for folder in self.store.threads_dir.glob("*"):
            thread_id = ThreadId(folder.name)
            try:
                path = self.store.thread_dir(thread_id) / "thread.json"
                stat = path.stat()
            except (NotFound, OSError):
                continue
            stamp = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
            cached = self.threads.get(thread_id)
            if cached is not None and cached[0] == stamp:
                fresh[thread_id] = cached
                continue
            with contextlib.suppress(NotFound, Corrupt):
                fresh[thread_id] = (stamp, self.store.thread(thread_id))
        self.threads = fresh

    def watched_threads(self) -> frozenset[ThreadId]:
        children: dict[ThreadId, list[ThreadId]] = {}
        for thread_id, (_, thread) in self.threads.items():
            parent = thread.owner.parent_thread
            if parent is not None:
                children.setdefault(parent, []).append(thread_id)
        found: set[ThreadId] = set()
        frontier = list(self.roots)
        while frontier:
            for child in children.get(frontier.pop(), ()):
                if child not in found:
                    found.add(child)
                    frontier.append(child)
        return frozenset(found)

    def read_tasks(self, watched: frozenset[ThreadId]) -> dict[ThreadId, list[Task]]:
        held: dict[ThreadId, list[Task]] = {}
        seen: set[TaskId] = set()
        with os.scandir(self.store.tasks_dir) as entries:
            for entry in entries:
                if not entry.is_dir(follow_symlinks=False):
                    continue
                task_id = TaskId(entry.name)
                seen.add(task_id)
                cached = self.task_threads.get(task_id)
                if cached is not None and cached not in watched:
                    continue
                try:
                    task = self.store.task(task_id)
                except (NotFound, Corrupt):
                    self.task_threads.pop(task_id, None)
                    continue
                self.task_threads[task_id] = task.thread_id
                if task.thread_id in watched:
                    held.setdefault(task.thread_id, []).append(task)
        for gone in set(self.task_threads) - seen:
            self.task_threads.pop(gone, None)
        return held

    def running_parents(self, records: Mapping[ThreadId, list[Task]]) -> frozenset[ThreadId]:
        return frozenset(
            parent
            for thread_id, tasks in records.items()
            if any(task.status not in TERMINAL for task in tasks)
            and (parent := self.threads[thread_id][1].owner.parent_thread) is not None
        )


def receipt_key(notice: NestedNotice) -> str:
    if notice.kind == "approval":
        return f"approval:{notice.task_id}:{notice.turn_id}:{notice.request_id}"
    return f"stall:{notice.task_id}:{notice.stall_at}"


def read_receipts(folder: Path) -> frozenset[str]:
    try:
        record = json.loads((folder / RECEIPTS_FILE).read_text())
    except (OSError, ValueError):
        return frozenset()
    found = record.get("receipts") if isinstance(record, dict) else None
    return frozenset(found) if isinstance(found, list) else frozenset()


def write_receipts(folder: Path, keys: frozenset[str]) -> None:
    write_atomic(folder / RECEIPTS_FILE, json.dumps({"receipts": sorted(keys)}))


@contextlib.contextmanager
def receipts_lock(store: Store, folder: Path) -> Generator[bool, None, None]:
    """The observer's own lock file, taken without blocking and never Store.lock."""
    store.locks_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(store.locks_dir / f"{folder.name}-receipts.lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            try:
                yield True
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def claim_notices(
    store: Store, observer: Owner, candidates: Sequence[NestedNotice]
) -> tuple[NestedNotice, ...]:
    """The candidates still active and unseen by this observer, receipted under its lock."""
    if not candidates:
        return ()
    folder = store.orchestrator_path(observer)
    with receipts_lock(store, folder) as locked:
        if not locked:
            return ()
        known = read_receipts(folder)
        fresh = [notice for notice in candidates if receipt_key(notice) not in known]
        if not fresh:
            return ()
        active = []
        for notice in sorted(fresh, key=lambda item: item.kind != "approval"):
            try:
                task = store.task(notice.task_id)
                current = task_notices(store, task, store.thread(task.thread_id))
            except (NotFound, Corrupt):
                continue
            if receipt_key(notice) in {receipt_key(found) for found in current}:
                pointer = spill_payload(store, task.id, notice.action, None, None, force_spill=True)
                if pointer:
                    path, preview = pointer
                    notice = replace(notice, action=preview, result_path=path)
                active.append(replace(notice, note=store.latest_note(task)))
        if not active:
            return ()
        folder = store.orchestrator_folder(observer)
        write_receipts(folder, known | {receipt_key(notice) for notice in active})
        return tuple(active)


def drainable(
    store: Store,
    task_id: TaskId,
    waiter: asyncio.Task[Task | Refusal],
    caller: str | None,
) -> bool:
    """Whether a still-pending direct waiter should be drained now rather than cancelled."""
    if waiter.done():
        return True
    task = store.task(task_id)
    if unseen(task, caller) and (task.pending or task.stall_at is not None):
        return True
    return task.status in TERMINAL


def caller_key(owner: Owner) -> str:
    return owner_key(owner)


def is_outstanding(task: Task) -> bool:
    return task.status not in TERMINAL or task.delivery == "pending"


def outstanding(store: Store, owner: Owner) -> tuple[str, ...]:
    return tuple(
        task.id
        for task in store.tasks().tasks
        if owner_key(store.thread(task.thread_id).owner) == owner_key(owner)
        and is_outstanding(task)
    )


async def wait(
    store: Store,
    task_ids: Sequence[str],
    *,
    any_: bool,
    timeout_s: float | None,
    caller: str | None = None,
    services: Services | None = None,
    observer: Owner | None = None,
) -> WaitResult | Refusal:
    """Until the tasks settle or ask something, or until timeout_s passes."""
    if timeout_s is not None and (not math.isfinite(timeout_s) or timeout_s < 0):
        return Refusal(kind="bad_arguments", fields={"detail": str(timeout_s)})
    ids = []
    for task_id in task_ids:
        found = find_task(store, task_id)
        if isinstance(found, Refusal):
            return found
        if caller is None or not any_ or is_outstanding(found):
            ids.append(found.id)
    if ids:
        await asyncio.to_thread(own_build_id)
    loop = asyncio.get_running_loop()
    tree = observer is not None
    roots = (
        frozenset(store.task(task_id).thread_id for task_id in ids) if tree and ids else frozenset()
    )
    notices: tuple[NestedNotice, ...] | None = () if tree else None
    watch = TreeWatch(store=store, roots=roots) if tree else None
    async with asyncio.TaskGroup() as group:
        waits = [
            group.create_task(
                wait_one(store, task_id, caller, upgrade=thread_upgrade(store, task_id, services))
            )
            for task_id in ids
        ]
        deadline = None if timeout_s is None else loop.time() + timeout_s
        pending = set(waits)
        done = set()
        timed_out = False
        poll = tree
        selected = frozenset(ids)

        def needs_input(finished: Iterable[asyncio.Task[Task | Refusal]]) -> bool:
            return any(
                isinstance(result := waiter.result(), Refusal)
                or result.status == "waiting"
                or result.stall_at is not None
                for waiter in finished
            )

        while pending:
            remaining = None if deadline is None else max(0, deadline - loop.time())
            timeout = remaining
            if tree:
                interval = TREE_POLL_S if remaining is None else min(remaining, TREE_POLL_S)
                timeout = 0 if poll else interval
            poll = False
            settled, pending = await asyncio.wait(
                pending, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
            )
            done.update(settled)
            events = set(settled)
            unseen: tuple[NestedNotice, ...] = ()
            if tree:
                candidates: tuple[NestedNotice, ...] = ()
                if roots:
                    assert watch is not None
                    scan = group.create_task(asyncio.to_thread(watch.scan))
                    await asyncio.wait(
                        {scan},
                        timeout=None if deadline is None else max(0, deadline - loop.time()),
                    )
                    if scan.done():
                        candidates = tuple(
                            notice for notice in scan.result() if notice.task_id not in selected
                        )
                    else:
                        scan.cancel()
                late = {waiter for waiter in pending if waiter.done()}
                pending.difference_update(late)
                done.update(late)
                events |= late
                if candidates:
                    known = read_receipts(store.orchestrator_path(observer))
                    unseen = tuple(
                        notice for notice in candidates if receipt_key(notice) not in known
                    )
            if unseen or (events and (any_ or needs_input(events))):
                ready = {
                    waiter
                    for task_id, waiter in zip(ids, waits, strict=True)
                    if waiter in pending and drainable(store, task_id, waiter, caller)
                }
                if ready:
                    drained, _ = await asyncio.wait(
                        ready,
                        timeout=None if deadline is None else max(0, deadline - loop.time()),
                    )
                    done.update(drained)
                    pending.difference_update(drained)
                    events |= drained
            if (
                tree
                and unseen
                and not any(isinstance(waiter.result(), Refusal) for waiter in events)
            ):
                claimed = claim_notices(store, observer, unseen)
                if claimed:
                    notices = claimed
                    break
            if not events:
                if deadline is not None and loop.time() >= deadline:
                    timed_out = True
                    break
                continue
            if not (any_ or needs_input(events)) and pending:
                continue
            break
        for unfinished in pending:
            unfinished.cancel()
    results: list[Task] = []
    for task_id, waited in zip(ids, waits, strict=True):
        if (caller is not None or (any_ and not timed_out)) and waited not in done:
            continue
        found = waited.result() if waited in done else store.task(task_id)
        if isinstance(found, Refusal):
            return found
        results.append(found)
    return WaitResult(tasks=tuple(results), timed_out=timed_out, notices=notices)


def group_members(store: Store, owner: Owner | None, name: str) -> tuple[TaskId, ...] | Refusal:
    if owner is None:
        return Refusal(kind="owner_not_found", fields={})
    try:
        return tuple(
            task_id for task_id in store.group(owner, name).members if store.exists(task_id)
        )
    except NotFound:
        return Refusal(kind="group_unknown", fields={"group": name})


def readable_tasks(store: Store) -> tuple[list[tuple[Task, Thread]], tuple[str, ...]]:
    listing = store.tasks()
    entries = []
    unreadable = list(listing.unreadable)
    for task in listing.tasks:
        try:
            thread = store.thread(task.thread_id)
            root_owner(store, thread.owner)
        except (NotFound, Corrupt):
            unreadable.append(task.id)
        else:
            entries.append((task, thread))
    return entries, tuple(unreadable)


def listed(
    store: Store, owner: Owner | None, members: tuple[TaskId, ...] | None = None
) -> tuple[list[tuple[Task, Thread]], tuple[str, ...]]:
    """Tasks newest first with their threads: the owner's tree, or every one without an owner."""
    entries, unreadable = readable_tasks(store)
    key = None if owner is None else owner_key(root_owner(store, owner))
    selected = [
        (task, thread)
        for task, thread in entries
        if (members is None or task.id in members)
        and (key is None or owner_key(root_owner(store, thread.owner)) == key)
    ]
    return sorted(selected, key=lambda entry: entry[0].created, reverse=True), unreadable


def clear_scratch(store: Store) -> list[TaskId]:
    cleared = []
    for task in store.tasks().tasks:
        if task.status in TERMINAL:
            path = store.scratch(task.id)
            if path.is_symlink():
                continue
            shutil.rmtree(path, ignore_errors=True)
            path.mkdir(mode=0o700, exist_ok=True)
            cleared.append(task.id)
    return cleared


def collect(store: Store, older_than_s: float) -> list[ThreadId]:
    """Delete inactive threads on this host and their tasks."""
    cutoff = time.time() - older_than_s
    if older_than_s == 0:
        threads, task_ids = store.inactive_folders()
    else:
        threads = set()
        task_ids = set()
        by_thread: dict[ThreadId, list[Task]] = {}
        for task in store.tasks().tasks:
            by_thread.setdefault(task.thread_id, []).append(task)
        for thread_id, tasks in by_thread.items():
            newest = max(tasks, key=lambda task: task.created)
            if newest.supervisor is not None and not provably_dead(newest.supervisor):
                continue
            if newest.created > cutoff or any(task.status not in TERMINAL for task in tasks):
                continue
            threads.add(thread_id)
            task_ids.update(task.id for task in tasks)
    for thread_id in threads:
        stop(store.procs(thread_id))
    for task_id in task_ids:
        remove_group_scratch(store, task_id)
        shutil.rmtree(store.task_dir(task_id), ignore_errors=True)
    for thread_id in threads:
        shutil.rmtree(store.thread_dir(thread_id), ignore_errors=True)
    store.prune_groups()
    store.prune_orchestrator_scratch(cutoff)
    return sorted(threads)


@dataclass(frozen=True, kw_only=True, slots=True)
class Bucket:
    """Usage summed over the tasks of one harness and model, or of all of them."""

    harness: str
    model: str
    tasks: int
    usage: UsageTotals


def usage(
    store: Store,
    owner: Owner | None,
    members: tuple[TaskId, ...] | None = None,
) -> tuple[Bucket, tuple[Bucket, ...]]:
    """The total and one bucket per (harness, model), over the owner's tree or every task."""
    entries, _ = listed(store, owner, members)
    groups: dict[tuple[str, str], list[Task]] = {}
    for task, thread in entries:
        model = thread.usage_model or thread.target.model
        groups.setdefault((thread.target.harness, model), []).append(settle_lost(store, task))
    buckets = tuple(
        Bucket(
            harness=harness,
            model=model,
            tasks=len(tasks),
            usage=sum((task.usage for task in tasks), UsageTotals()),
        )
        for (harness, model), tasks in sorted(groups.items())
    )
    total = Bucket(
        harness="",
        model="",
        tasks=len(entries),
        usage=sum((bucket.usage for bucket in buckets), UsageTotals()),
    )
    return total, buckets


def remove_group_scratch(store: Store, task_id: TaskId) -> None:
    path = store.scratch(task_id)
    if path.is_relative_to((store.root / "groups").resolve()) and path.name == task_id:
        shutil.rmtree(path, ignore_errors=True)


DOCTOR_PROBE_TIMEOUT_S = 15.0
CAPABILITIES_PROBE_TIMEOUT_S = 2.0


@dataclass(frozen=True, kw_only=True, slots=True)
class DoctorRoute:
    name: str
    state: str
    detail: str
    next: str


@dataclass(frozen=True, kw_only=True, slots=True)
class DoctorSandbox:
    state: str
    detail: str = ""


@dataclass(frozen=True, kw_only=True, slots=True)
class TargetReadiness:
    ready: bool
    reason: str | None = None
    next: str | None = None


async def probe_route(
    name: str,
    route: Route | None,
    configured: RouteConfig | None,
    environ: Mapping[str, str],
    *,
    prompts_dir: Path | None = None,
    timeout_s: float = DOCTOR_PROBE_TIMEOUT_S,
) -> DoctorRoute:
    if route is None:
        return DoctorRoute(name=name, state="unknown", detail="", next="")
    next_config = render(
        PromptKey.NEXT_CONFIG_CHECK, audience_harness=None, prompts_dir=prompts_dir
    )
    key_env = configured.key_env if configured is not None else None
    if configured is not None and configured.kind == "gemini-translator" and key_env is None:
        return DoctorRoute(name=name, state="missing", detail="key_env", next=next_config)
    if key_env is not None and not environ.get(key_env):
        return DoctorRoute(name=name, state="missing", detail=key_env, next=next_config)
    try:
        await asyncio.wait_for(route.health(), timeout_s)
    except RouteDown:
        started = render(
            PromptKey.NEXT_DOCTOR_ROUTE,
            audience_harness=None,
            prompts_dir=prompts_dir,
            route=name,
        )
        return DoctorRoute(name=name, state="down", detail="", next=started)
    except TimeoutError:
        return DoctorRoute(name=name, state="error", detail="timeout", next=next_config)
    except Exception as error:
        return DoctorRoute(name=name, state="error", detail=type(error).__name__, next=next_config)
    return DoctorRoute(name=name, state="ok", detail="", next="")


async def probe_sandbox(
    worker: WorkerRole | None,
    environ: Mapping[str, str],
    *,
    mode: RuntimeMode | None = None,
    timeout_s: float = DOCTOR_PROBE_TIMEOUT_S,
) -> DoctorSandbox:
    if worker is None:
        return DoctorSandbox(state="unknown")
    if mode == "full-access":
        return DoctorSandbox(state="ok")
    try:
        detail = await asyncio.wait_for(
            asyncio.to_thread(worker.sandbox_probe, sys.platform, environ, timeout_s),
            timeout_s,
        )
    except TimeoutError:
        return DoctorSandbox(state="error", detail="timeout")
    except OSError as error:
        return DoctorSandbox(state="error", detail=type(error).__name__)
    if detail:
        return DoctorSandbox(state="error", detail=detail)
    return DoctorSandbox(state="ok")


async def probe_targets_readiness(
    targets: Sequence[tuple[Target, RuntimeMode | TargetPolicy | None]],
    config: Config,
    harnesses: Harnesses,
    routes: Mapping[str, Route],
    environ: Mapping[str, str],
    *,
    timeout_s: float = CAPABILITIES_PROBE_TIMEOUT_S,
) -> dict[str, TargetReadiness]:
    route_names = tuple(dict.fromkeys(target.route for target, _ in targets))
    sandbox_harnesses = tuple(
        dict.fromkeys(
            target.harness
            for target, item in targets
            if (item.effective if isinstance(item, TargetPolicy) else item) != "full-access"
            and target.harness in harnesses
        )
    )
    route_tasks: dict[str, asyncio.Task[DoctorRoute]] = {}
    sandbox_tasks: dict[str, asyncio.Task[DoctorSandbox]] = {}
    async with asyncio.TaskGroup() as group:
        for name in route_names:
            route_tasks[name] = group.create_task(
                probe_route(
                    name,
                    routes.get(name),
                    config.routes.get(name),
                    environ,
                    prompts_dir=config.prompts_dir,
                    timeout_s=timeout_s,
                )
            )
        for name in sandbox_harnesses:
            sandbox_tasks[name] = group.create_task(
                probe_sandbox(
                    harnesses[name].worker,
                    environ,
                    timeout_s=timeout_s,
                )
            )
    results: dict[str, TargetReadiness] = {}
    for target, item in targets:
        policy = item if isinstance(item, TargetPolicy) else None
        mode = policy.effective if policy is not None else item
        route = route_tasks[target.route].result()
        reasons: list[str] = []
        next_hint: str | None = None
        if policy is not None and policy.refusal is not None:
            rendered = render_error(
                policy.refusal, audience_harness=None, prompts_dir=config.prompts_dir
            )
            reasons.append(rendered.message)
            next_hint = rendered.next or None
        if route.state != "ok":
            if route.state == "error" and route.detail == "timeout":
                reasons.append("timeout")
            else:
                reasons.append(
                    f"route:{route.state}:{route.detail}"
                    if route.detail
                    else f"route:{route.state}"
                )
                if next_hint is None:
                    next_hint = route.next or None
        elif mode != "full-access" and target.harness in sandbox_tasks:
            sandbox = sandbox_tasks[target.harness].result()
            if sandbox.state == "error":
                reasons.append(
                    "timeout" if sandbox.detail == "timeout" else f"sandbox:{sandbox.detail}"
                )
        if not reasons:
            results[target.name] = TargetReadiness(ready=True)
            continue
        reason = "; ".join(reasons)
        if next_hint is None and (route.state == "ok" or "timeout" in reasons):
            next_hint = render(
                PromptKey.NEXT_DOCTOR_TARGET,
                audience_harness=None,
                prompts_dir=config.prompts_dir,
                target=target.name,
            )
        results[target.name] = TargetReadiness(ready=False, reason=reason, next=next_hint)
    return results


@dataclass(frozen=True, kw_only=True, slots=True)
class TargetCapabilities:
    target: Target
    policy: TargetPolicy
    readiness: TargetReadiness
    asks_questions: bool
    may_request_approval: bool
    accepted_efforts: tuple[Effort, ...] | None
    effort_error: str | None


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


def target_result(item: TargetCapabilities) -> TargetResult:
    return TargetResult(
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


@dataclass(frozen=True, kw_only=True, slots=True)
class CapabilitiesSnapshot:
    permissions: Permissions | None
    depth: int
    max_depth: int
    push: bool
    targets: tuple[TargetCapabilities, ...]
    issues: tuple[ConfigIssue, ...]
    harnesses: tuple[str, ...]
    max_running: int
    config_dir: Path
    config_readme: Path | None
    orchestrator_scratch: Path | None


async def capabilities_snapshot(
    services: Services,
    owner: Owner | None,
    *,
    target: str | None = None,
    check_defaults: bool = False,
) -> CapabilitiesSnapshot:
    config = services.config
    harnesses = services.harnesses
    routes = services.routes
    caps = orchestrator_caps(owner, harnesses)
    parent = services.store.thread(owner.parent_thread) if owner and owner.parent_thread else None
    live = parent_modes(owner, parent, harnesses) if owner else (None, "default")
    issues = list(config_issues(config, harnesses))
    resolved_targets = target_policies(
        config, harnesses, live, parent.limits if parent else config.limits, target
    )
    readiness_map = await probe_targets_readiness(
        resolved_targets, config, harnesses, routes, services.environ
    )
    targets: list[TargetCapabilities] = []
    for candidate, policy in resolved_targets:
        accepted, issue = await asyncio.to_thread(
            discover_target_efforts, candidate, harnesses, routes, check_default=check_defaults
        )
        if issue is not None:
            issues.append(issue)
        harness = harnesses[candidate.harness]
        targets.append(
            TargetCapabilities(
                target=candidate,
                policy=policy,
                readiness=readiness_map[candidate.name],
                asks_questions=harness.worker.capabilities(harness.version()).can_ask_questions,
                may_request_approval=may_request_approval(
                    candidate, harnesses, limits=config.limits, owner=owner, parent=parent
                ),
                accepted_efforts=accepted,
                effort_error=issue.detail if issue and accepted is None else None,
            )
        )
    folder = config_dir(services.environ)
    readme = folder / "README.md"
    return CapabilitiesSnapshot(
        permissions=live[0],
        depth=parent.depth if parent else 0,
        max_depth=parent.max_depth if parent else config.limits.max_depth,
        push=bool(caps and caps.can_receive_push),
        targets=tuple(targets),
        issues=tuple(issues),
        harnesses=tuple(sorted(harnesses)),
        max_running=config.limits.max_running,
        config_dir=folder,
        config_readme=readme if readme.is_file() else None,
        orchestrator_scratch=services.store.orchestrator_scratch(owner) if owner else None,
    )


def list_models(
    services: Services, harness: str | None, search: str | None
) -> tuple[list[tuple[str, ModelInfo]], list[str]]:
    found = []
    unlisted = []
    for name, candidate in sorted(services.harnesses.items()):
        if harness is not None and name != harness:
            continue
        defaults = services.config.harnesses.get(name)
        route = services.routes.get(defaults.route if defaults else NATIVE_ROUTE)
        if route is None:
            continue
        model_id = defaults.model if defaults and defaults.model else ""
        try:
            env = route.env(Target(name=name, harness=name, model=model_id))
        except RouteDown:
            env = RouteEnv()
        models = candidate.worker.list_models(env)
        if not models:
            unlisted.append(name)
        found.extend(
            (name, model) for model in models if not search or search.lower() in model.id.lower()
        )
    return found, unlisted


def validate_output_schema(schema: object) -> str | None:
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import SchemaError

    try:
        Draft202012Validator.check_schema(cast("Mapping[str, object] | bool", schema))
    except SchemaError as error:
        return str(error).splitlines()[0]
    return None


def usage_snapshot(
    services: Services,
    owner: Owner | None,
    members: tuple[TaskId, ...] | None,
    *,
    session: bool,
    verbose: bool,
) -> tuple[Bucket, tuple[Bucket, ...], int, OutputSummary, tuple[str, ...]] | Refusal:
    readable, unreadable = readable_tasks(services.store)
    scope = owner
    if session:
        if owner is None:
            return Refusal(kind="bad_arguments", fields={"detail": "--session"})
        root = root_owner(services.store, owner)
        if not root.session:
            return Refusal(kind="bad_arguments", fields={"detail": "--session"})
        scope = root
        members = tuple(
            task.id
            for task, thread in readable
            if (found := root_owner(services.store, thread.owner)).harness == root.harness
            and found.session == root.session
        )
        owner = None
    total, buckets = usage(services.store, owner, members)
    dg_output = output_summary(
        services.config, services.store, services.environ, owner=scope, verbose=verbose
    )
    shown = buckets if verbose else buckets[:OUTPUT_COMMANDS_LIMIT]
    return total, shown, len(buckets) - len(shown), dg_output, unreadable


LS_HISTORY_LIMIT = 10
LS_DEFAULT_LIMIT = 15
OUTPUT_COMMANDS_LIMIT = 5


def spill_result(
    directory: Path, payload: str, *, suffix: str = ".txt", tag: str | None = None
) -> tuple[str, str]:
    """Atomically write a large payload to a private task file and return its path and preview."""
    import hashlib

    from delegate.prompts.render import PREVIEW_CHARS
    from delegate.store import write_atomic

    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    digest = hashlib.sha256(f"{tag or ''}\0{payload}".encode()).hexdigest()[:12]
    target = directory / f"result-{digest}{suffix}"
    write_atomic(target, payload)
    preview = payload[:PREVIEW_CHARS]
    if len(payload) > PREVIEW_CHARS:
        preview = preview.rstrip() + "..."
    return str(target.resolve()), preview


def spill_payload(
    store: Store,
    task_id: TaskId,
    text: str | None,
    data: Mapping[str, object] | None,
    fields: Sequence[str] | None,
    *,
    force_spill: bool = False,
) -> tuple[str, str] | None:
    from delegate.prompts.render import PREVIEW_CHARS, SPILL_CHARS

    payload = json.dumps(data, ensure_ascii=False) if data is not None else text
    if payload is None or max(len(payload), len(text or "")) <= (
        PREVIEW_CHARS if force_spill else SPILL_CHARS
    ):
        return None
    return spill_result(
        store.task_dir(task_id),
        payload,
        suffix=".json" if data is not None else ".txt",
        tag=",".join(fields) if fields else None,
    )


LS_COMPACT = ("task_id", "target", "status", "age_s", "title", "asks", "note")
LS_FIELDS = {
    *LS_COMPACT,
    "thread_id",
    "parent_thread",
    "owner_gone",
    "depth",
    "harness",
    "model",
    "permissions",
    "plan",
    "pinned_permissions",
    "waiting_inputs",
    "unsuccessful_inputs",
    "silent",
    "activity",
    "started_at",
    "usage",
    "host",
}


def started_at(created: float) -> str:
    return datetime.fromtimestamp(created).astimezone().isoformat(timespec="seconds")


def request_text(request: Question | Approval) -> str:
    return request.text if isinstance(request, Question) else request.action


def waiting_inputs(store: Store, task: Task) -> tuple[TaskId, ...]:
    return tuple(
        task_id
        for task_id in task.after
        if task.status == "starting" and store.task(task_id).status not in TERMINAL
    )


def silence(config: Config, task: Task) -> str:
    if task.status != "running" or task.stall_at is None or task.last_event_at is None:
        return ""
    from delegate.prompts.render import duration_text

    return render(
        PromptKey.SILENT,
        audience_harness=None,
        prompts_dir=config.prompts_dir,
        duration=duration_text(time.time() - task.last_event_at),
    )


def listing_row(
    store: Store, config: Config, task: Task, thread: Thread, owner_dead: bool, now: float
) -> dict[str, object]:
    active = task.status not in TERMINAL
    latest = activity(store.task_events(task, tail_bytes=65536), task) if active else None
    note = store.latest_note(task) if active else None
    return {
        "task_id": task.id,
        "thread_id": task.thread_id,
        "parent_thread": thread.owner.parent_thread,
        "owner_gone": owner_dead,
        "depth": thread.depth,
        "title": task.title,
        "target": thread.target.name,
        "harness": thread.target.harness,
        "model": thread.target.model,
        "permissions": thread.runtime_mode,
        "plan": thread.interaction_mode == "plan",
        "pinned_permissions": thread.target.permissions,
        "status": task.status,
        "waiting_inputs": list(waiting_inputs(store, task)),
        "unsuccessful_inputs": list(task.unsuccessful_inputs),
        "silent": silence(config, task),
        "activity": asdict(latest) if latest is not None else None,
        "note": note,
        "age_s": round(now - task.created),
        "started_at": started_at(task.created),
        "usage": asdict(task.usage),
        "host": task.supervisor.host
        if task.supervisor and task.supervisor.host != hostname()
        else "",
        "asks": "; ".join(request_text(request) for request in task.pending),
    }


def listing_entries(
    store: Store,
    owner: Owner | None,
    members: tuple[TaskId, ...] | None,
    group: str | None,
    fields: Sequence[str] | None,
    pending: Owner | None,
) -> tuple[list[tuple[Task, Thread]], tuple[str, ...]] | Refusal:
    entries, unreadable = listed(store, owner, members)
    if group is not None and fields is not None:
        accepted: set[str] = set()
        for task, _ in entries:
            accepted.update(task.result_json or {})
            properties = (store.schema(task.id) or {}).get("properties")
            if isinstance(properties, dict):
                accepted.update(properties)
        if unknown := set(fields) - accepted:
            return Refusal(
                kind="fields_unknown",
                fields={
                    "group": group,
                    "fields": ", ".join(sorted(unknown)),
                    "accepted": ", ".join(sorted(accepted)) or "none",
                },
            )
    entries = [(settle_lost(store, task), thread) for task, thread in entries]
    if pending is not None:
        entries = [
            (task, thread)
            for task, thread in entries
            if owner_key(thread.owner) == owner_key(pending)
            and (is_outstanding(task) or task.pending)
        ]
    return entries, unreadable


@dataclass(frozen=True, kw_only=True, slots=True)
class EntrySelection:
    shown: tuple[tuple[Task, Thread], ...]
    omitted_history: int
    overflow_actionable: int


def dead_owners(entries: Sequence[tuple[Task, Thread]]) -> dict[TaskId, bool]:
    return {task.id: provably_dead(thread.owner.proc) for task, thread in entries}


def select_entries(
    entries: Sequence[tuple[Task, Thread]],
    *,
    owner_dead: Mapping[TaskId, bool],
    status: str | None = None,
    target: str | None = None,
    limit: int | None = None,
    verbose: bool = False,
) -> EntrySelection:
    """Partition into never-hidden actionable rows and recent settled history, applying budgets."""
    actionable: list[tuple[Task, Thread]] = []
    history: list[tuple[Task, Thread]] = []
    for task, thread in entries:
        if (status is not None and task.status != status) or (
            target is not None and thread.target.name != target
        ):
            continue
        if (
            task.status not in TERMINAL
            or task.pending
            or (task.delivery == "pending" and not owner_dead[task.id])
        ):
            actionable.append((task, thread))
        else:
            history.append((task, thread))
    history.sort(
        key=lambda pair: max(pair[0].last_event_at or 0, pair[0].finished_at or 0, pair[0].created),
        reverse=True,
    )
    if verbose:
        shown_actionable, shown_history = actionable, history
    elif limit is not None:
        shown_actionable = actionable[:limit]
        shown_history = history[: max(0, limit - len(shown_actionable))]
    else:
        shown_actionable = actionable[:LS_DEFAULT_LIMIT]
        shown_history = history[: min(LS_HISTORY_LIMIT, LS_DEFAULT_LIMIT - len(shown_actionable))]
    return EntrySelection(
        shown=tuple([*shown_actionable, *shown_history]),
        omitted_history=len(history) - len(shown_history),
        overflow_actionable=len(actionable) - len(shown_actionable),
    )


def output_summary(
    config: Config,
    store: Store,
    environ: Mapping[str, str],
    *,
    owner: Owner | None,
    verbose: bool = False,
) -> OutputSummary:
    """Read and aggregate dg's own output metrics, bounded unless verbose."""
    from delegate.metrics import metrics_dir
    from delegate.stats import InvalidMetrics, aggregate_output, read_output

    root = metrics_dir(config, store.root, environ)
    limit = None if verbose else OUTPUT_COMMANDS_LIMIT
    try:
        return aggregate_output(
            read_output(root),
            owner=owner.harness if owner else None,
            session=owner.session if owner else None,
            limit=limit,
        )
    except (InvalidMetrics, OSError):
        return aggregate_output((), limit=limit)
