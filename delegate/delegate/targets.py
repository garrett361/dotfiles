import asyncio
import difflib
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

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
from delegate.harnesses.base import (
    EffortDiscoveryError,
    Harnesses,
    ModelInfo,
    OrchestratorCapabilities,
    WorkerCapabilities,
    WorkerRole,
)
from delegate.model import Owner, Thread
from delegate.modes import permission_bound, resolve_permissions, resolve_plan
from delegate.owner import info
from delegate.prompts.keys import PromptKey
from delegate.prompts.render import render, render_error, render_issue
from delegate.routes.base import Route, RouteDown, RouteEnv
from delegate.tasks import Services
from delegate.types import (
    BoundBy,
    Effort,
    InteractionMode,
    Permissions,
    Refusal,
    RequestId,
    RuntimeMode,
    SteeringAvailability,
    TaskId,
)

SHELL_MARGIN_S = 10
CANDIDATES = 5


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


def mapped_model(target: Target, config: Config) -> str:
    route = config.routes.get(target.route)
    return route.models.get(target.model, target.model) if route is not None else target.model


async def route_up(route: Route | None) -> bool:
    """Whether the target's route can serve a worker now: its translator, if any, answers."""
    if route is None:
        return False
    try:
        await route.health()
    except RouteDown:
        return False
    return True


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


def delivery(
    owner: Owner | None,
    harnesses: Harnesses,
    task_ids: Sequence[str],
    config: Config,
    *,
    command: str | None = None,
) -> str:
    """Delivery mode, IDs and wait selection for unsettled tasks."""
    caps = orchestrator_caps(owner, harnesses)
    suffix = f" task_ids={','.join(task_ids)}" if task_ids else ""
    if caps is not None and caps.can_receive_push:
        return f"delivery=push{suffix}"
    wait = command if command is not None else wait_command((), caps, config)
    return f"delivery=pull wait={wait}{suffix}"


def doctor_next(config: Config, target: str, audience: str | None = None) -> str:
    return render(
        PromptKey.NEXT_DOCTOR_TARGET,
        audience_harness=audience,
        prompts_dir=config.prompts_dir,
        target=target if target in config.targets else "",
    ).rstrip()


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
