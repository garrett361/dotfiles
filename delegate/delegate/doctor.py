from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from delegate.output import EXIT_FAILED, EXIT_OK, Context, Outcome, run
from delegate.prompts.keys import PromptKey
from delegate.types import Refusal

if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable, Mapping

    from delegate.config import Config, ConfigIssue, RouteConfig, Target
    from delegate.harnesses.base import Harness, WorkerRole
    from delegate.model import Owner
    from delegate.routes.base import Route


@dataclass(frozen=True, kw_only=True, slots=True)
class DoctorBinary:
    name: str
    path: str | None
    version: str
    state: str


@dataclass(frozen=True, kw_only=True, slots=True)
class DoctorCredential:
    name: str
    passed: bool
    via: str | None


def describe(issue: ConfigIssue) -> dict[str, str]:
    from delegate.prompts.render import render_issue

    return {
        "kind": issue.kind,
        "where": issue.where,
        "message": render_issue(issue, audience_harness=None),
    }


def diagnose(
    args: argparse.Namespace,
    ctx: Context,
    owner: Owner | None,
    build_routes: Callable[[Config, Mapping[str, str]], Mapping[str, Route]],
) -> Outcome | Refusal:
    """Check targets and installed harnesses without starting a worker."""
    import asyncio
    import shutil

    from delegate.config import NATIVE_ROUTE, ConfigIssue
    from delegate.env import probe_env
    from delegate.routes.base import RouteDown, RouteEnv
    from delegate.targets import (
        DOCTOR_PROBE_TIMEOUT_S,
        config_issues,
        discover_target_efforts,
        effective_mode,
        probe_route,
        probe_sandbox,
    )

    parent = ctx.store.thread(owner.parent_thread) if owner and owner.parent_thread else None
    issues = config_issues(ctx.config, ctx.harnesses)

    general = [
        describe(issue)
        for issue in ctx.issues
        if issue.kind == "credential" or not issue.where.startswith("targets.")
    ]
    unavailable = {
        where.removeprefix("targets."): detail
        for where, detail in ctx.config.unavailable.items()
        if where.startswith("targets.")
    }
    known = sorted({*ctx.config.targets, *unavailable})
    if args.targets:
        missing = [name for name in args.targets if name not in known]
        if missing:
            return Refusal(
                kind="unknown_target",
                fields={"target": missing[0], "targets": ", ".join(known)},
            )
        selected = list(dict.fromkeys(args.targets))
    else:
        selected = known
    routes = build_routes(ctx.config, ctx.environ)

    def target_issues(name: str) -> tuple[ConfigIssue, ...]:
        prefix = f"targets.{name}"
        return tuple(
            issue
            for issue in issues
            if issue.where == prefix or issue.where.startswith(prefix + ".")
        )

    async def binary_probe(harness: Harness | None) -> DoctorBinary:
        if harness is None:
            return DoctorBinary(name="", path=None, version="", state="unknown")
        try:
            executable = harness.binary(ctx.environ)
        except Exception:
            return DoctorBinary(name="", path=None, version="", state="unknown")
        if not executable:
            return DoctorBinary(name="", path=None, version="", state="unknown")

        def resolve() -> tuple[str | None, str]:
            path = shutil.which(executable, path=ctx.environ.get("PATH"))
            return path, harness.version() if path is not None else ""

        try:
            path, version = await asyncio.wait_for(
                asyncio.to_thread(resolve), DOCTOR_PROBE_TIMEOUT_S
            )
        except Exception:
            return DoctorBinary(name=executable, path=None, version="", state="unknown")
        return DoctorBinary(
            name=executable,
            path=path,
            version=version,
            state="ok" if path is not None else "missing",
        )

    async def login_probe(
        worker: WorkerRole | None, route_env: RouteEnv, route_key: str | None
    ) -> str:
        if worker is None:
            return "unknown"
        env = probe_env(worker, route_env, ctx.environ)
        if route_key is not None and (key := ctx.environ.get(route_key)) is not None:
            env[route_key] = key
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(worker.login_status, route_env, env, route_key),
                DOCTOR_PROBE_TIMEOUT_S,
            )
        except Exception:
            return "unknown"

    def credential_rows(
        worker: WorkerRole | None,
        target: Target | None,
        configured: RouteConfig | None,
        route_env: RouteEnv,
    ) -> tuple[DoctorCredential, ...]:
        rows: list[DoctorCredential] = []
        if worker is None:
            return ()
        named = worker.passed_env_names(target) if target is not None else ()
        for variable in dict.fromkeys((*worker.credential_names, *named)):
            if variable not in ctx.environ:
                continue
            if variable in worker.credential_env:
                via: str | None = "credential_env"
            elif variable in named:
                via = "target_option"
            elif (configured is not None and configured.key_env == variable) or (
                variable in route_env.env
            ):
                via = "route"
            else:
                via = None
            rows.append(DoctorCredential(name=variable, passed=via is not None, via=via))
        return tuple(rows)

    def report(
        name: str | None, harness: str | None, status: str, binary: DoctorBinary, **checks: object
    ) -> dict[str, object]:
        data = {
            "model": None,
            "config": [],
            "binary": {**asdict(binary), "version": binary.version or None}
            if binary.name
            else None,
            "login": None,
            "route": None,
            "sandbox": None,
            "credentials": [],
            **checks,
        }
        return {
            "target": name,
            "harness": harness,
            "status": status,
            "path": ctx.store.report("doctor", data),
        }

    async def probe_target(name: str, target: Target | None) -> dict[str, object]:
        harness = ctx.harnesses.get(target.harness) if target is not None else None
        route_name = target.route if target is not None else ""
        route = routes.get(route_name) if target is not None else None
        configured = ctx.config.routes.get(route_name) if target is not None else None
        route_env = RouteEnv()
        if target is not None and route is not None:
            try:
                route_env = route.env(target)
            except RouteDown:
                route_env = RouteEnv()
        worker = harness.worker if harness is not None else None
        async with asyncio.TaskGroup() as group:
            binary_task = group.create_task(binary_probe(harness))
            login_task = group.create_task(
                login_probe(
                    worker,
                    route_env,
                    configured.key_env if configured is not None else None,
                )
            )
            sandbox_task = group.create_task(
                probe_sandbox(
                    worker,
                    ctx.environ,
                    mode=effective_mode(
                        target,
                        ctx.harnesses,
                        limits=ctx.config.limits,
                        owner=owner,
                        parent=parent,
                    )
                    if target is not None and harness is not None
                    else None,
                )
            )
            found = target_issues(name)
            if target is not None and harness is not None and target.effort is not None:
                try:
                    _, issue = await asyncio.wait_for(
                        asyncio.to_thread(discover_target_efforts, target, ctx.harnesses, routes),
                        DOCTOR_PROBE_TIMEOUT_S,
                    )
                except TimeoutError:
                    issue = ConfigIssue(
                        kind="invalid_value", where=f"targets.{name}.effort", detail="timeout"
                    )
                if issue:
                    found = (*found, issue)
        binary = binary_task.result()
        login = login_task.result()
        route_result = probe_route(
            route_name,
            route,
            configured,
            ctx.environ,
            PromptKey.DOCTOR_HELP,
        )
        sandbox = sandbox_task.result()
        problems = (
            ("config", bool(found) or target is None or harness is None),
            ("binary", binary.state == "missing"),
            ("route", route_result.state != "ok"),
            ("sandbox", sandbox.state == "error"),
            (
                "login",
                login == "logged_out" and target is not None and target.route == NATIVE_ROUTE,
            ),
        )
        status = next((key for key, failed in problems if failed), "ready")
        return report(
            name,
            target.harness if target else None,
            status,
            binary,
            model=target.model if target else None,
            config=[*general, *(describe(issue) for issue in found)],
            login=login if harness else None,
            route={
                "name": route_result.name,
                "state": route_result.state,
                "detail": route_result.detail,
            }
            if target
            else None,
            sandbox=asdict(sandbox) if harness else None,
            credentials=[
                asdict(item) for item in credential_rows(worker, target, configured, route_env)
            ],
        )

    async def harness_probe(harness: Harness) -> dict[str, object] | None:
        binary = await binary_probe(harness)
        if binary.path is None:
            return None
        return report(None, harness.name, "available", binary)

    async def probe_all() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        used = {target.harness for target in ctx.config.targets.values()}
        async with asyncio.TaskGroup() as group:
            target_tasks = {
                name: group.create_task(probe_target(name, ctx.config.targets.get(name)))
                for name in selected
            }
            harness_tasks = {
                name: group.create_task(harness_probe(harness))
                for name, harness in ctx.harnesses.items()
                if name not in used
            }
        rows = [target_tasks[name].result() for name in selected]
        harness_rows = [
            row
            for name in sorted(harness_tasks)
            if (row := harness_tasks[name].result()) is not None
        ]
        return rows, harness_rows

    rows, harness_rows = run(probe_all())
    return Outcome(
        records=tuple(rows + harness_rows),
        code=EXIT_FAILED if any(row["status"] != "ready" for row in rows) else EXIT_OK,
    )
