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
    from delegate.targets import DoctorRoute, DoctorSandbox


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
    from delegate.prompts.render import render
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
    next_config = render(PromptKey.DOCTOR_HELP, audience_harness=None)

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
    ) -> tuple[tuple[DoctorCredential, ...], str]:
        rows: list[DoctorCredential] = []
        parts: list[str] = []
        if worker is None:
            return (), "-"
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
            parts.append(
                f"{variable}=passed:via={via}" if via is not None else f"{variable}=dropped"
            )
        return tuple(rows), ", ".join(parts) or "-"

    def binary_text(binary: DoctorBinary) -> str:
        if not binary.name:
            return "-"
        return (
            f"{binary.name} path={binary.path or '-'} "
            f"version={binary.version or '-'} state={binary.state}"
        )

    def route_text(route: DoctorRoute) -> str:
        text = f"{route.name or '-'} state={route.state}"
        return f"{text} detail={route.detail}" if route.detail else text

    def sandbox_text(sandbox: DoctorSandbox) -> str:
        text = f"state={sandbox.state}"
        return f"{text} detail={sandbox.detail}" if sandbox.detail else text

    def target_row(
        name: str,
        target: Target | None,
        harness: Harness | None,
        binary: DoctorBinary,
        login: str,
        route: DoctorRoute,
        sandbox: DoctorSandbox,
        credentials: tuple[DoctorCredential, ...],
        credentials_text: str,
        found: tuple[ConfigIssue, ...],
    ) -> tuple[dict[str, object], dict[str, object]]:
        rendered = [describe(issue) for issue in found]
        problems: list[str] = []
        if found:
            problems.append("config")
        if target is not None and harness is not None:
            if binary.state == "missing":
                problems.append("binary")
            if route.state != "ok":
                problems.append("route")
            if sandbox.state == "error":
                problems.append("sandbox")
            if login == "logged_out" and target.route == NATIVE_ROUTE:
                problems.append("login")
        status = problems[0] if problems else "ready"
        ready = not problems
        if route.next:
            next_hint = route.next
        elif problems == ["sandbox"]:
            next_hint = render(
                PromptKey.DOCTOR_SANDBOX_REMEDY,
                audience_harness=None,
                target=name,
            )
        else:
            next_hint = "" if ready else next_config
        harness_name = target.harness if target is not None else None
        row = {
            "name": name,
            "harness": harness_name,
            "model": target.model if target is not None else None,
            "ready": ready,
            "status": status,
            "config": rendered,
            "binary": asdict(binary),
            "login": login,
            "route": asdict(route),
            "sandbox": asdict(sandbox),
            "credentials": [asdict(credential) for credential in credentials],
            "next": next_hint,
        }
        fields = {
            "target": name,
            "harness": harness_name or "-",
            "status": status,
            "config": "; ".join(str(issue["message"]) for issue in rendered) or "-",
            "binary": binary_text(binary),
            "login": login,
            "route": route_text(route),
            "sandbox": sandbox_text(sandbox),
            "credentials": credentials_text,
        }
        return row, fields

    async def probe_target(
        name: str, target: Target | None
    ) -> tuple[dict[str, object], dict[str, object]]:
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
        credentials, credentials_text = credential_rows(worker, target, configured, route_env)
        return target_row(
            name,
            target,
            harness,
            binary,
            login,
            route_result,
            sandbox,
            credentials,
            credentials_text,
            found,
        )

    async def harness_probe(harness: Harness) -> dict[str, object] | None:
        binary = await binary_probe(harness)
        if binary.path is None:
            return None
        return {"harness": harness.name, "binary": binary.path, "version": binary.version}

    async def probe_all() -> tuple[
        list[tuple[dict[str, object], dict[str, object]]], list[dict[str, object]]
    ]:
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
    targets = [row for row, _ in rows]
    verbose = args.verbose
    displayed = rows if verbose else [(row, fields) for row, fields in rows if not row["ready"]]
    ready = [str(row["name"]) for row in targets if row["ready"]]
    ok = len(ready) == len(targets)
    lines = [issue["message"] for issue in general]
    lines += (
        [] if verbose else [f"doctor: passed={len(ready)}/{len(targets)} failed={len(displayed)}"]
    )
    lines += [
        render(PromptKey.DOCTOR_ROW, audience_harness=None, **fields) for _, fields in displayed
    ]
    if verbose:
        lines += [
            render(
                PromptKey.DOCTOR_HARNESS,
                audience_harness=None,
                harness=row["harness"],
                path=row["binary"],
                version=row["version"],
            )
            for row in harness_rows
        ]
    problem_next = next(
        (
            str(row["next"])
            for row in targets
            if row["status"] in ("route", "sandbox") and row["next"]
        ),
        "",
    )
    if problem_next:
        after = problem_next
    elif not ok:
        after = next_config
    elif ready:
        after = render(
            PromptKey.NEXT_DOCTOR,
            audience_harness=None,
            target=ready[0],
        )
    else:
        after = next_config
    if after:
        lines.append(render(PromptKey.DOCTOR_NEXT, audience_harness=None, next=after))
    code = EXIT_OK if ok else EXIT_FAILED
    if verbose:
        envelope: dict[str, object] = {
            "ok": ok,
            "targets": targets,
            "harnesses": harness_rows,
            "next": after,
        }
    else:
        failures = [row for row, _ in displayed]
        envelope = {
            "ok": ok,
            "passed": len(ready),
            "failed": len(failures),
            "total": len(targets),
            "next": after,
        }
        if failures:
            envelope["failures"] = failures
    envelope = {"issues": general, **envelope}
    return Outcome(envelope=envelope, text="\n".join(lines), code=code)
