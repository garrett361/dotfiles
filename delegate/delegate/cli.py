"""Commands; output is rendered through prompts/."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NoReturn, TypeVar, get_args

from typing_extensions import override

from delegate.prompts.keys import Command, PromptKey
from delegate.prompts.render import render, render_error, render_help
from delegate.types import RUNTIME_MODES, Refusal, SendMode, ThreadId

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine, Mapping, Sequence

    from delegate.config import Config
    from delegate.delegate import Bucket, Services
    from delegate.harnesses.base import Harnesses
    from delegate.machine import Sent
    from delegate.model import Owner, Task
    from delegate.store import Store
    from delegate.types import Approval, Question
    from delegate.usage import UsageTotals

PROG = "dg"
SUPERVISE = "supervise"
ROLES = ("implementation", "research", "review", "design", "test", "general")
VERDICTS: Mapping[str, Literal["allow_once", "deny"]] = {"approve": "allow_once", "deny": "deny"}
DURATION_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}
EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_WAITING, EXIT_TIMEOUT, EXIT_REFUSED = range(6)
USAGE_KINDS = ("bad_arguments", "input_required", "invalid_choice")
UNSETTLED = ("starting", "running")
SKILLS = Path(__file__).resolve().parents[1] / "skills" / "delegate"
NOTES = "NOTES.md"
README = "README.md"
TOTAL = "total"
Result = TypeVar("Result")
COLUMNS = ("ID", "TITLE", "TARGET", "STATUS", "AGE", "USAGE", "HOST", "ASKS")


class BadArguments(Exception):
    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class Parser(argparse.ArgumentParser):
    @override
    def error(self, message: str) -> NoReturn:
        raise BadArguments(message)


@dataclass(frozen=True, kw_only=True, slots=True)
class Outcome:
    """What one command prints: a JSON envelope and its plain-text form, and the exit code."""

    envelope: Mapping[str, object]
    text: str
    code: int = EXIT_OK


def run(awaitable: Coroutine[object, object, Result]) -> Result:
    """Run one operation to completion; dg --help never loads asyncio."""
    import asyncio

    return asyncio.run(awaitable)


def help_text(command: Command) -> str:
    return render_help(command, audience_harness=None, prompts_dir=None)


def summary(command: Command) -> str:
    return help_text(command).split("\n", 1)[0]


def build_parser() -> argparse.ArgumentParser:
    parser = Parser(prog=PROG)
    parser.add_argument("--config-dir", type=Path)
    commands = parser.add_subparsers(dest="command", required=True, parser_class=Parser)

    def add(command: Command) -> argparse.ArgumentParser:
        sub = commands.add_parser(
            command,
            help=summary(command),
            description=help_text(command),
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        sub.add_argument("--json", action="store_true")
        return sub

    add("capabilities")
    models = add("models")
    models.add_argument("--harness")
    models.add_argument("--search")
    delegate = add("delegate")
    delegate.add_argument("target", nargs="?")
    delegate.add_argument("--title")
    delegate.add_argument("--role", choices=ROLES, default="general")
    delegate.add_argument("--cwd", type=Path, default=Path.cwd())
    delegate.add_argument("--mode", choices=RUNTIME_MODES)
    delegate.add_argument("--plan", action="store_true")
    delegate.add_argument("--effort")
    delegate.add_argument("--max-depth", type=int)
    delegate.add_argument("--harness")
    delegate.add_argument("--model")
    delegate.add_argument("--skill", action="append", default=[])
    delegate.add_argument("--output-schema", type=Path)
    delegate.add_argument("--request-id")
    delegate.add_argument("--brief-file", type=Path)
    delegate.add_argument("--wait", action="store_true")
    delegate.add_argument("--timeout", type=float)
    add("status").add_argument("task_id")
    wait = add("wait")
    wait.add_argument("task_ids", nargs="+")
    wait.add_argument("--any", action="store_true")
    wait.add_argument("--timeout", type=float)
    send = add("send")
    send.add_argument("task_id")
    send.add_argument("--mode", choices=get_args(SendMode), default="auto")
    answer = add("answer")
    answer.add_argument("task_id")
    answer.add_argument("--request")
    answer.add_argument("--option")
    for decide in (add("approve"), add("deny")):
        decide.add_argument("task_id")
        decide.add_argument("--request")
    add("cancel").add_argument("task_id")
    route = add("route")
    route.add_argument("action", choices=("start", "stop"))
    route.add_argument("name")
    add("ls").add_argument("--all", action="store_true")
    add("usage").add_argument("--all", action="store_true")
    add("gc").add_argument("--older-than", default="14d")
    add("config").add_argument("action", choices=("check",))
    hook = add("hook")
    hook.add_argument("harness")
    hook.add_argument("event")
    add("mcp")
    return parser


@dataclass(frozen=True, kw_only=True, slots=True)
class Context:
    """What every command reads: environment, config, store and harnesses."""

    environ: Mapping[str, str]
    config: Config
    store: Store
    harnesses: Harnesses


def environment(flag: Path | None) -> dict[str, str]:
    """This process's environment, with the config folder resolved for supervisors and workers."""
    from delegate.config import CONFIG_DIR_ENV, config_dir

    environ = dict(os.environ)
    if flag is not None:
        environ[CONFIG_DIR_ENV] = str(flag.expanduser().resolve())
    elif config_dir(environ).is_dir():
        environ[CONFIG_DIR_ENV] = str(config_dir(environ).resolve())
    return environ


def context(environ: dict[str, str]) -> Context | Refusal:
    from delegate import registry
    from delegate.config import ConfigError, config_path, load_config
    from delegate.prompts.render import render_issue

    try:
        config = load_config(environ=environ)
    except ConfigError as error:
        problem = "; ".join(
            render_issue(issue, audience_harness=None, prompts_dir=None) for issue in error.issues
        )
        fields = {"path": str(config_path(environ)), "problem": problem}
        return Refusal(kind="config_invalid", fields=fields)
    return Context(
        environ=environ,
        config=config,
        store=registry.store(environ),
        harnesses=registry.harnesses(environ),
    )


def rooted(ctx: Context, owner: Owner | None) -> Context | Refusal:
    """Inside a worker, the context with the config its tree started with, whatever the env says."""
    from delegate.config import CONFIG_DIR_ENV

    if owner is None or owner.parent_thread is None:
        return ctx
    recorded = ctx.store.thread(owner.parent_thread).config_dir
    environ = {key: value for key, value in ctx.environ.items() if key != CONFIG_DIR_ENV}
    if recorded is not None:
        environ[CONFIG_DIR_ENV] = str(recorded)
    found = context(environ)
    return found if isinstance(found, Refusal) else replace(found, harnesses=ctx.harnesses)


def find_owner(ctx: Context) -> Owner | Refusal:
    from delegate.owner import find_owner as find

    return find(ctx.harnesses, ctx.store, ctx.environ)


def agent_owner(ctx: Context) -> Owner | None:
    found = find_owner(ctx)
    return None if isinstance(found, Refusal) else found


def error_outcome(refusal: Refusal, prompts_dir: Path | None, next_command: str | None) -> Outcome:
    text = render_error(refusal, audience_harness=None, prompts_dir=prompts_dir)
    after = text.next if next_command is None else next_command
    error = {"kind": refusal.kind, "message": text.message, "next": after}
    line = render(PromptKey.ERROR, audience_harness=None, prompts_dir=prompts_dir, **error)
    code = EXIT_USAGE if refusal.kind in USAGE_KINDS else EXIT_REFUSED
    return Outcome(envelope={"ok": False, "error": error}, text=line, code=code)


def say(ctx: Context, key: PromptKey, **fields: object) -> str:
    return render(key, audience_harness=None, prompts_dir=ctx.config.prompts_dir, **fields)


def task_json(task: Task) -> dict[str, object]:
    from delegate.store import task_adapter

    return task_adapter().dump_python(task, mode="json")


def read_text(command: str, path: Path | None) -> str | Refusal:
    """The command's text from a file or stdin; refused rather than waiting on a terminal."""
    if path is not None:
        try:
            text = path.read_text()
        except OSError as error:
            raise BadArguments(f"{path}: {error.strerror}") from error
    elif sys.stdin.isatty():
        text = ""
    else:
        text = sys.stdin.read()
    if not text.strip():
        return Refusal(kind="input_required", fields={"command": command})
    return text


def exit_code(tasks: Sequence[Task], timed_out: bool) -> int:
    statuses = {task.status for task in tasks}
    if "waiting" in statuses:
        return EXIT_WAITING
    if timed_out:
        return EXIT_TIMEOUT
    if statuses - {"completed", *UNSETTLED}:
        return EXIT_FAILED
    return EXIT_OK


def wakes(ctx: Context, owner: Owner | None) -> bool:
    from delegate.delegate import orchestrator_caps

    caps = orchestrator_caps(owner, ctx.harnesses)
    return caps is not None and caps.can_receive_push


def wait_for(ctx: Context, owner: Owner | None, task_ids: Sequence[str]) -> str:
    from delegate.delegate import orchestrator_caps, wait_command

    return wait_command(task_ids, orchestrator_caps(owner, ctx.harnesses), ctx.config)


def follow(ctx: Context, owner: Owner | None, tasks: Sequence[Task]) -> str:
    """The next command after reading tasks: answer, wait, or retry a rejected result."""
    from delegate.types import Question

    for task in tasks:
        for request in task.pending:
            if isinstance(request, Question):
                return say(
                    ctx, PromptKey.NEXT_ANSWER, task_id=task.id, request_id=request.request_id
                )
            return say(ctx, PromptKey.NEXT_STATUS, task_id=task.id)
    unsettled = [task.id for task in tasks if task.status in UNSETTLED]
    if unsettled:
        return wait_for(ctx, owner, unsettled)
    rejected = [task.id for task in tasks if task.failure == "output_invalid"]
    if rejected:
        return say(ctx, PromptKey.NEXT_SEND, task_id=rejected[0])
    return ""


def compact(count: int) -> str:
    for size, suffix in ((1_000_000, "M"), (1_000, "k")):
        if count >= size:
            return f"{count / size:.1f}{suffix}"
    return str(count)


def usage_field(ctx: Context, usage: UsageTotals) -> str:
    tokens = compact(usage.input_tokens + usage.output_tokens)
    cost, notional = f"{usage.cost_usd:.2f}", f"{usage.notional_usd:.2f}"
    return say(ctx, PromptKey.TASK_USAGE, tokens=tokens, cost_usd=cost, notional_usd=notional)


def usage_row(ctx: Context, label: str, bucket: Bucket) -> str:
    usage = bucket.usage
    flags = ""
    if usage.unpriced_turns or usage.incomplete_turns:
        flags = say(
            ctx,
            PromptKey.USAGE_FLAGS,
            unpriced=usage.unpriced_turns,
            incomplete=usage.incomplete_turns,
        )
    return say(
        ctx,
        PromptKey.USAGE_ROW,
        label=label,
        tasks=bucket.tasks,
        turns=usage.turns,
        input_tokens=usage.input_tokens,
        cache_read_tokens=usage.cache_read_tokens,
        cache_write_tokens=usage.cache_write_tokens,
        output_tokens=usage.output_tokens,
        reasoning_tokens=usage.reasoning_tokens,
        cost_usd=f"{usage.cost_usd:.4f}",
        notional_usd=f"{usage.notional_usd:.4f}",
        flags=flags,
    )


def bucket_json(bucket: Bucket) -> dict[str, object]:
    return {
        "harness": bucket.harness,
        "model": bucket.model,
        "tasks": bucket.tasks,
        **asdict(bucket.usage),
    }


def explained(ctx: Context, owner: Owner | None, tasks: Sequence[Task]) -> str:
    """The tasks as their reader gets them: results, open requests and rejected output."""
    from delegate.delegate import delivered
    from delegate.prompts.render import render_delivery

    ready = [delivered(task) for task in tasks if task.status not in UNSETTLED]
    parts = [
        render_delivery(
            ready,
            budget_bytes=ctx.config.limits.result_budget_bytes,
            audience_harness=owner.harness if owner else None,
            prompts_dir=ctx.config.prompts_dir,
        )
    ]
    for task in ready:
        rejected = ctx.store.rejected(task.id)
        if task.failure == "output_invalid" and rejected is not None:
            parts.append(
                say(
                    ctx,
                    PromptKey.OUTPUT_INVALID,
                    task_id=task.id,
                    output=rejected.get("output") or "",
                    problem=rejected.get("problem") or "",
                )
            )
    return "\n\n".join(part for part in parts if part)


def tasks_outcome(
    ctx: Context, owner: Owner | None, tasks: Sequence[Task], timed_out: bool
) -> Outcome:
    from delegate.delegate import delivered

    text = explained(ctx, owner, tasks)
    after = follow(ctx, owner, tasks)
    records = [
        {**task_json(delivered(task)), "rejected": ctx.store.rejected(task.id)} for task in tasks
    ]
    envelope = {"ok": True, "tasks": records, "text": text, "timed_out": timed_out, "next": after}
    lines = "\n\n".join(part for part in (text, after and f"next: {after}") if part)
    return Outcome(envelope=envelope, text=lines, code=exit_code(tasks, timed_out))


def parse_effort(raw: str | None) -> str | int | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        raise BadArguments("--effort")
    if text.isdecimal() or (text.startswith("-") and text[1:].isdecimal()):
        return int(text)
    return text


def capabilities(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate import registry
    from delegate.config import ConfigIssue, config_dir
    from delegate.delegate import (
        available_targets,
        config_issues,
        orchestrator_caps,
        resolve_effort,
        target_efforts,
    )
    from delegate.harnesses.base import EffortDiscoveryError
    from delegate.prompts.render import render_issue

    owner = agent_owner(ctx)
    found = rooted(ctx, owner)
    if isinstance(found, Refusal):
        return found
    ctx = found
    caps = orchestrator_caps(owner, ctx.harnesses)
    folder = config_dir(ctx.environ)
    readme = folder / README
    orchestrator = None
    if owner is not None:
        notes = SKILLS / (owner.harness or "") / NOTES
        orchestrator = {
            "harness": owner.harness,
            "session": owner.session,
            "notes": str(notes) if notes.exists() else None,
            "push": bool(caps and caps.can_receive_push),
            "wait_command": wait_for(ctx, owner, ["ID"]),
        }
    issues = list(config_issues(ctx.config, ctx.harnesses))
    route_map = registry.routes(ctx.config, ctx.environ)
    targets = []
    target_lines: list[str] = []
    for target in available_targets(ctx.config, ctx.harnesses):
        effort_error: str | None = None
        try:
            accepted = target_efforts(target, ctx.harnesses, route_map)
        except EffortDiscoveryError as error:
            accepted = None
            effort_error = error.detail
            issues.append(
                ConfigIssue(
                    kind="invalid_value",
                    where=f"targets.{target.name}.effort",
                    detail=error.detail,
                )
            )
        else:
            if target.effort is not None:
                checked = resolve_effort(target.effort, target, accepted)
                if isinstance(checked, Refusal):
                    issues.append(
                        ConfigIssue(
                            kind="invalid_value",
                            where=f"targets.{target.name}.effort",
                            detail=f"{target.effort} not in {checked.fields['accepted']}",
                        )
                    )
        effective_mode = target.mode or target.mode_limit
        targets.append(
            {
                "name": target.name,
                "harness": target.harness,
                "model": target.model,
                "route": target.route,
                "mode": target.mode,
                "mode_limit": target.mode_limit,
                "effective_mode": effective_mode,
                "effort": target.effort,
                "accepted_efforts": None if accepted is None else list(accepted),
                "effort_error": effort_error,
                "note": target.note,
            }
        )
        parts = [target.name, target.harness, target.model]
        if target.mode is not None:
            parts.append(f"mode={effective_mode}")
        if target.effort is not None:
            parts.append(f"effort={target.effort}")
        if accepted:
            parts.append(f"efforts={','.join(str(v) for v in accepted)}")
        elif effort_error is not None:
            parts.append(f"effort_error={effort_error}")
        if target.note:
            parts.append(target.note)
        target_lines.append("  " + "  ".join(parts))
    unavailable = {
        issue.where: render_issue(issue, audience_harness=None, prompts_dir=None)
        for issue in issues
    }
    after = say(ctx, PromptKey.NEXT_DELEGATE)
    envelope = {
        "ok": True,
        "orchestrator": orchestrator,
        "targets": targets,
        "harnesses": sorted(ctx.harnesses),
        "unavailable": unavailable,
        "config_dir": str(folder),
        "config_readme": str(readme) if readme.is_file() else None,
        "next": after,
    }
    lines = [f"config: {folder}"]
    if readme.is_file():
        lines.append(f"readme: {readme}")
    if owner is not None and orchestrator is not None:
        lines.append(f"orchestrator: {owner.harness} session={owner.session}")
        lines.append(f"notes: {orchestrator['notes'] or '-'}")
        lines.append(f"push: {'yes' if orchestrator['push'] else 'no'}")
        lines.append(f"wait: {orchestrator['wait_command']}")
    lines.append("targets:")
    lines += target_lines
    lines += [f"unavailable: {message}" for message in unavailable.values()]
    lines.append(f"next: {after}")
    return Outcome(envelope=envelope, text="\n".join(lines))


def models(args: argparse.Namespace, ctx: Context) -> Outcome:
    from delegate.config import NATIVE_ROUTE, Target
    from delegate.registry import routes
    from delegate.routes.base import RouteDown, RouteEnv

    found = []
    route_map = routes(ctx.config, ctx.environ)
    for name, harness in sorted(ctx.harnesses.items()):
        if args.harness and name != args.harness:
            continue
        defaults = ctx.config.harnesses.get(name)
        route = route_map.get(defaults.route if defaults else NATIVE_ROUTE)
        if route is None:
            continue
        model_id = defaults.model if defaults and defaults.model else ""
        probe = Target(name=name, harness=name, model=model_id)
        try:
            route_env = route.env(probe)
        except RouteDown:
            route_env = RouteEnv()
        for model in harness.worker.list_models(route_env):
            if args.search and args.search.lower() not in model.id.lower():
                continue
            price = None
            if model.price is not None:
                price = {"input": model.price.input, "output": model.price.output}
            found.append(
                {
                    "harness": name,
                    "id": model.id,
                    "endpoint": model.endpoint,
                    "price": price,
                }
            )
    rows = [
        "\t".join(
            [
                str(m["harness"]),
                str(m["id"]),
                str(m["endpoint"] or ""),
            ]
        ).rstrip("\t")
        for m in found
    ]
    return Outcome(envelope={"ok": True, "models": found}, text="\n".join(rows))


def load_schema(path: Path) -> Mapping[str, object]:
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import SchemaError

    try:
        schema = json.loads(path.read_text())
        Draft202012Validator.check_schema(schema)
    except (OSError, json.JSONDecodeError, SchemaError) as error:
        raise BadArguments(f"{path}: {str(error).splitlines()[0]}") from error
    if not isinstance(schema, dict):
        raise BadArguments(str(path))
    return schema


def delegate_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.delegate import DelegateRequest, advice, delegate, title_of, wait
    from delegate.types import RequestId

    owner = find_owner(ctx)
    if isinstance(owner, Refusal):
        return owner
    found = rooted(ctx, owner)
    if isinstance(found, Refusal):
        return found
    ctx = found
    if args.target is None and args.harness is None:
        raise BadArguments(PROG)
    brief = read_text("delegate", args.brief_file)
    if isinstance(brief, Refusal):
        return brief
    schema = load_schema(args.output_schema) if args.output_schema is not None else None
    title = args.title or title_of(brief)
    request = DelegateRequest(
        brief=brief,
        title=title,
        cwd=args.cwd.resolve(),
        target=args.target,
        harness=args.harness,
        model=args.model,
        role=args.role,
        mode=args.mode,
        interaction_mode="plan" if args.plan else None,
        effort=parse_effort(args.effort),
        max_depth=args.max_depth,
        skills=tuple(args.skill),
        output_schema=schema,
        request_id=RequestId(args.request_id) if args.request_id else None,
    )
    task = run(delegate(request, owner=owner, services=services_for(ctx)))
    if isinstance(task, Refusal):
        return task
    if args.wait:
        result = run(wait(ctx.store, [task.id], any_=False, timeout_s=args.timeout))
        if isinstance(result, Refusal):
            return result
        return tasks_outcome(ctx, owner, result.tasks, result.timed_out)
    if task.status == "failed":
        return tasks_outcome(ctx, owner, [task], False)
    line = advice(owner, ctx.harnesses, [task.id], ctx.config)
    after = "" if wakes(ctx, owner) else wait_for(ctx, owner, [task.id])
    envelope = {
        "ok": True,
        "task_id": task.id,
        "thread_id": task.thread_id,
        "status": task.status,
        "advice": line,
        "next": after,
    }
    return Outcome(envelope=envelope, text=f"{task.id}\n{line}")


def request_json(request: Question | Approval) -> dict[str, object]:
    return {"kind": type(request).__name__.lower(), **asdict(request)}


def status_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.delegate import status

    task = status(ctx.store, args.task_id)
    if isinstance(task, Refusal):
        return task
    thread = ctx.store.thread(task.thread_id)
    owner = agent_owner(ctx)
    text = explained(ctx, owner, [task]) if task.status not in UNSETTLED else ""
    head = f"{task.id} {task.status} {usage_field(ctx, task.usage)}"
    after = follow(ctx, owner, [task])
    envelope = {
        "ok": True,
        "task": task_json(task),
        "target": thread.target.name,
        "pinned_mode": thread.target.mode,
        "pending": [request_json(request) for request in task.pending],
        "rejected": ctx.store.rejected(task.id),
        "next": after,
    }
    result = task.result if task.result and task.delivery == "pushed" else ""
    lines = [head, text, result, after and f"next: {after}"]
    return Outcome(
        envelope=envelope,
        text="\n\n".join(line for line in lines if line),
        code=exit_code([task], False),
    )


def wait_command_run(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.delegate import wait

    result = run(wait(ctx.store, args.task_ids, any_=args.any, timeout_s=args.timeout))
    if isinstance(result, Refusal):
        return result
    return tasks_outcome(ctx, agent_owner(ctx), result.tasks, result.timed_out)


def answered(ctx: Context, owner: Owner | None, reply: Sent | Task | Refusal) -> Outcome | Refusal:
    """A supervisor's answer to send, answer, approve, deny or cancel, as an outcome."""
    from delegate.machine import Sent

    if isinstance(reply, Refusal):
        return reply
    if isinstance(reply, Sent):
        after = "" if wakes(ctx, owner) else wait_for(ctx, owner, [reply.task_id])
        envelope = {"ok": True, "delivery": reply.delivery, "task_id": reply.task_id, "next": after}
        text = f"{reply.delivery} {reply.task_id}" + (f"\nnext: {after}" if after else "")
        return Outcome(envelope=envelope, text=text)
    after = follow(ctx, owner, [reply])
    if reply.status in UNSETTLED and wakes(ctx, owner):
        after = ""
    envelope = {"ok": True, "task": task_json(reply), "next": after}
    text = f"{reply.id} {reply.status}" + (f"\nnext: {after}" if after else "")
    return Outcome(envelope=envelope, text=text)


def send_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.delegate import send

    text = read_text("send", None)
    if isinstance(text, Refusal):
        return text
    owner = agent_owner(ctx)
    reply = run(send(args.task_id, text, args.mode, owner=owner, services=services_for(ctx)))
    return answered(ctx, owner, reply)


def answer_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.delegate import answer

    text = None
    if args.option is None:
        text = read_text("answer", None)
        if isinstance(text, Refusal):
            return text
    reply = run(answer(ctx.store, args.task_id, args.request, text, args.option))
    return answered(ctx, agent_owner(ctx), reply)


def decide_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.delegate import decide

    reply = run(decide(ctx.store, args.task_id, args.request, VERDICTS[args.command]))
    return answered(ctx, agent_owner(ctx), reply)


def cancel_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.delegate import cancel

    return answered(ctx, agent_owner(ctx), run(cancel(ctx.store, args.task_id)))


def age(seconds: float) -> str:
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if seconds >= size:
            return f"{int(seconds // size)}{unit}"
    return f"{int(seconds)}s"


def request_text(request: Question | Approval) -> str:
    from delegate.types import Question

    return request.text if isinstance(request, Question) else request.action


def ls_command(args: argparse.Namespace, ctx: Context) -> Outcome:
    from delegate.delegate import listed, usage

    owner = None if args.all else agent_owner(ctx)
    entries, unreadable = listed(ctx.store, owner)
    now = time.time()
    rows = [
        {
            "task_id": task.id,
            "thread_id": task.thread_id,
            "parent_thread": thread.owner.parent_thread,
            "depth": thread.depth,
            "title": task.title,
            "target": thread.target.name,
            "harness": thread.target.harness,
            "model": thread.target.model,
            "runtime_mode": thread.runtime_mode,
            "interaction_mode": thread.interaction_mode,
            "pinned_mode": thread.target.mode,
            "status": task.status,
            "age_s": round(now - task.created),
            "usage": asdict(task.usage),
            "host": task.supervisor.host if task.supervisor else "",
            "asks": "; ".join(request_text(request) for request in task.pending),
        }
        for task, thread in entries
    ]
    cells = [
        (
            "  " * (thread.depth - 1) + task.id,
            task.title,
            thread.target.name,
            task.status,
            age(now - task.created),
            usage_field(ctx, task.usage),
            task.supervisor.host if task.supervisor else "",
            "; ".join(request_text(request) for request in task.pending),
        )
        for task, thread in entries
    ]
    table = [COLUMNS, *cells]
    widths = [max(len(line[index]) for line in table) for index in range(len(COLUMNS))]
    lines = [
        "  ".join(cell.ljust(width) for cell, width in zip(line, widths, strict=True)).rstrip()
        for line in table
    ]
    total, _ = usage(ctx.store, owner)
    lines.append(usage_row(ctx, TOTAL, total))
    envelope = {
        "ok": True,
        "tasks": rows,
        "total": bucket_json(total),
        "unreadable": list(unreadable),
    }
    return Outcome(envelope=envelope, text="\n".join(lines))


def usage_command(args: argparse.Namespace, ctx: Context) -> Outcome:
    from delegate.delegate import usage

    owner = None if args.all else agent_owner(ctx)
    total, buckets = usage(ctx.store, owner)
    lines = [usage_row(ctx, TOTAL, total)]
    lines += [usage_row(ctx, f"{b.harness}/{b.model}", b) for b in buckets]
    envelope = {
        "ok": True,
        "total": bucket_json(total),
        "buckets": [bucket_json(bucket) for bucket in buckets],
    }
    return Outcome(envelope=envelope, text="\n".join(lines))


def duration_s(text: str) -> float:
    number, unit = text[:-1], text[-1:]
    if unit not in DURATION_UNITS or not number.isdigit():
        raise BadArguments(text)
    return int(number) * DURATION_UNITS[unit]


def gc_command(args: argparse.Namespace, ctx: Context) -> Outcome:
    from delegate.delegate import collect

    deleted = collect(ctx.store, duration_s(args.older_than))
    return Outcome(envelope={"ok": True, "deleted": deleted}, text="\n".join(deleted))


def config_command(args: argparse.Namespace, environ: Mapping[str, str]) -> Outcome:
    from delegate import registry
    from delegate.config import ConfigIssue, check_config, config_path
    from delegate.delegate import target_effort_issues
    from delegate.prompts.render import render_issue

    config, issues = check_config(environ=environ)
    if config is not None:
        harnesses = registry.harnesses(environ)
        routes = registry.routes(config, environ)
        issues = (
            *issues,
            *(
                ConfigIssue(kind="unknown_harness", where=f"targets.{name}", detail=target.harness)
                for name, target in config.targets.items()
                if target.harness not in harnesses
            ),
            *target_effort_issues(config, harnesses, routes),
        )
    prompts_dir = config.prompts_dir if config else None
    found = [
        {
            "kind": issue.kind,
            "where": issue.where,
            "message": render_issue(issue, audience_harness=None, prompts_dir=prompts_dir),
        }
        for issue in issues
    ]
    text = "\n".join(f"{issue['kind']}: {issue['message']}" for issue in found)
    if config is not None:
        return Outcome(envelope={"ok": True, "issues": found}, text=text)
    problem = "; ".join(str(issue["message"]) for issue in found)
    fields = {"path": str(config_path(environ)), "problem": problem}
    failed = error_outcome(Refusal(kind="config_invalid", fields=fields), None, "")
    return replace(failed, envelope={**failed.envelope, "issues": found})


def route_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    """Start or stop a configured route's translator, which records its pid and port."""
    from delegate import registry
    from delegate.routes.base import RouteDown

    route = registry.routes(ctx.config, ctx.environ).get(args.name)
    if route is None:
        return Refusal(kind="bad_arguments", fields={"detail": args.name})
    if args.action == "stop":
        stopped = route.stop()
        return Outcome(envelope={"ok": True, "route": args.name, "stopped": stopped}, text="")
    try:
        started = route.start()
    except RouteDown:
        return Refusal(kind="route_down", fields={"route": args.name})
    if started is None:
        return Refusal(kind="bad_arguments", fields={"detail": args.name})
    pid, port = started.pid, started.port
    envelope = {"ok": True, "route": args.name, "pid": pid, "port": port}
    return Outcome(envelope=envelope, text=f"{args.name}\t{pid or ''}\t{port or ''}")


def hook_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    harness = ctx.harnesses.get(args.harness)
    if harness is None:
        return Refusal(kind="unknown_target", fields={"target": args.harness})
    raw = "" if sys.stdin.isatty() else sys.stdin.read()
    payload = json.loads(raw) if raw.strip() else {}
    harness.orchestrator.on_hook(args.event, payload if isinstance(payload, dict) else {})
    return Outcome(envelope={"ok": True}, text="")


def services_for(ctx: Context) -> Services:
    from delegate import registry
    from delegate.config import config_dir
    from delegate.delegate import Services

    return Services(
        config=ctx.config,
        store=ctx.store,
        harnesses=ctx.harnesses,
        routes=registry.routes(ctx.config, ctx.environ),
        spawn=registry.spawner(ctx.environ),
        environ=ctx.environ,
        config_dir=config_dir(ctx.environ),
    )


def mcp_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.mcp_server import serve
    from delegate.owner import server_owner

    owner = server_owner(ctx.harnesses, ctx.store, ctx.environ)
    if isinstance(owner, Refusal):
        return owner
    found = rooted(ctx, owner)
    if isinstance(found, Refusal):
        return found
    run(serve(services_for(found), owner))
    return Outcome(envelope={"ok": True}, text="")


COMMANDS: Mapping[str, Callable[[argparse.Namespace, Context], Outcome | Refusal]] = {
    "capabilities": capabilities,
    "models": models,
    "delegate": delegate_command,
    "status": status_command,
    "wait": wait_command_run,
    "send": send_command,
    "answer": answer_command,
    "approve": decide_command,
    "deny": decide_command,
    "cancel": cancel_command,
    "ls": ls_command,
    "usage": usage_command,
    "gc": gc_command,
    "route": route_command,
    "hook": hook_command,
    "mcp": mcp_command,
}


def supervise(argv: list[str]) -> int:
    from delegate import registry
    from delegate.config import load_config
    from delegate.supervisor import run

    parser = Parser(prog=SUPERVISE)
    parser.add_argument("thread_id")
    parser.add_argument("--ready-fd", type=int)
    args = parser.parse_args(argv)
    environ = dict(os.environ)
    deps = registry.deps(environ, load_config(environ=environ))
    return run(ThreadId(args.thread_id), deps, args.ready_fd)


def emit(outcome: Outcome, as_json: bool) -> int:
    if as_json:
        print(json.dumps(outcome.envelope))
    elif outcome.text:
        stream = sys.stdout if outcome.envelope.get("ok") else sys.stderr
        print(outcome.text, file=stream)
    return outcome.code


def main(argv: list[str] | None = None) -> int:
    args_list = sys.argv[1:] if argv is None else argv
    if args_list[:1] == [SUPERVISE]:
        return supervise(args_list[1:])
    as_json = "--json" in args_list
    try:
        args = build_parser().parse_args(args_list)
        if args.command == "config":
            return emit(config_command(args, environment(args.config_dir)), as_json)
        ctx = context(environment(args.config_dir))
        if isinstance(ctx, Refusal):
            return emit(error_outcome(ctx, None, None), as_json)
        result = COMMANDS[args.command](args, ctx)
    except BadArguments as error:
        refusal = Refusal(kind="bad_arguments", fields={"detail": error.detail})
        return emit(error_outcome(refusal, None, None), as_json)
    except Exception as error:
        traceback.print_exc()
        refusal = Refusal(kind="internal", fields={"error": type(error).__name__})
        return emit(error_outcome(refusal, None, None), as_json)
    if isinstance(result, Refusal):
        return emit(error_outcome(result, ctx.config.prompts_dir, None), as_json)
    return emit(result, as_json)
