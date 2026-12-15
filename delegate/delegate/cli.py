"""Commands; output is rendered through prompts/."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NoReturn, get_args

from typing_extensions import override

from delegate.prompts.keys import Command, PromptKey
from delegate.prompts.render import render, render_error, render_help
from delegate.types import RUNTIME_MODES, Refusal, SendMode, ThreadId

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from delegate.config import Config
    from delegate.control import Request, Response
    from delegate.delegate import Spawner
    from delegate.harnesses.base import Harnesses
    from delegate.model import Owner, Task
    from delegate.store import Store
    from delegate.types import Approval, Question

PROG = "dg"
SUPERVISE = "supervise"
ROLES = ("implementation", "research", "review", "design", "test", "general")
VERDICTS: Mapping[str, Literal["allow_once", "deny"]] = {"approve": "allow_once", "deny": "deny"}
DURATION_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}
TITLE_CHARS = 60
EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_WAITING, EXIT_TIMEOUT, EXIT_REFUSED = range(6)
SKILLS = Path(__file__).resolve().parents[1] / "skills" / "delegate"
NOTES = "NOTES.md"
COLUMNS = ("ID", "TITLE", "TARGET", "STATUS", "AGE", "HOST", "ASKS")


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
    add("ls").add_argument("--all", action="store_true")
    add("gc").add_argument("--older-than", default="14d")
    add("config").add_argument("action", choices=("check",))
    hook = add("hook")
    hook.add_argument("harness")
    hook.add_argument("event")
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


def refused(refusal: Refusal, audience: str | None, prompts_dir: Path | None) -> Outcome:
    text = render_error(refusal, audience_harness=audience, prompts_dir=prompts_dir)
    error = {"kind": refusal.kind, "message": text.message, "next": text.next}
    line = render(PromptKey.ERROR, audience_harness=audience, prompts_dir=prompts_dir, **error)
    code = EXIT_USAGE if refusal.kind in ("bad_arguments", "input_required") else EXIT_REFUSED
    return Outcome(envelope={"ok": False, "error": error}, text=line, code=code)


def next_command(key: PromptKey, ctx: Context, **fields: str) -> str:
    return render(key, audience_harness=None, prompts_dir=ctx.config.prompts_dir, **fields)


def task_json(task: Task) -> dict[str, object]:
    from delegate.store import task_adapter

    return task_adapter().dump_python(task, mode="json")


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


def read_text(command: str, path: Path | None) -> str | Refusal:
    """The command's text from a file or stdin; refused rather than waiting on a terminal."""
    if path is not None:
        text = path.read_text()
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
    if statuses - {"completed", "starting", "running"}:
        return EXIT_FAILED
    return EXIT_OK


def shown(task: Task) -> Task:
    """A result already pushed is shown as a pointer, so it is never delivered twice."""
    return replace(task, result=None) if task.delivery == "pushed" else task


def delivered(ctx: Context, tasks: Sequence[Task], owner: Owner | None, timed_out: bool) -> Outcome:
    from delegate.delegate import orchestrator_caps, wait_command
    from delegate.prompts.render import render_delivery

    ready = [task for task in tasks if task.status != "running" and task.status != "starting"]
    text = render_delivery(
        [shown(task) for task in ready],
        budget_bytes=ctx.config.limits.result_budget_bytes,
        audience_harness=owner.harness if owner else None,
        prompts_dir=ctx.config.prompts_dir,
    )
    unsettled = [task.id for task in tasks if task.status in ("running", "starting")]
    waiting = [task for task in tasks if task.status == "waiting"]
    if unsettled:
        follow = wait_command(unsettled, orchestrator_caps(owner, ctx.harnesses), ctx.config)
    elif waiting:
        follow = next_command(PromptKey.NEXT_STATUS, ctx, task_id=waiting[0].id)
    else:
        follow = ""
    records = [task_json(shown(task)) for task in tasks]
    envelope = {"ok": True, "tasks": records, "text": text, "timed_out": timed_out, "next": follow}
    lines = "\n\n".join(part for part in (text, follow and f"next: {follow}") if part)
    return Outcome(envelope=envelope, text=lines, code=exit_code(tasks, timed_out))


def agent_owner(ctx: Context) -> Owner | None:
    found = find_owner(ctx)
    return None if isinstance(found, Refusal) else found


def capabilities(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.config import config_dir
    from delegate.delegate import orchestrator_caps, wait_command

    owner = agent_owner(ctx)
    found = rooted(ctx, owner)
    if isinstance(found, Refusal):
        return found
    ctx = found
    caps = orchestrator_caps(owner, ctx.harnesses)
    orchestrator = None
    if owner is not None:
        notes = SKILLS / (owner.harness or "") / NOTES
        orchestrator = {
            "harness": owner.harness,
            "session": owner.session,
            "notes": str(notes) if notes.exists() else None,
            "push": bool(caps and caps.can_receive_push),
            "wait_command": wait_command(["ID"], caps, ctx.config),
        }
    targets = [
        {
            "name": target.name,
            "harness": target.harness,
            "model": target.model,
            "route": target.route,
            "mode_limit": target.mode_limit,
            "ignore_mode_ceiling": target.ignore_mode_ceiling,
            "note": target.note,
        }
        for target in ctx.config.targets.values()
        if target.harness in ctx.harnesses
    ]
    follow = next_command(PromptKey.NEXT_DELEGATE, ctx)
    envelope = {
        "ok": True,
        "orchestrator": orchestrator,
        "targets": targets,
        "harnesses": sorted(ctx.harnesses),
        "unavailable": dict(ctx.config.unavailable),
        "config_dir": str(config_dir(ctx.environ)),
        "next": follow,
    }
    rows = [f"{t['name']}\t{t['harness']}\t{t['model']}\t{t['note']}" for t in targets]
    head = json.dumps(orchestrator) if orchestrator else ""
    return Outcome(envelope=envelope, text="\n".join([head, *rows, f"next: {follow}"]).strip())


def models(args: argparse.Namespace, ctx: Context) -> Outcome:
    from delegate.config import NATIVE_ROUTE, Target
    from delegate.registry import routes

    found = []
    route_map = routes(ctx.config)
    for name, harness in sorted(ctx.harnesses.items()):
        if args.harness and name != args.harness:
            continue
        defaults = ctx.config.harnesses.get(name)
        route = route_map.get(defaults.route if defaults else NATIVE_ROUTE)
        if route is None:
            continue
        model_id = defaults.model if defaults and defaults.model else ""
        probe = Target(name=name, harness=name, model=model_id)
        for model in harness.worker.list_models(route.env(probe)):
            if args.search and args.search.lower() not in model.id.lower():
                continue
            price = None
            if model.price is not None:
                price = {"input": model.price.input, "output": model.price.output}
            found.append(
                {"harness": name, "id": model.id, "endpoint": model.endpoint, "price": price}
            )
    rows = [f"{m['harness']}\t{m['id']}\t{m['endpoint'] or ''}" for m in found]
    return Outcome(envelope={"ok": True, "models": found}, text="\n".join(rows))


def delegate_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate import registry
    from delegate.config import config_dir
    from delegate.delegate import DelegateRequest, advice, delegate, wait
    from delegate.types import RequestId

    owner = find_owner(ctx)
    if isinstance(owner, Refusal):
        return owner
    found = rooted(ctx, owner)
    if isinstance(found, Refusal):
        return found
    ctx = found
    brief = read_text("delegate", args.brief_file)
    if isinstance(brief, Refusal):
        return brief
    if args.target is None and args.harness is None:
        raise BadArguments("TARGET or --harness")
    schema = None
    if args.output_schema is not None:
        schema = load_schema(args.output_schema)
    title = args.title or brief.strip().splitlines()[0][:TITLE_CHARS]
    request = DelegateRequest(
        brief=brief,
        title=title,
        cwd=args.cwd.resolve(),
        target=args.target,
        harness=args.harness,
        model=args.model,
        role=args.role,
        mode=args.mode,
        plan=args.plan,
        max_depth=args.max_depth,
        skills=tuple(args.skill),
        output_schema=schema,
        request_id=RequestId(args.request_id) if args.request_id else None,
    )
    task = delegate(
        request,
        owner=owner,
        config=ctx.config,
        store=ctx.store,
        harnesses=ctx.harnesses,
        routes=registry.routes(ctx.config),
        spawn=registry.spawner(ctx.environ),
        environ=ctx.environ,
        config_dir=config_dir(ctx.environ),
    )
    if isinstance(task, Refusal):
        return task
    if args.wait:
        result = wait([task.id], any_=False, timeout_s=args.timeout, store=ctx.store)
        if isinstance(result, Refusal):
            return result
        return delivered(ctx, result.tasks, owner, result.timed_out)
    if task.status == "failed":
        return delivered(ctx, [task], owner, False)
    line = advice(owner, ctx.harnesses, [task.id], ctx.config)
    from delegate.delegate import orchestrator_caps, wait_command

    follow = wait_command([task.id], orchestrator_caps(owner, ctx.harnesses), ctx.config)
    envelope = {
        "ok": True,
        "task_id": task.id,
        "thread_id": task.thread_id,
        "status": task.status,
        "advice": line,
        "next": follow,
    }
    return Outcome(envelope=envelope, text=f"{task.id}\n{line}")


def load_schema(path: Path) -> Mapping[str, object]:
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import SchemaError

    try:
        schema = json.loads(path.read_text())
        Draft202012Validator.check_schema(schema)
    except (OSError, json.JSONDecodeError, SchemaError) as error:
        raise BadArguments(str(error).splitlines()[0]) from error
    if not isinstance(schema, dict):
        raise BadArguments(str(path))
    return schema


def status_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.delegate import status
    from delegate.prompts.render import render_request

    task = status(ctx.store, args.task_id)
    if isinstance(task, Refusal):
        return task
    thread = ctx.store.thread(task.thread_id)
    owner = agent_owner(ctx)
    audience = owner.harness if owner else None
    asks = [{"request_id": request.request_id, **request_json(request)} for request in task.pending]
    how = [
        render_request(
            task.id, request, audience_harness=audience, prompts_dir=ctx.config.prompts_dir
        )
        for request in task.pending
    ]
    unsettled = task.status in ("starting", "running")
    follow = ""
    if unsettled:
        from delegate.delegate import orchestrator_caps, wait_command

        follow = wait_command([task.id], orchestrator_caps(owner, ctx.harnesses), ctx.config)
    envelope = {
        "ok": True,
        "task": task_json(task),
        "target": thread.target.name,
        "mode_ceiling_ignored": thread.target.ignore_mode_ceiling,
        "pending": asks,
        "next": follow,
    }
    lines = [f"{task.id} {task.status}", *how, task.result or ""]
    code = exit_code([task], False)
    return Outcome(envelope=envelope, text="\n".join(line for line in lines if line), code=code)


def request_json(request: object) -> dict[str, object]:
    from dataclasses import asdict, is_dataclass

    assert is_dataclass(request) and not isinstance(request, type)
    return {"kind": type(request).__name__.lower(), **asdict(request)}


def wait_command_run(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.delegate import wait

    result = wait(args.task_ids, any_=args.any, timeout_s=args.timeout, store=ctx.store)
    if isinstance(result, Refusal):
        return result
    return delivered(ctx, result.tasks, agent_owner(ctx), result.timed_out)


def talk(
    ctx: Context, task: Task, message: Request, resume: Spawner | None = None
) -> Response | Refusal | None:
    import asyncio

    from delegate.delegate import ask

    return asyncio.run(ask(ctx.store, task, message, resume=resume))


def answered(ctx: Context, task: Task, reply: Response | Refusal | None) -> Outcome | Refusal:
    """The supervisor's answer as an outcome; a thread nobody runs has ended."""
    from delegate.delegate import orchestrator_caps, status, wait_command

    if reply is None:
        settled = status(ctx.store, task.id)
        if isinstance(settled, Refusal):
            return settled
        if settled.status in ("starting", "running", "waiting"):
            return Refusal(kind="supervisor_lost", fields={"task_id": task.id, "host": ""})
        return Refusal(kind="thread_ended", fields={"thread_id": task.thread_id})
    if isinstance(reply, Refusal):
        return reply
    if reply.refusal is not None:
        return reply.refusal
    owner = agent_owner(ctx)
    caps = orchestrator_caps(owner, ctx.harnesses)
    if reply.sent is not None:
        task_id = reply.sent.task_id
        follow = wait_command([task_id], caps, ctx.config)
        envelope = {"ok": True, "delivery": reply.sent.delivery, "task_id": task_id, "next": follow}
        return Outcome(envelope=envelope, text=f"{reply.sent.delivery} {task_id}\nnext: {follow}")
    current = reply.task or task
    follow = ""
    if current.status not in ("completed", "failed", "cancelled", "interrupted"):
        follow = wait_command([current.id], caps, ctx.config)
    envelope = {"ok": True, "task": task_json(current), "next": follow}
    text = f"{current.id} {current.status}" + (f"\nnext: {follow}" if follow else "")
    return Outcome(envelope=envelope, text=text, code=exit_code([current], False))


def send_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate import registry
    from delegate.control import SendRequest
    from delegate.delegate import find_task
    from delegate.prompts.render import render_brief

    task = find_task(ctx.store, args.task_id)
    if isinstance(task, Refusal):
        return task
    text = read_text("send", None)
    if isinstance(text, Refusal):
        return text
    thread = ctx.store.thread(task.thread_id)
    owner = agent_owner(ctx)
    if owner is not None:
        text = render_brief(
            "general",
            text,
            harness=owner.harness or "",
            session=owner.session or str(owner.proc.pid),
            audience_harness=thread.target.harness,
            prompts_dir=ctx.config.prompts_dir,
        )
    harness = ctx.harnesses.get(thread.target.harness)
    resumable = (
        harness is not None
        and thread.native_id is not None
        and harness.worker.capabilities(harness.version()).can_resume
    )
    resume = registry.spawner(ctx.environ) if resumable else None
    return answered(ctx, task, talk(ctx, task, SendRequest(text=text, mode=args.mode), resume))


def pick_request(task: Task, named: str | None) -> str | Refusal:
    """The request named, or the only open one; several open ones need a name."""
    if named is not None:
        return named
    open_ids = [request.request_id for request in task.pending]
    if len(open_ids) == 1:
        return open_ids[0]
    if open_ids:
        fields = {"task_id": task.id, "request_ids": ", ".join(open_ids)}
        return Refusal(kind="request_required", fields=fields)
    return Refusal(kind="request_unknown", fields={"task_id": task.id, "request_id": ""})


def answer_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.control import ReplyRequest
    from delegate.delegate import status
    from delegate.types import RequestId

    task = status(ctx.store, args.task_id)
    if isinstance(task, Refusal):
        return task
    request_id = pick_request(task, args.request)
    if isinstance(request_id, Refusal):
        return request_id
    text = None
    if args.option is None:
        text = read_text("answer", None)
        if isinstance(text, Refusal):
            return text
    message = ReplyRequest(request_id=RequestId(request_id), text=text, choice=args.option)
    return answered(ctx, task, talk(ctx, task, message))


def decide_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.control import ReplyRequest
    from delegate.delegate import status
    from delegate.types import RequestId

    task = status(ctx.store, args.task_id)
    if isinstance(task, Refusal):
        return task
    request_id = pick_request(task, args.request)
    if isinstance(request_id, Refusal):
        return request_id
    message = ReplyRequest(request_id=RequestId(request_id), verdict=VERDICTS[args.command])
    return answered(ctx, task, talk(ctx, task, message))


def cancel_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.control import CancelRequest
    from delegate.delegate import status

    task = status(ctx.store, args.task_id)
    if isinstance(task, Refusal):
        return task
    reply = talk(ctx, task, CancelRequest())
    if reply is None:
        settled = status(ctx.store, task.id)
        if isinstance(settled, Refusal):
            return settled
        envelope = {"ok": True, "task": task_json(settled), "next": ""}
        return Outcome(envelope=envelope, text=f"{settled.id} {settled.status}")
    return answered(ctx, task, reply)


def age(seconds: float) -> str:
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if seconds >= size:
            return f"{int(seconds // size)}{unit}"
    return f"{int(seconds)}s"


@dataclass(frozen=True, kw_only=True, slots=True)
class Row:
    """One task as dg ls shows it."""

    task_id: str
    thread_id: str
    parent_thread: str | None
    depth: int
    title: str
    target: str
    harness: str
    model: str
    runtime_mode: str
    interaction_mode: str
    mode_ceiling_ignored: bool
    status: str
    age_s: int
    host: str
    asks: str

    def cells(self) -> tuple[str, ...]:
        task_id = "  " * (self.depth - 1) + self.task_id
        return (
            task_id,
            self.title,
            self.target,
            self.status,
            age(self.age_s),
            self.host,
            self.asks,
        )


def ls_command(args: argparse.Namespace, ctx: Context) -> Outcome:
    from dataclasses import asdict

    from delegate.delegate import root_owner, settle_lost, tree

    listing = ctx.store.tasks()
    owner = None if args.all else agent_owner(ctx)
    shown = listing.tasks if owner is None else tree(ctx.store, root_owner(ctx.store, owner))
    threads = {task.thread_id: ctx.store.thread(task.thread_id) for task in shown}
    now = time.time()
    rows: list[Row] = []
    for found in sorted(shown, key=lambda task: task.created, reverse=True):
        thread = threads[found.thread_id]
        task = settle_lost(ctx.store, found)
        rows.append(
            Row(
                task_id=task.id,
                thread_id=task.thread_id,
                parent_thread=thread.owner.parent_thread,
                depth=thread.depth,
                title=task.title,
                target=thread.target.name,
                harness=thread.target.harness,
                model=thread.target.model,
                runtime_mode=thread.runtime_mode,
                interaction_mode=thread.interaction_mode,
                mode_ceiling_ignored=thread.target.ignore_mode_ceiling,
                status=task.status,
                age_s=round(now - task.created),
                host=task.supervisor.host if task.supervisor else "",
                asks="; ".join(request_text(request) for request in task.pending),
            )
        )
    table = [COLUMNS, *(row.cells() for row in rows)]
    widths = [max(len(line[index]) for line in table) for index in range(len(COLUMNS))]
    text = "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(line, widths, strict=True)).rstrip()
        for line in table
    )
    records = [asdict(row) for row in rows]
    envelope = {"ok": True, "tasks": records, "unreadable": list(listing.unreadable)}
    return Outcome(envelope=envelope, text=text)


def request_text(request: Question | Approval) -> str:
    from delegate.types import Question

    return request.text if isinstance(request, Question) else request.action


def duration_s(text: str) -> float:
    number, unit = text[:-1], text[-1:]
    if unit not in DURATION_UNITS or not number.isdigit():
        raise BadArguments(text)
    return int(number) * DURATION_UNITS[unit]


def gc_command(args: argparse.Namespace, ctx: Context) -> Outcome:
    """Delete threads on this host whose every task settled before the cutoff."""
    from delegate.model import TERMINAL
    from delegate.procs import stop
    from delegate.store import hostname, is_running

    cutoff = time.time() - duration_s(args.older_than)
    by_thread: dict[str, list[Task]] = {}
    for task in ctx.store.tasks().tasks:
        by_thread.setdefault(task.thread_id, []).append(task)
    deleted = []
    for thread_id, tasks in sorted(by_thread.items()):
        newest = max(tasks, key=lambda task: task.created)
        supervisor = newest.supervisor
        if supervisor is not None and (supervisor.host != hostname() or is_running(supervisor)):
            continue
        if newest.created > cutoff or any(task.status not in TERMINAL for task in tasks):
            continue
        stop(ctx.store.procs(ThreadId(thread_id)))
        for task in tasks:
            shutil.rmtree(ctx.store.task_dir(task.id), ignore_errors=True)
        shutil.rmtree(ctx.store.thread_dir(ThreadId(thread_id)), ignore_errors=True)
        deleted.append(thread_id)
    return Outcome(envelope={"ok": True, "deleted": deleted}, text="\n".join(deleted))


def config_command(args: argparse.Namespace, environ: Mapping[str, str]) -> Outcome:
    from delegate.config import check_config, config_path
    from delegate.prompts.render import render_issue

    config, issues = check_config(environ=environ)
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
    outcome = refused(Refusal(kind="config_invalid", fields=fields), None, None)
    return replace(outcome, envelope={**outcome.envelope, "issues": found})


def hook_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    harness = ctx.harnesses.get(args.harness)
    if harness is None:
        return Refusal(kind="unknown_target", fields={"target": args.harness})
    raw = "" if sys.stdin.isatty() else sys.stdin.read()
    payload = json.loads(raw) if raw.strip() else {}
    harness.orchestrator.on_hook(args.event, payload if isinstance(payload, dict) else {})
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
    "gc": gc_command,
    "hook": hook_command,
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
            return emit(refused(ctx, None, None), as_json)
        result = COMMANDS[args.command](args, ctx)
    except BadArguments as error:
        command = next((word for word in args_list if not word.startswith("-")), "")
        fields = {"command": command, "detail": error.detail}
        return emit(refused(Refusal(kind="bad_arguments", fields=fields), None, None), as_json)
    except Exception as error:
        traceback.print_exc()
        fields = {"error": type(error).__name__}
        return emit(refused(Refusal(kind="internal", fields=fields), None, None), as_json)
    if isinstance(result, Refusal):
        return emit(refused(result, None, ctx.config.prompts_dir), as_json)
    return emit(result, as_json)
