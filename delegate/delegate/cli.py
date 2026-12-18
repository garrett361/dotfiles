"""Commands; output is rendered through prompts/."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NoReturn, TextIO, assert_never, cast, get_args

from typing_extensions import override

from delegate.output import (
    EXIT_FAILED,
    EXIT_OK,
    EXIT_REFUSED,
    EXIT_TIMEOUT,
    EXIT_USAGE,
    EXIT_WAITING,
    Context,
    Outcome,
    emit,
    encode,
    error_outcome,
    exit_code,
    observation,
    observations,
    output_fields,
    reply_outcome,
    run,
)
from delegate.prompts.keys import SETTINGS_OPTION, Command, PromptKey
from delegate.prompts.render import render, render_guide, render_help, render_quickstart
from delegate.types import (
    DURATION_UNITS,
    BadArguments,
    Permissions,
    Refusal,
    ThreadId,
    task_duration,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from delegate.config import ConfigIssue
    from delegate.model import Owner
    from delegate.tasks import Services
    from delegate.types import TaskId

PROG = "dg"
SUPERVISE = "supervise"
VERDICTS: Mapping[str, Literal["allow_once", "deny"]] = {"approve": "allow_once", "deny": "deny"}
WATCH_SLEEP_S = 0.25
WATCH_RECENT = 20


def positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise BadArguments(f"--limit={value}") from error
    if parsed < 1:
        raise BadArguments(f"--limit={value}")
    return parsed


class Parser(argparse.ArgumentParser):
    verbose_help: bool = False

    @override
    def format_help(self) -> str:
        if self.prog == PROG:
            guide = render_guide() if self.verbose_help else render_quickstart()
            return f"{guide}\n\n{self.format_usage()}"
        if self.verbose_help:
            return super().format_help()
        usage_line = self.format_usage().rstrip()
        summary = (self.description or "").splitlines()[0] if self.description else ""
        parts = [usage_line]
        if summary:
            parts.append(summary)
        parts.append(f"{self.prog} --help --verbose")
        return "\n\n".join(parts) + "\n"

    @override
    def error(self, message: str) -> NoReturn:
        raise BadArguments(message)


def help_text(command: Command) -> str:
    return render_help(command, audience_harness=None)


def add_output_options(parser: argparse.ArgumentParser, command: Command) -> None:
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    if command == "capabilities":
        parser.add_argument("--target")
        parser.add_argument("--fields")
    elif command == "ls":
        from delegate.model import Status

        parser.add_argument("--status", choices=get_args(Status))
        parser.add_argument("--target")
        parser.add_argument("--limit", type=positive_int)


def build_parser(*, verbose_help: bool = False) -> argparse.ArgumentParser:
    parser = Parser(prog=PROG, allow_abbrev=False)
    parser.verbose_help = verbose_help
    parser.add_argument("--config-dir", type=Path)
    parser.add_argument("--verbose", action="store_true")
    commands = parser.add_subparsers(dest="command", required=True, parser_class=Parser)

    def add(command: Command) -> argparse.ArgumentParser:
        sub = commands.add_parser(
            command,
            allow_abbrev=False,
            description=help_text(command),
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        sub.verbose_help = verbose_help
        add_output_options(sub, command)
        return sub

    skills = add("skills")
    skills.add_argument("--install", action="store_true")
    skills.add_argument("--dir", type=Path)
    skills.add_argument(SETTINGS_OPTION, dest="settings", type=Path)
    add("capabilities")
    delegate = add("start")
    delegate.add_argument("targets", nargs="+")
    delegate.add_argument("--title")
    delegate.add_argument("--group")
    delegate.add_argument("--cwd", type=Path, default=Path.cwd())
    delegate.add_argument("--permissions", choices=get_args(Permissions))
    delegate.add_argument("--effort")
    delegate.add_argument("--max-depth", type=int)
    delegate.add_argument("--output-schema", type=Path)
    delegate.add_argument("--request-id")
    delegate.add_argument("--brief-file", type=Path, action="append")
    delegate.add_argument("--deadline", type=task_duration)
    status = add("status")
    status.add_argument("task_id", metavar="TASK_ID")
    status.add_argument("--fields")
    messages = add("messages")
    messages._negative_number_matcher = re.compile(r"^-\d+(?::(?:-?\d*)?(?::(?:-?\d*)?)?)?$")
    messages.add_argument("task_id", metavar="TASK_ID")
    messages.add_argument("slice", nargs="?", default=":")
    watch = add("watch")
    watch.add_argument("task_id", metavar="WORKER_ID")
    wait = add("wait")
    wait.add_argument("task_ids", nargs="*", metavar="TASK_ID")
    wait.add_argument("--all", action="store_true")
    wait.add_argument("--timeout", type=task_duration)
    wait.add_argument("--group")
    wait.add_argument("--fields")
    wait.add_argument("--tree", action="store_true")
    send = add("queue")
    send.add_argument("task_id", metavar="WORKER_ID")
    send.add_argument("--adopt", action="store_true")
    send.add_argument("--request-id")
    send.add_argument("--brief-file", type=Path, action="append")
    send.add_argument("--output-schema", type=Path)
    steer = add("steer")
    steer.add_argument("task_id", metavar="WORKER_ID")
    steer.add_argument("--request-id")
    steer.add_argument("--brief-file", type=Path, action="append")
    answer = add("answer")
    answer.add_argument("task_id", metavar="WORKER_ID")
    answer.add_argument("--request")
    answer.add_argument("--option")
    answer.add_argument("--brief-file", type=Path, action="append")
    for decide in (add("approve"), add("deny")):
        decide.add_argument("task_id", metavar="WORKER_ID")
        decide.add_argument("--request")
    for verb in ("cancel", "close"):
        command = add(verb)
        command.add_argument(
            "task_id", nargs="?", metavar="WORKER_ID" if verb == "close" else "TASK_ID"
        )
        command.add_argument("--group")
    ls = add("ls")
    ls.add_argument("--fields")
    ls.add_argument("--pending", action="store_true")
    ls.add_argument("--all", action="store_true")
    group = add("group")
    group.add_argument("group", metavar="NAME")
    group.add_argument("--fields")
    usage = add("usage")
    selection = usage.add_mutually_exclusive_group()
    selection.add_argument("--all", action="store_true")
    selection.add_argument("--session", action="store_true")
    selection.add_argument("--group")
    gc = commands.add_parser(
        "gc",
        allow_abbrev=False,
        description=help_text("gc"),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    gc.verbose_help = verbose_help
    gc_sub = gc.add_subparsers(dest="gc_target", required=True, parser_class=Parser)

    def add_gc(name: str) -> argparse.ArgumentParser:
        sub = gc_sub.add_parser(
            name,
            allow_abbrev=False,
            description=help_text("gc"),
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        sub.verbose_help = verbose_help
        add_output_options(sub, "gc")
        sub.add_argument("--apply", action="store_true")
        return sub

    gc_threads = add_gc("threads")
    gc_threads.add_argument("--older-than", default="14d")
    add_gc("scratch")
    gc_metrics = add_gc("metrics")
    gc_metrics.add_argument("--older-than", required=True)
    doctor = add("doctor")
    doctor.add_argument("targets", nargs="*")
    hook = add("hook")
    hook.add_argument("harness")
    hook.add_argument("event")
    return parser


def environment(flag: Path | None) -> dict[str, str]:
    """This process's environment, with the config folder resolved for supervisors and workers."""
    from delegate.config import CONFIG_DIR_ENV, config_dir

    environ = dict(os.environ)
    if flag is not None:
        environ[CONFIG_DIR_ENV] = str(flag.expanduser().resolve())
    elif config_dir(environ).is_dir():
        environ[CONFIG_DIR_ENV] = str(config_dir(environ).resolve())
    return environ


def context(environ: dict[str, str], *, doctor: bool = False) -> Context | Outcome:
    from delegate import registry
    from delegate.config import check_config
    from delegate.control import runtime_refusal
    from delegate.prompts.render import render_issue

    config, issues = check_config(environ=environ)
    if config is None:
        errors = tuple(
            error_outcome(
                Refusal(
                    kind="config_invalid",
                    fields={
                        "path": issue.where,
                        "problem": f"{issue.kind}: {render_issue(issue, audience_harness=None)}",
                    },
                ),
                render(PromptKey.DOCTOR_HELP, audience_harness=None) if doctor else None,
            ).refusals[0]
            for issue in issues
            if issue.refuses
        )
        return Outcome(refusals=errors, code=EXIT_REFUSED)
    store = registry.store(environ)
    blocked = runtime_refusal(store.root, environ)
    if blocked is not None:
        return error_outcome(blocked, None)
    return Context(
        environ=environ,
        config=config,
        store=store,
        harnesses=registry.harnesses(environ),
        issues=issues,
    )


def rooted(ctx: Context, owner: Owner | None, *, doctor: bool = False) -> Context | Outcome:
    """Inside a worker, the context with the config its tree started with, whatever the env says."""
    from delegate.config import CONFIG_DIR_ENV

    if owner is None or owner.parent_thread is None:
        return ctx
    recorded = ctx.store.thread(owner.parent_thread).config_dir
    environ = {key: value for key, value in ctx.environ.items() if key != CONFIG_DIR_ENV}
    if recorded is not None:
        environ[CONFIG_DIR_ENV] = str(recorded)
    found = context(environ, doctor=doctor)
    return found if isinstance(found, Outcome) else replace(found, harnesses=ctx.harnesses)


def find_owner(ctx: Context) -> Owner | Refusal:
    from delegate.owner import find_owner as find

    return find(ctx.harnesses, ctx.store, ctx.environ)


def agent_owner(ctx: Context) -> Owner | None:
    found = find_owner(ctx)
    return None if isinstance(found, Refusal) else found


def read_text(command: str, path: list[Path] | None) -> str | Refusal:
    """The command's text from a file or stdin; refused rather than waiting on a terminal."""
    if path is not None:
        try:
            text = "\n\n".join(
                sys.stdin.read() if file == Path("/dev/stdin") else file.read_text()
                for file in path
            )
        except (OSError, UnicodeError) as error:
            raise BadArguments(f"{path}: {type(error).__name__}") from error
    elif sys.stdin.isatty():
        text = ""
    else:
        text = sys.stdin.read()
    if not text.strip():
        return Refusal(kind="input_required", fields={"command": command})
    return text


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
    from delegate.doctor import describe
    from delegate.targets import TargetResult, capabilities_snapshot

    keys = output_fields(args)
    if keys and set(keys) - TargetResult.__annotations__.keys():
        raise BadArguments(f"--fields={args.fields}")
    owner = agent_owner(ctx)
    found = rooted(ctx, owner)
    if isinstance(found, Outcome):
        return found
    ctx = found
    snap = run(capabilities_snapshot(services_for(ctx), owner))
    targets = [item for item in snap.targets if args.target is None or item["name"] == args.target]
    report = {
        "orchestrator": {
            "harness": owner.harness,
            "session": owner.session,
            "permissions": snap.permissions,
        }
        if owner
        else None,
        "orchestrator_scratch": str(snap.orchestrator_scratch)
        if snap.orchestrator_scratch
        else None,
        "config_dir": str(snap.config_dir.resolve()),
        "config_readme": str(snap.config_readme.resolve()) if snap.config_readme else None,
        "harnesses": snap.harnesses,
        "unavailable": [describe(issue) for issue in snap.issues],
        "plans": ctx.store.plans(),
        "targets": [{key: item.get(key) for key in keys} for item in targets] if keys else targets,
    }
    record = {
        "delivery": ("push" if snap.push else "pull") if owner else None,
        "max_running": snap.max_running,
        "depth": snap.depth if owner else None,
        "max_depth": snap.max_depth,
        "targets": len(targets),
        "path": ctx.store.report("capabilities", report),
    }
    return Outcome(records=(record,))


def load_schema(path: Path) -> Mapping[str, object]:
    from delegate.delegate import validate_output_schema

    try:
        schema = json.loads(path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise BadArguments(f"{path}: {str(error).splitlines()[0]}") from error
    if (detail := validate_output_schema(schema)) is not None:
        raise BadArguments(f"{path}: {detail}")
    if not isinstance(schema, dict):
        raise BadArguments(str(path))
    return schema


def delegate_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.delegate import delegate, delegate_many, title_of
    from delegate.targets import DelegateRequest, orchestrator_caps
    from delegate.types import RequestId

    owner = find_owner(ctx)
    if isinstance(owner, Refusal):
        return owner
    found = rooted(ctx, owner)
    if isinstance(found, Outcome):
        return found
    ctx = found
    brief = read_text("start", args.brief_file)
    if isinstance(brief, Refusal):
        return brief
    schema = load_schema(args.output_schema) if args.output_schema is not None else None
    title = title_of(brief) if args.title is None else args.title
    request = DelegateRequest(
        brief=brief,
        title=title,
        group=args.group,
        deadline_s=args.deadline,
        cwd=args.cwd.resolve(),
        target=args.targets[0],
        permissions=args.permissions,
        effort=parse_effort(args.effort),
        max_depth=args.max_depth,
        output_schema=schema,
        request_id=RequestId(args.request_id) if args.request_id is not None else None,
    )
    if len(args.targets) > 1:
        group = request.group if request.group is not None else request.title
        requests = tuple(replace(request, target=target, group=group) for target in args.targets)
        launched = run(delegate_many(requests, owner=owner, services=services_for(ctx)))
        if isinstance(launched, Refusal):
            return launched
    else:
        task = run(delegate(request, owner=owner, services=services_for(ctx)))
        if isinstance(task, Refusal):
            return task
        launched = (task,)
    caps = orchestrator_caps(owner, ctx.harnesses)
    delivery = "push" if caps and caps.can_receive_push else "pull"
    records = []
    for item in launched:
        thread = ctx.store.thread(item.thread_id)
        records.append(
            {
                "task_id": item.id,
                "target": thread.target.name,
                "status": item.status,
                "delivery": delivery,
                "depth": thread.depth,
                "max_depth": thread.max_depth,
            }
        )
    return Outcome(records=tuple(records), code=exit_code(launched, False))


def status_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.tasks import status

    keys = output_fields(args)
    task = status(ctx.store, args.task_id)
    if isinstance(task, Refusal):
        return task
    return Outcome(records=observations(ctx.store, task, keys), code=exit_code([task], False))


def messages_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.listing import messages
    from delegate.tasks import status

    selection: str = args.slice
    checked = messages((), selection)
    if isinstance(checked, Refusal):
        return checked
    task = status(ctx.store, args.task_id)
    if isinstance(task, Refusal):
        return task
    selected = messages(ctx.store.task_events(task), selection)
    if isinstance(selected, Refusal):
        return selected
    return Outcome(records=tuple({"index": index, "text": text} for index, text in selected))


def watch_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.listing import watch_item, watch_lost
    from delegate.model import TERMINAL
    from delegate.store import EventTail
    from delegate.tasks import find_task

    task = find_task(ctx.store, args.task_id)
    if isinstance(task, Refusal):
        return task
    tail = EventTail(
        ctx.store,
        task,
        recent=WATCH_RECENT,
        displayable=lambda record: watch_item(record) is not None,
    )

    def events(records: Sequence[Mapping]) -> None:
        for record in records:
            row = {
                "kind": watch_item(record),
                "task_id": args.task_id,
                "status": None,
                "at": record["at"],
                "path": str(tail.path.absolute()),
                "offset": record["offset"],
            }
            print(encode(row, args.json), flush=True)

    try:
        events(tail.recent())
        while True:
            events(tail.appended())
            current = ctx.store.task(task.id)
            terminal = current.status in TERMINAL
            if terminal or watch_lost(ctx.store, current):
                while records := tail.appended():
                    events(records)
                row = {
                    "kind": "result" if terminal else "lost",
                    "task_id": task.id,
                    "status": current.status if terminal else None,
                    "at": current.finished_at if terminal else time.time(),
                    "path": ctx.store.result_path(current) if terminal else None,
                    "offset": None,
                }
                return Outcome(records=(row,))
            time.sleep(WATCH_SLEEP_S)
    except KeyboardInterrupt:
        return Outcome()


def selected_group(args: argparse.Namespace, ctx: Context) -> tuple[TaskId, ...] | Refusal | None:
    from delegate.listing import group_members
    from delegate.store import TASK_ID

    if args.group is None:
        return None
    if (
        getattr(args, "task_ids", None)
        or getattr(args, "task_id", None)
        or (getattr(args, "all", False) and args.command != "wait")
    ):
        raise BadArguments(args.group)
    members = group_members(ctx.store, agent_owner(ctx), args.group)
    if isinstance(members, Refusal) or args.command not in ("wait", "cancel", "close"):
        return members
    return tuple(task for task in members if TASK_ID.fullmatch(task))


def wait_command_run(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.model import TERMINAL
    from delegate.store import owner_key
    from delegate.waiting import outstanding, wait

    keys = output_fields(args)
    owner = agent_owner(ctx)
    if args.tree and owner is None:
        return Refusal(kind="tree_owner_required", fields={})
    members = selected_group(args, ctx)
    if isinstance(members, Refusal):
        return members
    ids = args.task_ids if members is None else members
    if not ids and members is None:
        if owner is None:
            return Refusal(kind="owner_not_found", fields={})
        ids = outstanding(ctx.store, owner)
    result = run(
        wait(
            ctx.store,
            ids,
            caller=owner_key(owner) if not args.task_ids and owner is not None else None,
            any_=not args.all,
            timeout_s=args.timeout,
            services=services_for(ctx),
            observer=owner if args.tree else None,
        )
    )
    if isinstance(result, Refusal):
        return result
    records = [
        row
        for task in result.tasks
        for row in observations(
            ctx.store, ctx.store.task(task.id) if task.status in TERMINAL else task, keys
        )
    ]
    for notice in result.notices or ():
        records.append(
            observation(
                notice.kind,
                notice.task_id,
                "waiting" if notice.kind == "approval" else "running",
                notice.result_path,
                notice.request_id,
                notice.parent_thread,
            )
        )
    if result.timed_out:
        records.append(observation("timeout"))
    return Outcome(
        records=tuple(records),
        refusals=tuple(row for error in result.refusals for row in error_outcome(error).refusals),
        code=EXIT_REFUSED
        if result.refusals
        else exit_code(result.tasks, result.timed_out, result.notices or ()),
    )


def send_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.tasks import send

    text = read_text("queue", args.brief_file)
    if isinstance(text, Refusal):
        return text
    schema = load_schema(args.output_schema) if args.output_schema is not None else None
    owner = agent_owner(ctx)
    reply = run(
        send(
            args.task_id,
            text,
            "queue",
            adopt=args.adopt,
            request_id=args.request_id,
            owner=owner,
            services=services_for(ctx),
            output_schema=schema,
        )
    )
    return reply_outcome(reply)


def steer_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.tasks import send

    text = read_text("steer", args.brief_file)
    if isinstance(text, Refusal):
        return text
    owner = agent_owner(ctx)
    reply = run(
        send(
            args.task_id,
            text,
            "steer",
            adopt=False,
            request_id=args.request_id,
            owner=owner,
            services=services_for(ctx),
            output_schema=None,
        )
    )
    return reply_outcome(reply)


def answer_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.tasks import answer

    text = None
    if args.option is not None and args.brief_file is not None:
        raise BadArguments("--option with --brief-file")
    if args.option is None:
        text = read_text("answer", args.brief_file)
        if isinstance(text, Refusal):
            return text
    reply = run(
        answer(ctx.store, args.task_id, args.request, text, args.option, services=services_for(ctx))
    )
    return reply_outcome(reply)


def decide_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.tasks import decide

    reply = run(
        decide(
            ctx.store,
            args.task_id,
            args.request,
            VERDICTS[args.command],
            services=services_for(ctx),
        )
    )
    return reply_outcome(reply)


def group_action(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.tasks import act_on_tasks

    members = selected_group(args, ctx)
    if isinstance(members, Refusal):
        return members
    if members is None and args.task_id is None:
        raise BadArguments(args.command)
    replies = run(
        act_on_tasks(
            services_for(ctx),
            (args.task_id,) if members is None else members,
            close=args.command == "close",
        )
    )
    records = []
    errors = []
    for reply in replies:
        if isinstance(reply, Refusal):
            errors.extend(error_outcome(reply).refusals)
        elif args.command == "close":
            records.append({"worker_id": reply.thread_id, "outcome": "closed"})
        else:
            records.append({"task_id": reply.id, "status": reply.status})
    return Outcome(
        records=tuple(records), refusals=tuple(errors), code=EXIT_REFUSED if errors else EXIT_OK
    )


def ls_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.listing import LS_FIELDS, listed, listing_row
    from delegate.tasks import is_outstanding, settle_lost

    keys = output_fields(args)
    if keys and set(keys) - LS_FIELDS:
        raise BadArguments(f"--fields={args.fields}")
    owner = None if args.all else agent_owner(ctx)
    if args.pending and owner is None:
        return Refusal(kind="owner_not_found", fields={})
    entries, _ = listed(ctx.store, owner)
    now = time.time()
    records = []
    projection = {}
    groups = ctx.store.group_names() if keys and "group" in keys else {}
    for task, thread in entries:
        task = settle_lost(ctx.store, task)
        if args.pending and (thread.owner != owner or not (is_outstanding(task) or task.pending)):
            continue
        if (args.target is not None and thread.target.name != args.target) or (
            args.status is not None and task.status != args.status
        ):
            continue
        row = {
            "task_id": task.id,
            "parent_worker_id": thread.owner.parent_thread,
            "target": thread.target.name,
            "status": task.status,
            "age_s": max(0, int(now - task.created)),
            "title": task.title,
        }
        if keys:
            metadata = {
                **row,
                **listing_row(ctx.store, task, thread, now, keys),
                "group": groups.get(task.id),
            }
            projection[task.id] = {key: metadata[key] for key in keys}
        records.append(row)
        if len(records) == args.limit:
            break
    path = ctx.store.report("ls", projection) if projection else None
    return Outcome(records=tuple({**row, "path": path} for row in records))


def group_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.listing import listed
    from delegate.model import TERMINAL
    from delegate.tasks import settle_lost

    keys = output_fields(args)
    members = selected_group(args, ctx)
    if isinstance(members, Refusal):
        return members
    owner = agent_owner(ctx)
    assert owner is not None and members is not None
    folder = str(ctx.store.group_folder(owner, args.group).absolute())
    tasks = {task.id: task for task, _ in listed(ctx.store, None, members)[0]}
    now = time.time()
    records = []
    for task_id in members:
        if task_id not in tasks:
            continue
        task = settle_lost(ctx.store, tasks[task_id])
        path = ctx.store.result_path(task, keys) if task.status in TERMINAL else None
        records.append(
            {
                "task_id": task.id,
                "status": task.status,
                "elapsed_s": max(
                    0,
                    int((task.finished_at if task.finished_at is not None else now) - task.created),
                ),
                "folder": folder,
                "path": path,
            }
        )
    return Outcome(records=tuple(records))


def usage_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.listing import bucket_json, output_summary, readable_tasks, usage
    from delegate.tasks import root_owner

    owner = None if args.all else agent_owner(ctx)
    members = selected_group(args, ctx)
    if isinstance(members, Refusal):
        return members
    readable, unreadable = readable_tasks(ctx.store)
    scope = owner
    if args.session:
        if owner is None:
            return Refusal(kind="bad_arguments", fields={"detail": "--session"})
        root = root_owner(ctx.store, owner)
        if not root.session:
            return Refusal(kind="bad_arguments", fields={"detail": "--session"})
        scope = root
        members = tuple(
            task.id
            for task, thread in readable
            if (found := root_owner(ctx.store, thread.owner)).harness == root.harness
            and found.session == root.session
        )
        owner = None
    total, all_buckets = usage(ctx.store, owner, members)
    if not scope or not scope.harness or not scope.session:
        scope = None
    report = {
        "total": bucket_json(total),
        "buckets": [bucket_json(bucket) for bucket in all_buckets],
        "plans": ctx.store.plans(),
        "unreadable": unreadable,
        "output_scope": "session" if scope else "all",
        "dg_output": output_summary(ctx.config, ctx.store, ctx.environ, owner=scope),
    }
    record = {
        key: report["total"][key]
        for key in (
            "tasks",
            "turns",
            "input_tokens",
            "output_tokens",
            "cost_usd",
            "notional_usd",
            "unpriced_turns",
            "incomplete_turns",
        )
    }
    return Outcome(records=({**record, "path": ctx.store.report("usage", report)},))


def duration_s(text: str) -> float:
    number, unit = text[:-1], text[-1:]
    if unit not in DURATION_UNITS or not number.isdigit():
        raise BadArguments(text)
    return int(number) * DURATION_UNITS[unit]


def gc_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.listing import clear_scratch, collect
    from delegate.metrics import metrics_dir, prune_metrics

    target: Literal["threads", "scratch", "metrics"] = args.gc_target
    errors: list[Refusal] = []
    match target:
        case "threads":
            deleted: list[str] = list(
                collect(ctx.store, duration_s(args.older_than), apply=args.apply, errors=errors)
            )
        case "scratch":
            deleted = list(clear_scratch(ctx.store, apply=args.apply, errors=errors))
        case "metrics":
            root = metrics_dir(ctx.config, ctx.store.root, ctx.environ)
            deleted = prune_metrics(
                root, duration_s(args.older_than), apply=args.apply, errors=errors
            )
        case _:
            assert_never(target)
    key = {"threads": "worker_id", "scratch": "task_id", "metrics": "path"}[target]
    failed = {error.fields["subject"] for error in errors}
    return Outcome(
        records=tuple(
            {key: item, "dry_run": not args.apply} for item in sorted(deleted) if item not in failed
        ),
        refusals=tuple(row for error in errors for row in error_outcome(error).refusals),
        code=EXIT_REFUSED if errors else EXIT_OK,
    )


def doctor_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate import registry
    from delegate.doctor import diagnose

    owner = agent_owner(ctx)
    found = rooted(ctx, owner, doctor=True)
    if isinstance(found, Outcome):
        return found
    return diagnose(args, found, owner, registry.routes)


def hook_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    harness = ctx.harnesses.get(args.harness)
    if harness is None:
        return Refusal(
            kind="unknown_target",
            fields={"target": args.harness, "targets": ", ".join(ctx.harnesses)},
        )
    raw = "" if sys.stdin.isatty() else sys.stdin.read()
    try:
        payload = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError as error:
        raise BadArguments(error.msg) from error
    if not isinstance(payload, dict):
        raise BadArguments(type(payload).__name__)
    harness.orchestrator.on_hook(args.event, payload)
    return Outcome()


def services_for(ctx: Context) -> Services:
    from delegate import registry
    from delegate.config import config_dir
    from delegate.tasks import Services

    return Services(
        config=ctx.config,
        store=ctx.store,
        harnesses=ctx.harnesses,
        routes=registry.routes(ctx.config, ctx.environ),
        spawn=registry.spawner(ctx.environ),
        environ=ctx.environ,
        config_dir=config_dir(ctx.environ),
    )


COMMANDS: Mapping[str, Callable[[argparse.Namespace, Context], Outcome | Refusal]] = {
    "capabilities": capabilities,
    "start": delegate_command,
    "status": status_command,
    "messages": messages_command,
    "watch": watch_command,
    "wait": wait_command_run,
    "queue": send_command,
    "steer": steer_command,
    "answer": answer_command,
    "approve": decide_command,
    "deny": decide_command,
    "cancel": group_action,
    "close": group_action,
    "ls": ls_command,
    "group": group_command,
    "usage": usage_command,
    "gc": gc_command,
    "doctor": doctor_command,
    "hook": hook_command,
}


def supervise(argv: list[str]) -> int:
    import fcntl

    from delegate import registry
    from delegate.store import WORKER_ID, NotFound
    from delegate.supervisor import run

    parser = Parser(prog=SUPERVISE)
    parser.add_argument("thread_id")
    parser.add_argument("--ready-fd", type=int)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if not WORKER_ID.fullmatch(args.thread_id):
        raise BadArguments(args.thread_id)
    if args.ready_fd is not None:
        try:
            access = fcntl.fcntl(args.ready_fd, fcntl.F_GETFL) & os.O_ACCMODE
        except (OSError, ValueError) as error:
            raise BadArguments(str(args.ready_fd)) from error
        if access == os.O_RDONLY:
            raise BadArguments(str(args.ready_fd))
    environ = dict(os.environ)
    ctx = context(environ)
    if isinstance(ctx, Outcome):
        return emit(ctx, args.json)
    thread_id = ThreadId(args.thread_id)
    try:
        if ctx.store.thread(thread_id).id != thread_id:
            raise BadArguments(args.thread_id)
    except NotFound as error:
        raise BadArguments(args.thread_id) from error
    return run(thread_id, registry.deps(environ, ctx.config), args.ready_fd)


class CountingStream(io.TextIOBase):
    def __init__(self, wrapped: TextIO) -> None:
        self.wrapped = wrapped
        self.chars = 0

    @override
    def write(self, data: str) -> int:
        self.chars += len(data)
        return self.wrapped.write(data)

    @override
    def flush(self) -> None:
        self.wrapped.flush()

    @override
    def isatty(self) -> bool:
        return self.wrapped.isatty()

    def __getattr__(self, name: str) -> object:
        return getattr(self.wrapped, name)


def canonical_cli_command(args_list: Sequence[str]) -> str:
    known = {*COMMANDS, "skills"}
    found: str | None = None
    index = 0
    while index < len(args_list):
        token = args_list[index]
        if token == "--config-dir":
            index += 2
            continue
        if token.startswith("-"):
            index += 1
            continue
        if token in known:
            found = token
        break
    if not args_list or "-h" in args_list or "--help" in args_list:
        return f"{found}:help" if found is not None else "help"
    return found or "unknown"


def config_dir_flag(args_list: list[str]) -> Path | None:
    for index, arg in enumerate(args_list):
        if arg == "--":
            break
        if arg == "--config-dir" and index + 1 < len(args_list):
            return Path(args_list[index + 1])
        if arg.startswith("--config-dir="):
            return Path(arg.partition("=")[2])
    return None


def early_metrics_root(args_list: list[str], environ: Mapping[str, str]) -> Path:
    import tomllib

    from delegate.config import CONFIG_FILE, LOCAL_CONFIG_FILE, config_dir, expand_tree
    from delegate.store import state_dir

    configured = environ.get("DG_METRICS_DIR")
    if configured:
        return Path(configured).expanduser()
    flag = config_dir_flag(args_list)
    folder = flag.expanduser() if flag is not None else config_dir(environ)
    raw: str | None = None
    for filename in (CONFIG_FILE, LOCAL_CONFIG_FILE):
        try:
            data = tomllib.loads((folder / filename).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, tomllib.TOMLDecodeError):
            continue
        value = data.get("metrics_dir")
        if isinstance(value, str) and value:
            raw = value
    if raw is not None:
        issues: list[ConfigIssue] = []
        expanded = expand_tree(raw, ("metrics_dir",), environ, issues)
        if not issues and isinstance(expanded, str) and expanded:
            return Path(expanded).expanduser()
    return state_dir(environ) / "metrics"


def early_owner_session(
    environ: Mapping[str, str], *, is_help: bool
) -> tuple[str | None, str | None]:
    from delegate import registry

    harnesses = registry.harnesses(environ)
    if not is_help:
        from delegate.owner import find_owner as find
        from delegate.store import Store, state_dir

        try:
            found = find(harnesses, Store(state_dir(environ), initialize=False), environ)
        except OSError:
            found = None
        if found is not None and not isinstance(found, Refusal):
            return found.harness, found.session
    for name, harness in harnesses.items():
        variable = harness.orchestrator.session_env
        if variable and (session := environ.get(variable)):
            return name, session
    return None, None


def json_requested(args: list[str]) -> bool:
    return "--json" in args[: args.index("--") if "--" in args else None]


def cli_outcome(code: int) -> Literal["ok", "error", "timeout", "refused"]:
    if code in (EXIT_OK, EXIT_WAITING):
        return "ok"
    if code == EXIT_TIMEOUT:
        return "timeout"
    if code in (EXIT_USAGE, EXIT_REFUSED):
        return "refused"
    return "error"


def main(argv: list[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list[:1] == [SUPERVISE]:
        return dispatch(args_list)
    out_stream = CountingStream(sys.stdout)
    err_stream = CountingStream(sys.stderr)
    meta: dict[str, object] = {}
    code = EXIT_FAILED
    try:
        with (
            contextlib.redirect_stdout(out_stream),
            contextlib.redirect_stderr(err_stream),
        ):
            code = dispatch(args_list, metrics_meta=meta)
            return code
    except SystemExit as exit_error:
        code = exit_error.code if isinstance(exit_error.code, int) else EXIT_FAILED
        raise
    finally:
        command = canonical_cli_command(args_list)
        chars = out_stream.chars + err_stream.chars
        if not (command == "hook" and chars == 0):
            from delegate.metrics import record_output

            root = cast("Path | None", meta.get("root"))
            if root is None:
                root = early_metrics_root(args_list, os.environ)
            owner = cast("str | None", meta.get("owner"))
            session = cast("str | None", meta.get("session"))
            if owner is None and session is None:
                owner, session = early_owner_session(os.environ, is_help=command.endswith("help"))
            record_output(
                root,
                surface="cli",
                kind="call",
                command=command,
                chars=chars,
                owner=owner,
                session=session,
                task_id=os.environ.get("DG_TASK_ID") or None,
                outcome=cli_outcome(code),
                items=cast("int | None", meta.get("items")),
                fmt="json" if json_requested(args_list) else "text",
            )


def dispatch(args_list: list[str], *, metrics_meta: dict[str, object] | None = None) -> int:
    as_json = json_requested(args_list)
    try:
        if args_list[:1] == [SUPERVISE]:
            return supervise(args_list[1:])
        options = args_list[: args_list.index("--") if "--" in args_list else None]
        if "--verbose" in options and not {"-h", "--help"}.intersection(options):
            raise BadArguments("--verbose")
        args = build_parser(verbose_help="--verbose" in options).parse_args(args_list)
        if args.command == "start" and args.title is not None and not 1 <= len(args.title) <= 128:
            raise BadArguments("--title (1..128)")
        from delegate.store import (
            TASK_ID,
            TASK_KEY,
            WORKER_ID,
            WORKER_KEY,
            NotFound,
            Store,
            state_dir,
        )

        worker = args.command in ("queue", "steer", "answer", "approve", "deny", "close", "watch")
        ids = getattr(args, "task_ids", ()) or (getattr(args, "task_id", None),)
        for value in ids:
            if value is None:
                continue
            expected = "WORKER_ID" if worker else "TASK_ID"
            if TASK_ID.fullmatch(value) or TASK_KEY.fullmatch(value):
                name, _, number = value.rpartition(".")
            elif WORKER_ID.fullmatch(value) or WORKER_KEY.fullmatch(value):
                name, number = value, "1"
            else:
                raise BadArguments(expected)
            recorded = Store(state_dir(), initialize=False).worker_id(name, number)
            if not WORKER_ID.fullmatch(recorded):
                raise BadArguments(expected)
            corrected = recorded if worker else f"{recorded}.{number}"
            if value == corrected:
                continue
            if name != recorded:
                refusal = Refusal(
                    kind="target_mismatch", fields={"given": value, "recorded": corrected}
                )
            else:
                refusal = Refusal(kind="bad_arguments", fields={"detail": expected})
            remedy = render(
                PromptKey.NEXT_ID,
                audience_harness=None,
                command=args.command,
                id=corrected,
            )
            return emit(error_outcome(refusal, remedy), as_json, config_dir_flag(args_list))
        if args.command == "start" and args.deadline is not None and args.deadline <= 0:
            raise BadArguments(str(args.deadline))
        if args.command == "skills":
            from delegate import registry
            from delegate.skills import install

            try:
                records = install(
                    registry.harnesses({}),
                    home=Path.home(),
                    destination=args.dir,
                    settings=args.settings,
                    write=args.install,
                )
            except (OSError, ValueError, RuntimeError) as error:
                raise BadArguments(str(error)) from error
            return emit(Outcome(records=records), as_json, config_dir_flag(args_list))
        ctx = context(environment(args.config_dir), doctor=args.command == "doctor")
        if isinstance(ctx, Outcome):
            return emit(ctx, as_json, config_dir_flag(args_list))
        if metrics_meta is not None:
            from delegate.metrics import metrics_dir

            metrics_meta["root"] = metrics_dir(ctx.config, ctx.store.root, ctx.environ)
            caller = agent_owner(ctx)
            if caller is not None:
                metrics_meta["owner"] = caller.harness
                metrics_meta["session"] = caller.session
        if worker and args.task_id is not None and getattr(args, "group", None) is None:
            try:
                args.task_id = ctx.store.current(args.task_id)
            except NotFound:
                refusal = Refusal(kind="unknown_worker", fields={"worker_id": args.task_id})
                return emit(error_outcome(refusal, None), as_json, config_dir_flag(args_list))
        result = COMMANDS[args.command](args, ctx)
    except BadArguments as error:
        refusal = Refusal(kind="bad_arguments", fields={"detail": error.detail})
        return emit(error_outcome(refusal, None), as_json, config_dir_flag(args_list))
    except Exception as error:
        refusal = Refusal(kind="internal", fields={"error": type(error).__name__})
        return emit(error_outcome(refusal, None), as_json, config_dir_flag(args_list))
    if isinstance(result, Refusal):
        result = error_outcome(result)
    if metrics_meta is not None:
        metrics_meta["items"] = len(result.records)
    return emit(result, as_json, config_dir_flag(args_list))
