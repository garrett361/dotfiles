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
import traceback
from dataclasses import asdict, replace
from datetime import datetime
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
    age,
    bucket_json,
    compact_json,
    emit,
    error_outcome,
    exit_code,
    explained,
    follow,
    format_table,
    omission_lines,
    output_fields,
    project_record,
    reply_outcome,
    request_json,
    run,
    say,
    start_time,
    task_json,
    tasks_outcome,
    tree_lines,
    usage_field,
    usage_row,
    wait_for,
    wakes,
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
    from delegate.model import Owner, WatchItem
    from delegate.stats import OutputSummary
    from delegate.tasks import Services
    from delegate.types import TaskId

PROG = "dg"
SUPERVISE = "supervise"
VERDICTS: Mapping[str, Literal["allow_once", "deny"]] = {"approve": "allow_once", "deny": "deny"}
WATCH_SLEEP_S = 0.25
WATCH_RECENT = 20
WATCH_CHARS = 160
NOTE_CHARS = 200
SKILLS = Path(__file__).resolve().parents[1] / "skills" / "delegate"
if not SKILLS.is_dir():
    SKILLS = Path(__file__).parent / "skills" / "delegate"
NOTES = "NOTES.md"
TOTAL = "total"
COMPACT_COLUMNS = ("TASK_ID", "TARGET", "STATUS", "AGE", "TITLE")
COLUMNS = (
    "TASK_ID",
    "TITLE",
    "TARGET",
    "STATUS",
    "AGE",
    "STARTED",
    "USAGE",
    "ACTIVITY",
    "HOST",
    "ASKS",
    "OWNER_GONE",
)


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
    return render_help(command, audience_harness=None, prompts_dir=None)


def stats_by(value: str) -> tuple[str, ...]:
    from delegate.stats import GROUP_KEYS

    keys = tuple(value.split(","))
    if len(set(keys)) != len(keys) or any(key not in GROUP_KEYS for key in keys):
        raise BadArguments(f"--by={value}; accepted={','.join(GROUP_KEYS)}; next=dg stats --help")
    return keys


def stats_since(value: str) -> object:
    import re
    from datetime import UTC

    try:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            raise ValueError(value)
        return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=UTC)
    except ValueError as error:
        raise BadArguments(f"--since={value}; accepted=YYYY-MM-DD; next=dg stats --help") from error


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
    stats = add("stats")
    stats.add_argument("--by", type=stats_by, default=())
    stats.add_argument("--since", type=stats_since)
    add("capabilities")
    models = add("models")
    models.add_argument("--harness")
    models.add_argument("--search")
    delegate = add("start")
    delegate.add_argument("targets", nargs="*")
    delegate.add_argument("--title")
    delegate.add_argument("--group")
    delegate.add_argument("--cwd", type=Path, default=Path.cwd())
    delegate.add_argument("--permissions", choices=get_args(Permissions))
    delegate.add_argument("--plan", action="store_true")
    delegate.add_argument("--effort")
    delegate.add_argument("--max-depth", type=int)
    delegate.add_argument("--harness")
    delegate.add_argument("--model")
    delegate.add_argument("--skill", action="append", default=[])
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
    note = add("note")
    note.add_argument("text")
    watch = add("watch")
    watch.add_argument("task_id", metavar="WORKER_ID")
    watch.add_argument("--pane", action="store_true")
    watch.add_argument("--pane-child", action="store_true", help=argparse.SUPPRESS)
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
    route = add("route")
    route.add_argument("action", choices=("start", "stop"))
    route.add_argument("name")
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
    add("config").add_argument("action", choices=("check",), nargs="?")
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


def context(environ: dict[str, str]) -> Context | Refusal:
    from delegate import registry
    from delegate.config import ConfigError, failed_config_path, load_config
    from delegate.control import runtime_refusal
    from delegate.prompts.render import override_issues, render_issue

    try:
        config = load_config(environ=environ)
        issues = override_issues(config.prompts_dir)
        if issues:
            raise ConfigError(Path(failed_config_path(issues, environ=environ)), issues)
    except ConfigError as error:
        problem = "; ".join(
            render_issue(issue, audience_harness=None, prompts_dir=None) for issue in error.issues
        )
        fields = {"path": str(error.path), "problem": problem}
        return Refusal(kind="config_invalid", fields=fields)
    store = registry.store(environ)
    blocked = runtime_refusal(store.root, environ)
    if blocked is not None:
        return blocked
    return Context(
        environ=environ,
        config=config,
        store=store,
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
    from delegate.prompts.render import fields_text, render_issue
    from delegate.targets import TargetResult, capabilities_snapshot

    keys = output_fields(args)
    if keys and set(keys) - TargetResult.__annotations__.keys():
        raise BadArguments(f"--fields={args.fields}")
    owner = agent_owner(ctx)
    found = rooted(ctx, owner)
    if isinstance(found, Refusal):
        return found
    ctx = found
    snap = run(capabilities_snapshot(services_for(ctx), owner))
    orchestrator = None
    if owner is not None:
        notes = SKILLS / (owner.harness or "") / NOTES
        orchestrator = {
            "harness": owner.harness,
            "session": owner.session,
            "permissions": snap.permissions,
            "depth": snap.depth,
            "max_depth": snap.max_depth,
            "notes": str(notes) if notes.exists() else None,
            "push": snap.push,
            "delivery": "push" if snap.push else "pull",
            "wait_command": "" if snap.push else wait_for(ctx, owner, []),
        }
    full_targets = list(snap.targets)
    selected = (
        [item for item in full_targets if item["name"] == args.target]
        if args.target is not None
        else full_targets
    )
    projected = [{key: item.get(key) for key in keys} for item in selected] if keys else selected
    unavailable = {
        issue.where: render_issue(issue, audience_harness=None, prompts_dir=None)
        for issue in snap.issues
    }
    after = say(ctx, PromptKey.NEXT_START)
    if args.verbose:
        plans = ctx.store.plans()
        envelope: dict[str, object] = {
            "ok": True,
            "orchestrator": orchestrator,
            "targets": projected,
            "plans": plans,
            "max_running": snap.max_running,
            "harnesses": list(snap.harnesses),
            "unavailable": unavailable,
            "config_dir": str(snap.config_dir),
            "config_readme": str(snap.config_readme) if snap.config_readme is not None else None,
            "orchestrator_scratch": str(snap.orchestrator_scratch)
            if snap.orchestrator_scratch is not None
            else None,
            "next": after,
        }
        lines = [
            f"config: {snap.config_dir}",
            f"max_running: {snap.max_running}",
            f"orchestrator_scratch: {snap.orchestrator_scratch}",
            *[f"{key}: {json.dumps(value)}" for key, value in plans.items()],
        ]
        if snap.config_readme is not None:
            lines.append(f"readme: {snap.config_readme}")
        if orchestrator is not None:
            lines.append(
                f"orchestrator: {orchestrator['harness']} session={orchestrator['session']} "
                f"permissions={orchestrator['permissions'] or '-'} "
                f"depth={orchestrator['depth']}/{orchestrator['max_depth']}"
            )
            lines.append(f"notes: {orchestrator['notes'] or '-'}")
            lines.append(f"delivery: {orchestrator['delivery']}")
            lines.append(f"wait: {orchestrator['wait_command']}")
        lines.append("targets:")
        for item in projected:
            if keys:
                lines.append("  " + fields_text(item))
                continue
            permissions = cast("dict[str, object]", item["permissions"])
            parts = [
                str(item["name"]),
                str(item["harness"]),
                str(item["model"]),
                f"permissions={permissions['effective']}",
                f"can_plan={item['can_plan']}",
                f"can_steer={item['can_steer']}",
                f"approvals={item['may_request_approval']}",
                f"questions={item['asks_questions']}",
                f"can_resume={item['can_resume']}",
            ]
            if item["effort"] is not None:
                parts.append(f"effort={item['effort']}")
            accepted = item["accepted_efforts"]
            if isinstance(accepted, tuple) and accepted:
                parts.append(f"efforts={','.join(str(v) for v in accepted)}")
            elif item["effort_error"] is not None:
                parts.append(f"effort_error={item['effort_error']}")
            if not item["ready"]:
                parts.append("ready=False")
                if item["reason"]:
                    parts.append(f"reason={item['reason']}")
                if item["next"]:
                    parts.append(f"next={item['next']}")
            if item["note"]:
                parts.append(str(item["note"]))
            lines.append("  " + "  ".join(parts))
        lines += [f"unavailable: {message}" for message in unavailable.values()]
        lines.append(f"next: {after}")
        return Outcome(envelope=envelope, text="\n".join(lines))

    compact_source: dict[str, object] = {
        "ok": True,
        "max_running": snap.max_running,
        "unavailable": unavailable,
        "next": after,
    }
    envelope = {key: value for key, value in compact_source.items() if value}
    header = f"max_running={snap.max_running} targets={len(selected)}"
    if orchestrator is not None:
        envelope["depth"] = orchestrator["depth"]
        envelope["max_depth"] = orchestrator["max_depth"]
        envelope["delivery"] = orchestrator["delivery"]
        if orchestrator.get("permissions"):
            header += f" permissions={orchestrator['permissions']}"
        header += f" depth={orchestrator['depth']}/{orchestrator['max_depth']}"
        header += f" delivery={orchestrator['delivery']}"
        if orchestrator["wait_command"]:
            envelope["wait_command"] = orchestrator["wait_command"]
            header += f" wait={orchestrator['wait_command']}"
    lines = [header]
    if snap.orchestrator_scratch is not None:
        envelope["orchestrator_scratch"] = str(snap.orchestrator_scratch)
        lines.append(f"scratch={snap.orchestrator_scratch}")
    if keys:
        targets = projected
    else:
        keep = (
            "name",
            "harness",
            "model",
            "ready",
            "can_plan",
            "can_steer",
            "can_resume",
            "permissions",
            "effort",
            "accepted_efforts",
        )
        targets = [
            {
                key: item[key]
                for key in (keep if item["ready"] else (*keep, "reason", "next"))
                if item.get(key) is not None
            }
            for item in selected
        ]
    for item in targets:
        if keys:
            lines.append("  " + fields_text(item))
            continue
        parts = [
            str(item["name"]),
            f"{item['harness']}/{item['model']}",
            f"ready={'yes' if item['ready'] else 'no'}",
        ]
        permissions = item["permissions"]
        if isinstance(permissions, dict):
            parts.append(f"permissions={permissions['effective']}")
        for key in ("effort", "reason"):
            if key in item:
                parts.append(f"{key}={item[key]}")
        lines.append("  " + "  ".join(parts))
    envelope["targets"] = targets
    return Outcome(envelope=envelope, text="\n".join(lines))


def models(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.targets import list_models

    if args.harness is not None and args.harness not in ctx.harnesses:
        return Refusal(
            kind="bad_arguments", fields={"detail": f"{args.harness}: {', '.join(ctx.harnesses)}"}
        )
    matches, unlisted = list_models(services_for(ctx), args.harness, args.search)
    found = [
        {
            "harness": name,
            "id": model.id,
            "endpoint": model.endpoint,
            "price": {"input": model.price.input, "output": model.price.output}
            if model.price
            else None,
        }
        for name, model in matches
    ]
    rows = [f"{name}\t{model.id}\t{model.endpoint or ''}".rstrip("\t") for name, model in matches]
    rows += [say(ctx, PromptKey.MODELS_UNLISTED, harness=name) for name in unlisted]
    envelope = {"ok": True, "models": found, "unlisted": unlisted}
    return Outcome(envelope=envelope, text="\n".join(rows))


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
    from delegate.targets import DelegateRequest, delivery
    from delegate.types import RequestId

    owner = find_owner(ctx)
    if isinstance(owner, Refusal):
        return owner
    found = rooted(ctx, owner)
    if isinstance(found, Refusal):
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
        target=args.targets[0] if args.targets else None,
        harness=args.harness,
        model=args.model,
        permissions=args.permissions,
        plan=args.plan,
        effort=parse_effort(args.effort),
        max_depth=args.max_depth,
        skills=tuple(args.skill),
        output_schema=schema,
        request_id=RequestId(args.request_id) if args.request_id is not None else None,
    )
    if len(args.targets) > 1:
        group = request.group if request.group is not None else request.title
        requests = tuple(replace(request, target=target, group=group) for target in args.targets)
        launched = run(delegate_many(requests, owner=owner, services=services_for(ctx)))
        if isinstance(launched, Refusal):
            return launched
        tasks = tuple(
            {
                "target": target,
                "task_id": item.id,
                "depth": (thread := ctx.store.thread(item.thread_id)).depth,
                "max_depth": thread.max_depth,
            }
            for target, item in zip(args.targets, launched, strict=True)
        )
        ids = [item.id for item in launched]
        line = delivery(owner, ctx.harnesses, ids, ctx.config)
        return Outcome(
            envelope={
                "ok": True,
                "task_ids": ids,
                "delivery": line,
                "next": "" if wakes(ctx, owner) else wait_for(ctx, owner, []),
                "group": group,
                "tasks": tasks,
            },
            text="\n".join(
                [
                    *(
                        f"{row['task_id']} depth={row['depth']} max_depth={row['max_depth']}"
                        for row in tasks
                    ),
                    line,
                ]
            ),
        )
    task = run(delegate(request, owner=owner, services=services_for(ctx)))
    if isinstance(task, Refusal):
        return task
    if task.status == "failed":
        return tasks_outcome(ctx, owner, [task], False)
    line = delivery(owner, ctx.harnesses, [task.id], ctx.config)
    after = "" if wakes(ctx, owner) else wait_for(ctx, owner, [])
    thread = ctx.store.thread(task.thread_id)
    envelope = {
        "ok": True,
        "depth": thread.depth,
        "max_depth": thread.max_depth,
        "task_id": task.id,
        "thread_id": task.thread_id,
        "status": task.status,
        "delivery": line,
        "next": after,
    }
    return Outcome(
        envelope=envelope,
        text=f"{task.id} depth={thread.depth} max_depth={thread.max_depth}\n{line}",
    )


def status_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.listing import activity, silence
    from delegate.tasks import status

    keys = output_fields(args)
    task = status(ctx.store, args.task_id)
    if isinstance(task, Refusal):
        return task
    thread = ctx.store.thread(task.thread_id)
    owner = agent_owner(ctx)
    latest_note = ctx.store.latest_note(task)
    head_parts = [task.id, task.status]
    if args.verbose:
        head_parts.append(usage_field(ctx, task.usage))
    if silent := silence(ctx.config, task):
        head_parts.append(silent)
    head = " ".join(head_parts)
    note_line = say(ctx, PromptKey.STATUS_NOTE, text=latest_note) if latest_note else ""
    after = follow(ctx, owner, [task])
    record = task_json(task, args.verbose)
    envelope: dict[str, object] = {
        "ok": True,
        "task": record,
        "target": thread.target.name,
        "pinned_permissions": thread.target.permissions,
        "pending": [request_json(request) for request in task.pending],
        "note": latest_note,
        "next": after,
    }
    events = ctx.store.task_events(task)
    latest = activity(events, task)
    envelope["activity"] = asdict(latest) if latest is not None else None
    pointer = project_record(ctx.store, task, record, keys)
    envelope["rejected"] = record.pop("rejected", None)
    text = explained(
        ctx,
        owner,
        [task],
        refer=False,
        fields=keys,
        pointers={task.id: pointer} if pointer else None,
        verbose=args.verbose,
        include_notes=False,
    )
    peek = say(ctx, PromptKey.ACTIVITY, text=latest.text, age=age(latest.age_s)) if latest else ""
    lines = [head, note_line, peek, text, after and f"next: {after}"]
    return Outcome(
        envelope=envelope,
        text="\n\n".join(line for line in lines if line),
        code=exit_code([task], False),
    )


def messages_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.listing import messages, spill_message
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
    envelope: dict[str, object] = {
        "ok": True,
        "task_id": task.id,
        "messages": list(selected),
    }
    if (
        ":" not in selection
        and selected
        and (spill := spill_message(ctx.store, task.id, selected[0], selection))
    ):
        path, preview = spill
        envelope["messages"] = []
        envelope["result_path"] = path
        envelope["preview"] = preview
        return Outcome(
            envelope=envelope,
            text=f"result_path={path}",
            code=exit_code([task], False),
        )
    return Outcome(
        envelope=envelope, text="\n\n".join(selected), code=exit_code([task], False), raw=True
    )


def note_refusal(refusal: Refusal) -> Refusal:
    if refusal.kind == "owner_not_found":
        return Refusal(kind="note_plain", fields={})
    if refusal.kind == "lineage_mismatch":
        return Refusal(kind="note_hidden", fields={"thread_id": refusal.fields["thread_id"]})
    return refusal


def note_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.tasks import note

    found = find_owner(ctx)
    if isinstance(found, Refusal):
        return note_refusal(found)
    if found.parent_thread is None:
        return Refusal(kind="note_root", fields={})
    text = args.text
    if not text.strip():
        return Refusal(kind="note_empty", fields={})
    if "\n" in text or "\r" in text:
        return Refusal(kind="note_newline", fields={})
    if len(text) > NOTE_CHARS:
        return Refusal(kind="note_too_long", fields={"limit": str(NOTE_CHARS)})
    thread = ctx.store.thread(found.parent_thread)
    reply = run(note(ctx.store, thread, text, environ=ctx.environ))
    if isinstance(reply, Refusal):
        return reply
    return Outcome(
        envelope={"ok": True, "task_id": reply.id, "note": text, "next": ""},
        text=say(ctx, PromptKey.NOTE_RECORDED, task_id=reply.id),
    )


def watch_clock(at: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(at))


def watch_brief(ctx: Context, text: str) -> str:
    line = " ".join(text.split())
    if len(line) <= WATCH_CHARS:
        return line
    marker = say(ctx, PromptKey.WATCH_ELLIPSIS)
    return line[: WATCH_CHARS - len(marker)].rstrip() + marker


def watch_shaped(ctx: Context, item: WatchItem) -> WatchItem:
    """One bounded line for each field, so text and --json show the same summary."""
    return replace(item, name=watch_brief(ctx, item.name), text=watch_brief(ctx, item.text))


def watch_text(ctx: Context, item: WatchItem) -> str:
    moment = watch_clock(item.at)
    match item.kind:
        case "turn_started":
            line = say(ctx, PromptKey.WATCH_TURN_STARTED, time=moment)
        case "turn_ended":
            line = say(
                ctx,
                PromptKey.WATCH_TURN_ENDED,
                time=moment,
                outcome=item.text or say(ctx, PromptKey.WATCH_UNKNOWN),
            )
        case "tool":
            line = say(ctx, PromptKey.WATCH_TOOL, time=moment, name=item.name, summary=item.text)
        case "message":
            line = say(ctx, PromptKey.WATCH_MESSAGE, time=moment, text=item.text)
        case "steer":
            line = say(ctx, PromptKey.WATCH_STEER, time=moment, text=item.text)
        case "followup":
            line = say(ctx, PromptKey.WATCH_FOLLOWUP, time=moment, text=item.text)
        case "question":
            line = say(ctx, PromptKey.WATCH_QUESTION, time=moment, text=item.text)
        case "approval":
            line = say(
                ctx,
                PromptKey.WATCH_APPROVAL,
                time=moment,
                action=item.name,
                detail=item.text,
            )
        case "note":
            line = say(ctx, PromptKey.WATCH_NOTE, time=moment, text=item.text)
        case "failed":
            line = say(
                ctx,
                PromptKey.WATCH_FAILED,
                time=moment,
                kind=item.text or say(ctx, PromptKey.WATCH_UNKNOWN),
            )
        case _:
            assert_never(item.kind)
    return line.rstrip()


def watch_json(item: WatchItem) -> dict[str, object]:
    return {
        "type": "event",
        "at": item.at,
        "kind": item.kind,
        "name": item.name,
        "text": item.text,
    }


def watch_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.listing import watch_item, watch_lost, watch_pane
    from delegate.model import TERMINAL
    from delegate.store import EventTail
    from delegate.tasks import find_task

    task = find_task(ctx.store, args.task_id)
    if isinstance(task, Refusal):
        return task
    if args.pane:
        refused = watch_pane(
            task.id, environ=ctx.environ, config_dir=args.config_dir, json_output=args.json
        )
        return (
            refused
            if refused is not None
            else Outcome(envelope={"ok": True, "task_id": task.id, "pane": True}, text="")
        )
    thread = ctx.store.thread(task.thread_id)
    header = {
        "task_id": task.id,
        "target": thread.target.name,
        "harness": thread.target.harness,
    }

    def emit(records: Sequence[Mapping]) -> None:
        for record in records:
            item = watch_item(record)
            if item is None:
                continue
            item = watch_shaped(ctx, item)
            print(json.dumps(watch_json(item)) if args.json else watch_text(ctx, item), flush=True)

    try:
        if args.json:
            print(json.dumps({"type": "header", **header}), flush=True)
        else:
            print(say(ctx, PromptKey.WATCH_HEADER, **header), flush=True)
        tail = EventTail(
            ctx.store,
            task,
            recent=WATCH_RECENT,
            displayable=lambda record: watch_item(record) is not None,
        )
        emit(tail.recent())
        while True:
            emit(tail.appended())
            current = ctx.store.task(task.id)
            if current.status in TERMINAL:
                while records := tail.appended():
                    emit(records)
                after = say(ctx, PromptKey.NEXT_STATUS, task_id=current.id)
                if not args.json:
                    print(
                        say(ctx, PromptKey.WATCH_FINAL, status=current.status, next=after),
                        flush=True,
                    )
                return Outcome(
                    envelope={
                        "ok": True,
                        "type": "final",
                        "task_id": current.id,
                        "status": current.status,
                        "next": after,
                    },
                    text="",
                )
            if watch_lost(ctx.store, current):
                while records := tail.appended():
                    emit(records)
                after = say(ctx, PromptKey.NEXT_STATUS, task_id=current.id)
                if not args.json:
                    print(say(ctx, PromptKey.WATCH_LOST, next=after), flush=True)
                return Outcome(
                    envelope={
                        "ok": True,
                        "type": "final",
                        "task_id": current.id,
                        "status": "lost",
                        "next": after,
                    },
                    text="",
                )
            time.sleep(WATCH_SLEEP_S)
    except KeyboardInterrupt:
        return Outcome(
            envelope={"ok": True, "type": "final", "task_id": task.id, "interrupted": True},
            text="",
        )


def watch_hold(ctx: Context, as_json: bool) -> None:
    try:
        sys.stdout.flush()
        stream = sys.stderr if as_json else sys.stdout
        print(say(ctx, PromptKey.WATCH_HOLD), file=stream, flush=True)
        sys.stdin.readline()
    except KeyboardInterrupt:
        pass


def selected_group(args: argparse.Namespace, ctx: Context) -> tuple[TaskId, ...] | Refusal | None:
    from delegate.listing import group_members

    if args.group is None:
        return None
    if (
        getattr(args, "task_ids", None)
        or getattr(args, "task_id", None)
        or (getattr(args, "all", False) and args.command != "wait")
    ):
        raise BadArguments(args.group)
    return group_members(ctx.store, agent_owner(ctx), args.group)


def wait_command_run(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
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
    return tasks_outcome(
        ctx, agent_owner(ctx), result.tasks, result.timed_out, keys, args.verbose, result.notices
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
    return reply_outcome(ctx, owner, reply)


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
    return reply_outcome(ctx, owner, reply)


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
    return reply_outcome(ctx, agent_owner(ctx), reply)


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
    return reply_outcome(ctx, agent_owner(ctx), reply)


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
    if isinstance(replies, Refusal):
        return replies
    if members is None:
        return reply_outcome(ctx, agent_owner(ctx), replies[0])
    return tasks_outcome(ctx, agent_owner(ctx), replies, False)


def ls_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.listing import (
        LS_COMPACT,
        LS_FIELDS,
        LS_HISTORY_LIMIT,
        dead_owners,
        listing_entries,
        listing_row,
        select_entries,
        spill_result,
    )
    from delegate.prompts.render import SPILL_CHARS

    verbose = args.verbose
    field_keys = output_fields(args)
    if field_keys is not None and (set(field_keys) - LS_FIELDS):
        raise BadArguments(f"--fields={args.fields}")

    owner = None if args.all else agent_owner(ctx)
    pending = agent_owner(ctx) if args.pending else None
    if args.pending and pending is None:
        return Refusal(kind="owner_not_found", fields={})
    listing = listing_entries(ctx.store, owner, None, None, None, pending)
    if isinstance(listing, Refusal):
        return listing
    entries, unreadable = listing
    owner_dead = dead_owners(entries)
    selection = select_entries(
        entries,
        owner_dead=owner_dead,
        status=args.status,
        target=args.target,
        limit=args.limit,
        verbose=verbose,
        history_limit=LS_HISTORY_LIMIT,
    )
    shown_entries = selection.shown
    now = time.time()
    rows = [
        listing_row(ctx.store, ctx.config, task, thread, owner_dead[task.id], now)
        for task, thread in shown_entries
    ]
    labels = {}
    for row, (task, _) in zip(rows, shown_entries, strict=True):
        if row["note"]:
            labels[task.id] = say(ctx, PromptKey.STATUS_NOTE, text=row["note"])
        elif isinstance(latest := row["activity"], dict):
            labels[task.id] = f"{latest['kind']} {age(latest['age_s'])}"
        else:
            labels[task.id] = ""
    envelope: dict[str, object] = {
        "ok": True,
        "tasks": rows,
        "unreadable": list(unreadable),
    }
    hints = omission_lines(
        selection.omitted_history,
        selection.overflow_actionable,
        hint="--limit N / --status / --target",
    )
    if selection.omitted_history:
        envelope["omitted"] = selection.omitted_history
    if selection.overflow_actionable:
        envelope["overflow_actionable"] = selection.overflow_actionable
    if args.pending:
        for row, (task, _) in zip(rows, shown_entries, strict=True):
            result = project_record(ctx.store, task, row, None).replace("\n", " ", 1)
            if not result:
                result = (task.result or "").split("\n", 1)[0]
                row.update(result=result, fields=task.result_json)
    if field_keys is not None:
        json_rows = [{key: row.get(key) for key in field_keys} for row in rows]
        active_columns = tuple(key.upper() for key in field_keys)
        cells = [tuple(str(row.get(key, "")) for key in field_keys) for row in rows]
    else:
        has_asks = any(row["asks"] for row in rows)
        active_columns = (
            COLUMNS if verbose else (*COMPACT_COLUMNS, "ASKS") if has_asks else COMPACT_COLUMNS
        )
        cells = []
        for row, (task, thread) in zip(rows, shown_entries, strict=True):
            task_id = "  " * (thread.depth - 1) + task.id if args.pending else task.id
            status = f"{task.status} {row['silent']}".rstrip()
            common = (thread.target.name, status, age(now - task.created))
            if verbose:
                cells.append(
                    (
                        task_id,
                        task.title,
                        *common,
                        start_time(task.created, now),
                        usage_field(ctx, task.usage),
                        labels[task.id],
                        str(row["host"]),
                        str(row["asks"]),
                        str(row["owner_gone"]).lower(),
                    )
                )
            else:
                cells.append(
                    (
                        task_id,
                        *common,
                        f"{task.title} {labels[task.id]}" if row["note"] else task.title,
                        *((str(row["asks"]),) if has_asks else ()),
                    )
                )
        json_rows = rows
        if not verbose:
            keys = LS_COMPACT
            if args.pending:
                keys += (
                    "fields",
                    "result",
                    "result_path",
                    "preview",
                )
            json_rows = [
                {key: row[key] for key in keys if row.get(key) not in ("", None, [])}
                for row in rows
            ]
    envelope["tasks"] = json_rows

    if args.pending or field_keys is not None:
        rendered = cells
    else:
        visible = {task.id: cell for (task, _), cell in zip(shown_entries, cells, strict=True)}
        matched = [
            (task, thread)
            for task, thread in entries
            if (not args.status or task.status == args.status)
            and (not args.target or thread.target.name == args.target)
        ]
        rendered = tree_lines(ctx, matched, visible, now)
    table = iter(
        format_table([active_columns, *(row for row in rendered if isinstance(row, tuple))])
    )
    lines = [next(table), *(row if isinstance(row, str) else next(table) for row in rendered)]
    lines.extend(hints)
    text = "\n".join(lines)
    payload = compact_json(envelope) if args.json else text
    if len(payload) > SPILL_CHARS:
        path, _ = spill_result(
            ctx.store.root / "listings",
            payload,
            suffix=".json" if args.json else ".txt",
        )
        spilled_lines = [f"{len(shown_entries)} tasks, {len(payload)} chars: {path}", *hints]
        envelope.pop("tasks", None)
        envelope.pop("unreadable", None)
        envelope.update(count=len(shown_entries), chars=len(payload), result_path=path)
        return Outcome(envelope=envelope, text="\n".join(spilled_lines))
    return Outcome(envelope=envelope, text=text)


def group_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.listing import (
        dead_owners,
        listing_entries,
        listing_row,
        select_entries,
        usage,
    )
    from delegate.prompts.render import fields_text

    verbose = args.verbose
    field_keys = output_fields(args)

    owner = agent_owner(ctx)
    members = selected_group(args, ctx)
    if isinstance(members, Refusal):
        return members
    listing = listing_entries(ctx.store, owner, members, args.group, field_keys, None)
    if isinstance(listing, Refusal):
        return listing
    entries, unreadable = listing
    total, _ = usage(ctx.store, owner, members)
    owner_dead = dead_owners(entries)
    selection = select_entries(
        entries,
        owner_dead=owner_dead,
        status=None,
        target=None,
        limit=None,
        verbose=verbose,
    )
    shown_entries = selection.shown
    now = time.time()
    rows = [
        listing_row(ctx.store, ctx.config, task, thread, owner_dead[task.id], now)
        for task, thread in shown_entries
    ]
    labels = {}
    for row, (task, _) in zip(rows, shown_entries, strict=True):
        if row["note"]:
            labels[task.id] = say(ctx, PromptKey.STATUS_NOTE, text=row["note"])
        elif isinstance(latest := row["activity"], dict):
            labels[task.id] = f"{latest['kind']} {age(latest['age_s'])}"
        else:
            labels[task.id] = ""
    envelope: dict[str, object] = {
        "ok": True,
        "tasks": rows,
        "total": bucket_json(total),
        "unreadable": list(unreadable),
        "omitted": selection.omitted_history,
        "overflow_actionable": selection.overflow_actionable,
    }
    hints = omission_lines(selection.omitted_history, selection.overflow_actionable)
    lines = []
    for row, (task, _) in zip(rows, shown_entries, strict=True):
        result = project_record(ctx.store, task, row, field_keys).replace("\n", " ", 1)
        if not result:
            if field_keys:
                result = fields_text(cast("dict[str, object]", row.get("fields")) or {})
                row["result"] = None
            else:
                result = (task.result or "").split("\n", 1)[0]
                row.update(result=result, fields={})
        lines.append(
            f"{task.id} {task.status} "
            f"{age((task.finished_at or now) - task.created)} "
            f"{start_time(task.created, now)} "
            f"{usage_field(ctx, task.usage)} {row['silent']} {labels[task.id]} {result}"
        )
    if owner is not None:
        folder = str(ctx.store.group_folder(owner, args.group))
        envelope["folder"] = folder
        lines.insert(0, folder)
    return Outcome(envelope=envelope, text="\n".join([*lines, *hints]))


def stats_cell(row: Mapping[str, object], key: str) -> str:
    value = row[key]
    if value is None:
        return "unknown"
    cell = format(value, ".6g") if isinstance(value, float) else str(value)
    gaps = row["unknown_tasks"]
    missing = gaps.get(key) if isinstance(gaps, dict) else None
    return f"{cell} (+{missing} unknown)" if missing else cell


def stats_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.listing import OUTPUT_COMMANDS_LIMIT
    from delegate.metrics import metrics_dir
    from delegate.stats import (
        InvalidMetrics,
        aggregate,
        aggregate_output,
        read,
        read_output,
    )

    verbose = args.verbose
    root = metrics_dir(ctx.config, ctx.store.root, ctx.environ)
    try:
        rows = aggregate(read(root, args.since), args.by)
        dg_output = aggregate_output(
            read_output(root, args.since), limit=None if verbose else OUTPUT_COMMANDS_LIMIT
        )
    except (InvalidMetrics, OSError) as error:
        raise BadArguments(f"{error}; next=dg stats --help") from error
    columns = (
        *args.by,
        "count",
        "success_rate",
        "median_wall_s",
        "p90_wall_s",
        "turns",
        "input_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "output_tokens",
        "reasoning_tokens",
        "reasoning_cost_usd",
        "reasoning_output_share",
        "cost_usd",
        "notional_usd",
    )
    omitted = 0 if verbose else max(0, len(rows) - OUTPUT_COMMANDS_LIMIT)
    rows = rows[: len(rows) - omitted]
    table = [columns, *(tuple(stats_cell(row, key) for key in columns) for row in rows)]
    lines = format_table(table)
    lines.extend(omission_lines(omitted, 0))
    lines.extend(dg_output_lines(dg_output, verbose=verbose))
    return Outcome(
        envelope={
            "ok": True,
            "metrics_dir": str(root),
            "rows": rows,
            "omitted": omitted,
            "dg_output": dg_output,
        },
        text="\n".join(lines),
    )


def dg_output_lines(
    summary: OutputSummary, *, verbose: bool = False, scope: str | None = None
) -> list[str]:
    calls = summary["calls"]
    chars = summary["chars"]
    tokens = summary["approx_tokens"]
    brief_tokens = summary["briefs"]["approx_tokens"]
    disc_tokens = summary["discovery"]["approx_tokens"]
    push_tokens = summary["pushes"]["approx_tokens"]
    if calls == 0 and brief_tokens == 0 and disc_tokens == 0 and push_tokens == 0:
        return []
    lines = [
        f"dg_output(est_emitted,upper_bound): calls={calls} chars={chars} ~{tokens}tok"
        + (f" scope={scope}" if scope is not None else "")
        + (f" pushes=~{push_tokens}tok" if push_tokens else "")
        + (f" worker_prompts=~{brief_tokens}tok" if brief_tokens else "")
        + (f" discovery(startup_est)=~{disc_tokens}tok" if disc_tokens else "")
    ]
    for item in summary["commands"]:
        spills = (
            f"{item['spilled_calls']}/{item['spilled_known']}"
            if item["spilled_known"]
            else "unknown"
        )
        extra = f" mean={item['mean_chars']} spills={spills}" if verbose else ""
        lines.append(
            f"  {item['surface']}:{item['command']} "
            f"calls={item['calls']} chars={item['chars']} ~{item['approx_tokens']}tok{extra}"
        )
    omitted = summary["omitted_commands"]
    if omitted:
        lines.append(f"  +{omitted} commands (--verbose)")
    return lines


def usage_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.listing import OUTPUT_COMMANDS_LIMIT, output_summary, readable_tasks, usage
    from delegate.tasks import root_owner

    verbose = args.verbose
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
    dg_output = output_summary(ctx.config, ctx.store, ctx.environ, owner=scope, verbose=verbose)
    buckets = all_buckets if verbose else all_buckets[:OUTPUT_COMMANDS_LIMIT]
    omitted = len(all_buckets) - len(buckets)
    labels = [f"{bucket.harness}/{bucket.model}" for bucket in buckets]
    width = max([30, *(len(label) for label in labels)])
    lines = [usage_row(ctx, TOTAL, total, width)]
    plans = ctx.store.plans()
    lines += [f"{key}: {json.dumps(value)}" for key, value in plans.items()]
    lines += [
        usage_row(ctx, label, bucket, width) for label, bucket in zip(labels, buckets, strict=True)
    ]
    lines.extend(omission_lines(omitted, 0))
    output_scope = ("session" if owner is not None else "all") if args.group is not None else None
    lines.extend(dg_output_lines(dg_output, verbose=verbose, scope=output_scope))
    envelope = {
        "ok": True,
        "total": bucket_json(total),
        "buckets": [bucket_json(bucket) for bucket in buckets],
        "omitted": omitted,
        "plans": plans,
        "dg_output": dg_output,
        "unreadable": list(unreadable),
    }
    return Outcome(envelope=envelope, text="\n".join(lines))


def duration_s(text: str) -> float:
    number, unit = text[:-1], text[-1:]
    if unit not in DURATION_UNITS or not number.isdigit():
        raise BadArguments(text)
    return int(number) * DURATION_UNITS[unit]


def gc_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.listing import clear_scratch, collect
    from delegate.metrics import metrics_dir, prune_metrics

    target: Literal["threads", "scratch", "metrics"] = args.gc_target
    match target:
        case "threads":
            deleted: list[str] = list(
                collect(ctx.store, duration_s(args.older_than), apply=args.apply)
            )
        case "scratch":
            deleted = list(clear_scratch(ctx.store, apply=args.apply))
        case "metrics":
            root = metrics_dir(ctx.config, ctx.store.root, ctx.environ)
            deleted = prune_metrics(root, duration_s(args.older_than), apply=args.apply)
        case _:
            assert_never(target)
    return Outcome(
        envelope={"ok": True, "dry_run": not args.apply, "deleted": deleted},
        text="\n".join(deleted),
    )


def config_command(args: argparse.Namespace, environ: Mapping[str, str]) -> Outcome:
    from delegate import registry
    from delegate.config import check_config, failed_config_path
    from delegate.prompts.render import override_issues, render_issue
    from delegate.targets import config_issues, target_effort_issues

    config, issues = check_config(environ=environ)
    if config is not None:
        harnesses = registry.harnesses(environ)
        routes = registry.routes(config, environ)
        issues = (
            *issues,
            *config_issues(config, harnesses),
            *target_effort_issues(config, harnesses, routes),
        )
    if any(issue.kind == "invalid_value" for issue in issues):
        config = None
    if config is not None:
        template_problems = override_issues(config.prompts_dir)
        if template_problems:
            issues = (*issues, *template_problems)
            config = None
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
    fields = {"path": failed_config_path(issues, environ=environ), "problem": problem}
    next_command = render(PromptKey.NEXT_CONFIG_HELP, audience_harness=None, prompts_dir=None)
    failed = error_outcome(Refusal(kind="config_invalid", fields=fields), None, next_command)
    return replace(failed, envelope={**failed.envelope, "issues": found})


def doctor_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate import registry
    from delegate.doctor import diagnose

    owner = agent_owner(ctx)
    found = rooted(ctx, owner)
    if isinstance(found, Refusal):
        return found
    return diagnose(args, found, owner, registry.routes)


def route_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    """Start or stop a configured route's translator, which records its pid and port."""
    from delegate import registry
    from delegate.routes.base import RouteBusy, RouteDown

    configured = ctx.config.routes.get(args.name)
    if (
        args.action == "start"
        and configured is not None
        and configured.key_env is not None
        and not ctx.environ.get(configured.key_env)
    ):
        return Refusal(kind="bad_arguments", fields={"detail": configured.key_env})
    route = registry.routes(ctx.config, ctx.environ).get(args.name)
    if route is None:
        return Refusal(
            kind="bad_arguments",
            fields={
                "detail": f"{args.name}: {', '.join(registry.routes(ctx.config, ctx.environ))}"
            },
        )
    if args.action == "stop":
        stopped = route.stop()
        return Outcome(envelope={"ok": True, "route": args.name, "stopped": stopped}, text="")
    try:
        started = route.start()
    except RouteBusy as error:
        return Refusal(
            kind="route_busy", fields={"route": args.name, "threads": ", ".join(error.threads)}
        )
    except RouteDown:
        return Refusal(kind="route_down", fields={"route": args.name})
    if started is None:
        return Refusal(
            kind="bad_arguments",
            fields={
                "detail": f"{args.name}: {', '.join(registry.routes(ctx.config, ctx.environ))}"
            },
        )
    pid, port = started.pid, started.port
    envelope = {"ok": True, "route": args.name, "pid": pid, "port": port}
    return Outcome(envelope=envelope, text=f"{args.name}\t{pid or ''}\t{port or ''}")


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
    return Outcome(envelope={"ok": True}, text="")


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
    "models": models,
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
    "note": note_command,
    "ls": ls_command,
    "group": group_command,
    "usage": usage_command,
    "stats": stats_command,
    "gc": gc_command,
    "route": route_command,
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
    if isinstance(ctx, Refusal):
        return emit(error_outcome(ctx, None, None), args.json)
    thread_id = ThreadId(args.thread_id)
    try:
        ctx.store.thread(thread_id)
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
    known = {*COMMANDS, "config", "skills"}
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


def envelope_counts(envelope: Mapping[str, object]) -> tuple[int | None, int | None]:
    if isinstance(tasks := envelope.get("tasks"), (list, tuple)):
        if isinstance(notices := envelope.get("notices"), (list, tuple)):
            tasks = (*tasks, *notices)
        spilled = sum(1 for row in tasks if isinstance(row, dict) and "result_path" in row)
        return len(tasks), spilled
    if isinstance(task := envelope.get("task"), dict):
        return 1, int("result_path" in task or "result_path" in envelope)
    if isinstance(msgs := envelope.get("messages"), (list, tuple)):
        return len(msgs), int("result_path" in envelope)
    if "result_path" in envelope and isinstance(count := envelope.get("count"), int):
        return count, 1
    for key in ("rows", "targets", "deleted"):
        if isinstance(seq := envelope.get(key), (list, tuple)):
            return len(seq), None
    return None, None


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
                spilled=cast("int | None", meta.get("spilled")),
                fmt="json" if "--json" in args_list else "text",
            )


def dispatch(args_list: list[str], *, metrics_meta: dict[str, object] | None = None) -> int:
    as_json = "--json" in args_list
    try:
        if args_list[:1] == [SUPERVISE]:
            return supervise(args_list[1:])
        args = build_parser(verbose_help="--verbose" in args_list).parse_args(args_list)
        from delegate.store import TASK_ID, WORKER_ID, NotFound

        worker = args.command in ("queue", "steer", "answer", "approve", "deny", "close", "watch")
        ids = getattr(args, "task_ids", ()) or (getattr(args, "task_id", None),)
        for value in ids:
            if value is None or (WORKER_ID if worker else TASK_ID).fullmatch(value):
                continue
            expected = "WORKER_ID" if worker else "TASK_ID"
            if not (TASK_ID if worker else WORKER_ID).fullmatch(value):
                raise BadArguments(expected)
            corrected = value.partition(".")[0] if worker else f"{value}.1"
            refusal = Refusal(kind="bad_arguments", fields={"detail": expected})
            remedy = render(
                PromptKey.NEXT_ID,
                audience_harness=None,
                prompts_dir=None,
                command=args.command,
                id=corrected,
            )
            return emit(error_outcome(refusal, None, remedy), as_json)
        if args.command == "start" and args.deadline is not None and args.deadline <= 0:
            raise BadArguments(str(args.deadline))
        if args.command == "start" and (
            bool(args.targets) == (args.harness is not None)
            or (args.model is not None and args.harness is None)
        ):
            raise BadArguments(
                render(PromptKey.TARGET_REQUIRED, audience_harness=None, prompts_dir=None)
            )
        if args.command == "config" and args.action is None:
            return emit(
                error_outcome(
                    Refusal(kind="bad_arguments", fields={"detail": "config"}),
                    None,
                    render(PromptKey.NEXT_CONFIG_CHECK, audience_harness=None, prompts_dir=None),
                ),
                as_json,
            )
        if args.command == "config":
            return emit(config_command(args, environment(args.config_dir)), as_json)
        if args.command == "skills":
            from delegate import registry
            from delegate.skills import install

            try:
                text = install(
                    registry.harnesses({}),
                    home=Path.home(),
                    destination=args.dir,
                    settings=args.settings,
                    write=args.install,
                )
            except (OSError, ValueError, RuntimeError) as error:
                raise BadArguments(str(error)) from error
            return emit(Outcome(envelope={"ok": True, "text": text}, text=text), as_json)
        ctx = context(environment(args.config_dir))
        if isinstance(ctx, Refusal):
            return emit(error_outcome(ctx, None, None), as_json)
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
                return emit(error_outcome(refusal, ctx.config.prompts_dir, None), as_json)
        result = COMMANDS[args.command](args, ctx)
    except BadArguments as error:
        refusal = Refusal(kind="bad_arguments", fields={"detail": error.detail})
        return emit(error_outcome(refusal, None, None), as_json)
    except Exception as error:
        traceback.print_exc()
        refusal = Refusal(kind="internal", fields={"error": type(error).__name__})
        return emit(error_outcome(refusal, None, None), as_json)
    if isinstance(result, Refusal):
        wake = result.kind == "running_limit" and wakes(ctx, agent_owner(ctx))
        return emit(error_outcome(result, ctx.config.prompts_dir, None, wake=wake), as_json)
    if metrics_meta is not None:
        items, spilled = envelope_counts(result.envelope)
        metrics_meta["items"] = items
        metrics_meta["spilled"] = spilled
    code = emit(result, as_json)
    if (
        args.command == "watch"
        and getattr(args, "pane_child", False)
        and result.envelope.get("type") == "final"
        and "status" in result.envelope
    ):
        watch_hold(ctx, as_json)
    return code
