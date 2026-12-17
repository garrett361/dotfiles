"""Commands; output is rendered through prompts/."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
import traceback
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NoReturn, TextIO, TypeVar, assert_never, cast, get_args

from typing_extensions import override

from delegate.prompts.keys import SETTINGS_OPTION, Command, Migration, PromptKey
from delegate.prompts.render import (
    render,
    render_error,
    render_guide,
    render_help,
    render_migration,
    render_notice,
    render_quickstart,
    sender_note_pattern,
)
from delegate.types import Permissions, Refusal, SendDelivery, ThreadId

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine, Mapping, Sequence

    from delegate.config import Config, ConfigIssue, RouteConfig, Target
    from delegate.delegate import Bucket, DoctorRoute, DoctorSandbox, Services
    from delegate.harnesses.base import Harness, Harnesses, WorkerRole
    from delegate.machine import Sent
    from delegate.model import Owner, Task, Thread, WatchItem
    from delegate.stats import OutputSummary
    from delegate.store import Store
    from delegate.types import Approval, NestedNotice, Question, TaskId
    from delegate.usage import UsageTotals

PROG = "dg"
SUPERVISE = "supervise"
VERDICTS: Mapping[str, Literal["allow_once", "deny"]] = {"approve": "allow_once", "deny": "deny"}
DURATION_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}
EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_WAITING, EXIT_TIMEOUT, EXIT_REFUSED = range(6)
USAGE_KINDS = (
    "bad_arguments",
    "input_required",
    "invalid_choice",
    "group_unknown",
    "fields_unknown",
)
UNSETTLED = ("starting", "running")
WATCH_SLEEP_S = 0.25
WATCH_RECENT = 20
WATCH_CHARS = 160
NOTE_CHARS = 200
SKILLS = Path(__file__).resolve().parents[1] / "skills" / "delegate"
if not SKILLS.is_dir():
    SKILLS = Path(__file__).parent / "skills" / "delegate"
NOTES = "NOTES.md"
README = "README.md"
TOTAL = "total"
Result = TypeVar("Result")
COMPACT_COLUMNS = ("ID", "TARGET", "STATUS", "AGE", "TITLE")
COLUMNS = (
    "ID",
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


class BadArguments(Exception):
    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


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


@dataclass(frozen=True, kw_only=True, slots=True)
class Outcome:
    """What one command prints: a JSON envelope and its plain-text form, and the exit code."""

    envelope: Mapping[str, object]
    text: str
    code: int = EXIT_OK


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


def run(awaitable: Coroutine[object, object, Result]) -> Result:
    """Run one operation to completion; dg --help never loads asyncio."""
    import asyncio

    return asyncio.run(awaitable)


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
    from datetime import UTC, datetime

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
    stats.add_argument("--export", action="store_true")
    add("capabilities")
    models = add("models")
    models.add_argument("--harness")
    models.add_argument("--search")
    delegate = add("delegate")
    delegate.add_argument("target", nargs="*")
    delegate.add_argument("--title")
    delegate.add_argument("--group")
    delegate.add_argument("--after")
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
    status.add_argument("task_id")
    status.add_argument("--messages")
    status.add_argument("--fields")
    note = add("note")
    note.add_argument("text")
    watch = add("watch")
    watch.add_argument("task_id")
    watch.add_argument("--pane", action="store_true")
    watch.add_argument("--pane-child", action="store_true", help=argparse.SUPPRESS)
    wait = add("wait")
    wait.add_argument("task_ids", nargs="*")
    wait.add_argument("--all", action="store_true")
    wait.add_argument("--timeout", type=task_duration)
    wait.add_argument("--group")
    wait.add_argument("--fields")
    wait.add_argument("--tree", action="store_true")
    send = add("send")
    send.add_argument("task_id")
    send.add_argument("--brief-file", type=Path, action="append")
    send.add_argument("--output-schema", type=Path)
    send.add_argument("--delivery", choices=get_args(SendDelivery), default="queue")
    answer = add("answer")
    answer.add_argument("task_id")
    answer.add_argument("--request")
    answer.add_argument("--option")
    answer.add_argument("--brief-file", type=Path, action="append")
    for decide in (add("approve"), add("deny")):
        decide.add_argument("task_id")
        decide.add_argument("--request")
    for verb in ("cancel", "close"):
        command = add(verb)
        command.add_argument("task_id", nargs="?")
        command.add_argument("--group")
    route = add("route")
    route.add_argument("action", choices=("start", "stop"))
    route.add_argument("name")
    for verb in ("ls", "usage"):
        command = add(verb)
        if verb == "ls":
            command.add_argument("--fields")
            command.add_argument("--pending", action="store_true")
        selection = command.add_mutually_exclusive_group()
        selection.add_argument("--all", action="store_true")
        if verb == "usage":
            selection.add_argument("--session", action="store_true")
        selection.add_argument("--group")
    gc = add("gc")
    gc.add_argument("--older-than")
    gc.add_argument("--scratch", action="store_true")
    gc.add_argument("--metrics", action="store_true")
    gc.add_argument("--apply", action="store_true")
    add("config").add_argument("action", choices=("check",), nargs="?")
    doctor = add("doctor")
    doctor.add_argument("targets", nargs="*")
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


def error_outcome(
    refusal: Refusal, prompts_dir: Path | None, next_command: str | None, *, wake: bool = False
) -> Outcome:
    text = render_error(refusal, audience_harness=None, prompts_dir=prompts_dir, wake=wake)
    after = text.next if next_command is None else next_command
    error = {"kind": refusal.kind, "message": text.message, "next": after}
    line = render(PromptKey.ERROR, audience_harness=None, prompts_dir=prompts_dir, **error)
    code = EXIT_USAGE if refusal.kind in USAGE_KINDS else EXIT_REFUSED
    return Outcome(envelope={"ok": False, "error": error}, text=line, code=code)


def say(ctx: Context, key: PromptKey, **fields: object) -> str:
    return render(key, audience_harness=None, prompts_dir=ctx.config.prompts_dir, **fields)


def task_json(task: Task, verbose: bool) -> dict[str, object]:
    from delegate.delegate import TASK_METADATA, task_metadata
    from delegate.store import task_adapter

    data = task_adapter().dump_python(
        task, mode="json", exclude={"thread_phase", "live_usage"} | TASK_METADATA
    )
    if task.failure_detail is None:
        data.pop("failure_detail")
    if verbose:
        data.update(task_metadata(task))
    return data


def output_fields(args: argparse.Namespace) -> list[str] | None:
    keys = None if args.fields is None else args.fields.split(",")
    if keys is not None and not all(keys):
        raise BadArguments(args.fields)
    return keys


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


def exit_code(tasks: Sequence[Task], timed_out: bool, notices: Sequence[NestedNotice] = ()) -> int:
    statuses = {task.status for task in tasks}
    if "waiting" in statuses or any(notice.kind == "approval" for notice in notices):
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


def follow(
    ctx: Context, owner: Owner | None, tasks: Sequence[Task], notices: Sequence[NestedNotice] = ()
) -> str:
    """The next command after reading tasks: answer, wait, or retry a rejected result."""
    from delegate.types import Question

    for task in tasks:
        for request in task.pending:
            if isinstance(request, Question):
                return say(
                    ctx, PromptKey.NEXT_ANSWER, task_id=task.id, request_id=request.request_id
                )
            return say(ctx, PromptKey.NEXT_STATUS, task_id=task.id)
    for notice in notices:
        if notice.kind == "approval":
            return say(ctx, PromptKey.NEXT_STATUS, task_id=notice.task_id)
    unsettled = [task.id for task in tasks if task.status in UNSETTLED]
    if unsettled:
        return "" if wakes(ctx, owner) else wait_for(ctx, owner, [])
    rejected = [task.id for task in tasks if task.failure == "output_invalid"]
    if rejected:
        return say(ctx, PromptKey.NEXT_SEND, task_id=rejected[0])
    for task in tasks:
        if task.failure == "supervisor_lost":
            from delegate.delegate import doctor_next

            return doctor_next(ctx.config, ctx.store.thread(task.thread_id).target.name)
    earlier = [task.id for task in tasks if task.earlier_report]
    if earlier:
        return say(ctx, PromptKey.NEXT_EARLIER, task_id=earlier[0])
    from delegate.delegate import empty_result

    empty = [task.id for task in tasks if empty_result(ctx.store, task)]
    if empty:
        return say(ctx, PromptKey.NEXT_EARLIER, task_id=empty[0])
    return ""


def compact(count: int) -> str:
    for size, suffix in ((1_000_000, "M"), (1_000, "k")):
        if count >= size:
            return f"{count / size:.1f}{suffix}"
    return str(count)


def usage_field(ctx: Context, usage: UsageTotals) -> str:
    from delegate.prompts.render import cost_text

    tokens = compact(usage.input_tokens + usage.output_tokens)
    cost = cost_text(usage.cost_usd, usage.unpriced_turns > 0, 2)
    notional = cost_text(usage.notional_usd, usage.unpriced_turns > 0, 2)
    return say(ctx, PromptKey.TASK_USAGE, tokens=tokens, cost_usd=cost, notional_usd=notional)


def usage_row(ctx: Context, label: str, bucket: Bucket, width: int = 30) -> str:
    from delegate.prompts.render import cost_text
    from delegate.usage import reasoning_details

    usage = bucket.usage
    reasoning = reasoning_details(usage)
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
        label=label.ljust(width),
        tasks=bucket.tasks,
        turns=usage.turns,
        input_tokens=usage.input_tokens,
        cache_read_tokens=usage.cache_read_tokens,
        cache_write_tokens=usage.cache_write_tokens,
        output_tokens=usage.output_tokens,
        reasoning_tokens=reasoning["reasoning_tokens"]
        if reasoning["reasoning_tokens"] is not None
        else "unknown",
        reasoning_cost_usd=(
            "unknown"
            if reasoning["reasoning_tokens"] is None
            else cost_text(usage.reasoning_cost_usd, bool(usage.unpriced_reasoning_turns))
        ),
        reasoning_output_share=(
            f"{reasoning['reasoning_output_share']:.1%}"
            if reasoning["reasoning_output_share"] is not None
            else "unknown"
        ),
        cost_usd=cost_text(usage.cost_usd, usage.unpriced_turns > 0),
        notional_usd=cost_text(usage.notional_usd, usage.unpriced_turns > 0),
        flags=flags,
    )


def bucket_json(bucket: Bucket) -> dict[str, object]:
    from delegate.usage import reasoning_details

    return {
        "harness": bucket.harness,
        "model": bucket.model,
        "tasks": bucket.tasks,
        **asdict(bucket.usage),
        **reasoning_details(bucket.usage),
    }


def explained(
    ctx: Context,
    owner: Owner | None,
    tasks: Sequence[Task],
    *,
    refer: bool = True,
    fields: Sequence[str] | None = None,
    pointers: Mapping[str, str] | None = None,
    verbose: bool = False,
    include_notes: bool = True,
) -> str:
    """The tasks as their reader gets them: results, open requests and rejected output."""
    from delegate.delegate import empty_result, last_message_or_tool, task_metadata
    from delegate.prompts.render import fields_text, render_delivery

    ready = [task for task in tasks if task.status not in UNSETTLED or task.stall_at is not None]
    empty: dict[str, str] = {
        task.id: say(ctx, PromptKey.ACTIVITY, text=latest.text, age=age(latest.age_s))
        if (latest := last_message_or_tool(ctx.store.task_events(task))) is not None
        else say(ctx, PromptKey.ACTIVITY_NONE)
        for task in ready
        if empty_result(ctx.store, task)
    }
    parts = [
        render_delivery(
            ready,
            budget_bytes=ctx.config.limits.result_budget_bytes,
            audience_harness=owner.harness if owner else None,
            prompts_dir=ctx.config.prompts_dir,
            refer=refer,
            fields=fields,
            empty=empty,
            pointers=pointers,
            waiting=lambda task: ctx.store.delegated_running(task.thread_id),
            notes=ctx.store.latest_note if include_notes else None,
        )
    ]
    if verbose:
        parts.extend(f"{task.id} {fields_text(task_metadata(task))}" for task in tasks)
    for task in ready:
        if task.failure != "output_invalid" or (pointers and task.id in pointers):
            continue
        rejected = ctx.store.rejected(task.id)
        if rejected is not None:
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


def project_record(
    store: Store,
    task: Task,
    record: dict[str, object],
    fields: Sequence[str] | None = None,
    *,
    force: bool = False,
) -> str:
    from delegate.delegate import spill_payload
    from delegate.prompts.render import selected_fields

    data, text = task.result_json, task.result
    if task.failure == "output_invalid":
        data = store.rejected(task.id)
        record["rejected"] = data
    elif fields is not None:
        text = None
        data = selected_fields(task, fields) if data is not None else None
        record["fields"] = data
    pointer = spill_payload(store, task.id, text, data, fields, force_spill=force)
    if fields is not None or pointer:
        record.pop("result", None)
        record.pop("result_json", None)
    if pointer:
        path, preview = pointer
        record.pop("fields", None)
        record.pop("rejected", None)
        record.update(result_path=path, preview=preview)
        return f"result_path={path}\n{preview}"
    return ""


def tasks_outcome(
    ctx: Context,
    owner: Owner | None,
    tasks: Sequence[Task],
    timed_out: bool,
    fields: Sequence[str] | None = None,
    verbose: bool = False,
    notices: Sequence[NestedNotice] | None = None,
) -> Outcome:
    from delegate.delegate import delivered
    from delegate.model import TERMINAL

    noticed = [
        render_notice(
            notice,
            audience_harness=owner.harness if owner else None,
            prompts_dir=ctx.config.prompts_dir,
        )
        for notice in notices or ()
    ]
    shown = [delivered(task) for task in tasks]
    records = [task_json(task, verbose) for task in shown]
    after = follow(ctx, owner, tasks, notices or ())
    envelope: dict[str, object] = {
        "ok": True,
        "tasks": records,
        "timed_out": timed_out,
        "next": after,
    }
    if notices is not None:
        envelope["notices"] = [asdict(notice) for notice in notices]
    pointers: dict[str, str] = {}
    text = ""
    for force in (False, True):
        for task, record in zip(shown, records, strict=True):
            if task.status not in TERMINAL or task.id in pointers:
                continue
            if pointer := project_record(ctx.store, task, record, fields, force=force):
                pointers[task.id] = pointer
        text = explained(ctx, owner, shown, fields=fields, pointers=pointers, verbose=verbose)
        text = "\n\n".join(part for part in (text, *noticed) if part)
        envelope["text"] = text
        if force or len(compact_json(envelope)) < (2000 if len(tasks) == 1 else 1200):
            break
    lines = "\n\n".join(part for part in (text, after and f"next: {after}") if part)
    return Outcome(envelope=envelope, text=lines, code=exit_code(tasks, timed_out, notices or ()))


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
        config_issues,
        may_request_approval,
        orchestrator_caps,
        parent_modes,
        probe_targets_readiness,
        resolve_effort,
        target_efforts,
        target_policies,
    )
    from delegate.harnesses.base import EffortDiscoveryError
    from delegate.prompts.render import fields_text, render_issue

    owner = agent_owner(ctx)
    found = rooted(ctx, owner)
    if isinstance(found, Refusal):
        return found
    ctx = found
    caps = orchestrator_caps(owner, ctx.harnesses)
    scratch = ctx.store.orchestrator_scratch(owner) if owner is not None else None
    folder = config_dir(ctx.environ)
    readme = folder / README
    parent = ctx.store.thread(owner.parent_thread) if owner and owner.parent_thread else None
    live = parent_modes(owner, parent, ctx.harnesses) if owner else (None, "default")
    depth = parent.depth if parent is not None else 0
    max_depth = parent.max_depth if parent is not None else ctx.config.limits.max_depth
    orchestrator = None
    if owner is not None:
        notes = SKILLS / (owner.harness or "") / NOTES
        orchestrator = {
            "harness": owner.harness,
            "session": owner.session,
            "permissions": live[0],
            "depth": depth,
            "max_depth": max_depth,
            "notes": str(notes) if notes.exists() else None,
            "push": bool(caps and caps.can_receive_push),
            "wait_command": "" if caps and caps.can_receive_push else wait_for(ctx, owner, []),
            "wait_advice": say(ctx, PromptKey.WAKE_ADVICE, wait_command="")
            if caps and caps.can_receive_push
            else say(ctx, PromptKey.BACKGROUND_WAIT),
        }
    issues = list(config_issues(ctx.config, ctx.harnesses))
    route_map = registry.routes(ctx.config, ctx.environ)
    resolved_targets = target_policies(
        ctx.config, ctx.harnesses, live, parent.limits if parent else ctx.config.limits
    )
    readiness_map = run(
        probe_targets_readiness(
            resolved_targets,
            ctx.config,
            ctx.harnesses,
            route_map,
            ctx.environ,
        )
    )
    targets = []
    target_lines: list[str] = []
    for target, policy in resolved_targets:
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
        readiness = readiness_map[target.name]
        targets.append(
            {
                "name": target.name,
                "harness": target.harness,
                "model": target.model,
                "route": target.route,
                "permissions": {
                    "effective": policy.effective,
                    "ceiling": policy.ceiling,
                    "bound_by": policy.bound_by,
                    "supported": policy.supported,
                },
                "can_plan": policy.can_plan,
                "can_steer": policy.can_steer,
                "ready": readiness.ready,
                "reason": readiness.reason,
                "next": readiness.next,
                "can_resume": policy.can_resume,
                "asks_questions": ctx.harnesses[target.harness]
                .worker.capabilities(ctx.harnesses[target.harness].version())
                .can_ask_questions,
                "may_request_approval": may_request_approval(
                    target,
                    ctx.harnesses,
                    limits=ctx.config.limits,
                    owner=owner,
                    parent=parent,
                ),
                "effort": target.effort,
                "accepted_efforts": None if accepted is None else list(accepted),
                "effort_error": effort_error,
                "note": target.note,
            }
        )
        if args.target is not None and target.name != args.target:
            continue
        if args.fields:
            target_lines.append(
                "  " + fields_text({key: targets[-1].get(key) for key in args.fields.split(",")})
            )
            continue
        parts = [target.name, target.harness, target.model]
        parts.append(f"permissions={policy.effective}")
        parts.append(f"can_plan={policy.can_plan}")
        parts.append(f"can_steer={policy.can_steer}")
        parts.append(f"approvals={targets[-1]['may_request_approval']}")
        parts.append(f"questions={targets[-1]['asks_questions']}")
        parts.append(f"can_resume={targets[-1]['can_resume']}")
        if target.effort is not None:
            parts.append(f"effort={target.effort}")
        if accepted:
            parts.append(f"efforts={','.join(str(v) for v in accepted)}")
        elif effort_error is not None:
            parts.append(f"effort_error={effort_error}")
        if not readiness.ready:
            parts.append("ready=False")
            if readiness.reason:
                parts.append(f"reason={readiness.reason}")
            if readiness.next:
                parts.append(f"next={readiness.next}")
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
        "plans": ctx.store.plans(),
        "max_running": ctx.config.limits.max_running,
        "harnesses": sorted(ctx.harnesses),
        "unavailable": unavailable,
        "config_dir": str(folder),
        "config_readme": str(readme) if readme.is_file() else None,
        "orchestrator_scratch": str(scratch) if scratch is not None else None,
        "next": after,
    }
    lines = [
        f"config: {folder}",
        f"max_running: {ctx.config.limits.max_running}",
        f"orchestrator_scratch: {scratch}",
        *[f"{key}: {json.dumps(value)}" for key, value in ctx.store.plans().items()],
    ]
    if readme.is_file():
        lines.append(f"readme: {readme}")
    if owner is not None and orchestrator is not None:
        lines.append(
            f"orchestrator: {owner.harness} session={owner.session} "
            f"permissions={orchestrator['permissions'] or '-'} "
            f"depth={orchestrator['depth']}/{orchestrator['max_depth']}"
        )
        lines.append(f"notes: {orchestrator['notes'] or '-'}")
        lines.append(f"push: {'yes' if orchestrator['push'] else 'no'}")
        lines.append(f"wait: {orchestrator['wait_command']}")
        lines.append(str(orchestrator["wait_advice"]))
    lines.append("targets:")
    lines += target_lines
    lines += [f"unavailable: {message}" for message in unavailable.values()]
    lines.append(f"next: {after}")
    return Outcome(envelope=envelope, text="\n".join(lines))


def models(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.config import NATIVE_ROUTE, Target
    from delegate.registry import routes
    from delegate.routes.base import RouteDown, RouteEnv

    if args.harness is not None and args.harness not in ctx.harnesses:
        return Refusal(
            kind="bad_arguments", fields={"detail": f"{args.harness}: {', '.join(ctx.harnesses)}"}
        )
    found = []
    unlisted = []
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
        listed = harness.worker.list_models(route_env)
        if not listed:
            unlisted.append(name)
        for model in listed:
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
    rows += [say(ctx, PromptKey.MODELS_UNLISTED, harness=name) for name in unlisted]
    envelope = {"ok": True, "models": found, "unlisted": unlisted}
    return Outcome(envelope=envelope, text="\n".join(rows))


def load_schema(path: Path) -> Mapping[str, object]:
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import SchemaError

    try:
        schema = json.loads(path.read_text())
        Draft202012Validator.check_schema(schema)
    except (OSError, UnicodeError, json.JSONDecodeError, SchemaError) as error:
        raise BadArguments(f"{path}: {str(error).splitlines()[0]}") from error
    if not isinstance(schema, dict):
        raise BadArguments(str(path))
    return schema


def delegate_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.delegate import DelegateRequest, advice, delegate, delegate_many, title_of
    from delegate.types import RequestId, TaskId

    owner = find_owner(ctx)
    if isinstance(owner, Refusal):
        return owner
    found = rooted(ctx, owner)
    if isinstance(found, Refusal):
        return found
    ctx = found
    if args.after == "":
        raise BadArguments(args.after)
    brief = read_text("delegate", args.brief_file)
    if isinstance(brief, Refusal):
        return brief
    schema = load_schema(args.output_schema) if args.output_schema is not None else None
    title = title_of(brief) if args.title is None else args.title
    request = DelegateRequest(
        brief=brief,
        title=title,
        group=args.group,
        deadline_s=args.deadline,
        after=tuple(TaskId(value) for value in args.after.split(",")) if args.after else (),
        cwd=args.cwd.resolve(),
        target=args.target[0] if args.target else None,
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
    if len(args.target) > 1:
        if args.request_id:
            raise BadArguments(args.request_id)
        group = args.group if args.group is not None else title
        requests = tuple(replace(request, target=target, group=group) for target in args.target)
        tasks = run(delegate_many(requests, owner=owner, services=services_for(ctx)))
        if isinstance(tasks, Refusal):
            return tasks
        ids = [task.id for task in tasks]
        threads = [ctx.store.thread(task.thread_id) for task in tasks]
        line = advice(owner, ctx.harnesses, ids, ctx.config)
        return Outcome(
            envelope={
                "ok": True,
                "task_ids": ids,
                "advice": line,
                "next": "" if wakes(ctx, owner) else wait_for(ctx, owner, []),
                "group": group,
                "tasks": [
                    {
                        "target": target,
                        "task_id": task.id,
                        "depth": thread.depth,
                        "max_depth": thread.max_depth,
                    }
                    for target, task, thread in zip(args.target, tasks, threads, strict=True)
                ],
            },
            text="\n".join(
                [
                    *(
                        f"{task.id} depth={thread.depth} max_depth={thread.max_depth}"
                        for task, thread in zip(tasks, threads, strict=True)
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
    line = advice(owner, ctx.harnesses, [task.id], ctx.config)
    after = "" if wakes(ctx, owner) else wait_for(ctx, owner, [])
    thread = ctx.store.thread(task.thread_id)
    envelope = {
        "ok": True,
        "depth": thread.depth,
        "max_depth": thread.max_depth,
        "task_id": task.id,
        "thread_id": task.thread_id,
        "status": task.status,
        "advice": line,
        "next": after,
    }
    return Outcome(
        envelope=envelope,
        text=f"{task.id} depth={thread.depth} max_depth={thread.max_depth}\n{line}",
    )


def request_json(request: Question | Approval) -> dict[str, object]:
    return {"kind": type(request).__name__.lower(), **asdict(request)}


def waiting_inputs(ctx: Context, task: Task) -> tuple[TaskId, ...]:
    from delegate.model import TERMINAL

    return tuple(
        task_id
        for task_id in task.after
        if task.status == "starting" and ctx.store.task(task_id).status not in TERMINAL
    )


def task_status(ctx: Context, task: Task) -> str:
    inputs = waiting_inputs(ctx, task)
    if inputs:
        return say(ctx, PromptKey.WAITING_INPUTS, tasks=", ".join(inputs))
    if task.unsuccessful_inputs:
        return (
            task.status
            + " "
            + say(ctx, PromptKey.UNSUCCESSFUL_INPUTS, tasks=", ".join(task.unsuccessful_inputs))
        )
    return task.status


def silence(ctx: Context, task: Task) -> str:
    if task.status != "running" or task.stall_at is None or task.last_event_at is None:
        return ""
    from delegate.prompts.render import duration_text

    return say(ctx, PromptKey.SILENT, duration=duration_text(time.time() - task.last_event_at))


def status_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.delegate import activity, messages, status

    keys = output_fields(args)

    if args.messages is not None:
        checked = messages((), args.messages)
        if isinstance(checked, Refusal):
            return checked
    task = status(ctx.store, args.task_id)
    if isinstance(task, Refusal):
        return task
    thread = ctx.store.thread(task.thread_id)
    owner = agent_owner(ctx)
    latest_note = ctx.store.latest_note(task)
    head = (
        f"{task.id} {task_status(ctx, task)} {usage_field(ctx, task.usage)} {silence(ctx, task)}"
    ).rstrip()
    note_line = say(ctx, PromptKey.STATUS_NOTE, text=latest_note) if latest_note else ""
    after = follow(ctx, owner, [task])
    record = task_json(task, args.verbose)
    envelope: dict[str, object] = {
        "ok": True,
        "task": record,
        "target": thread.target.name,
        "pinned_permissions": thread.target.permissions,
        "pending": [request_json(request) for request in task.pending],
        "waiting_inputs": list(waiting_inputs(ctx, task)),
        "note": latest_note,
        "next": after,
    }
    events = ctx.store.task_events(task)
    latest = activity(events, task)
    envelope["activity"] = asdict(latest) if latest is not None else None
    text = ""
    if args.messages is not None:
        selected = messages(events, args.messages)
        if isinstance(selected, Refusal):
            return selected
        envelope["messages"] = list(selected)
        from delegate.prompts.render import failure_text

        text = "\n\n".join(filter(None, (failure_text(task), *selected)))
    pointer = project_record(ctx.store, task, record, keys)
    if not pointer and len(compact_json(envelope)) >= 2000:
        pointer = project_record(ctx.store, task, record, keys, force=True)
    envelope["rejected"] = record.pop("rejected", None)
    if args.messages is None:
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


def note_refusal(refusal: Refusal) -> Refusal:
    if refusal.kind == "owner_not_found":
        return Refusal(kind="note_plain", fields={})
    if refusal.kind == "lineage_mismatch":
        return Refusal(kind="note_hidden", fields={"thread_id": refusal.fields["thread_id"]})
    return refusal


def note_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.delegate import note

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


def watch_display(ctx: Context, thread: Thread, item: WatchItem) -> WatchItem:
    """A send as the reader sees it, without a sender line any agent send carries."""
    if item.kind not in ("steer", "followup"):
        return item
    pattern = sender_note_pattern(
        audience_harness=thread.target.harness, prompts_dir=ctx.config.prompts_dir
    )
    match = pattern.match(item.text)
    return replace(item, text=item.text[match.end() :]) if match is not None else item


def watch_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.delegate import find_task, watch_item, watch_lost, watch_pane
    from delegate.model import TERMINAL
    from delegate.store import EventTail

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
            item = watch_shaped(ctx, watch_display(ctx, thread, item))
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
    from delegate.delegate import group_members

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
    from delegate.delegate import outstanding, wait
    from delegate.store import owner_key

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


def reply_outcome(
    ctx: Context, owner: Owner | None, reply: Sent | Task | Refusal
) -> Outcome | Refusal:
    from delegate.delegate import answered
    from delegate.machine import Sent

    if isinstance(reply, Refusal):
        return reply
    if isinstance(reply, Sent):
        after = "" if wakes(ctx, owner) else wait_for(ctx, owner, [])
    else:
        after = follow(ctx, owner, [reply])
        if reply.status in UNSETTLED and wakes(ctx, owner):
            after = ""
    envelope, text = answered(reply, after)
    return Outcome(envelope=envelope, text=text)


def send_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.delegate import send, validate_send

    refusal = validate_send(args.delivery, {} if args.output_schema is not None else None)
    if refusal is not None:
        return refusal

    text = read_text("send", args.brief_file)
    if isinstance(text, Refusal):
        return text
    schema = load_schema(args.output_schema) if args.output_schema is not None else None
    owner = agent_owner(ctx)
    reply = run(
        send(
            args.task_id,
            text,
            args.delivery,
            owner=owner,
            services=services_for(ctx),
            output_schema=schema,
        )
    )
    return reply_outcome(ctx, owner, reply)


def answer_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.delegate import answer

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
    from delegate.delegate import decide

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


def cancel_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    return group_action(args, ctx, close=False)


def close_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    return group_action(args, ctx, close=True)


def group_action(args: argparse.Namespace, ctx: Context, *, close: bool) -> Outcome | Refusal:
    import asyncio

    from delegate.delegate import cancel, close_thread

    members = selected_group(args, ctx)
    if isinstance(members, Refusal):
        return members
    if members is None and args.task_id is None:
        raise BadArguments(args.command)
    operation = close_thread if close else cancel
    if members is None:
        return reply_outcome(
            ctx,
            agent_owner(ctx),
            run(operation(ctx.store, args.task_id, services=services_for(ctx))),
        )

    async def perform() -> list:
        return await asyncio.gather(
            *(operation(ctx.store, task_id, services=services_for(ctx)) for task_id in members)
        )

    replies = run(perform())
    for reply in replies:
        if isinstance(reply, Refusal):
            return reply
    return tasks_outcome(ctx, agent_owner(ctx), replies, False)


def age(seconds: float) -> str:
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if seconds >= size:
            return f"{int(seconds // size)}{unit}"
    return f"{int(seconds)}s"


def start_time(created: float, now: float) -> str:
    moment = time.localtime(created)
    pattern = "%H:%M" if moment[:3] == time.localtime(now)[:3] else "%b %d %H:%M"
    return time.strftime(pattern, moment)


def started_at(created: float) -> str:
    return datetime.fromtimestamp(created).astimezone().isoformat(timespec="seconds")


def request_text(request: Question | Approval) -> str:
    from delegate.types import Question

    return request.text if isinstance(request, Question) else request.action


def format_table(rows: Sequence[Sequence[str]]) -> list[str]:
    widths = [max(len(line[index]) for line in rows) for index in range(len(rows[0]))]
    return [
        "  ".join(cell.ljust(width) for cell, width in zip(line, widths, strict=True)).rstrip()
        for line in rows
    ]


def omission_lines(omitted_history: int, overflow_actionable: int) -> list[str]:
    lines: list[str] = []
    if overflow_actionable:
        lines.append(f"+{overflow_actionable} actionable (dg ls --verbose)")
    if omitted_history:
        lines.append(f"+{omitted_history} omitted (dg ls --verbose)")
    return lines


def ls_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.delegate import activity, dead_owners, group_fields, listed, select_entries, usage
    from delegate.model import TERMINAL
    from delegate.prompts.render import fields_text
    from delegate.store import hostname, owner_key

    verbose = args.verbose
    valid_ls_fields = {
        "task_id",
        "thread_id",
        "parent_thread",
        "owner_gone",
        "depth",
        "title",
        "target",
        "harness",
        "model",
        "permissions",
        "plan",
        "pinned_permissions",
        "status",
        "waiting_inputs",
        "unsuccessful_inputs",
        "silent",
        "activity",
        "note",
        "age_s",
        "started_at",
        "usage",
        "host",
        "asks",
    }
    field_keys = args.fields.split(",") if args.fields is not None else None
    if field_keys is not None:
        if any(not key for key in field_keys):
            raise BadArguments(args.fields)
        if args.group is None and (set(field_keys) - valid_ls_fields):
            raise BadArguments(f"--fields={args.fields}")

    owner = None if args.all else agent_owner(ctx)
    members = selected_group(args, ctx)
    if isinstance(members, Refusal):
        return members
    entries, unreadable = listed(ctx.store, owner, members)
    if field_keys is not None and args.group is not None:
        accepted = group_fields(ctx.store, entries)
        unknown = set(field_keys) - accepted
        if unknown:
            return Refusal(
                kind="fields_unknown",
                fields={
                    "group": args.group,
                    "fields": ", ".join(sorted(unknown)),
                    "accepted": ", ".join(sorted(accepted)) or "none",
                },
            )
    if args.pending:
        caller = agent_owner(ctx)
        if caller is None:
            return Refusal(kind="owner_not_found", fields={})
        entries = [
            (task, thread)
            for task, thread in entries
            if owner_key(thread.owner) == owner_key(caller)
            and (task.status not in TERMINAL or task.pending or task.delivery == "pending")
        ]
    total, _ = usage(ctx.store, owner, members, config=ctx.config)
    owner_dead = dead_owners(entries)
    selection = select_entries(
        entries,
        owner_dead=owner_dead,
        status=args.status,
        target=args.target,
        limit=args.limit,
        verbose=verbose,
    )
    shown_entries = selection.shown
    now = time.time()
    activities = {
        task.id: activity(ctx.store.task_events(task, tail_bytes=65536), task)
        if task.status not in TERMINAL
        else None
        for task, _ in shown_entries
    }
    notes = {
        task.id: ctx.store.latest_note(task) if task.status not in TERMINAL else None
        for task, _ in shown_entries
    }
    labels = {}
    for task_id, latest in activities.items():
        if notes[task_id]:
            labels[task_id] = say(ctx, PromptKey.STATUS_NOTE, text=notes[task_id])
        elif latest is not None:
            labels[task_id] = f"{latest.kind} {age(latest.age_s)}"
        else:
            labels[task_id] = ""
    rows: list[dict[str, object]] = [
        {
            "task_id": task.id,
            "thread_id": task.thread_id,
            "parent_thread": thread.owner.parent_thread,
            "owner_gone": owner_dead[task.id],
            "depth": thread.depth,
            "title": task.title,
            "target": thread.target.name,
            "harness": thread.target.harness,
            "model": thread.target.model,
            "permissions": thread.runtime_mode,
            "plan": thread.interaction_mode == "plan",
            "pinned_permissions": thread.target.permissions,
            "status": task.status,
            "waiting_inputs": list(waiting_inputs(ctx, task)),
            "unsuccessful_inputs": list(task.unsuccessful_inputs),
            "silent": silence(ctx, task),
            "activity": asdict(latest) if (latest := activities[task.id]) is not None else None,
            "note": notes[task.id],
            "age_s": round(now - task.created),
            "started_at": started_at(task.created),
            "usage": asdict(task.usage),
            "host": task.supervisor.host
            if task.supervisor and task.supervisor.host != hostname()
            else "",
            "asks": "; ".join(request_text(request) for request in task.pending),
        }
        for task, thread in shown_entries
    ]
    envelope: dict[str, object] = {
        "ok": True,
        "tasks": rows,
        "total": bucket_json(total),
        "unreadable": list(unreadable),
    }
    hints = omission_lines(selection.omitted_history, selection.overflow_actionable)
    if selection.omitted_history or members is not None:
        envelope["omitted"] = selection.omitted_history
    if selection.overflow_actionable or members is not None:
        envelope["overflow_actionable"] = selection.overflow_actionable
    if members is not None or args.pending:
        lines = []
        for row, (task, _) in zip(rows, shown_entries, strict=True):
            digest_keys = field_keys if members is not None else None
            result = project_record(ctx.store, task, row, digest_keys).replace("\n", " ", 1)
            if not result:
                if digest_keys:
                    result = fields_text(cast("dict[str, object]", row["fields"]) or {})
                    row["result"] = None
                else:
                    result = (task.result or "").split("\n", 1)[0]
                    row.update(result=result, fields=task.result_json if args.pending else {})
            if members is not None:
                lines.append(
                    f"{task.id} {task_status(ctx, task)} "
                    f"{age((task.finished_at or now) - task.created)} "
                    f"{start_time(task.created, now)} "
                    f"{usage_field(ctx, task.usage)} {row['silent']} {labels[task.id]} {result}"
                )
        if members is not None:
            if owner is not None:
                folder = str(ctx.store.group_folder(owner, args.group))
                envelope["folder"] = folder
                lines.insert(0, folder)
            return Outcome(envelope=envelope, text="\n".join([*lines, *hints]))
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
            status = f"{task_status(ctx, task)} {row['silent']}".rstrip()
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
                        f"{task.title} {labels[task.id]}" if notes[task.id] else task.title,
                        *((str(row["asks"]),) if has_asks else ()),
                    )
                )
        json_rows = rows
        if not verbose:
            keys = ("task_id", "target", "status", "age_s", "title", "asks", "note")
            if args.pending:
                keys += (
                    "waiting_inputs",
                    "unsuccessful_inputs",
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

    def tree_lines() -> list[tuple[str, ...] | str]:
        by_thread: dict[ThreadId, list[tuple[Task, tuple[str, ...] | None]]] = {}
        threads: dict[ThreadId, Thread] = {}
        visible = {task.id: cell for (task, _), cell in zip(shown_entries, cells, strict=True)}
        for task, thread in entries:
            if (args.status and task.status != args.status) or (
                args.target and thread.target.name != args.target
            ):
                continue
            by_thread.setdefault(thread.id, []).append((task, visible.get(task.id)))
            threads[thread.id] = thread
        parent_of: dict[ThreadId, ThreadId | None] = {}
        for thread in threads.values():
            parent = thread.owner.parent_thread
            parent_of[thread.id] = parent if parent in threads and parent != thread.id else None
        verified: set[ThreadId] = set()
        for start in threads:
            if start in verified:
                continue
            path: list[ThreadId] = []
            index: dict[ThreadId, int] = {}
            node: ThreadId | None = start
            while node is not None and node not in verified:
                if node in index:
                    cycle = path[index[node] :]
                    newest = max(cycle, key=lambda member: (threads[member].created, member))
                    parent_of[newest] = None
                    break
                index[node] = len(path)
                path.append(node)
                node = parent_of[node]
            verified.update(path)
        children: dict[ThreadId, list[Thread]] = {}
        roots: list[Thread] = []
        for thread in threads.values():
            parent = parent_of[thread.id]
            if parent is not None:
                children.setdefault(parent, []).append(thread)
            else:
                roots.append(thread)
        roots.sort(key=lambda found: found.created, reverse=True)
        for found in children.values():
            found.sort(key=lambda child: child.created)

        output: list[tuple[str, ...] | str] = []

        def walk(thread: Thread, depth: int) -> tuple[int, int, float]:
            displayed = any(cell for _, cell in by_thread[thread.id])
            tokens = 0
            unsettled = 0
            latest = float("-inf")
            for task, cell in by_thread[thread.id]:
                if cell is not None:
                    output.append(("  " * depth + cell[0], *cell[1:]))
                tokens += task.usage.input_tokens + task.usage.output_tokens
                unsettled += int(task.status not in TERMINAL)
                for moment in (task.last_event_at, task.finished_at, task.created):
                    if moment is not None:
                        latest = max(latest, moment)
            for child in children.get(thread.id, []):
                child_tokens, child_unsettled, child_latest = walk(child, depth + int(displayed))
                tokens += child_tokens
                unsettled += child_unsettled
                latest = max(latest, child_latest)
            if displayed and thread.id in children:
                output.append(
                    "  " * depth
                    + say(
                        ctx,
                        PromptKey.LS_TOTALS,
                        tokens=compact(tokens),
                        unsettled=unsettled,
                        activity=age(now - latest),
                    )
                )
            return tokens, unsettled, latest

        for root in roots:
            walk(root, 0)
        return output

    rendered = cells if args.pending or field_keys is not None else tree_lines()
    table = iter(
        format_table([active_columns, *(row for row in rendered if isinstance(row, tuple))])
    )
    lines = [next(table), *(row if isinstance(row, str) else next(table) for row in rendered)]
    lines.extend(hints)
    lines.append(usage_row(ctx, TOTAL, total))
    return Outcome(envelope=envelope, text="\n".join(lines))


def stats_cell(row: Mapping[str, object], key: str) -> str:
    value = row[key]
    if value is None:
        return "unknown"
    cell = format(value, ".6g") if isinstance(value, float) else str(value)
    gaps = row["unknown_tasks"]
    missing = gaps.get(key) if isinstance(gaps, dict) else None
    return f"{cell} (+{missing} unknown)" if missing else cell


def stats_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.delegate import OUTPUT_COMMANDS_LIMIT
    from delegate.metrics import metrics_dir
    from delegate.stats import (
        InvalidMetrics,
        aggregate,
        aggregate_output,
        export_metrics,
        read,
        read_output,
    )

    verbose = args.verbose
    root = metrics_dir(ctx.config, ctx.store.root, ctx.environ)
    if args.export and args.by:
        return Refusal(kind="bad_arguments", fields={"detail": "--export/--by"})
    try:
        if args.export:
            exported = export_metrics(root, args.since)
            return Outcome(envelope={"ok": True, **exported}, text=compact_json(exported))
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
    from delegate.delegate import (
        OUTPUT_COMMANDS_LIMIT,
        output_summary,
        readable_tasks,
        root_owner,
        usage,
    )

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
    total, buckets = usage(ctx.store, owner, members, config=ctx.config)
    dg_output = output_summary(
        ctx.config,
        ctx.store,
        ctx.environ,
        owner=scope,
        verbose=verbose,
    )
    omitted = 0 if verbose else max(0, len(buckets) - OUTPUT_COMMANDS_LIMIT)
    buckets = buckets[: len(buckets) - omitted]
    labels = [f"{bucket.harness}/{bucket.model}" for bucket in buckets]
    width = max([30, *(len(label) for label in labels)])
    lines = [usage_row(ctx, TOTAL, total, width)]
    lines += [f"{key}: {json.dumps(value)}" for key, value in ctx.store.plans().items()]
    lines += [
        usage_row(ctx, label, bucket, width) for label, bucket in zip(labels, buckets, strict=True)
    ]
    lines.extend(omission_lines(omitted, 0))
    output_scope = ("session" if scope is not None else "all") if args.group is not None else None
    lines.extend(dg_output_lines(dg_output, verbose=verbose, scope=output_scope))
    envelope = {
        "ok": True,
        "total": bucket_json(total),
        "buckets": [bucket_json(bucket) for bucket in buckets],
        "omitted": omitted,
        "plans": ctx.store.plans(),
        "dg_output": dg_output,
        "unreadable": list(unreadable),
    }
    return Outcome(envelope=envelope, text="\n".join(lines))


def task_duration(text: str) -> float:
    import math

    try:
        scale = DURATION_UNITS.get(text[-1:], 1)
        value = float(text[:-1] if text[-1:] in DURATION_UNITS else text) * scale
    except ValueError as error:
        raise BadArguments(text) from error
    if not math.isfinite(value):
        raise BadArguments(text)
    return value


def duration_s(text: str) -> float:
    number, unit = text[:-1], text[-1:]
    if unit not in DURATION_UNITS or not number.isdigit():
        raise BadArguments(text)
    return int(number) * DURATION_UNITS[unit]


def gc_command(args: argparse.Namespace, ctx: Context) -> Outcome | Refusal:
    from delegate.delegate import clear_scratch, collect
    from delegate.metrics import metrics_dir, prune_metrics

    if args.metrics:
        if args.scratch:
            return Refusal(kind="bad_arguments", fields={"detail": "--metrics/--scratch"})
        if args.older_than is None:
            return Refusal(kind="bad_arguments", fields={"detail": "--older-than"})
        root = metrics_dir(ctx.config, ctx.store.root, ctx.environ)
        deleted = prune_metrics(root, duration_s(args.older_than), apply=args.apply)
        return Outcome(
            envelope={"ok": True, "dry_run": not args.apply, "deleted": deleted},
            text="\n".join(deleted),
        )
    if args.apply:
        return Refusal(kind="bad_arguments", fields={"detail": "--apply"})
    if args.scratch and args.older_than is not None:
        return Refusal(kind="bad_arguments", fields={"detail": "--scratch/--older-than"})
    deleted = (
        clear_scratch(ctx.store)
        if args.scratch
        else collect(
            ctx.store, duration_s(args.older_than if args.older_than is not None else "14d")
        )
    )
    return Outcome(envelope={"ok": True, "deleted": deleted}, text="\n".join(deleted))


def config_command(args: argparse.Namespace, environ: Mapping[str, str]) -> Outcome:
    from delegate import registry
    from delegate.config import check_config, failed_config_path
    from delegate.delegate import config_issues, target_effort_issues
    from delegate.prompts.render import override_issues, render_issue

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
    """Check targets and installed harnesses without starting a worker."""
    import asyncio
    import shutil

    from delegate import registry
    from delegate.config import NATIVE_ROUTE
    from delegate.delegate import (
        DOCTOR_PROBE_TIMEOUT_S,
        config_issues,
        effective_mode,
        probe_route,
        probe_sandbox,
    )
    from delegate.env import probe_env
    from delegate.prompts.render import render, render_issue
    from delegate.routes.base import RouteDown, RouteEnv

    owner = agent_owner(ctx)
    found = rooted(ctx, owner)
    if isinstance(found, Refusal):
        return found
    ctx = found
    parent = ctx.store.thread(owner.parent_thread) if owner and owner.parent_thread else None
    prompts_dir = ctx.config.prompts_dir
    issues = config_issues(ctx.config, ctx.harnesses)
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
    routes = registry.routes(ctx.config, ctx.environ)
    next_config = render(
        PromptKey.NEXT_CONFIG_CHECK, audience_harness=None, prompts_dir=prompts_dir
    )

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
    ) -> tuple[dict[str, object], dict[str, object]]:
        found = target_issues(name)
        rendered = [
            {
                "kind": issue.kind,
                "where": issue.where,
                "message": render_issue(issue, audience_harness=None, prompts_dir=prompts_dir),
            }
            for issue in found
        ]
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
                prompts_dir=prompts_dir,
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
            route_task = group.create_task(
                probe_route(
                    route_name,
                    route,
                    configured,
                    ctx.environ,
                    prompts_dir=prompts_dir,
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
        binary = binary_task.result()
        login = login_task.result()
        route_result = route_task.result()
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
    lines = (
        [] if verbose else [f"doctor: passed={len(ready)}/{len(targets)} failed={len(displayed)}"]
    )
    lines += [
        render(PromptKey.DOCTOR_ROW, audience_harness=None, prompts_dir=prompts_dir, **fields)
        for _, fields in displayed
    ]
    if verbose:
        lines += [
            render(
                PromptKey.DOCTOR_HARNESS,
                audience_harness=None,
                prompts_dir=prompts_dir,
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
            prompts_dir=prompts_dir,
            target=ready[0],
        )
    else:
        after = next_config
    if after:
        lines.append(
            render(
                PromptKey.DOCTOR_NEXT, audience_harness=None, prompts_dir=prompts_dir, next=after
            )
        )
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
    return Outcome(envelope=envelope, text="\n".join(lines), code=code)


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

    def reload() -> Services | Refusal:
        updated = context(dict(found.environ))
        if isinstance(updated, Refusal):
            return updated
        return services_for(updated)

    run(serve(services_for(found), owner, reload))
    return Outcome(envelope={"ok": True}, text="")


COMMANDS: Mapping[str, Callable[[argparse.Namespace, Context], Outcome | Refusal]] = {
    "capabilities": capabilities,
    "models": models,
    "delegate": delegate_command,
    "status": status_command,
    "watch": watch_command,
    "wait": wait_command_run,
    "send": send_command,
    "answer": answer_command,
    "approve": decide_command,
    "deny": decide_command,
    "cancel": cancel_command,
    "close": close_command,
    "note": note_command,
    "ls": ls_command,
    "usage": usage_command,
    "stats": stats_command,
    "gc": gc_command,
    "route": route_command,
    "doctor": doctor_command,
    "hook": hook_command,
    "mcp": mcp_command,
}


def supervise(argv: list[str]) -> int:
    import fcntl

    from delegate import registry
    from delegate.store import ID, NotFound
    from delegate.supervisor import run

    parser = Parser(prog=SUPERVISE)
    parser.add_argument("thread_id")
    parser.add_argument("--ready-fd", type=int)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if not ID.fullmatch(args.thread_id):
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


def compact_json(envelope: Mapping[str, object]) -> str:
    return json.dumps(envelope, ensure_ascii=False, separators=(",", ":"))


def emit(outcome: Outcome, as_json: bool) -> int:
    if as_json:
        print(compact_json(outcome.envelope))
    elif outcome.text:
        stream = sys.stdout if outcome.envelope.get("ok") else sys.stderr
        print(outcome.text, file=stream)
    return outcome.code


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
        from delegate.store import Store, UnsupportedVersion, state_dir

        try:
            found = find(harnesses, Store(state_dir(environ), initialize=False), environ)
        except (UnsupportedVersion, OSError):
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
        return 1, int("result_path" in task)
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
                fmt="json" if "--json" in args_list or "--export" in args_list else "text",
            )


def shape_output(command: Command, outcome: Outcome, *, args: argparse.Namespace) -> Outcome:
    if command != "capabilities" or (args.verbose and args.target is None and args.fields is None):
        return outcome
    from delegate.prompts.render import fields_text

    source = outcome.envelope
    targets = cast("list[dict[str, object]]", source["targets"])
    keys = args.fields.split(",") if args.fields is not None else None
    if keys and (not all(keys) or set(keys) - {key for item in targets for key in item}):
        raise BadArguments(f"--fields={args.fields}")
    if args.target is not None:
        targets = [item for item in targets if item["name"] == args.target]
    if keys:
        targets = [{key: item.get(key) for key in keys} for item in targets]
    if args.verbose:
        return Outcome(envelope={**source, "targets": targets}, text=outcome.text)
    else:
        envelope = {
            key: source[key] for key in ("ok", "max_running", "unavailable", "next") if source[key]
        }
        header = f"max_running={source['max_running']} targets={len(targets)}"
        orch = source["orchestrator"]
        if isinstance(orch, dict):
            envelope["depth"] = orch["depth"]
            envelope["max_depth"] = orch["max_depth"]
            if orch.get("permissions"):
                header += f" permissions={orch['permissions']}"
            header += f" depth={orch['depth']}/{orch['max_depth']}"
        lines = [header]
        if not keys:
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
                for item in targets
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
    return Outcome(envelope=envelope, text="\n".join(lines), code=outcome.code)


def dispatch(args_list: list[str], *, metrics_meta: dict[str, object] | None = None) -> int:
    from delegate.store import UnsupportedVersion

    for index in range(len(args_list) - 2, -1, -1):
        value = args_list[index + 1]
        if args_list[index] == "--messages" and value.startswith("-") and value[1:2].isdigit():
            args_list[index : index + 2] = [f"--messages={value}"]
    as_json = "--json" in args_list
    try:
        if args_list[:1] == [SUPERVISE]:
            return supervise(args_list[1:])
        command = 0
        while command < len(args_list) and args_list[command].partition("=")[0] in (
            "--config-dir",
            "--verbose",
        ):
            command += 2 if args_list[command] == "--config-dir" else 1
        retired: dict[tuple[str, str], Migration] = {
            ("delegate", "--mode"): "delegate_mode",
            ("delegate", "--role"): "role",
            ("delegate", "--wait"): "delegate_wait",
            ("delegate", "--timeout"): "delegate_timeout",
            ("send", "--mode"): "send_mode",
            ("wait", "--any"): "wait_any",
        }
        for index in range(command + 1, len(args_list)):
            flag, equals, value = args_list[index].partition("=")
            if flag == "--":
                break
            verb = args_list[command]
            key = retired.get((verb, flag))
            if not equals and index + 1 < len(args_list):
                value = args_list[index + 1]
            if verb == "send" and flag in ("--mode", "--delivery") and value in ("auto", "restart"):
                key = "auto" if value == "auto" else "restart"
            if verb == "delegate" and flag == "--permissions" and value == "inherit":
                key = "inherit"
            if key is not None:
                refusal = Refusal(kind="bad_arguments", fields={"detail": render_migration(key)})
                return emit(error_outcome(refusal, None, f"dg {verb} --help"), as_json)
        args = build_parser(verbose_help="--verbose" in args_list).parse_args(args_list)
        if args.command == "delegate" and args.deadline is not None and args.deadline <= 0:
            raise BadArguments(str(args.deadline))
        if args.command == "delegate" and (
            bool(args.target) == (args.harness is not None)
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
        result = COMMANDS[args.command](args, ctx)
    except UnsupportedVersion as error:
        refusal = Refusal(kind="state_version", fields={"detail": str(error)})
        return emit(error_outcome(refusal, None, None), as_json)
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
    try:
        shaped = shape_output(args.command, result, args=args)
    except BadArguments as error:
        refusal = Refusal(kind="bad_arguments", fields={"detail": error.detail})
        return emit(error_outcome(refusal, None, None), as_json)
    if metrics_meta is not None:
        items, spilled = envelope_counts(shaped.envelope)
        metrics_meta["items"] = items
        metrics_meta["spilled"] = spilled
    code = emit(shaped, as_json)
    if (
        args.command == "watch"
        and getattr(args, "pane_child", False)
        and result.envelope.get("type") == "final"
        and "status" in result.envelope
    ):
        watch_hold(ctx, as_json)
    return code
