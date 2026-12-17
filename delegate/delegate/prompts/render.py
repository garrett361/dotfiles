"""render(): the only path from typed values to text a model reads."""

import json
import re
import time
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import assert_never, get_args

from delegate.config import ConfigIssue
from delegate.model import TERMINAL, Task
from delegate.prompts.keys import (
    TOOL_ERROR_KINDS,
    Command,
    Migration,
    PromptKey,
    Tool,
    error_template,
    help_template,
    issue_template,
    next_template,
    template_fields,
    tool_error_template,
    tool_template,
)
from delegate.types import Approval, NestedNotice, Question, Refusal

PROMPTS = Path(__file__).parent
BASE = "base"
SPILL_CHARS = 1600
PREVIEW_CHARS = 80
SEPARATOR = "\n\n"
NO_CHOICES = "-"
LEADING_COMMAND = re.compile(r"\s*(?:/|[$\u00a2-\u00a5\u20a0-\u20c0][a-zA-Z0-9:_-]*[a-zA-Z])")


class TemplateError(LookupError):
    """A template is missing, or the fields given do not match the ones it declares."""


@dataclass(frozen=True, kw_only=True, slots=True)
class ErrorText:
    message: str
    next: str


def override_issues(folder: Path | None) -> tuple[ConfigIssue, ...]:
    if folder is None:
        return ()
    issues = []
    declared = template_fields()
    for path in folder.glob("*/**/*.md"):
        name = "/".join(path.relative_to(folder).parts[1:]).removesuffix(".md")
        fields = declared.get(name)
        if fields is None:
            continue
        try:
            path.read_text().format_map({key: "" for key in fields})
        except (OSError, UnicodeError, ValueError, KeyError, IndexError, AttributeError):
            issues.append(ConfigIssue(kind="invalid_value", where=str(path)))
    return tuple(issues)


@cache
def catalog() -> dict[str, str]:
    return tomllib.loads((PROMPTS / BASE / "catalog.toml").read_text())


def find(name: str, audience_harness: str | None, prompts_dir: Path | None) -> str:
    """The first of prompts_dir/<harness>, prompts_dir/base, prompts/<harness>, prompts/base."""
    roots = [root for root in (prompts_dir, PROMPTS) if root is not None]
    folders = [folder for folder in (audience_harness, BASE) if folder is not None]
    for root in roots:
        for folder in folders:
            path = root / folder / f"{name}.md"
            if path.is_file():
                return path.read_text().removesuffix("\n")
    try:
        return catalog()[name]
    except KeyError:
        raise TemplateError(name) from None


def fill(
    name: str,
    fields: Mapping[str, object],
    *,
    audience_harness: str | None,
    prompts_dir: Path | None,
) -> str:
    declared = template_fields().get(name)
    if declared is None or set(fields) != declared:
        raise TemplateError(name, sorted(fields), sorted(declared or ()))
    text = find(name, audience_harness, prompts_dir)
    return text.format_map({key: str(value) for key, value in fields.items()})


def render(
    key: PromptKey,
    *,
    audience_harness: str | None,
    prompts_dir: Path | None,
    **fields: object,
) -> str:
    """The text for key, read by a model running in audience_harness."""
    return fill(key, fields, audience_harness=audience_harness, prompts_dir=prompts_dir)


def refusal_template(refusal: Refusal) -> str:
    return error_template(refusal.kind)


def render_error(
    refusal: Refusal,
    *,
    audience_harness: str | None,
    prompts_dir: Path | None,
    wake: bool = False,
) -> ErrorText:
    """A refusal's message and its next step; wake is whether completion wakes the caller."""
    message, next_command = (
        fill(name, refusal.fields, audience_harness=audience_harness, prompts_dir=prompts_dir)
        for name in (
            refusal_template(refusal),
            next_template(refusal.kind, wake=wake and refusal.kind == "running_limit"),
        )
    )
    return ErrorText(message=message, next=next_command)


MIGRATIONS: tuple[Migration, ...] = get_args(Migration)


def migration_key(text: str) -> Migration | None:
    for key in MIGRATIONS:
        if key == text:
            return key
    return None


def render_issue(
    issue: ConfigIssue, *, audience_harness: str | None, prompts_dir: Path | None
) -> str:
    key = migration_key(issue.detail) if issue.kind == "invalid_value" else None
    detail = (
        render_migration(key, audience_harness=audience_harness, prompts_dir=prompts_dir)
        if key is not None
        else issue.detail
    )
    fields = {"where": issue.where, "detail": detail}
    return fill(
        issue_template(issue.kind),
        fields,
        audience_harness=audience_harness,
        prompts_dir=prompts_dir,
    )


def render_migration(
    key: Migration, *, audience_harness: str | None = None, prompts_dir: Path | None = None
) -> str:
    return fill(f"migration/{key}", {}, audience_harness=audience_harness, prompts_dir=prompts_dir)


def render_guide() -> str:
    return (PROMPTS / "help" / "guide.md").read_text().removesuffix("\n")


def render_quickstart() -> str:
    return (PROMPTS / "help" / "quickstart.md").read_text().removesuffix("\n")


def render_help(command: Command, *, audience_harness: str | None, prompts_dir: Path | None) -> str:
    return fill(
        help_template(command), {}, audience_harness=audience_harness, prompts_dir=prompts_dir
    )


def render_tool(tool: Tool, *, audience_harness: str | None, prompts_dir: Path | None) -> str:
    """An MCP tool's description."""
    return fill(tool_template(tool), {}, audience_harness=audience_harness, prompts_dir=prompts_dir)


def render_tool_error(
    refusal: Refusal,
    *,
    audience_harness: str | None,
    prompts_dir: Path | None,
    wake: bool = False,
    next_tool: str | None = None,
) -> str:
    """A refusal as an MCP tool's error, worded for tools where the command wording differs."""
    kind = refusal.kind
    name = tool_error_template(kind) if kind in TOOL_ERROR_KINDS else refusal_template(refusal)
    message = fill(name, refusal.fields, audience_harness=audience_harness, prompts_dir=prompts_dir)
    fields = {
        "kind": kind,
        "message": message,
        "next": next_tool
        if next_tool is not None
        else "end your turn; completion wakes this session"
        if kind == "running_limit" and wake
        else "wait"
        if kind == "running_limit"
        else "thread_send"
        if kind in ("steer_unsupported", "steer_rejected")
        else "delegate_task"
        if kind in ("thread_ended", "unresumable")
        else "capabilities",
    }
    return fill(
        PromptKey.TOOL_ERROR, fields, audience_harness=audience_harness, prompts_dir=prompts_dir
    )


def render_brief(
    brief: str,
    *,
    harness: str,
    session: str,
    audience_harness: str | None,
    prompts_dir: Path | None,
) -> str:
    if LEADING_COMMAND.match(brief):
        return brief
    note = fill(
        PromptKey.SENT_BY,
        {"harness": harness, "session": session},
        audience_harness=audience_harness,
        prompts_dir=prompts_dir,
    )
    return note + SEPARATOR + brief if brief else note


def sender_note_pattern(
    *, audience_harness: str | None, prompts_dir: Path | None
) -> re.Pattern[str]:
    """The sender-note template as a start-anchored pattern with its values left open."""
    template = find(PromptKey.SENT_BY, audience_harness, prompts_dir)
    pattern = re.escape(template)
    for field in ("harness", "session"):
        pattern = pattern.replace(re.escape("{" + field + "}"), ".+")
    return re.compile(r"\A" + pattern + r"(?:\n\n|\Z)")


def delivery_note(
    task: Task,
    notes: Callable[[Task], str | None] | None,
    *,
    audience_harness: str | None,
    prompts_dir: Path | None,
) -> list[str]:
    """The task's latest note as one line, for a delivery that should carry it."""
    if notes is None:
        return []
    text = notes(task)
    if not text:
        return []
    return [
        fill(
            PromptKey.STATUS_NOTE,
            {"text": text},
            audience_harness=audience_harness,
            prompts_dir=prompts_dir,
        )
    ]


def failure_text(task: Task) -> str:
    return " ".join(filter(None, (task.failure, task.failure_detail)))


def render_results(
    tasks: Sequence[Task],
    *,
    budget_bytes: int,
    audience_harness: str | None,
    prompts_dir: Path | None,
    now: float | None = None,
    refer: bool = True,
    fields: Sequence[str] | None = None,
    empty: Mapping[str, str] | None = None,
    pointers: Mapping[str, str] | None = None,
    notes: Callable[[Task], str | None] | None = None,
) -> str:
    """T3's delivery: each result whole while the shared byte budget lasts, else a pointer.

    With refer False the pointer is a plain header, for a reader that is dg status itself.
    With fields, every result is a pointer followed by those fields of its structured result.
    With empty, a settled task that kept no final message gets a notice in place of the
    pointer, naming the last activity the caller passed for its id.
    """
    now = time.time() if now is None else now
    remaining = budget_bytes
    parts = []
    for task in tasks:
        finished = task.finished_at if task.finished_at is not None else now
        label = {
            "task_id": task.id,
            "title": task.title,
            "thread_id": task.thread_id,
            "status": task.status
            if not task.unsuccessful_inputs
            else f"{task.status} "
            + fill(
                PromptKey.UNSUCCESSFUL_INPUTS,
                {"tasks": ", ".join(task.unsuccessful_inputs)},
                audience_harness=audience_harness,
                prompts_dir=prompts_dir,
            ),
            "tokens": str(task.usage.input_tokens + task.usage.output_tokens),
            "cost_usd": cost_text(task.usage.cost_usd, task.usage.unpriced_turns > 0),
            "wall_s": f"{max(0, finished - task.created):.1f}",
        }
        notice = (
            [
                fill(
                    PromptKey.EARLIER_REPORT,
                    {"task_id": task.id},
                    audience_harness=audience_harness,
                    prompts_dir=prompts_dir,
                )
            ]
            if task.earlier_report
            else []
        )
        note = (
            delivery_note(task, notes, audience_harness=audience_harness, prompts_dir=prompts_dir)
            if task.status == "failed"
            else []
        )
        if task.failure:
            note.insert(0, failure_text(task))
        if pointers and task.id in pointers:
            parts.append(
                "\n".join([f"{task.id} {label['status']} {pointers[task.id]}", *notice, *note])
            )
            continue
        if task.result is not None and fields is None:
            whole = fill(
                PromptKey.RESULT,
                {**label, "result": task.result},
                audience_harness=audience_harness,
                prompts_dir=prompts_dir,
            )
            size = len(whole.encode())
            if size <= remaining:
                remaining -= size
                parts.append("\n".join([whole, *notice, *note]))
                continue
        lost = task.failure == "supervisor_lost"
        if not lost and fields is None and empty is not None and task.id in empty:
            line = fill(
                PromptKey.RESULT_EMPTY,
                {**label, "activity": empty[task.id]},
                audience_harness=audience_harness,
                prompts_dir=prompts_dir,
            )
            parts.append("\n".join([line, *notice, *note]))
            continue
        pointer = fill(
            PromptKey.RESULT_POINTER if refer and not lost else PromptKey.RESULT_HEADER,
            label,
            audience_harness=audience_harness,
            prompts_dir=prompts_dir,
        )
        selected = (
            [fields_text(selected_fields(task, fields))]
            if fields is not None and task.result_json is not None
            else []
        )
        parts.append("\n".join([pointer, *selected, *notice, *note]))
    return SEPARATOR.join(parts)


def render_request(
    task_id: str,
    request: Question | Approval,
    *,
    audience_harness: str | None,
    prompts_dir: Path | None,
) -> str:
    """How the orchestrator learns a worker is blocked, and how to unblock it."""
    match request:
        case Question():
            key = PromptKey.QUESTION
            choices = ", ".join(request.choices) or NO_CHOICES
            fields = {"task_id": task_id, "question": request.text, "choices": choices}
        case Approval():
            key, fields = PromptKey.APPROVAL, {"task_id": task_id, "action": request.action}
        case _:
            assert_never(request)
    fields = {**fields, "request_id": request.request_id}
    return fill(key, fields, audience_harness=audience_harness, prompts_dir=prompts_dir)


def render_notice(
    notice: NestedNotice, *, audience_harness: str | None, prompts_dir: Path | None
) -> str:
    """One nested event as the single line a tree wait reports it with."""
    shared = {
        "task_id": notice.task_id,
        "parent_thread": notice.parent_thread,
        "target": notice.target,
    }
    shared["note"] = ""
    if notice.note:
        shared["note"] = " " + fill(
            PromptKey.STATUS_NOTE,
            {"text": notice.note},
            audience_harness=audience_harness,
            prompts_dir=prompts_dir,
        )
    match notice.kind:
        case "approval":
            line = fill(
                PromptKey.NESTED_APPROVAL,
                {**shared, "request_id": notice.request_id or ""},
                audience_harness=audience_harness,
                prompts_dir=prompts_dir,
            )
            return f"{line} result_path={notice.result_path}" if notice.result_path else line
        case "stall":
            silent = notice.silent_since if notice.silent_since is not None else time.time()
            return fill(
                PromptKey.NESTED_STALL,
                {**shared, "duration": duration_text(time.time() - silent)},
                audience_harness=audience_harness,
                prompts_dir=prompts_dir,
            )
        case _:
            assert_never(notice.kind)


def duration_text(seconds: float) -> str:
    seconds = int(max(0, seconds))
    return f"{seconds}s" if seconds < 60 else f"{seconds // 60}m"


def waiting_clause(
    task: Task,
    waiting: Callable[[Task], Sequence[Task]] | None,
    *,
    audience_harness: str | None,
    prompts_dir: Path | None,
) -> str:
    """What the silence notice appends when the worker is blocked on its own delegated tasks."""
    if waiting is None:
        return ""
    running = waiting(task)
    if not running:
        return ""
    names = "; ".join(
        fill(
            PromptKey.STALL_WAITING_TASK,
            {"task_id": child.id, "age": duration_text(time.time() - active_at(child))},
            audience_harness=audience_harness,
            prompts_dir=prompts_dir,
        )
        for child in running
    )
    return fill(
        PromptKey.STALL_WAITING,
        {"tasks": names},
        audience_harness=audience_harness,
        prompts_dir=prompts_dir,
    )


def active_at(task: Task) -> float:
    return task.last_event_at if task.last_event_at is not None else task.created


def render_delivery(
    tasks: Sequence[Task],
    *,
    budget_bytes: int,
    audience_harness: str | None,
    prompts_dir: Path | None,
    refer: bool = True,
    fields: Sequence[str] | None = None,
    empty: Mapping[str, str] | None = None,
    pointers: Mapping[str, str] | None = None,
    waiting: Callable[[Task], Sequence[Task]] | None = None,
    notes: Callable[[Task], str | None] | None = None,
) -> str:
    """What dg wait prints and a push sends: settled results within the budget, then requests."""
    stalls = [
        "\n".join(
            [
                fill(
                    PromptKey.STALL,
                    {
                        "task_id": task.id,
                        "duration": duration_text(time.time() - task.last_event_at),
                        "waiting": waiting_clause(
                            task,
                            waiting,
                            audience_harness=audience_harness,
                            prompts_dir=prompts_dir,
                        ),
                    },
                    audience_harness=audience_harness,
                    prompts_dir=prompts_dir,
                ),
                *delivery_note(
                    task, notes, audience_harness=audience_harness, prompts_dir=prompts_dir
                ),
            ]
        )
        for task in tasks
        if task.stall_at is not None and task.last_event_at is not None and task.status == "running"
    ]
    finished = [task for task in tasks if task.status in TERMINAL]
    parts = (
        [
            render_results(
                finished,
                budget_bytes=budget_bytes,
                audience_harness=audience_harness,
                prompts_dir=prompts_dir,
                refer=refer,
                fields=fields,
                empty=empty,
                pointers=pointers,
                notes=notes,
            )
        ]
        if finished
        else []
    )
    parts += [
        "\n".join(
            [
                *(
                    render_request(
                        task.id,
                        request,
                        audience_harness=audience_harness,
                        prompts_dir=prompts_dir,
                    )
                    for request in task.pending
                ),
                *delivery_note(
                    task, notes, audience_harness=audience_harness, prompts_dir=prompts_dir
                ),
            ]
        )
        for task in tasks
        if task.pending
    ]
    return SEPARATOR.join([*parts, *stalls])


def selected_fields(task: Task, keys: Sequence[str]) -> dict[str, object]:
    """The named top-level fields of the task's structured result, preserving types."""
    return {key: (task.result_json or {}).get(key) for key in keys}


def fields_text(selected: Mapping[str, object]) -> str:
    return " ".join(
        f"{key}={json.dumps(value, ensure_ascii=False)}" for key, value in selected.items()
    )


def cost_text(value: float, unpriced: bool, digits: int = 4) -> str:
    if unpriced and value == 0:
        return "unpriced"
    return f"${value:.{digits}f}" + ("+unpriced" if unpriced else "")
