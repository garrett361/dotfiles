"""render(): the only path from typed values to text a model reads."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from delegate.config import ConfigIssue
from delegate.model import Role, Task
from delegate.prompts.keys import (
    Command,
    PromptKey,
    error_template,
    help_template,
    issue_template,
    next_template,
    template_fields,
)
from delegate.types import Refusal

PROMPTS = Path(__file__).parent
BASE = "base"
SEPARATOR = "\n\n"
GENERAL_ROLE = "general"
LEADING_COMMAND = re.compile(r"\s*(?:/|[$\u00a2-\u00a5\u20a0-\u20c0][a-zA-Z0-9:_-]*[a-zA-Z])")


class TemplateError(LookupError):
    """A template is missing, or the fields given do not match the ones it declares."""


@dataclass(frozen=True, kw_only=True, slots=True)
class ErrorText:
    message: str
    next: str


def find(name: str, audience_harness: str | None, prompts_dir: Path | None) -> Path:
    """The first of prompts_dir/<harness>, prompts_dir/base, prompts/<harness>, prompts/base."""
    roots = [root for root in (prompts_dir, PROMPTS) if root is not None]
    folders = [folder for folder in (audience_harness, BASE) if folder is not None]
    for root in roots:
        for folder in folders:
            path = root / folder / f"{name}.md"
            if path.is_file():
                return path
    raise TemplateError(name)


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
    text = find(name, audience_harness, prompts_dir).read_text().removesuffix("\n")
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


def render_error(
    refusal: Refusal, *, audience_harness: str | None, prompts_dir: Path | None
) -> ErrorText:
    """A refusal's message and its next command."""
    message, next_command = (
        fill(name, refusal.fields, audience_harness=audience_harness, prompts_dir=prompts_dir)
        for name in (error_template(refusal.kind), next_template(refusal.kind))
    )
    return ErrorText(message=message, next=next_command)


def render_issue(
    issue: ConfigIssue, *, audience_harness: str | None, prompts_dir: Path | None
) -> str:
    fields = {"where": issue.where, "detail": issue.detail}
    return fill(
        issue_template(issue.kind),
        fields,
        audience_harness=audience_harness,
        prompts_dir=prompts_dir,
    )


def render_help(command: Command, *, audience_harness: str | None, prompts_dir: Path | None) -> str:
    return fill(
        help_template(command), {}, audience_harness=audience_harness, prompts_dir=prompts_dir
    )


def render_brief(
    role: Role,
    brief: str,
    *,
    harness: str,
    session: str,
    audience_harness: str | None,
    prompts_dir: Path | None,
) -> str:
    """T3's brief: the role line unless general, then the sender line unless it starts a command."""

    def line(key: PromptKey, fields: Mapping[str, str]) -> str:
        return fill(key, fields, audience_harness=audience_harness, prompts_dir=prompts_dir)

    text = brief
    if role != GENERAL_ROLE:
        text = line(PromptKey.ROLE, {"role": role}) + SEPARATOR + brief
    if LEADING_COMMAND.match(text):
        return text
    note = line(PromptKey.SENT_BY, {"harness": harness, "session": session})
    return note + SEPARATOR + text if text else note


def render_results(
    tasks: Sequence[Task],
    *,
    budget_bytes: int,
    audience_harness: str | None,
    prompts_dir: Path | None,
) -> str:
    """T3's delivery: each result whole while the shared byte budget lasts, else a pointer."""
    remaining = budget_bytes
    parts = []
    for task in tasks:
        label = {
            "task_id": task.id,
            "title": task.title,
            "thread_id": task.thread_id,
            "status": task.status,
        }
        if task.result is not None:
            whole = fill(
                PromptKey.RESULT,
                {**label, "result": task.result},
                audience_harness=audience_harness,
                prompts_dir=prompts_dir,
            )
            size = len(whole.encode())
            if size <= remaining:
                remaining -= size
                parts.append(whole)
                continue
        parts.append(
            fill(
                PromptKey.RESULT_POINTER,
                label,
                audience_harness=audience_harness,
                prompts_dir=prompts_dir,
            )
        )
    return SEPARATOR.join(parts)
