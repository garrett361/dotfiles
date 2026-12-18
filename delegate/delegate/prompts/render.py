"""render(): the only path from typed values to text a model reads."""

import shlex
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from delegate.config import ConfigIssue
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


class TemplateError(LookupError):
    """A template is missing, or the fields given do not match the ones it declares."""


@dataclass(frozen=True, kw_only=True, slots=True)
class ErrorText:
    message: str
    next: str


@cache
def catalog() -> dict[str, str]:
    return tomllib.loads((PROMPTS / BASE / "catalog.toml").read_text())


def find(name: str, audience_harness: str | None) -> str:
    folders = [folder for folder in (audience_harness, BASE) if folder is not None]
    for folder in folders:
        path = PROMPTS / folder / f"{name}.md"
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
) -> str:
    declared = template_fields().get(name)
    if declared is None or set(fields) != declared:
        raise TemplateError(name, sorted(fields), sorted(declared or ()))
    text = find(name, audience_harness)
    values = {key: str(value) for key, value in fields.items()}
    if "task_id" in values:
        values["worker_id"] = values["task_id"].rsplit(".", 1)[0]
    for key in ("id", "task_id", "worker_id"):
        if key in values:
            values[key] = shlex.quote(values[key])
    return text.format_map(values)


def render(
    key: PromptKey,
    *,
    audience_harness: str | None,
    **fields: object,
) -> str:
    """The text for key, read by a model running in audience_harness."""
    return fill(key, fields, audience_harness=audience_harness)


def render_error(
    refusal: Refusal,
    *,
    audience_harness: str | None,
) -> ErrorText:
    message = fill(
        error_template(refusal.kind),
        refusal.fields,
        audience_harness=audience_harness,
    )
    next_command = fill(
        next_template(refusal.kind), refusal.fields, audience_harness=audience_harness
    )
    return ErrorText(message=message, next=next_command)


def render_issue(issue: ConfigIssue, *, audience_harness: str | None) -> str:
    fields = {"where": issue.where, "detail": issue.detail}
    return fill(
        issue_template(issue.kind),
        fields,
        audience_harness=audience_harness,
    )


def render_guide() -> str:
    return (PROMPTS / "help" / "guide.md").read_text().removesuffix("\n")


def render_quickstart() -> str:
    return (PROMPTS / "help" / "quickstart.md").read_text().removesuffix("\n")


def render_help(command: Command, *, audience_harness: str | None) -> str:
    return fill(help_template(command), {}, audience_harness=audience_harness)
