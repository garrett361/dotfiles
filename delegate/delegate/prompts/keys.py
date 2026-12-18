"""PromptKey and the typed fields of each key."""

from collections.abc import Mapping
from enum import StrEnum
from typing import Literal, get_args

from delegate.types import CONFIG_ISSUE_KINDS, ERROR_FIELDS, ConfigIssueKind, ErrorKind

SETTINGS_OPTION = "--claude-settings"


class PromptKey(StrEnum):
    BACKGROUND_OUTPUT = "background_output"
    BACKGROUND_COMPLETED = "background_completed"
    OUTPUT_SCHEMA = "output_schema"
    DOCTOR = "doctor"
    DOCTOR_HELP = "doctor_help"
    NEXT_ID = "next_id"


Command = Literal[
    "capabilities",
    "start",
    "status",
    "messages",
    "watch",
    "wait",
    "queue",
    "steer",
    "answer",
    "approve",
    "deny",
    "cancel",
    "close",
    "ls",
    "group",
    "gc",
    "usage",
    "skills",
    "doctor",
    "hook",
]
COMMANDS: tuple[Command, ...] = get_args(Command)

FIELDS: Mapping[PromptKey, frozenset[str]] = {
    PromptKey.BACKGROUND_OUTPUT: frozenset({"output"}),
    PromptKey.BACKGROUND_COMPLETED: frozenset({"exit", "command", "output"}),
    PromptKey.OUTPUT_SCHEMA: frozenset({"schema"}),
    PromptKey.DOCTOR: frozenset(),
    PromptKey.DOCTOR_HELP: frozenset(),
    PromptKey.NEXT_ID: frozenset({"command", "id"}),
}

ISSUE_FIELDS = frozenset({"where", "detail"})


def error_template(kind: ErrorKind) -> str:
    return f"errors/{kind}"


def next_template(kind: ErrorKind) -> str:
    return f"errors/{kind}.next"


def issue_template(kind: ConfigIssueKind) -> str:
    return f"config/{kind}"


def help_template(command: Command) -> str:
    return f"help/{command}"


def template_fields() -> dict[str, frozenset[str]]:
    """Every template's name, the path under a prompts folder without .md, and its fields."""
    found = {key.value: fields for key, fields in FIELDS.items()}
    for kind, fields in ERROR_FIELDS.items():
        found[error_template(kind)] = fields
        found[next_template(kind)] = fields
    found |= {issue_template(kind): ISSUE_FIELDS for kind in CONFIG_ISSUE_KINDS}
    found |= {help_template(command): frozenset() for command in COMMANDS}
    return found
