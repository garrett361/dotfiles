"""PromptKey and the typed fields of each key."""

from collections.abc import Mapping
from enum import StrEnum
from typing import Literal, get_args

from delegate.types import CONFIG_ISSUE_KINDS, ERROR_FIELDS, ConfigIssueKind, ErrorKind


class PromptKey(StrEnum):
    SENT_BY = "sent_by"
    ROLE = "role"
    RESULT = "result"
    RESULT_POINTER = "result_pointer"
    QUESTION = "question"
    APPROVAL = "approval"
    WAKE_ADVICE = "wake_advice"
    WAIT_ADVICE = "wait_advice"
    SKILL_REFERENCE = "skill_reference"
    OUTPUT_SCHEMA = "output_schema"
    OUTPUT_REJECTED = "output_rejected"
    ERROR = "error"
    NEXT_WAIT = "next_wait"
    NEXT_WAIT_TIMEOUT = "next_wait_timeout"
    NEXT_STATUS = "next_status"
    NEXT_DELEGATE = "next_delegate"
    NEXT_LS = "next_ls"


Command = Literal[
    "capabilities",
    "mcp",
    "models",
    "delegate",
    "status",
    "wait",
    "send",
    "route",
    "answer",
    "approve",
    "deny",
    "cancel",
    "ls",
    "gc",
    "skills",
    "config",
    "hook",
]
COMMANDS: tuple[Command, ...] = get_args(Command)

RESULT_FIELDS = frozenset({"task_id", "title", "thread_id", "status"})

FIELDS: Mapping[PromptKey, frozenset[str]] = {
    PromptKey.SENT_BY: frozenset({"harness", "session"}),
    PromptKey.ROLE: frozenset({"role"}),
    PromptKey.RESULT: RESULT_FIELDS | {"result"},
    PromptKey.RESULT_POINTER: RESULT_FIELDS,
    PromptKey.QUESTION: frozenset({"task_id", "request_id"}),
    PromptKey.APPROVAL: frozenset({"task_id", "request_id", "action"}),
    PromptKey.WAKE_ADVICE: frozenset({"wait_command"}),
    PromptKey.WAIT_ADVICE: frozenset({"wait_command"}),
    PromptKey.SKILL_REFERENCE: frozenset({"skill"}),
    PromptKey.OUTPUT_SCHEMA: frozenset({"schema"}),
    PromptKey.OUTPUT_REJECTED: frozenset({"detail"}),
    PromptKey.ERROR: frozenset({"kind", "message", "next"}),
    PromptKey.NEXT_WAIT: frozenset({"task_ids"}),
    PromptKey.NEXT_WAIT_TIMEOUT: frozenset({"task_ids", "timeout_s"}),
    PromptKey.NEXT_STATUS: frozenset({"task_id"}),
    PromptKey.NEXT_DELEGATE: frozenset(),
    PromptKey.NEXT_LS: frozenset(),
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
