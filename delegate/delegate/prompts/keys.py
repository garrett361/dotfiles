"""PromptKey and the typed fields of each key."""

from collections.abc import Mapping
from enum import StrEnum
from typing import Literal, get_args

from delegate.types import CONFIG_ISSUE_KINDS, ERROR_FIELDS, ConfigIssueKind, ErrorKind

SETTINGS_OPTION = "--claude-settings"


class PromptKey(StrEnum):
    BACKGROUND_OUTPUT = "background_output"
    BACKGROUND_COMPLETED = "background_completed"
    SKILLS = "skills"
    SETUP = "setup"
    STALL = "stall"
    STALL_WAITING = "stall_waiting"
    STALL_WAITING_TASK = "stall_waiting_task"
    SILENT = "silent"
    ACTIVITY = "activity"
    ACTIVITY_NONE = "activity_none"
    WATCH_HEADER = "watch_header"
    WATCH_TURN_STARTED = "watch_turn_started"
    WATCH_TURN_ENDED = "watch_turn_ended"
    WATCH_TOOL = "watch_tool"
    WATCH_MESSAGE = "watch_message"
    WATCH_STEER = "watch_steer"
    WATCH_FOLLOWUP = "watch_followup"
    WATCH_QUESTION = "watch_question"
    WATCH_APPROVAL = "watch_approval"
    WATCH_NOTE = "watch_note"
    WATCH_FAILED = "watch_failed"
    WATCH_FINAL = "watch_final"
    WATCH_LOST = "watch_lost"
    WATCH_UNKNOWN = "watch_unknown"
    WATCH_ELLIPSIS = "watch_ellipsis"
    WATCH_HOLD = "watch_hold"
    SENT_BY = "sent_by"
    ROLE = "role"
    RESULT = "result"
    RESULT_POINTER = "result_pointer"
    RESULT_HEADER = "result_header"
    RESULT_EMPTY = "result_empty"
    STRAY_SESSION = "stray_session"
    QUESTION = "question"
    APPROVAL = "approval"
    NESTED_APPROVAL = "nested_approval"
    NESTED_STALL = "nested_stall"
    WAKE_ADVICE = "wake_advice"
    WAIT_ADVICE = "wait_advice"
    BACKGROUND_WAIT = "background_wait"
    SKILL_REFERENCE = "skill_reference"
    OUTPUT_SCHEMA = "output_schema"
    OUTPUT_REJECTED = "output_rejected"
    ERROR = "error"
    NEXT_CONFIG_HELP = "next_config_help"
    NEXT_CONFIG_CHECK = "next_config_check"
    UNSUCCESSFUL_INPUTS = "unsuccessful_inputs"
    WAITING_INPUTS = "waiting_inputs"
    REDUCER_INPUTS = "reducer_inputs"
    NEXT_WAIT = "next_wait"
    NEXT_WAIT_TIMEOUT = "next_wait_timeout"
    NEXT_STATUS = "next_status"
    NEXT_DELEGATE = "next_delegate"
    NEXT_ANSWER = "next_answer"
    NEXT_SEND = "next_send"
    OUTPUT_INVALID = "output_invalid"
    LS_TOTALS = "ls_totals"
    USAGE_ROW = "usage_row"
    USAGE_FLAGS = "usage_flags"
    TASK_USAGE = "task_usage"
    PLAN_CAPTURED = "plan_captured"
    STEER_SCHEMA = "steer_schema"
    TARGET_REQUIRED = "target_required"
    WAIT_RANGE = "wait_range"
    TOOL_ERROR = "tool_error"
    TOOL_WAIT_ADVICE = "tool_wait_advice"
    MODELS_UNLISTED = "models_unlisted"
    DOCTOR_ROW = "doctor_row"
    DOCTOR_HARNESS = "doctor_harness"
    DOCTOR_NEXT = "doctor_next"
    DOCTOR_SANDBOX_REMEDY = "doctor_sandbox_remedy"
    NEXT_DOCTOR = "next_doctor"
    NEXT_DOCTOR_ROUTE = "next_doctor_route"
    NEXT_DOCTOR_TARGET = "next_doctor_target"
    EARLIER_REPORT = "earlier_report"
    EARLIER_REPORT_TOOL = "earlier_report_tool"
    NEXT_EARLIER = "next_earlier"
    NOTE_RECORDED = "note_recorded"
    STATUS_NOTE = "status_note"
    DELIVERY_NOTE = "delivery_note"


Command = Literal[
    "capabilities",
    "mcp",
    "models",
    "delegate",
    "status",
    "watch",
    "wait",
    "send",
    "route",
    "answer",
    "approve",
    "deny",
    "cancel",
    "close",
    "note",
    "ls",
    "gc",
    "usage",
    "stats",
    "skills",
    "config",
    "doctor",
    "hook",
]
COMMANDS: tuple[Command, ...] = get_args(Command)

Migration = Literal[
    "delegate_mode",
    "delegate_wait",
    "delegate_timeout",
    "send_mode",
    "wait_any",
    "runtimeMode",
    "interactionMode",
    "launch_mode",
    "taskTimeoutMs",
    "timeoutMs",
    "thread_send_mode",
    "any",
    "auto",
    "restart",
    "inherit",
    "mode",
    "ignore_mode_ceiling",
    "mode_limit",
    "max_mode",
    "default_runtime_mode",
]

Tool = Literal[
    "delegate_task",
    "task_status",
    "task_cancel",
    "thread_close",
    "thread_send",
    "wait",
    "answer",
    "capabilities",
    "group_digest",
    "usage",
    "models",
]
TOOLS: tuple[Tool, ...] = get_args(Tool)
TOOL_ERROR_KINDS: tuple[ErrorKind, ...] = (
    "steer_unsupported",
    "steer_rejected",
    "no_request",
    "send_blocked",
    "request_required",
    "no_running_turn",
    "depth_limit",
    "input_required",
    "cannot_approve",
)

RESULT_FIELDS = frozenset(
    {"task_id", "title", "thread_id", "status", "tokens", "cost_usd", "wall_s"}
)
USAGE_FIELDS = frozenset(
    {
        "label",
        "tasks",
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
        "flags",
    }
)

FIELDS: Mapping[PromptKey, frozenset[str]] = {
    PromptKey.BACKGROUND_OUTPUT: frozenset({"output"}),
    PromptKey.BACKGROUND_COMPLETED: frozenset({"exit", "command", "output"}),
    PromptKey.SKILLS: frozenset({"source", "destinations", "settings", "action"}),
    PromptKey.SETUP: frozenset(),
    PromptKey.STALL: frozenset({"task_id", "duration", "waiting"}),
    PromptKey.STALL_WAITING: frozenset({"tasks"}),
    PromptKey.STALL_WAITING_TASK: frozenset({"task_id", "age"}),
    PromptKey.SILENT: frozenset({"duration"}),
    PromptKey.ACTIVITY: frozenset({"text", "age"}),
    PromptKey.ACTIVITY_NONE: frozenset(),
    PromptKey.WATCH_HEADER: frozenset({"task_id", "target", "harness"}),
    PromptKey.WATCH_TURN_STARTED: frozenset({"time"}),
    PromptKey.WATCH_TURN_ENDED: frozenset({"time", "outcome"}),
    PromptKey.WATCH_TOOL: frozenset({"time", "name", "summary"}),
    PromptKey.WATCH_MESSAGE: frozenset({"time", "text"}),
    PromptKey.WATCH_STEER: frozenset({"time", "text"}),
    PromptKey.WATCH_FOLLOWUP: frozenset({"time", "text"}),
    PromptKey.WATCH_QUESTION: frozenset({"time", "text"}),
    PromptKey.WATCH_APPROVAL: frozenset({"time", "action", "detail"}),
    PromptKey.WATCH_NOTE: frozenset({"time", "text"}),
    PromptKey.WATCH_FAILED: frozenset({"time", "kind"}),
    PromptKey.WATCH_FINAL: frozenset({"status", "next"}),
    PromptKey.WATCH_LOST: frozenset({"next"}),
    PromptKey.WATCH_UNKNOWN: frozenset(),
    PromptKey.WATCH_ELLIPSIS: frozenset(),
    PromptKey.WATCH_HOLD: frozenset(),
    PromptKey.SENT_BY: frozenset({"harness", "session"}),
    PromptKey.ROLE: frozenset({"role"}),
    PromptKey.RESULT: RESULT_FIELDS | {"result"},
    PromptKey.RESULT_POINTER: RESULT_FIELDS,
    PromptKey.RESULT_HEADER: RESULT_FIELDS,
    PromptKey.RESULT_EMPTY: RESULT_FIELDS | {"activity"},
    PromptKey.STRAY_SESSION: frozenset(),
    PromptKey.QUESTION: frozenset({"task_id", "request_id", "question", "choices"}),
    PromptKey.APPROVAL: frozenset({"task_id", "request_id", "action"}),
    PromptKey.NESTED_APPROVAL: frozenset(
        {"task_id", "parent_thread", "target", "request_id", "note"}
    ),
    PromptKey.NESTED_STALL: frozenset({"task_id", "parent_thread", "target", "duration", "note"}),
    PromptKey.WAKE_ADVICE: frozenset({"wait_command"}),
    PromptKey.BACKGROUND_WAIT: frozenset(),
    PromptKey.WAIT_ADVICE: frozenset({"wait_command"}),
    PromptKey.SKILL_REFERENCE: frozenset({"skill"}),
    PromptKey.OUTPUT_SCHEMA: frozenset({"schema"}),
    PromptKey.OUTPUT_REJECTED: frozenset({"detail"}),
    PromptKey.ERROR: frozenset({"kind", "message", "next"}),
    PromptKey.NEXT_CONFIG_HELP: frozenset(),
    PromptKey.NEXT_CONFIG_CHECK: frozenset(),
    PromptKey.UNSUCCESSFUL_INPUTS: frozenset({"tasks"}),
    PromptKey.WAITING_INPUTS: frozenset({"tasks"}),
    PromptKey.REDUCER_INPUTS: frozenset({"folder"}),
    PromptKey.NEXT_WAIT: frozenset({"task_ids"}),
    PromptKey.NEXT_WAIT_TIMEOUT: frozenset({"task_ids", "timeout_s"}),
    PromptKey.NEXT_STATUS: frozenset({"task_id"}),
    PromptKey.NEXT_DELEGATE: frozenset(),
    PromptKey.NEXT_ANSWER: frozenset({"task_id", "request_id"}),
    PromptKey.NEXT_SEND: frozenset({"task_id"}),
    PromptKey.OUTPUT_INVALID: frozenset({"task_id", "output", "problem"}),
    PromptKey.LS_TOTALS: frozenset({"tokens", "unsettled", "activity"}),
    PromptKey.USAGE_ROW: USAGE_FIELDS,
    PromptKey.USAGE_FLAGS: frozenset({"unpriced", "incomplete"}),
    PromptKey.TASK_USAGE: frozenset({"tokens", "cost_usd", "notional_usd"}),
    PromptKey.PLAN_CAPTURED: frozenset(),
    PromptKey.STEER_SCHEMA: frozenset(),
    PromptKey.TARGET_REQUIRED: frozenset(),
    PromptKey.WAIT_RANGE: frozenset(),
    PromptKey.TOOL_ERROR: frozenset({"kind", "message", "next"}),
    PromptKey.TOOL_WAIT_ADVICE: frozenset({"task_ids"}),
    PromptKey.MODELS_UNLISTED: frozenset({"harness"}),
    PromptKey.DOCTOR_ROW: frozenset(
        {
            "target",
            "harness",
            "status",
            "config",
            "binary",
            "login",
            "route",
            "sandbox",
            "credentials",
        }
    ),
    PromptKey.DOCTOR_HARNESS: frozenset({"harness", "path", "version"}),
    PromptKey.DOCTOR_NEXT: frozenset({"next"}),
    PromptKey.DOCTOR_SANDBOX_REMEDY: frozenset({"target"}),
    PromptKey.NEXT_DOCTOR: frozenset({"target"}),
    PromptKey.NEXT_DOCTOR_ROUTE: frozenset({"route"}),
    PromptKey.NEXT_DOCTOR_TARGET: frozenset({"target"}),
    PromptKey.EARLIER_REPORT: frozenset({"task_id"}),
    PromptKey.EARLIER_REPORT_TOOL: frozenset({"task_id"}),
    PromptKey.NEXT_EARLIER: frozenset({"task_id"}),
    PromptKey.NOTE_RECORDED: frozenset({"task_id"}),
    PromptKey.STATUS_NOTE: frozenset({"text"}),
    PromptKey.DELIVERY_NOTE: frozenset({"text"}),
}

ISSUE_FIELDS = frozenset({"where", "detail"})


def error_template(kind: ErrorKind) -> str:
    return f"errors/{kind}"


def next_template(kind: ErrorKind, *, wake: bool = False) -> str:
    return f"errors/{kind}.wake.next" if wake else f"errors/{kind}.next"


def issue_template(kind: ConfigIssueKind) -> str:
    return f"config/{kind}"


def help_template(command: Command) -> str:
    return f"help/{command}"


def tool_template(tool: Tool) -> str:
    return f"tools/{tool}"


def tool_error_template(kind: ErrorKind) -> str:
    return f"tools/errors/{kind}"


def template_fields() -> dict[str, frozenset[str]]:
    """Every template's name, the path under a prompts folder without .md, and its fields."""
    found = {key.value: fields for key, fields in FIELDS.items()}
    for kind, fields in ERROR_FIELDS.items():
        found[error_template(kind)] = fields
        found[next_template(kind)] = fields
    found[next_template("running_limit", wake=True)] = ERROR_FIELDS["running_limit"]
    found |= {issue_template(kind): ISSUE_FIELDS for kind in CONFIG_ISSUE_KINDS}
    found |= {help_template(command): frozenset() for command in COMMANDS}
    found |= {f"migration/{key}": frozenset() for key in get_args(Migration)}
    found |= {tool_template(tool): frozenset() for tool in get_args(Tool)}
    found |= {tool_error_template(kind): ERROR_FIELDS[kind] for kind in TOOL_ERROR_KINDS}
    return found
