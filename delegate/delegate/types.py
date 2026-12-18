"""Shared vocabulary: modes, ids, events, replies, ProcRef and HarnessError."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, NewType, get_args

DURATION_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}


class BadArguments(Exception):
    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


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


Permissions = Literal["approval-required", "auto-accept-edits", "auto", "full-access"]
RuntimeMode = Permissions
BoundBy = Literal["orchestrator", "max_permissions", "pinned"]
SteeringAvailability = Literal["yes", "no", "session"]
InteractionMode = Literal["default", "plan"]
Effort = str | int
RUNTIME_MODES: tuple[RuntimeMode, ...] = get_args(RuntimeMode)
FORBID = {"extra": "forbid"}

TaskId = NewType("TaskId", str)
ThreadId = NewType("ThreadId", str)
NativeSessionId = NewType("NativeSessionId", str)
RequestId = NewType("RequestId", str)
CallId = NewType("CallId", str)

SendMode = Literal["auto", "queue", "steer", "restart"]
SendDelivery = Literal["queue", "steer"]
SendOutcome = Literal["started", "queued", "steered", "prompt"]
RecordedSendOutcome = SendOutcome | Literal["restarted"]
NoticeKind = Literal["approval", "stall"]


@dataclass(frozen=True, kw_only=True, slots=True)
class SendReserved:
    receipt: tuple[str, str]
    delivery: Literal["started", "queued", "steer"]


@dataclass(frozen=True, kw_only=True, slots=True)
class Send:
    text: str
    delivery: RecordedSendOutcome
    receipt: tuple[str, str] | None = None


FailureKind = Literal[
    "not_installed",
    "auth",
    "protocol",
    "protocol_drift",
    "silence_expired",
    "crashed",
    "usage_limit",
    "steer_rejected",
]

ErrorKind = Literal[
    "control_version",
    "unknown_target",
    "model_unknown",
    "model_ambiguous",
    "skill_unavailable",
    "owner_not_found",
    "owner_alive",
    "adopt_required",
    "request_conflict",
    "queue_unknown",
    "tree_owner_required",
    "depth_limit",
    "budget_exceeded",
    "budget_unpriced",
    "permissions_refused",
    "permissions_unsupported",
    "plan_unsupported",
    "steer_unsupported",
    "steer_rejected",
    "effort_unsupported",
    "effort_unchecked",
    "no_running_turn",
    "queue_blocked",
    "queue_full",
    "cannot_approve",
    "request_required",
    "request_unknown",
    "task_settled",
    "thread_ended",
    "proxy_failed",
    "route_busy",
    "supervisor_lost",
    "close_incomplete",
    "config_invalid",
    "unknown_task",
    "unknown_worker",
    "input_required",
    "bad_arguments",
    "running_limit",
    "remote_host",
    "internal",
    "lineage_mismatch",
    "no_request",
    "invalid_choice",
    "unresumable",
    "group_unknown",
    "fields_unknown",
    "runtime_path",
    "pane_unavailable",
    "note_root",
    "note_plain",
    "note_hidden",
    "note_empty",
    "note_newline",
    "note_too_long",
    "note_no_task",
    "note_unrecorded",
]

MODEL_FIELDS = frozenset({"model", "harness", "candidates"})

ERROR_FIELDS: Mapping[ErrorKind, frozenset[str]] = {
    "control_version": frozenset(),
    "unknown_target": frozenset({"target", "targets"}),
    "model_unknown": MODEL_FIELDS,
    "model_ambiguous": MODEL_FIELDS,
    "skill_unavailable": frozenset({"skill", "harness"}),
    "owner_not_found": frozenset(),
    "adopt_required": frozenset({"task_id"}),
    "request_conflict": frozenset({"request_id"}),
    "queue_unknown": frozenset({"task_id"}),
    "owner_alive": frozenset({"thread_id"}),
    "tree_owner_required": frozenset(),
    "depth_limit": frozenset({"depth", "max_depth"}),
    "budget_exceeded": frozenset({"spent", "limit"}),
    "budget_unpriced": frozenset({"model", "limit"}),
    "permissions_refused": frozenset({"permissions", "ceiling", "bound_by"}),
    "permissions_unsupported": frozenset({"permissions", "supported"}),
    "plan_unsupported": frozenset({"target"}),
    "steer_unsupported": frozenset({"task_id"}),
    "steer_rejected": frozenset({"task_id"}),
    "effort_unsupported": frozenset({"effort", "target", "accepted"}),
    "effort_unchecked": frozenset({"target", "detail"}),
    "no_running_turn": frozenset({"task_id"}),
    "queue_full": frozenset({"thread_id", "task_id"}),
    "queue_blocked": frozenset({"thread_id", "task_id", "request_id"}),
    "cannot_approve": frozenset({"task_id", "request_id"}),
    "request_required": frozenset({"task_id", "request_ids"}),
    "request_unknown": frozenset({"task_id", "request_id"}),
    "task_settled": frozenset({"task_id"}),
    "thread_ended": frozenset({"thread_id"}),
    "proxy_failed": frozenset({"route", "detail"}),
    "route_busy": frozenset({"route", "threads"}),
    "supervisor_lost": frozenset({"task_id"}),
    "close_incomplete": frozenset({"task_id", "reason"}),
    "config_invalid": frozenset({"path", "problem"}),
    "unknown_task": frozenset({"task_id"}),
    "unknown_worker": frozenset({"worker_id"}),
    "input_required": frozenset({"command"}),
    "bad_arguments": frozenset({"detail"}),
    "running_limit": frozenset({"running", "requested", "limit", "free"}),
    "remote_host": frozenset({"task_id", "host"}),
    "internal": frozenset({"error"}),
    "lineage_mismatch": frozenset({"thread_id"}),
    "no_request": frozenset({"task_id"}),
    "invalid_choice": frozenset({"task_id", "request_id", "choice", "choices"}),
    "unresumable": frozenset({"thread_id", "task_id"}),
    "group_unknown": frozenset({"group"}),
    "fields_unknown": frozenset({"group", "fields", "accepted"}),
    "runtime_path": frozenset({"length", "limit", "runtime_dir", "folder"}),
    "pane_unavailable": frozenset({"task_id"}),
    "note_root": frozenset(),
    "note_plain": frozenset(),
    "note_hidden": frozenset({"thread_id"}),
    "note_empty": frozenset(),
    "note_newline": frozenset(),
    "note_too_long": frozenset({"limit"}),
    "note_no_task": frozenset({"task_id"}),
    "note_unrecorded": frozenset(),
}

ConfigIssueKind = Literal[
    "unreadable",
    "invalid_value",
    "missing_variable",
    "unavailable",
    "unknown_harness",
    "literal_key",
    "secret_reference",
    "unknown_route",
    "credential",
]
CONFIG_ISSUE_KINDS: tuple[ConfigIssueKind, ...] = get_args(ConfigIssueKind)

Billing = Literal["api", "subscription", "metered", "unknown"]
LoginState = Literal["logged_in", "logged_out", "unknown"]


@dataclass(frozen=True, kw_only=True, slots=True)
class ProcRef:
    """A process, safe against pid reuse and clock steps; started is for display only."""

    __pydantic_config__ = FORBID

    pid: int
    start_key: str
    host: str
    started: float = field(compare=False)
    pgid: int | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class Usage:
    """One turn's usage: input includes cache reads and writes, output includes reasoning."""

    __pydantic_config__ = FORBID

    harness: str
    model: str
    billing: Billing
    status: Literal["complete", "partial", "unavailable"]
    input_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    output_tokens: int
    reasoning_tokens: int | None
    reported_cost_usd: float | None
    model_reported: str | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class TurnStarted:
    turn_id: str
    continuation: bool = False


@dataclass(frozen=True, kw_only=True, slots=True)
class Message:
    turn_id: str
    text: str
    continuation: bool = False


@dataclass(frozen=True, kw_only=True, slots=True)
class Note:
    text: str


@dataclass(frozen=True, kw_only=True, slots=True)
class ToolCall:
    turn_id: str
    name: str
    summary: str


@dataclass(frozen=True, kw_only=True, slots=True)
class Question:
    __pydantic_config__ = FORBID

    request_id: RequestId
    turn_id: str
    text: str
    choices: tuple[str, ...]


@dataclass(frozen=True, kw_only=True, slots=True)
class Approval:
    __pydantic_config__ = FORBID

    request_id: RequestId
    turn_id: str
    action: str
    detail: str


@dataclass(frozen=True, kw_only=True, slots=True)
class NestedNotice:
    """One nested task's approval or stall, as a tree wait reports and receipts it."""

    task_id: TaskId
    thread_id: ThreadId
    parent_thread: ThreadId
    target: str
    kind: NoticeKind
    action: str = ""
    result_path: str | None = None
    request_id: RequestId | None = None
    turn_id: str | None = None
    note: str | None = None
    stall_at: float | None = None
    silent_since: float | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class TurnEnded:
    turn_id: str
    outcome: Literal["completed", "failed", "interrupted"]
    usage: Usage | None
    failure_detail: str | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class HarnessFailed:
    kind: FailureKind
    reset_at: float | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class UsageUpdated:
    turn_id: str
    usage: Usage


Event = (
    TurnStarted
    | Message
    | Note
    | ToolCall
    | Question
    | Approval
    | TurnEnded
    | HarnessFailed
    | UsageUpdated
)


@dataclass(frozen=True, kw_only=True, slots=True)
class Answer:
    request_id: RequestId
    text: str | None = None
    choice: str | None = None

    def digest(self) -> str:
        import hashlib
        import json

        payload = json.dumps((self.text, self.choice.casefold() if self.choice else self.choice))
        return hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True, kw_only=True, slots=True)
class Decision:
    request_id: RequestId
    verdict: Literal["allow_once", "allow_session", "deny"]


Reply = Answer | Decision


class HarnessError(Exception):
    """The only error type crossing a harness's edge."""

    def __init__(self, kind: FailureKind, detail: str = "") -> None:
        super().__init__(kind, detail)
        self.kind: FailureKind = kind
        self.detail = detail


@dataclass(frozen=True, kw_only=True, slots=True)
class Refusal:
    """What a command returns instead of acting; prompts/ renders it into a message and next."""

    kind: ErrorKind
    fields: Mapping[str, str]

    def __post_init__(self) -> None:
        if set(self.fields) != ERROR_FIELDS[self.kind]:
            raise ValueError(self.kind, sorted(self.fields))


@dataclass(frozen=True, kw_only=True, slots=True)
class PlanWindow:
    window: str
    window_minutes: int | None = None
    status: str
    reset_at: float | None = None
    used_percent: float | None = None
    overage: bool | None = None
