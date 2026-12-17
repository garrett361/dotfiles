"""Owner, Thread, Task and their statuses."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from delegate.config import Limits, Target
from delegate.types import (
    FORBID,
    Approval,
    FailureKind,
    InteractionMode,
    NativeSessionId,
    ProcRef,
    Question,
    RuntimeMode,
    TaskId,
    ThreadId,
)
from delegate.usage import UsageTotals

Status = Literal[
    "starting", "running", "waiting", "completed", "failed", "cancelled", "interrupted"
]
TERMINAL: frozenset[Status] = frozenset({"completed", "failed", "cancelled", "interrupted"})
Delivery = Literal["pending", "pushed", "read"]
Role = Literal["implementation", "research", "review", "design", "test", "general"]
Failure = FailureKind | Literal["supervisor_lost", "output_invalid", "deadline"]
WatchKind = Literal[
    "turn_started",
    "turn_ended",
    "tool",
    "message",
    "steer",
    "followup",
    "question",
    "approval",
    "note",
    "failed",
]


@dataclass(frozen=True, kw_only=True, slots=True)
class Owner:
    __pydantic_config__ = FORBID

    proc: ProcRef
    harness: str | None
    parent_thread: ThreadId | None
    session: str | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class Group:
    __pydantic_config__ = FORBID

    name: str
    owner: Owner
    members: tuple[TaskId, ...] = ()


@dataclass(frozen=True, kw_only=True, slots=True)
class Thread:
    """One worker conversation; follow-up tasks share it."""

    __pydantic_config__ = FORBID

    id: ThreadId
    target: Target
    cwd: Path
    owner: Owner
    runtime_mode: RuntimeMode
    interaction_mode: InteractionMode
    depth: int
    max_depth: int
    created: float
    native_id: NativeSessionId | None = None
    usage_model: str | None = None
    limits: Limits = field(default_factory=Limits)
    config_dir: Path | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class WatchItem:
    at: float
    kind: WatchKind
    name: str = ""
    text: str = ""


@dataclass(frozen=True, kw_only=True, slots=True)
class Task:
    """One delegated job and its one result; its status changes only in machine.py."""

    __pydantic_config__ = FORBID

    id: TaskId
    thread_id: ThreadId
    title: str
    role: Role
    status: Status
    created: float
    supervisor: ProcRef | None = None
    pending: tuple[Question | Approval, ...] = ()
    result: str | None = None
    result_json: Mapping[str, object] | None = None
    earlier_report: bool = False
    delivery: Delivery = "pending"
    usage: UsageTotals = field(default_factory=UsageTotals)
    live_usage: tuple[tuple[str, UsageTotals], ...] = ()
    failure: Failure | None = None
    reset_at: float | None = None
    finished_at: float | None = None
    timeout_s: float | None = None
    after: tuple[TaskId, ...] = ()
    unsuccessful_inputs: tuple[TaskId, ...] = ()
    seen_requests: tuple[tuple[str, str], ...] = ()
    last_event_at: float | None = None
    stall_at: float | None = None
    seen_stalls: tuple[tuple[str, float], ...] = ()
    dropped_sends: int = 0
    thread_phase: Literal["closed", "ended"] = "closed"

    def __post_init__(self) -> None:
        if (
            self.failure is not None
            and self.status != "failed"
            and (self.status, self.failure) != ("cancelled", "deadline")
        ):
            raise ValueError("failure", self.status)
        if self.reset_at is not None and self.failure != "usage_limit":
            raise ValueError("reset_at", self.failure)
        if self.pending and self.status != "waiting":
            raise ValueError("pending", self.status)
