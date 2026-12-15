"""Owner, Thread, Task and their statuses."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, get_args

from delegate.config import Target
from delegate.types import (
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
ROLES: tuple[Role, ...] = get_args(Role)
Failure = FailureKind | Literal["supervisor_lost"]


@dataclass(frozen=True, kw_only=True, slots=True)
class Owner:
    proc: ProcRef
    harness: str | None
    parent_thread: ThreadId | None


@dataclass(frozen=True, kw_only=True, slots=True)
class Thread:
    """One worker conversation; follow-up tasks share it."""

    id: ThreadId
    target: Target
    cwd: Path
    owner: Owner
    runtime_mode: RuntimeMode
    interaction_mode: InteractionMode
    depth: int
    max_depth: int
    native_id: NativeSessionId | None = None
    supervisor: ProcRef | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class Task:
    """One delegated job and its one result; its status changes only in machine.py."""

    id: TaskId
    thread_id: ThreadId
    title: str
    role: Role
    status: Status
    pending: tuple[Question | Approval, ...] = ()
    result: str | None = None
    result_json: Mapping[str, object] | None = None
    delivery: Delivery = "pending"
    usage: UsageTotals = field(default_factory=UsageTotals)
    failure: Failure | None = None
    reset_at: float | None = None
