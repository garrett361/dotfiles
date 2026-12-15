"""step(): the thread state machine, pure, with no I/O."""

from dataclasses import dataclass, replace
from typing import Literal

from delegate.model import TERMINAL, Role, Task
from delegate.types import (
    Approval,
    CallId,
    Event,
    FailureKind,
    HarnessError,
    Question,
    Refusal,
    Reply,
    SendDelivery,
    SendMode,
    TaskId,
    ThreadId,
)
from delegate.usage import PriceTable

Phase = Literal["opening", "running", "waiting", "idle", "closed", "ended"]


@dataclass(frozen=True, kw_only=True, slots=True)
class ThreadState:
    """One thread as its supervisor holds it; open requests live on the task."""

    phase: Phase
    task: Task
    turn_id: str | None = None
    queue: tuple[str, ...] = ()
    waiters: tuple[CallId, ...] = ()
    idle_since: float | None = None
    last_message: str | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class Caps:
    """What step() needs to know about the worker harness, the orchestrator and the limits."""

    can_steer: bool
    can_resume: bool
    can_push: bool
    idle_close_s: int
    prices: PriceTable


@dataclass(frozen=True, kw_only=True, slots=True)
class SendCmd:
    call: CallId | None
    text: str
    mode: SendMode
    new_task_id: TaskId


@dataclass(frozen=True, kw_only=True, slots=True)
class ReplyCmd:
    call: CallId
    reply: Reply


@dataclass(frozen=True, kw_only=True, slots=True)
class CancelCmd:
    call: CallId


@dataclass(frozen=True, kw_only=True, slots=True)
class WaitCmd:
    call: CallId
    task_id: TaskId


@dataclass(frozen=True, kw_only=True, slots=True)
class OwnerGone:
    pass


@dataclass(frozen=True, kw_only=True, slots=True)
class IdleTick:
    now: float


@dataclass(frozen=True, kw_only=True, slots=True)
class SessionOpened:
    pass


@dataclass(frozen=True, kw_only=True, slots=True)
class SessionClosed:
    pass


@dataclass(frozen=True, kw_only=True, slots=True)
class Open:
    pass


@dataclass(frozen=True, kw_only=True, slots=True)
class Prompt:
    text: str


@dataclass(frozen=True, kw_only=True, slots=True)
class Steer:
    text: str


@dataclass(frozen=True, kw_only=True, slots=True)
class Interrupt:
    pass


@dataclass(frozen=True, kw_only=True, slots=True)
class Respond:
    reply: Reply


@dataclass(frozen=True, kw_only=True, slots=True)
class Close:
    pass


@dataclass(frozen=True, kw_only=True, slots=True)
class Record:
    task: Task


@dataclass(frozen=True, kw_only=True, slots=True)
class Push:
    task: Task


@dataclass(frozen=True, kw_only=True, slots=True)
class Sent:
    delivery: SendDelivery
    task_id: TaskId


@dataclass(frozen=True, kw_only=True, slots=True)
class AnswerCaller:
    call: CallId
    answer: Sent | Task | Refusal


@dataclass(frozen=True, kw_only=True, slots=True)
class Notify:
    calls: tuple[CallId, ...]
    task: Task


Effect = Open | Prompt | Steer | Interrupt | Respond | Close | Record | Push | AnswerCaller | Notify


@dataclass(frozen=True, kw_only=True, slots=True)
class EffectFailed:
    effect: Effect
    kind: FailureKind

    @classmethod
    def from_error(cls, effect: Effect, error: Exception) -> "EffectFailed":
        """The failure of one effect, as an input; any error but a HarnessError is a crash."""
        kind: FailureKind = error.kind if isinstance(error, HarnessError) else "crashed"
        return cls(effect=effect, kind=kind)


Input = (
    Event
    | SendCmd
    | ReplyCmd
    | CancelCmd
    | WaitCmd
    | OwnerGone
    | IdleTick
    | SessionOpened
    | SessionClosed
    | EffectFailed
)

Request = Question | Approval


def new_task(
    *, task_id: TaskId, thread_id: ThreadId, title: str, role: Role, created: float
) -> Task:
    """A task as delegated, before its supervisor reports ready."""
    return Task(
        id=task_id, thread_id=thread_id, title=title, role=role, status="starting", created=created
    )


def lost(task: Task) -> Task:
    """The task failed as supervisor_lost; a settled task stays as it is."""
    if task.status in TERMINAL:
        return task
    return replace(task, status="failed", failure="supervisor_lost", pending=())


def initial_state(task: Task) -> ThreadState:
    """A supervisor's state before its first input: no session open."""
    return ThreadState(phase="closed", task=task)


def step(state: ThreadState, item: Input, caps: Caps) -> tuple[ThreadState, tuple[Effect, ...]]:
    """One input in, the next state and the effects to carry out, in order."""
    return state, ()
