"""step(): the thread state machine, pure, with no I/O."""

from dataclasses import dataclass, replace
from typing import Literal, assert_never

from delegate.model import TERMINAL, Role, Task
from delegate.types import (
    Answer,
    Approval,
    CallId,
    Decision,
    Event,
    FailureKind,
    HarnessError,
    HarnessFailed,
    Message,
    Question,
    Refusal,
    Reply,
    SendDelivery,
    SendMode,
    TaskId,
    ThreadId,
    ToolCall,
    TurnEnded,
    TurnStarted,
    Usage,
)
from delegate.usage import PriceTable, turn_totals

Phase = Literal["opening", "running", "waiting", "idle", "closed", "ended"]
QUEUE_CAP = 8
PENDING_CAP = 16
QUEUE_JOIN = "\n\n"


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
    now: float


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


Step = tuple[ThreadState, tuple[Effect, ...]]


def step(state: ThreadState, item: Input, caps: Caps) -> Step:
    """One input in, the next state and the effects to carry out, in order."""
    match state.phase, item:
        case "ended", _:
            return state, ()
        case _, TurnEnded() as ended if ended.turn_id != state.turn_id:
            return counted(state, ended.usage, caps)
        case _, TurnEnded() as ended if state.queue:
            return prompt_next(replace(state, task=with_usage(state.task, ended.usage, caps)))
        case _, TurnEnded() as ended:
            return settle(state, ended, caps)
        case "running" | "waiting", TurnStarted() as started:
            return replace(state, turn_id=started.turn_id), ()
        case "running" | "waiting", Message() as message if message.turn_id == state.turn_id:
            return replace(state, last_message=message.text), ()
        case _, TurnStarted() | Message() | ToolCall():
            return state, ()
        case "running" | "waiting", Question() | Approval() as request:
            return ask(state, request, caps)
        case _, Question() | Approval():
            return state, ()
        case _, HarnessFailed() as failed:
            return fail(state, failed.kind, failed.reset_at, caps)
        case _, SessionClosed():
            return fail(state, "crashed", None, caps)
        case "opening", SessionOpened() if state.queue:
            return prompt_next(state)
        case _, SessionOpened():
            return state, ()
        case "idle" | "closed", SendCmd(mode="steer" | "restart") as send:
            refusal = Refusal(kind="no_running_turn", fields={"task_id": state.task.id})
            return state, answer(send.call, refusal)
        case "idle", SendCmd() as send:
            return start(state, send)
        case "closed", SendCmd() as send:
            return reopen(state, send)
        case "running" | "waiting", SendCmd(mode="auto" | "steer") as send if (
            caps.can_steer and state.turn_id
        ):
            return steer(state, send)
        case "running" | "waiting", SendCmd(mode="steer" | "restart") as send if state.turn_id:
            return restart(state, send)
        case "opening" | "running" | "waiting", SendCmd() as send:
            return enqueue(state, send)
        case _, ReplyCmd() as command:
            return reply(state, command)
        case _, WaitCmd() as wait:
            return attach(state, wait)
        case _, CancelCmd() as command:
            return stop(state, "cancelled", command.call, caps)
        case _, OwnerGone():
            return stop(state, "interrupted", None, caps)
        case "idle" | "closed", IdleTick() as tick if state.idle_since is None:
            return replace(state, idle_since=tick.now), ()
        case "closed", IdleTick() as tick if idle_for(state, tick.now) >= caps.idle_close_s:
            return stop(state, "interrupted", None, caps)
        case "idle", IdleTick() as tick if (
            caps.can_resume and idle_for(state, tick.now) >= caps.idle_close_s
        ):
            return replace(state, phase="ended"), (Close(),)
        case _, IdleTick():
            return state, ()
        case _, EffectFailed() as failed:
            return effect_failed(state, failed, caps)
        case _:
            assert_never((state.phase, item))


def answer(call: CallId | None, reply: Sent | Task | Refusal) -> tuple[Effect, ...]:
    return () if call is None else (AnswerCaller(call=call, answer=reply),)


def recorded(before: Task, after: Task) -> tuple[Effect, ...]:
    return () if after == before else (Record(task=after),)


def with_usage(task: Task, usage: Usage | None, caps: Caps) -> Task:
    if usage is None:
        return task
    return replace(task, usage=task.usage + turn_totals(usage, caps.prices))


def idle_for(state: ThreadState, now: float) -> float:
    return 0.0 if state.idle_since is None else now - state.idle_since


def follow_up(task: Task, send: SendCmd) -> Task:
    """The task a send continues: the current one, or a new one once it has settled."""
    if task.status not in TERMINAL:
        return task
    created = new_task(
        task_id=send.new_task_id,
        thread_id=task.thread_id,
        title=task.title,
        role=task.role,
        created=send.now,
    )
    return replace(created, supervisor=task.supervisor)


def counted(state: ThreadState, usage: Usage | None, caps: Caps) -> Step:
    """A stale turn end changes nothing but the usage it reports."""
    task = with_usage(state.task, usage, caps)
    return replace(state, task=task), recorded(state.task, task)


def announce(state: ThreadState, caps: Caps, *, push: bool) -> Step:
    """Record the task, then hand it to attached waiters, or push it when none is attached."""
    task = state.task
    settled = task.status in TERMINAL
    if state.waiters:
        task = replace(task, delivery="read") if settled else task
        notify = Notify(calls=state.waiters, task=task)
        return replace(state, task=task, waiters=()), (Record(task=task), notify)
    if push and caps.can_push:
        task = replace(task, delivery="pushed") if settled else task
        return replace(state, task=task), (Record(task=task), Push(task=task))
    return state, (Record(task=task),)


def prompt_next(state: ThreadState) -> Step:
    task = replace(state.task, status="running", pending=())
    after = replace(state, phase="running", task=task, queue=state.queue[1:], turn_id=None)
    return after, (Record(task=task), Prompt(text=state.queue[0]))


def settle(state: ThreadState, ended: TurnEnded, caps: Caps) -> Step:
    task = replace(
        with_usage(state.task, ended.usage, caps),
        status=ended.outcome,
        result=state.last_message,
        pending=(),
    )
    after = replace(state, phase="idle", task=task, turn_id=None, last_message=None)
    return announce(after, caps, push=True)


def ask(state: ThreadState, request: Request, caps: Caps) -> Step:
    pending = state.task.pending
    if any(known.request_id == request.request_id for known in pending):
        return state, ()
    if len(pending) >= PENDING_CAP:
        return fail(state, "protocol", None, caps)
    task = replace(state.task, status="waiting", pending=(*pending, request))
    return announce(replace(state, phase="waiting", task=task), caps, push=True)


def fail(state: ThreadState, kind: FailureKind, reset_at: float | None, caps: Caps) -> Step:
    closing: tuple[Effect, ...] = () if state.phase == "closed" else (Close(),)
    ended = replace(state, phase="ended", turn_id=None, queue=(), last_message=None)
    if state.task.status in TERMINAL:
        return ended, closing
    task = replace(
        state.task,
        status="failed",
        failure=kind,
        reset_at=reset_at if kind == "usage_limit" else None,
        pending=(),
    )
    after, effects = announce(replace(ended, task=task), caps, push=True)
    return after, (*closing, *effects)


def stop(
    state: ThreadState,
    status: Literal["cancelled", "interrupted"],
    call: CallId | None,
    caps: Caps,
) -> Step:
    """Interrupt a running turn, close the session and settle the task with status."""
    interrupt: tuple[Effect, ...] = (Interrupt(),) if state.phase in ("running", "waiting") else ()
    closing: tuple[Effect, ...] = () if state.phase == "closed" else (Close(),)
    ended = replace(state, phase="ended", turn_id=None, queue=(), last_message=None)
    if state.task.status in TERMINAL:
        return ended, (*interrupt, *closing, *answer(call, state.task))
    task = replace(state.task, status=status, pending=())
    after, effects = announce(replace(ended, task=task), caps, push=False)
    return after, (*interrupt, *closing, *effects, *answer(call, after.task))


def start(state: ThreadState, send: SendCmd) -> Step:
    task = replace(follow_up(state.task, send), status="running")
    after = replace(
        state, phase="running", task=task, turn_id=None, idle_since=None, last_message=None
    )
    sent = Sent(delivery="started", task_id=task.id)
    return after, (Record(task=task), Prompt(text=send.text), *answer(send.call, sent))


def reopen(state: ThreadState, send: SendCmd) -> Step:
    task = follow_up(state.task, send)
    after = replace(
        state, phase="opening", task=task, queue=(send.text,), idle_since=None, last_message=None
    )
    sent = Sent(delivery="started", task_id=task.id)
    return after, (*recorded(state.task, task), Open(), *answer(send.call, sent))


def enqueue(state: ThreadState, send: SendCmd) -> Step:
    """Hold a send for the turn's end; past the cap it joins the last queued send."""
    queue = state.queue
    if len(queue) < QUEUE_CAP:
        queue = (*queue, send.text)
    else:
        queue = (*queue[:-1], queue[-1] + QUEUE_JOIN + send.text)
    sent = Sent(delivery="queued", task_id=state.task.id)
    return replace(state, queue=queue), answer(send.call, sent)


def steer(state: ThreadState, send: SendCmd) -> Step:
    """Join the running turn, unless it waits on a question the message would never reach."""
    questions = [
        request.request_id for request in state.task.pending if isinstance(request, Question)
    ]
    if questions:
        refusal = Refusal(
            kind="send_blocked",
            fields={
                "thread_id": state.task.thread_id,
                "task_id": state.task.id,
                "request_ids": " or ".join(questions),
            },
        )
        return state, answer(send.call, refusal)
    sent = Sent(delivery="steered", task_id=state.task.id)
    return state, (Steer(text=send.text), *answer(send.call, sent))


def restart(state: ThreadState, send: SendCmd) -> Step:
    """Interrupt the running turn and start a new one; its stale end is dropped by turn id."""
    task = replace(state.task, status="running", pending=())
    after = replace(state, phase="running", task=task, turn_id=None)
    sent = Sent(delivery="restarted", task_id=task.id)
    return after, (
        Interrupt(),
        *recorded(state.task, task),
        Prompt(text=send.text),
        *answer(send.call, sent),
    )


def reply(state: ThreadState, command: ReplyCmd) -> Step:
    task = state.task
    request_id = command.reply.request_id
    request = next((known for known in task.pending if known.request_id == request_id), None)
    fields = {"task_id": task.id, "request_id": request_id}
    match request, command.reply:
        case (Question(), Answer()) | (Approval(), Decision()):
            pending = tuple(known for known in task.pending if known != request)
            if pending:
                task = replace(task, status="waiting", pending=pending)
                after = replace(state, phase="waiting", task=task)
            else:
                task = replace(task, status="running", pending=pending)
                after = replace(state, phase="running", task=task)
            reply_effects = (Respond(reply=command.reply), Record(task=task))
            return after, (*reply_effects, *answer(command.call, task))
        case Approval(), Answer():
            return state, answer(command.call, Refusal(kind="cannot_approve", fields=fields))
        case (None, Answer() | Decision()) | (Question(), Decision()):
            return state, answer(command.call, Refusal(kind="request_unknown", fields=fields))
        case _:
            assert_never((request, command.reply))


def attach(state: ThreadState, wait: WaitCmd) -> Step:
    """Hold a waiter until its task settles or asks; answer at once if it already has."""
    task = state.task
    current = wait.task_id == task.id
    if current and task.status not in TERMINAL and task.status != "waiting":
        return replace(state, waiters=(*state.waiters, wait.call)), ()
    if current and task.status in TERMINAL and task.delivery != "read":
        task = replace(task, delivery="read")
        return replace(state, task=task), (Record(task=task), Notify(calls=(wait.call,), task=task))
    return state, (Notify(calls=(wait.call,), task=task),)


def effect_failed(state: ThreadState, failed: EffectFailed, caps: Caps) -> Step:
    match failed.effect:
        case Push(task=delivered) | Notify(task=delivered) if (
            delivered.id == state.task.id and delivered.status in TERMINAL
        ):
            task = replace(state.task, delivery="pending")
            return replace(state, task=task), recorded(state.task, task)
        case Push() | Notify() | AnswerCaller() | Close():
            return state, ()
        case Open() | Prompt() | Steer() | Interrupt() | Respond() | Record():
            return fail(state, failed.kind, None, caps)
        case _:
            assert_never(failed.effect)
