"""step(): the thread state machine, pure, with no I/O."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Literal, assert_never

from delegate.model import TERMINAL, Failure, Role, Task, Thread
from delegate.types import (
    Answer,
    Approval,
    CallId,
    Decision,
    Event,
    HarnessError,
    HarnessFailed,
    Message,
    Note,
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
    UsageUpdated,
)
from delegate.usage import PriceTable, UsageTotals, replace_snapshot, turn_totals

Phase = Literal["dependencies", "opening", "running", "checking", "idle", "closed", "ended"]
QUEUE_CAP = 8
PENDING_CAP = 16
CORRECTION_CAP = 2
EARLIER_RATIO = 4
EARLIER_MIN_CHARS = 200


@dataclass(frozen=True, kw_only=True, slots=True)
class Queued:
    task: Task | None
    text: str


Queue = tuple[Queued, ...]


@dataclass(frozen=True, kw_only=True, slots=True)
class ThreadState:
    """One thread as its supervisor holds it; open requests live on the task."""

    phase: Phase
    task: Task
    turn_id: str | None = None
    queue: Queue = ()
    waiters: tuple[tuple[TaskId, CallId, str | None], ...] = ()
    observers: tuple[tuple[TaskId, CallId], ...] = ()
    idle_since: float | None = None
    last_message: str | None = None
    report: str | None = None
    longest_earlier: int = 0
    continuing: bool = False
    corrections: int = 0


@dataclass(frozen=True, kw_only=True, slots=True)
class Caps:
    """What step() needs to know about the worker harness, the orchestrator, the task and limits."""

    can_steer: bool
    can_push: bool
    has_schema: bool
    idle_close_s: int
    prices: PriceTable
    now: float | None = None
    stall_s: float = 600
    batch_push: bool = False
    completion_ready: bool = True
    resumable: bool = True
    reopens_per_task: bool = False


@dataclass(frozen=True, kw_only=True, slots=True)
class SendCmd:
    """A send with an id for any task it starts or queues."""

    call: CallId | None
    text: str
    mode: SendMode
    now: float
    new_task_id: TaskId | None = None
    schema: Mapping[str, object] | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class ReplyCmd:
    call: CallId
    reply: Reply


@dataclass(frozen=True, kw_only=True, slots=True)
class CancelCmd:
    call: CallId
    task_id: TaskId | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class WaitCmd:
    call: CallId
    task_id: TaskId
    known: Task | None = None
    caller: str | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class WatchCmd:
    call: CallId
    task_id: TaskId
    known: Task | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class NoteCmd:
    call: CallId | None
    text: str
    note_id: str | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class WaitGone:
    call: CallId


@dataclass(frozen=True, kw_only=True, slots=True)
class CloseCmd:
    call: CallId


@dataclass(frozen=True, kw_only=True, slots=True)
class ReownCmd:
    call: CallId
    thread: Thread


@dataclass(frozen=True, kw_only=True, slots=True)
class Reown:
    thread: Thread


@dataclass(frozen=True, kw_only=True, slots=True)
class DependenciesReady:
    task_id: TaskId
    text: str
    now: float
    unsuccessful_inputs: tuple[TaskId, ...] = ()


@dataclass(frozen=True, kw_only=True, slots=True)
class Deadline:
    pass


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
class OutputChecked:
    """The shell's verdict on a Check: the parsed value, or the correction to prompt."""

    value: Mapping[str, object] | None = None
    correction: str | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class Open:
    pass


@dataclass(frozen=True, kw_only=True, slots=True)
class Prompt:
    text: str


@dataclass(frozen=True, kw_only=True, slots=True)
class Steer:
    """Join the running turn with send.text; if it fails, the send is queued instead."""

    send: SendCmd


@dataclass(frozen=True, kw_only=True, slots=True)
class Interrupt:
    pass


@dataclass(frozen=True, kw_only=True, slots=True)
class Respond:
    reply: Reply


@dataclass(frozen=True, kw_only=True, slots=True)
class Check:
    """Validate the turn's last message against the task's schema and answer OutputChecked."""

    text: str | None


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
class AddNote:
    call: CallId | None
    text: str
    note_id: str | None = None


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


Effect = (
    Open
    | Prompt
    | Steer
    | Interrupt
    | Respond
    | Check
    | Close
    | Record
    | Push
    | AnswerCaller
    | Notify
    | Reown
    | AddNote
)


@dataclass(frozen=True, kw_only=True, slots=True)
class EffectFailed:
    effect: Effect
    kind: Failure
    detail: str = ""

    @classmethod
    def from_error(cls, effect: Effect, error: Exception) -> "EffectFailed":
        """The failure of one effect, as an input; any error but a HarnessError is a crash."""
        if isinstance(error, HarnessError):
            return cls(effect=effect, kind=error.kind, detail=error.detail)
        return cls(effect=effect, kind="crashed")


Input = (
    Event
    | SendCmd
    | ReplyCmd
    | CancelCmd
    | CloseCmd
    | ReownCmd
    | WaitCmd
    | WatchCmd
    | NoteCmd
    | WaitGone
    | OwnerGone
    | Deadline
    | DependenciesReady
    | IdleTick
    | SessionOpened
    | OutputChecked
    | EffectFailed
)

Request = Question | Approval

BEST_EFFORT = (Interrupt, Close, Record, Push, Notify, AnswerCaller, AddNote)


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
    """A supervisor's state before its first input: no session open, no turn left running."""
    unfinished = task.status in ("running", "waiting")
    return ThreadState(
        phase="dependencies" if task.status == "starting" and task.after else task.thread_phase,
        task=lost(task) if unfinished else task,
    )


Step = tuple[ThreadState, tuple[Effect, ...]]


def step(state: ThreadState, item: Input, caps: Caps) -> Step:
    original = state.task
    if isinstance(item, (UsageUpdated, TurnEnded)):
        state, item = usage_event(state, item, caps)
    if (
        caps.now is not None
        and state.phase == "running"
        and isinstance(item, Event)
        and (not isinstance(item, UsageUpdated) or state.task.usage != original.usage)
        and (
            not hasattr(item, "turn_id")
            or item.turn_id == state.turn_id
            or isinstance(item, TurnStarted)
        )
    ):
        state = replace(state, task=replace(state.task, last_event_at=caps.now, stall_at=None))
    after, effects = transition(state, item, caps)
    if caps.now is not None:
        resumes = state.task.status == "waiting" and after.task.status == "running"
        if resumes or any(isinstance(effect, Prompt) for effect in effects):
            task = replace(after.task, last_event_at=caps.now, stall_at=None)
            effects = tuple(
                replace(effect, task=task)
                if isinstance(effect, Record) and effect.task.id == task.id
                else effect
                for effect in effects
            )
            after = replace(after, task=task)
        if (
            original.stall_at is not None
            and after.task != original
            and not any(
                isinstance(effect, Record) and effect.task.id == after.task.id for effect in effects
            )
        ):
            effects = (Record(task=after.task), *effects)
    if (
        after.task.usage is not original.usage
        and not any(
            isinstance(effect, Record) and effect.task.id == after.task.id for effect in effects
        )
        and after.task.usage != original.usage
    ):
        effects = (Record(task=after.task), *effects)
    if caps.now is not None:
        after = replace(after, task=finished_time(after.task, caps.now))
        effects = tuple(timed_effect(effect, caps.now) for effect in effects)
    notices: list[Effect] = []
    for effect in effects:
        if isinstance(effect, Record) and effect.task.status in TERMINAL:
            notices.extend(
                AnswerCaller(call=call, answer=effect.task)
                for task_id, call in after.observers
                if task_id == effect.task.id
            )
            after = replace(
                after,
                observers=tuple(entry for entry in after.observers if entry[0] != effect.task.id),
            )
    return after, (*effects, *notices)


def usage_event(
    state: ThreadState, item: UsageUpdated | TurnEnded, caps: Caps
) -> tuple[ThreadState, UsageUpdated | TurnEnded]:
    if isinstance(item, TurnEnded) and not any(
        turn_id == item.turn_id for turn_id, _ in state.task.live_usage
    ):
        return state, item
    if isinstance(item, UsageUpdated) and (
        state.phase != "running" or item.turn_id != state.turn_id
    ):
        return state, item
    previous = dict(state.task.live_usage).get(item.turn_id, UsageTotals())
    if item.usage is not None or previous != UsageTotals():
        prices = caps.prices
        if (
            isinstance(item, UsageUpdated)
            and item.usage.reported_cost_usd is not None
            and not (item.usage.input_tokens or item.usage.output_tokens)
        ):
            prices = {}
        totals = (
            turn_totals(item.usage, prices)
            if item.usage is not None
            else replace(previous, turns=1)
        )
        entries = tuple(entry for entry in state.task.live_usage if entry[0] != item.turn_id)
        if isinstance(item, UsageUpdated):
            totals = replace(totals, turns=0, incomplete_turns=1)
            entries = (*entries, (item.turn_id, totals))
        task = replace(
            state.task,
            usage=replace_snapshot(state.task.usage, previous, totals),
            live_usage=entries,
        )
        state = replace(state, task=task)
    if isinstance(item, TurnEnded):
        item = replace(item, usage=None)
    return state, item


def finished_time(task: Task, now: float) -> Task:
    if task.status in TERMINAL and task.finished_at is None:
        return replace(task, finished_at=now)
    return task


def timed_effect(effect: Effect, now: float) -> Effect:
    if isinstance(effect, (Record, Notify, Push)):
        return replace(effect, task=finished_time(effect.task, now))
    if isinstance(effect, AnswerCaller) and isinstance(effect.answer, Task):
        return replace(effect, answer=finished_time(effect.answer, now))
    return effect


def transition(state: ThreadState, item: Input, caps: Caps) -> Step:
    """One input in, the next state and its effects, which the shell runs in order; a failed
    effect stops the batch unless it is in BEST_EFFORT, and the shell steps an EffectFailed for
    each failed effect, in order, before any other input and before it honors ended."""
    match state.phase, item:
        case _, WatchCmd(task_id=task_id, call=call, known=known):
            task = state.task if state.task.id == task_id else known
            if task is not None and task.status in TERMINAL:
                return state, answer(call, task)
            return replace(state, observers=(*state.observers, (task_id, call))), ()
        case _, WaitGone(call=call):
            return replace(
                state,
                waiters=tuple(entry for entry in state.waiters if entry[1] != call),
                observers=tuple(entry for entry in state.observers if entry[1] != call),
            ), ()
        case _, EffectFailed() as failed:
            return effect_failed(state, failed, caps)
        case _, NoteCmd(call=call, text=text, note_id=note_id):
            if state.task.status in TERMINAL:
                fields = {"task_id": state.task.id}
                return state, answer(call, Refusal(kind="note_no_task", fields=fields))
            return state, (AddNote(call=call, text=text, note_id=note_id),)
        case "ended", SendCmd() | ReplyCmd() | CancelCmd() | CloseCmd() | ReownCmd() as command:
            refusal = Refusal(kind="thread_ended", fields={"thread_id": state.task.thread_id})
            return state, answer(command.call, refusal)
        case "ended", WaitCmd() as wait:
            return attach(state, wait)
        case "ended", _:
            return state, ()
        case "dependencies", DependenciesReady(task_id=task_id, text=text, now=now) as ready if (
            task_id == state.task.id
        ):
            updated = replace(state.task, unsuccessful_inputs=ready.unsuccessful_inputs)
            after, effects = reopen(
                replace(state, task=updated),
                SendCmd(call=None, text=text, mode="queue", now=now, new_task_id=task_id),
                caps,
            )
            return after, (*recorded(state.task, updated), *effects)
        case _, DependenciesReady():
            return state, ()
        case "dependencies", SendCmd() as send:
            return enqueue(state, send, caps)
        case _, TurnEnded() as ended if ended.turn_id != state.turn_id:
            return counted(state, ended.usage, caps)
        case _, TurnEnded(outcome="completed") as ended if caps.has_schema:
            return check(state, ended, caps)
        case _, TurnEnded() as ended:
            return settle(state, ended, caps)
        case "running", TurnStarted() as started:
            return replace(
                state,
                turn_id=started.turn_id,
                report=result_text(state) if started.continuation else state.report,
                last_message=None if started.continuation else state.last_message,
                longest_earlier=0 if started.continuation else state.longest_earlier,
                continuing=started.continuation,
            ), ()
        case "running", Message() as message if message.turn_id == state.turn_id:
            return replace(
                state,
                last_message=message.text,
                longest_earlier=max(state.longest_earlier, len(state.last_message or "")),
                report=state.last_message
                if message.continuation and not state.continuing
                else state.report,
                continuing=state.continuing or message.continuation,
            ), ()
        case "running", Question() | Approval() as request if request.turn_id == state.turn_id:
            return ask(state, request, caps)
        case (
            _,
            TurnStarted()
            | Message()
            | Note()
            | ToolCall()
            | Question()
            | Approval()
            | UsageUpdated(),
        ):
            return state, ()
        case _, HarnessFailed() as failed:
            return fail(state, failed.kind, failed.reset_at, caps)
        case "opening", SessionOpened() if state.queue:
            return prompt_next(state)
        case _, SessionOpened():
            return state, ()
        case "checking", OutputChecked() as checked:
            return checked_output(state, checked, caps)
        case _, OutputChecked():
            return state, ()
        case "running", SendCmd(mode="auto" | "steer") as send if caps.can_steer and state.turn_id:
            return steer(state, send, caps)
        case "running", SendCmd(mode="steer" | "restart") as send if state.turn_id:
            return restart(state, send)
        case _, SendCmd(mode="steer" | "restart") as send:
            refusal = Refusal(kind="no_running_turn", fields={"task_id": state.task.id})
            return state, answer(send.call, refusal)
        case "idle", SendCmd() as send:
            return start(state, send, caps)
        case "closed", SendCmd() as send:
            return reopen(state, send, caps)
        case "opening" | "running" | "checking", SendCmd() as send:
            return enqueue(state, send, caps)
        case _, CloseCmd() as command:
            after, effects = stop(state, "cancelled", command.call, caps)
            task = replace(after.task, thread_phase="ended")
            effects = tuple(
                replace(effect, task=replace(effect.task, thread_phase="ended"))
                if isinstance(effect, Record | Notify | Push)
                else effect
                for effect in effects
            )
            return replace(after, task=task), (Record(task=task), *effects)
        case _, ReownCmd() as command:
            return state, (Reown(thread=command.thread), *answer(command.call, state.task))
        case _, ReplyCmd() as command:
            return reply(state, command)
        case _, WaitCmd() as wait:
            return attach(state, wait)
        case _, CancelCmd() as command if command.task_id not in (None, state.task.id):
            return cancel_queued(state, command)
        case _, CancelCmd() as command:
            return stop(state, "cancelled", command.call, caps)
        case _, Deadline():
            task = replace(
                state.task, status="cancelled", failure="deadline", pending=(), delivery="pending"
            )
            after, effects = end(state, task, caps, push=True)
            interrupt = (Interrupt(),) if state.phase == "running" else ()
            return after, (*interrupt, *effects)
        case _, OwnerGone():
            return stop(state, "interrupted", None, caps)
        case "idle" | "closed", IdleTick() if (
            state.task.status in TERMINAL
            and state.task.delivery == "pending"
            and caps.can_push
            and caps.batch_push
            and caps.completion_ready
        ):
            return announce(state, caps, push=True)
        case "idle" | "closed", IdleTick() as tick if state.idle_since is None:
            return replace(state, idle_since=tick.now), ()
        case "closed", IdleTick() as tick if idle_for(state, tick.now) >= caps.idle_close_s:
            return stop(state, "interrupted", None, caps)
        case "idle", IdleTick() as tick if idle_for(state, tick.now) >= caps.idle_close_s:
            return replace(state, phase="ended"), (Close(),)
        case "running", IdleTick() as tick if (
            state.task.status == "running"
            and state.task.last_event_at is not None
            and tick.now
            - max(state.task.last_event_at, state.task.stall_at or state.task.last_event_at)
            >= caps.stall_s
        ):
            task = replace(state.task, stall_at=tick.now)
            return announce(replace(state, task=task), caps, push=True)
        case "running", IdleTick() if (
            state.task.stall_at is not None
            and caps.can_push
            and caps.completion_ready
            and dict(state.task.seen_stalls).get("push") != state.task.stall_at
        ):
            return announce(state, caps, push=True)
        case _, IdleTick():
            return state, ()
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


def wakes(task: Task) -> bool:
    """A settled task or an open question wakes the orchestrator; an approval is for the user."""
    return (
        task.status in TERMINAL
        or task.stall_at is not None
        or any(isinstance(known, Question) for known in task.pending)
    )


def follow_up(task: Task, send: SendCmd) -> Task | None:
    """The task a send continues: the current one, or a new one once it has settled."""
    if task.status not in TERMINAL:
        return task
    if send.new_task_id is None:
        return None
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


def unseen(task: Task, caller: str | None) -> bool:
    return (
        caller is None
        or (task.stall_at is not None and (caller, task.stall_at) not in task.seen_stalls)
        or any(
            (caller, f"{request.turn_id}:{request.request_id}") not in task.seen_requests
            for request in task.pending
        )
    )


def seen(task: Task, caller: str | None) -> Task:
    if caller is None:
        return task
    receipts = tuple(
        (caller, f"{request.turn_id}:{request.request_id}") for request in task.pending
    )
    stalls = task.seen_stalls
    if task.stall_at is not None:
        stalls = (*(entry for entry in stalls if entry[0] != caller), (caller, task.stall_at))
    return replace(
        task,
        seen_requests=tuple(dict.fromkeys((*task.seen_requests, *receipts))),
        seen_stalls=stalls,
    )


def announce(state: ThreadState, caps: Caps, *, push: bool) -> Step:
    """Record and deliver each new event to its task's attached callers."""
    task = state.task
    settled = task.status in TERMINAL
    remaining = []
    notices = []
    for task_id, call, caller in state.waiters:
        if task_id != task.id or (not settled and not unseen(task, caller)):
            remaining.append((task_id, call, caller))
            continue
        task = seen(task, caller)
        task = replace(task, delivery="read") if settled else task
        result = replace(task, result=None, result_json=None) if settled and notices else task
        notices.append(Notify(calls=(call,), task=result))
    after = replace(state, task=task, waiters=tuple(remaining))
    if notices:
        return after, (Record(task=task), *notices)
    stalled = task.status == "running" and task.stall_at is not None
    if push and caps.can_push and (not (settled or stalled) or caps.completion_ready):
        if stalled:
            task = seen(task, "push")
        task = replace(task, delivery="pushed") if settled and task.failure != "deadline" else task
        return replace(after, task=task), (Record(task=task), Push(task=task))
    return after, (Record(task=task),)


def prompt_next(state: ThreadState) -> Step:
    task = replace(state.queue[0].task or state.task, status="running", pending=())
    after = replace(
        state,
        phase="running",
        task=task,
        queue=state.queue[1:],
        turn_id=None,
        last_message=None,
        report=None,
        longest_earlier=0,
        continuing=False,
        corrections=0,
    )
    return after, (Record(task=task), Prompt(text=state.queue[0].text))


def finish(state: ThreadState, task: Task, caps: Caps) -> Step:
    after = replace(
        state,
        phase="idle",
        task=task,
        turn_id=None,
        last_message=None,
        report=None,
        longest_earlier=0,
        continuing=False,
    )
    after, effects = announce(after, caps, push=True)
    if after.queue:
        after, following = prompt_next(after)
        return after, (*effects, *following)
    return after, effects


def earlier_report(state: ThreadState) -> bool:
    """Whether an earlier message of the turn is much longer than the final one."""
    last = len(state.last_message or "")
    return (
        state.longest_earlier >= EARLIER_MIN_CHARS and state.longest_earlier >= EARLIER_RATIO * last
    )


def result_text(state: ThreadState) -> str | None:
    return "\n\n".join(part for part in (state.report, state.last_message) if part) or None


def settle(state: ThreadState, ended: TurnEnded, caps: Caps) -> Step:
    task = replace(
        with_usage(state.task, ended.usage, caps),
        status=ended.outcome,
        result=result_text(state),
        earlier_report=earlier_report(state),
        pending=(),
    )
    return finish(state, task, caps)


def check(state: ThreadState, ended: TurnEnded, caps: Caps) -> Step:
    """Hold a schema task's completed turn until the shell has checked its last message."""
    task = replace(with_usage(state.task, ended.usage, caps), status="running", pending=())
    after = replace(state, phase="checking", task=task, turn_id=None)
    return after, (*recorded(state.task, task), Check(text=state.last_message))


def checked_output(state: ThreadState, checked: OutputChecked, caps: Caps) -> Step:
    if checked.correction is None:
        task = replace(
            state.task,
            status="completed",
            result=result_text(state),
            result_json=checked.value,
            earlier_report=earlier_report(state),
        )
        return finish(state, task, caps)
    if state.corrections >= CORRECTION_CAP:
        return fail(state, "output_invalid", None, caps)
    after = replace(state, phase="running", corrections=state.corrections + 1)
    return after, (Prompt(text=checked.correction),)


def ask(state: ThreadState, request: Request, caps: Caps) -> Step:
    pending = state.task.pending
    if any(known.request_id == request.request_id for known in pending):
        return state, ()
    if len(pending) >= PENDING_CAP:
        return fail(state, "protocol", None, caps)
    task = replace(state.task, status="waiting", pending=(*pending, request))
    return announce(replace(state, task=task), caps, push=isinstance(request, Question))


def end(
    state: ThreadState,
    task: Task,
    caps: Caps,
    *,
    push: bool,
    call: CallId | None = None,
    refusal: Refusal | None = None,
) -> Step:
    """Settle as task unless settled, counting dropped queued sends, answer call, close last."""
    closing: tuple[Effect, ...] = () if state.phase == "closed" else (Close(),)
    ended = replace(
        state,
        phase="ended",
        turn_id=None,
        queue=(),
        last_message=None,
        report=None,
        longest_earlier=0,
        continuing=False,
    )
    if state.task.status in TERMINAL:
        after, effects = ended, ()
    else:
        dropped = task.dropped_sends + len(state.queue)
        after, effects = announce(
            replace(ended, task=replace(task, dropped_sends=dropped)), caps, push=push
        )
    cancelled = tuple(
        effect
        for entry in state.queue
        if (queued_task := entry.task) is not None
        for effect in (
            Record(task=replace(queued_task, status="cancelled")),
            Notify(
                calls=tuple(
                    call for task_id, call, _ in state.waiters if task_id == queued_task.id
                ),
                task=replace(queued_task, status="cancelled"),
            ),
        )
    )
    after = replace(after, waiters=())
    return after, (
        *effects,
        *cancelled,
        *answer(call, after.task if refusal is None else refusal),
        *closing,
    )


def fail(
    state: ThreadState,
    kind: Failure,
    reset_at: float | None,
    caps: Caps,
    *,
    call: CallId | None = None,
    detail: str = "",
) -> Step:
    """Settle the task as failed and end the thread; queued sends are dropped and counted."""
    task = replace(
        state.task,
        status="failed",
        failure=kind,
        reset_at=reset_at if kind == "usage_limit" else None,
        pending=(),
        result=state.task.result if state.task.result is not None else detail or None,
    )
    return end(state, task, caps, push=True, call=call)


def unresumable(state: ThreadState, send: SendCmd, caps: Caps) -> Step | None:
    """Refuse a follow-up that needs a new session the worker cannot resume, before it starts."""
    if caps.resumable or (state.phase != "closed" and not caps.reopens_per_task):
        return None
    fields = {"thread_id": state.task.thread_id, "task_id": state.task.id}
    return state, answer(send.call, Refusal(kind="unresumable", fields=fields))


def stop(
    state: ThreadState,
    status: Literal["cancelled", "interrupted"],
    call: CallId | None,
    caps: Caps,
) -> Step:
    """Interrupt a running turn and end the thread; a caller's own cancel counts as read."""
    interrupt: tuple[Effect, ...] = (Interrupt(),) if state.phase == "running" else ()
    delivery = state.task.delivery if call is None else "read"
    task = replace(state.task, status=status, pending=(), delivery=delivery)
    after, effects = end(state, task, caps, push=False, call=call)
    return after, (*interrupt, *effects)


def missing_task_id(state: ThreadState, send: SendCmd, caps: Caps) -> Step:
    """A send that may start a task but names no id breaks the shell's contract."""
    task = replace(state.task, status="failed", failure="protocol", reset_at=None, pending=())
    refusal = Refusal(kind="thread_ended", fields={"thread_id": state.task.thread_id})
    return end(state, task, caps, push=True, call=send.call, refusal=refusal)


def start(state: ThreadState, send: SendCmd, caps: Caps) -> Step:
    task = follow_up(state.task, send)
    if task is None:
        return missing_task_id(state, send, caps)
    refused = unresumable(state, send, caps) if task.id != state.task.id else None
    if refused is not None:
        return refused
    task = replace(task, status="running")
    after = replace(
        state,
        phase="running",
        task=task,
        turn_id=None,
        idle_since=None,
        last_message=None,
        report=None,
        longest_earlier=0,
        continuing=False,
        corrections=0,
    )
    sent = Sent(delivery="started", task_id=task.id)
    return after, (Record(task=task), *answer(send.call, sent), Prompt(text=send.text))


def reopen(state: ThreadState, send: SendCmd, caps: Caps) -> Step:
    task = follow_up(state.task, send)
    if task is None:
        return missing_task_id(state, send, caps)
    refused = unresumable(state, send, caps)
    if refused is not None:
        return refused
    after = replace(
        state,
        phase="opening",
        task=task,
        queue=(Queued(task=None, text=send.text), *state.queue),
        idle_since=None,
        last_message=None,
        report=None,
        longest_earlier=0,
        continuing=False,
        corrections=0,
    )
    sent = Sent(delivery="started", task_id=task.id)
    return after, (*recorded(state.task, task), *answer(send.call, sent), Open())


def enqueue(state: ThreadState, send: SendCmd, caps: Caps, *, first: bool = False) -> Step:
    if send.new_task_id is None:
        return missing_task_id(state, send, caps)
    refused = unresumable(state, send, caps)
    if refused is not None:
        return refused
    if len(state.queue) >= QUEUE_CAP:
        return state, answer(
            send.call,
            Refusal(
                kind="queue_full",
                fields={"thread_id": state.task.thread_id, "task_id": state.task.id},
            ),
        )
    task = replace(
        new_task(
            task_id=send.new_task_id,
            thread_id=state.task.thread_id,
            title=state.task.title,
            role=state.task.role,
            created=send.now,
        ),
        supervisor=state.task.supervisor,
    )
    entry = Queued(task=task, text=send.text)
    queue = (entry, *state.queue) if first else (*state.queue, entry)
    after = replace(state, queue=queue)
    sent = Sent(delivery="queued", task_id=task.id)
    return after, (Record(task=task), *answer(send.call, sent))


def steer(state: ThreadState, send: SendCmd, caps: Caps) -> Step:
    """Join the running turn, unless it waits on a question the message would never reach."""
    question = next((known for known in state.task.pending if isinstance(known, Question)), None)
    if question is not None:
        fields = {
            "thread_id": state.task.thread_id,
            "task_id": state.task.id,
            "request_id": question.request_id,
        }
        return state, answer(send.call, Refusal(kind="send_blocked", fields=fields))
    if send.new_task_id is None:
        return missing_task_id(state, send, caps)
    sent = Sent(delivery="steered", task_id=state.task.id)
    return state, (Steer(send=send), *answer(send.call, sent))


def resteer(state: ThreadState, send: SendCmd, caps: Caps) -> Step:
    """A steer the turn no longer takes becomes the next queued send, as T3 re-dispatches it."""
    if state.phase in ("idle", "closed"):
        return step(state, replace(send, mode="queue"), caps)
    return enqueue(state, send, caps, first=True)


def restart(state: ThreadState, send: SendCmd) -> Step:
    """Interrupt the running turn and start a new one; its stale end is dropped by turn id."""
    task = replace(state.task, status="running", pending=())
    after = replace(
        state,
        task=task,
        turn_id=None,
        last_message=None,
        report=None,
        longest_earlier=0,
        continuing=False,
    )
    sent = Sent(delivery="restarted", task_id=task.id)
    return after, (
        Interrupt(),
        *recorded(state.task, task),
        *answer(send.call, sent),
        Prompt(text=send.text),
    )


def reply(state: ThreadState, command: ReplyCmd) -> Step:
    task = state.task
    request_id = command.reply.request_id
    request = next((known for known in task.pending if known.request_id == request_id), None)
    fields = {"task_id": task.id, "request_id": request_id}
    match request, command.reply:
        case (Question(), Answer()) | (Approval(), Decision()):
            pending = tuple(known for known in task.pending if known != request)
            task = replace(task, status="waiting" if pending else "running", pending=pending)
            effects = (Record(task=task), *answer(command.call, task))
            return replace(state, task=task), (*effects, Respond(reply=command.reply))
        case Approval(), Answer():
            return state, answer(command.call, Refusal(kind="cannot_approve", fields=fields))
        case (None, Answer() | Decision()) | (Question(), Decision()):
            return state, answer(command.call, Refusal(kind="request_unknown", fields=fields))
        case _:
            assert_never((request, command.reply))


def cancel_queued(state: ThreadState, command: CancelCmd) -> Step:
    found = next(
        (
            entry.task
            for entry in state.queue
            if entry.task is not None and entry.task.id == command.task_id
        ),
        None,
    )
    if found is None:
        return state, answer(
            command.call, Refusal(kind="task_settled", fields={"task_id": command.task_id or ""})
        )
    task = replace(found, status="cancelled", delivery="read")
    calls = tuple(call for task_id, call, _ in state.waiters if task_id == task.id)
    after = replace(
        state,
        queue=tuple(entry for entry in state.queue if entry.task != found),
        waiters=tuple(entry for entry in state.waiters if entry[0] != task.id),
    )
    notices = (Notify(calls=calls, task=task),) if calls else ()
    return after, (Record(task=task), *notices, *answer(command.call, task))


def attach(state: ThreadState, wait: WaitCmd) -> Step:
    """Hold a waiter until its task settles or asks; answer at once if it already has."""
    task = state.task if wait.task_id == state.task.id else wait.known
    if any(entry.task is not None and entry.task.id == wait.task_id for entry in state.queue):
        return replace(state, waiters=(*state.waiters, (wait.task_id, wait.call, wait.caller))), ()
    if task is None:
        refusal = Refusal(kind="task_settled", fields={"task_id": wait.task_id})
        return state, answer(wait.call, refusal)
    if (
        task.status in ("starting", "running")
        and (task.stall_at is None or not unseen(task, wait.caller))
    ) or (task.status == "waiting" and not unseen(task, wait.caller)):
        return replace(state, waiters=(*state.waiters, (wait.task_id, wait.call, wait.caller))), ()
    if task.status in TERMINAL and task.delivery == "pending":
        task = replace(task, delivery="read")
        return (replace(state, task=task) if task.id == state.task.id else state), (
            Record(task=task),
            Notify(calls=(wait.call,), task=task),
        )
    marked = seen(task, wait.caller)
    result = replace(marked, result=None, result_json=None) if task.delivery == "read" else marked
    after = replace(state, task=marked) if task.id == state.task.id else state
    return after, (*recorded(task, marked), Notify(calls=(wait.call,), task=result))


def undelivered(state: ThreadState, delivery: Push | Notify, caps: Caps) -> Step:
    """A failed push leaves the result pending; a failed notify falls back to a push."""
    if delivery.task.id != state.task.id:
        task = replace(delivery.task, delivery="pending")
        if isinstance(delivery, Notify) and caps.can_push:
            task = replace(task, delivery="pushed")
            return state, (Record(task=task), Push(task=task))
        return state, recorded(delivery.task, task)
    task = state.task
    if task.status in TERMINAL:
        task = replace(task, delivery="pending")
    match delivery:
        case Push():
            return replace(state, task=task), recorded(state.task, task)
        case Notify():
            return announce(replace(state, task=task), caps, push=wakes(task))
        case _:
            assert_never(delivery)


def effect_failed(state: ThreadState, failed: EffectFailed, caps: Caps) -> Step:
    match failed.effect:
        case Push() | Notify() as delivery:
            return undelivered(state, delivery, caps)
        case Steer(send=send) if state.phase == "ended":
            refusal = Refusal(kind="thread_ended", fields={"thread_id": state.task.thread_id})
            return state, answer(send.call, refusal)
        case AddNote(call=call):
            return state, answer(call, Refusal(kind="note_unrecorded", fields={}))
        case _ if state.phase == "ended":
            return state, ()
        case Steer(send=send) if failed.kind == "steer_rejected":
            return resteer(state, send, caps)
        case Steer(send=send):
            requeued = replace(state, queue=(Queued(task=None, text=send.text), *state.queue))
            return fail(requeued, failed.kind, None, caps, call=send.call)
        case Interrupt() | AnswerCaller() | Close():
            return state, ()
        case Open() | Prompt() | Respond() | Check() | Record() | Reown():
            return fail(state, failed.kind, None, caps, detail=failed.detail)
        case _:
            assert_never(failed.effect)
