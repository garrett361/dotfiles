import random
from dataclasses import replace
from itertools import product
from typing import Literal, get_args

import pytest

from delegate.machine import (
    BEST_EFFORT,
    CORRECTION_CAP,
    PENDING_CAP,
    QUEUE_CAP,
    AddNote,
    AnswerCaller,
    CancelCmd,
    Caps,
    Check,
    Close,
    Effect,
    EffectFailed,
    IdleTick,
    Input,
    Interrupt,
    NoteCmd,
    Notify,
    Open,
    OutputChecked,
    OwnerGone,
    Prompt,
    Push,
    Queued,
    Record,
    ReplyCmd,
    Respond,
    SendCmd,
    Sent,
    SessionOpened,
    Steer,
    ThreadState,
    WaitCmd,
    initial_state,
    lost,
    new_task,
    step,
)
from delegate.model import TERMINAL, Delivery, Status, Task
from delegate.types import (
    Answer,
    Approval,
    CallId,
    Decision,
    ErrorKind,
    FailureKind,
    HarnessError,
    HarnessFailed,
    Message,
    ProcRef,
    Question,
    Refusal,
    RequestId,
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
from delegate.usage import Price

TASK_ID = TaskId("a41c")
NEXT_ID = TaskId("c9d0")
THREAD_ID = ThreadId("b7e2")
CALL = CallId("c1")
OTHER_CALL = CallId("c2")
Q1 = Question(request_id=RequestId("q1"), turn_id="t1", text="which branch?", choices=())
Q2 = Question(request_id=RequestId("q2"), turn_id="t1", text="which file?", choices=())
A1 = Approval(request_id=RequestId("p1"), turn_id="t1", action="shell", detail="make clean")
CAPS = Caps(can_steer=True, can_push=True, has_schema=False, idle_close_s=100, prices={})
NO_STEER = replace(CAPS, can_steer=False)
SCHEMA = replace(CAPS, has_schema=True)

SUPERVISOR = ProcRef(pid=61200, start_key="k", host="h", started=1.0)
STARTING = replace(
    new_task(task_id=TASK_ID, thread_id=THREAD_ID, title="t", role="review", created=1.0),
    supervisor=SUPERVISOR,
)
RUNNING = replace(STARTING, status="running")
ASKED = replace(RUNNING, status="waiting", pending=(Q1,))
COMPLETED = replace(STARTING, status="completed", result="done")
FOLLOW_UP = replace(
    new_task(task_id=NEXT_ID, thread_id=THREAD_ID, title="t", role="review", created=2.0),
    supervisor=SUPERVISOR,
)

CLOSED = initial_state(STARTING)
CLOSED_SETTLED = initial_state(COMPLETED)
OPENING = ThreadState(phase="opening", task=STARTING, queue=(Queued(task=None, text="brief"),))
TURN = ThreadState(phase="running", task=RUNNING, turn_id="t1", last_message="draft")
UNSTARTED = ThreadState(phase="running", task=RUNNING)
WAITING = replace(TURN, task=ASKED, last_message=None)
APPROVING = replace(WAITING, task=replace(ASKED, pending=(A1,)))
CHECKING = ThreadState(phase="checking", task=RUNNING, last_message="draft")
IDLE = ThreadState(phase="idle", task=COMPLETED)
ENDED = ThreadState(phase="ended", task=replace(STARTING, status="cancelled"))
STATES = {
    "closed": CLOSED,
    "closed_settled": CLOSED_SETTLED,
    "opening": OPENING,
    "running": TURN,
    "unstarted": UNSTARTED,
    "waiting": WAITING,
    "approving": APPROVING,
    "checking": CHECKING,
    "idle": IDLE,
    "ended": ENDED,
}

Outcome = Literal["completed", "failed", "interrupted"]


def send(mode: SendMode, *, call: CallId | None = CALL) -> SendCmd:
    return SendCmd(call=call, text="more", mode=mode, new_task_id=NEXT_ID, now=2.0)


def ended(
    turn_id: str = "t1", outcome: Outcome = "completed", usage: Usage | None = None
) -> TurnEnded:
    return TurnEnded(turn_id=turn_id, outcome=outcome, usage=usage)


def sent(delivery: SendDelivery, task_id: TaskId = TASK_ID) -> AnswerCaller:
    return AnswerCaller(call=CALL, answer=Sent(delivery=delivery, task_id=task_id))


def refused(kind: ErrorKind, **fields: str) -> AnswerCaller:
    return AnswerCaller(call=CALL, answer=Refusal(kind=kind, fields=fields))


def reply(answer: Answer | Decision) -> ReplyCmd:
    return ReplyCmd(call=CALL, reply=answer)


def wait(task_id: TaskId = TASK_ID) -> WaitCmd:
    return WaitCmd(call=CALL, task_id=task_id)


def run(state: ThreadState, *items: Input, caps: Caps = CAPS) -> tuple[ThreadState, list[Effect]]:
    effects: list[Effect] = []
    for item in items:
        state, out = step(state, item, caps)
        effects.extend(out)
    return state, effects


def holding(state: ThreadState) -> ThreadState:
    return replace(state, queue=(*state.queue, Queued(task=FOLLOW_UP, text="more")))


def restarted(state: ThreadState) -> ThreadState:
    return replace(state, task=RUNNING, turn_id=None, last_message=None)


def steered(mode: SendMode) -> tuple[Effect, ...]:
    return (Steer(send=send(mode)), sent("steered"))


def settled(status: Status, result: str = "draft", delivery: Delivery = "pending") -> Task:
    return replace(RUNNING, status=status, result=result, delivery=delivery)


def failed(kind: FailureKind, *, reset_at: float | None = None, dropped: int = 0) -> Task:
    return replace(
        RUNNING,
        status="failed",
        failure=kind,
        reset_at=reset_at,
        delivery="pushed",
        dropped_sends=dropped,
    )


QUEUED = (Record(task=FOLLOW_UP), sent("queued", NEXT_ID))
RESTARTED = (Interrupt(), sent("restarted"), Prompt(text="more"))
NO_TURN = refused("no_running_turn", task_id=TASK_ID)
BLOCKED = refused("send_blocked", thread_id=THREAD_ID, task_id=TASK_ID, request_id="q1")
THREAD_ENDED = refused("thread_ended", thread_id=THREAD_ID)
NEW_TASK = replace(FOLLOW_UP, status="running")

SEND_TABLE = [
    pytest.param(TURN, "auto", CAPS, TURN, steered("auto"), id="auto_steers"),
    pytest.param(TURN, "steer", CAPS, TURN, steered("steer"), id="steer_steers"),
    pytest.param(TURN, "auto", NO_STEER, holding(TURN), QUEUED, id="auto_queues_without_steering"),
    pytest.param(TURN, "queue", CAPS, holding(TURN), QUEUED, id="queue_queues"),
    pytest.param(TURN, "steer", NO_STEER, restarted(TURN), RESTARTED, id="steer_restarts_instead"),
    pytest.param(TURN, "restart", CAPS, restarted(TURN), RESTARTED, id="restart_restarts"),
    pytest.param(WAITING, "auto", CAPS, WAITING, (BLOCKED,), id="question_blocks_auto"),
    pytest.param(WAITING, "steer", CAPS, WAITING, (BLOCKED,), id="question_blocks_steer"),
    pytest.param(WAITING, "queue", CAPS, holding(WAITING), QUEUED, id="question_lets_queue"),
    pytest.param(
        WAITING, "auto", NO_STEER, holding(WAITING), QUEUED, id="question_lets_auto_queue"
    ),
    pytest.param(
        WAITING,
        "restart",
        CAPS,
        restarted(WAITING),
        (Interrupt(), Record(task=RUNNING), sent("restarted"), Prompt(text="more")),
        id="question_lets_restart",
    ),
    pytest.param(APPROVING, "steer", CAPS, APPROVING, steered("steer"), id="approval_lets_steer"),
]


@pytest.mark.parametrize(("state", "mode", "caps", "after", "effects"), SEND_TABLE)
def test_send_to_a_running_turn(
    state: ThreadState, mode: SendMode, caps: Caps, after: ThreadState, effects: tuple[Effect, ...]
) -> None:
    assert step(state, send(mode), caps) == (after, effects)


@pytest.mark.parametrize("mode", ["steer", "restart"])
@pytest.mark.parametrize("name", ["opening", "unstarted", "checking", "idle", "closed_settled"])
def test_explicit_steer_or_restart_without_a_running_turn_is_refused(
    name: str, mode: SendMode
) -> None:
    assert step(STATES[name], send(mode), CAPS) == (STATES[name], (NO_TURN,))


@pytest.mark.parametrize("mode", ["auto", "queue"])
@pytest.mark.parametrize("name", ["opening", "unstarted", "checking"])
def test_auto_and_queue_before_a_turn_runs_are_queued(name: str, mode: SendMode) -> None:
    assert step(STATES[name], send(mode), CAPS) == (holding(STATES[name]), QUEUED)


@pytest.mark.parametrize("mode", ["auto", "queue"])
def test_a_send_to_an_idle_thread_starts_a_new_task(mode: SendMode) -> None:
    after = ThreadState(phase="running", task=NEW_TASK)
    effects = (Record(task=NEW_TASK), sent("started", NEXT_ID), Prompt(text="more"))
    assert step(IDLE, send(mode), CAPS) == (after, effects)


def test_a_send_to_a_closed_settled_thread_reopens_it_with_a_new_task() -> None:
    after = ThreadState(phase="opening", task=FOLLOW_UP, queue=(Queued(task=None, text="more"),))
    effects = (Record(task=FOLLOW_UP), sent("started", NEXT_ID), Open())
    assert step(CLOSED_SETTLED, send("auto"), CAPS) == (after, effects)


@pytest.mark.parametrize("name", ["idle", "closed_settled"])
def test_a_send_needing_a_new_task_without_an_id_fails_the_thread(name: str) -> None:
    state = STATES[name]
    item = SendCmd(call=CALL, text="more", mode="auto", now=2.0)
    closing = () if state.phase == "closed" else (Close(),)
    assert step(state, item, CAPS) == (replace(state, phase="ended"), (THREAD_ENDED, *closing))


def test_the_brief_opens_a_new_thread_and_is_prompted_once_open() -> None:
    state, effects = run(CLOSED, send("queue", call=None))
    assert (state, effects) == (replace(OPENING, queue=(Queued(task=None, text="more"),)), [Open()])
    state, effects = run(state, SessionOpened())
    assert (state, effects) == (UNSTARTED, [Record(task=RUNNING), Prompt(text="more")])


def test_session_opened_prompts_the_first_queued_send_and_keeps_the_rest() -> None:
    after = replace(UNSTARTED, queue=(Queued(task=FOLLOW_UP, text="more"),))
    effects = (Record(task=RUNNING), Prompt(text="brief"))
    assert step(holding(OPENING), SessionOpened(), CAPS) == (after, effects)


def test_a_full_queue_refuses_without_merging_tasks() -> None:
    queue = tuple(Queued(task=None, text=f"m{index}") for index in range(QUEUE_CAP))
    before = replace(TURN, queue=queue)
    state, effects = step(before, send("queue"), CAPS)
    assert state == before
    assert isinstance(effects[0], AnswerCaller)
    assert isinstance(effects[0].answer, Refusal)
    assert effects[0].answer.kind == "queue_full"


@pytest.mark.parametrize("outcome", get_args(Outcome))
def test_the_current_turn_end_settles_with_the_last_message_and_pushes(outcome: Outcome) -> None:
    task = settled(outcome, delivery="pushed")
    after = ThreadState(phase="idle", task=task)
    assert step(TURN, ended(outcome=outcome), CAPS) == (after, (Record(task=task), Push(task=task)))


def test_a_turn_end_without_push_records_and_leaves_delivery_pending() -> None:
    task = settled("completed")
    caps = replace(CAPS, can_push=False)
    assert step(TURN, ended(), caps) == (ThreadState(phase="idle", task=task), (Record(task=task),))


def test_a_turn_end_with_waiters_notifies_them_instead_of_pushing() -> None:
    task = settled("completed", delivery="read")
    effects = (
        Record(task=task),
        Notify(calls=(CALL,), task=task),
        Notify(calls=(OTHER_CALL,), task=replace(task, result=None)),
    )
    state = replace(TURN, waiters=((TASK_ID, CALL, None), (TASK_ID, OTHER_CALL, None)))
    assert step(state, ended(), CAPS) == (ThreadState(phase="idle", task=task), effects)


def test_a_turn_end_with_a_queued_send_preserves_the_first_result() -> None:
    state, _ = step(TURN, send("queue"), CAPS)
    after, effects = step(state, ended(), CAPS)
    original = settled("completed", delivery="pushed")
    assert after.task.id == NEXT_ID
    assert after.last_message is None
    assert effects == (
        Record(task=original),
        Push(task=original),
        Record(task=NEW_TASK),
        Prompt(text="more"),
    )


def test_a_turn_end_while_a_question_is_open_settles_and_drops_the_question() -> None:
    task = replace(ASKED, status="completed", result="draft", pending=(), delivery="pushed")
    state = replace(WAITING, last_message="draft")
    after = ThreadState(phase="idle", task=task)
    assert step(state, ended(), CAPS) == (after, (Record(task=task), Push(task=task)))


@pytest.mark.parametrize(
    ("name", "turn_id"),
    [("running", "t0"), ("unstarted", "t1"), ("idle", "t1"), ("opening", "t1"), ("checking", "t1")],
)
def test_a_stale_turn_end_without_usage_is_dropped(name: str, turn_id: str) -> None:
    assert step(STATES[name], ended(turn_id), CAPS) == (STATES[name], ())


USAGE = Usage(
    harness="fake",
    model="m",
    billing="api",
    status="complete",
    input_tokens=1000,
    cache_read_tokens=0,
    cache_write_tokens=0,
    output_tokens=500,
    reasoning_tokens=None,
    reported_cost_usd=None,
)
PRICED = replace(CAPS, prices={"m": Price(input=1.0, output=2.0)})


def test_turn_end_usage_is_priced_and_summed_on_the_task() -> None:
    state, _ = run(TURN, ended(usage=USAGE), caps=PRICED)
    usage = state.task.usage
    assert (usage.turns, usage.input_tokens, usage.output_tokens) == (1, 1000, 500)
    assert usage.cost_usd == pytest.approx(0.002)


def test_a_stale_turn_end_still_counts_its_usage() -> None:
    state, effects = run(IDLE, ended("t0", usage=USAGE), caps=PRICED)
    assert (state.phase, state.task.status, state.task.usage.turns) == ("idle", "completed", 1)
    assert effects == [Record(task=state.task)]


def test_a_stale_end_after_a_restart_does_not_settle_the_task() -> None:
    state, effects = run(TURN, send("restart"), ended("t1", "interrupted"))
    assert (state, effects) == (restarted(TURN), list(RESTARTED))
    state, effects = run(
        state,
        TurnStarted(turn_id="t2"),
        Message(turn_id="t1", text="late"),
        Message(turn_id="t2", text="redone"),
        ended("t2"),
    )
    task = settled("completed", "redone", delivery="pushed")
    assert (state, effects) == (
        ThreadState(phase="idle", task=task),
        [Record(task=task), Push(task=task)],
    )


def test_a_stale_end_arriving_after_the_restarted_turn_started_is_dropped() -> None:
    state, _ = run(TURN, send("restart"), TurnStarted(turn_id="t2"))
    assert state.turn_id == "t2"
    assert step(state, ended("t1", "interrupted"), CAPS) == (state, ())


@pytest.mark.parametrize(
    "item",
    [
        TurnStarted(turn_id="t9"),
        Message(turn_id="t1", text="x"),
        ToolCall(turn_id="t1", name="Read", summary="x"),
        Q1,
        A1,
    ],
    ids=lambda item: type(item).__name__,
)
@pytest.mark.parametrize("name", ["idle", "opening", "closed", "checking"])
def test_turn_output_outside_a_running_turn_is_ignored(name: str, item: Input) -> None:
    assert step(STATES[name], item, CAPS) == (STATES[name], ())


@pytest.mark.parametrize(
    "item",
    [
        Message(turn_id="t0", text="x"),
        Question(request_id=RequestId("q7"), turn_id="t0", text="?", choices=()),
        Approval(request_id=RequestId("p7"), turn_id="t0", action="shell", detail="x"),
    ],
    ids=lambda item: type(item).__name__,
)
@pytest.mark.parametrize("name", ["running", "unstarted"])
def test_output_from_a_turn_that_is_not_current_is_dropped(name: str, item: Input) -> None:
    assert step(STATES[name], item, CAPS) == (STATES[name], ())


def test_a_question_waits_the_task_and_pushes_it() -> None:
    after = replace(TURN, task=ASKED)
    assert step(TURN, Q1, CAPS) == (after, (Record(task=ASKED), Push(task=ASKED)))


def test_an_approval_waits_the_task_without_a_push() -> None:
    task = replace(ASKED, pending=(A1,))
    assert step(TURN, A1, CAPS) == (replace(TURN, task=task), (Record(task=task),))


@pytest.mark.parametrize("open_request", [Q1, A1], ids=["question", "approval"])
def test_a_request_goes_to_attached_waiters_and_releases_them(
    open_request: Question | Approval,
) -> None:
    task = replace(ASKED, pending=(open_request,))
    effects = (Record(task=task), Notify(calls=(CALL,), task=task))
    assert step(replace(TURN, waiters=((TASK_ID, CALL, None),)), open_request, CAPS) == (
        replace(TURN, task=task),
        effects,
    )


def test_several_requests_stay_open_together_and_a_repeat_is_ignored() -> None:
    state, _ = run(WAITING, Q2, A1, Q1)
    assert (state.phase, state.task.status, state.task.pending) == (
        "running",
        "waiting",
        (Q1, Q2, A1),
    )


def test_a_request_past_the_cap_fails_the_task_as_a_protocol_error() -> None:
    pending = tuple(
        Question(request_id=RequestId(f"q{index}"), turn_id="t1", text="?", choices=())
        for index in range(PENDING_CAP)
    )
    state = replace(WAITING, task=replace(ASKED, pending=pending))
    task = failed("protocol")
    after = ThreadState(phase="ended", task=task)
    assert step(state, A1, CAPS) == (after, (Record(task=task), Push(task=task), Close()))


ANSWER_Q1 = Answer(request_id=RequestId("q1"), text="main")
ALLOW_P1 = Decision(request_id=RequestId("p1"), verdict="allow_once")


@pytest.mark.parametrize(
    ("state", "answer"), [(WAITING, ANSWER_Q1), (APPROVING, ALLOW_P1)], ids=["answer", "decision"]
)
def test_resolving_the_last_request_resumes_the_turn(
    state: ThreadState, answer: Answer | Decision
) -> None:
    effects = (Record(task=RUNNING), AnswerCaller(call=CALL, answer=RUNNING), Respond(reply=answer))
    assert step(state, reply(answer), CAPS) == (replace(state, task=RUNNING), effects)


def test_answering_one_of_several_requests_keeps_the_task_waiting() -> None:
    state = replace(WAITING, task=replace(ASKED, pending=(Q1, Q2)))
    task = replace(ASKED, pending=(Q2,))
    effects = (Record(task=task), AnswerCaller(call=CALL, answer=task), Respond(reply=ANSWER_Q1))
    assert step(state, reply(ANSWER_Q1), CAPS) == (replace(state, task=task), effects)


@pytest.mark.parametrize(
    ("state", "answer", "kind", "request_id"),
    [
        (APPROVING, Answer(request_id=RequestId("p1"), text="yes"), "cannot_approve", "p1"),
        (
            WAITING,
            Decision(request_id=RequestId("q1"), verdict="allow_once"),
            "request_unknown",
            "q1",
        ),
        (WAITING, Answer(request_id=RequestId("q9"), text="x"), "request_unknown", "q9"),
        (TURN, ANSWER_Q1, "request_unknown", "q1"),
        (IDLE, ANSWER_Q1, "request_unknown", "q1"),
    ],
    ids=["answer_to_approval", "decision_to_question", "unknown_id", "nothing_open", "idle"],
)
def test_a_reply_that_fits_no_open_request_is_refused(
    state: ThreadState, answer: Answer | Decision, kind: ErrorKind, request_id: str
) -> None:
    assert step(state, reply(answer), CAPS) == (
        state,
        (refused(kind, task_id=TASK_ID, request_id=request_id),),
    )


def test_a_blocked_steer_names_one_valid_request() -> None:
    state = replace(WAITING, task=replace(ASKED, pending=(A1, Q2, Q1)))
    blocked = refused("send_blocked", thread_id=THREAD_ID, task_id=TASK_ID, request_id="q2")
    assert step(state, send("steer"), CAPS) == (state, (blocked,))


@pytest.mark.parametrize("name", ["running", "unstarted", "opening", "closed", "checking"])
def test_a_waiter_attaches_to_an_unsettled_task(name: str) -> None:
    assert step(STATES[name], wait(), CAPS) == (
        replace(STATES[name], waiters=((TASK_ID, CALL, None),)),
        (),
    )


@pytest.mark.parametrize("name", ["idle", "ended"])
def test_a_waiter_after_settle_is_answered_at_once_and_marks_the_result_read(name: str) -> None:
    state = STATES[name]
    task = replace(state.task, delivery="read")
    effects = (Record(task=task), Notify(calls=(CALL,), task=task))
    assert step(state, wait(), CAPS) == (replace(state, task=task), effects)


@pytest.mark.parametrize("name", ["waiting", "approving"])
def test_a_waiter_on_a_waiting_task_is_answered_at_once(name: str) -> None:
    state = STATES[name]
    assert step(state, wait(), CAPS) == (state, (Notify(calls=(CALL,), task=state.task),))


def test_a_waiter_on_a_read_result_is_answered_without_a_record() -> None:
    state = replace(IDLE, task=replace(COMPLETED, delivery="read"))
    assert step(state, wait(), CAPS) == (
        state,
        (Notify(calls=(CALL,), task=replace(state.task, result=None)),),
    )


@pytest.mark.parametrize("name", ["running", "idle", "ended"])
def test_a_waiter_for_another_task_is_refused(name: str) -> None:
    refusal = refused("task_settled", task_id=NEXT_ID)
    assert step(STATES[name], wait(NEXT_ID), CAPS) == (STATES[name], (refusal,))


def test_a_waiter_attached_before_settle_is_answered_at_settle() -> None:
    state, effects = run(TURN, wait(), ended())
    task = settled("completed", delivery="read")
    assert (state, effects) == (
        ThreadState(phase="idle", task=task),
        [Record(task=task), Notify(calls=(CALL,), task=task)],
    )


@pytest.mark.parametrize("item", [send("auto"), CancelCmd(call=CALL), reply(ANSWER_Q1)])
def test_a_call_after_the_thread_ended_is_answered(item: Input) -> None:
    assert step(ENDED, item, CAPS) == (ENDED, (THREAD_ENDED,))


CANCELLED = replace(RUNNING, status="cancelled", delivery="read")


@pytest.mark.parametrize("name", ["running", "unstarted", "waiting"])
def test_cancel_interrupts_a_running_turn(name: str) -> None:
    effects = (
        Interrupt(),
        Record(task=CANCELLED),
        AnswerCaller(call=CALL, answer=CANCELLED),
        Close(),
    )
    assert step(STATES[name], CancelCmd(call=CALL), CAPS) == (
        ThreadState(phase="ended", task=CANCELLED),
        effects,
    )


@pytest.mark.parametrize(
    ("name", "task", "effects"),
    [
        (
            "opening",
            replace(STARTING, status="cancelled", delivery="read", dropped_sends=1),
            (Close(),),
        ),
        ("checking", CANCELLED, (Close(),)),
        ("closed", replace(STARTING, status="cancelled", delivery="read"), ()),
    ],
)
def test_cancel_without_a_running_turn_closes_and_settles(
    name: str, task: Task, effects: tuple[Effect, ...]
) -> None:
    after = ThreadState(phase="ended", task=task)
    expected = (Record(task=task), AnswerCaller(call=CALL, answer=task), *effects)
    assert step(STATES[name], CancelCmd(call=CALL), CAPS) == (after, expected)


@pytest.mark.parametrize(("name", "effects"), [("idle", (Close(),)), ("closed_settled", ())])
def test_cancel_of_a_settled_task_ends_the_thread_and_keeps_the_task(
    name: str, effects: tuple[Effect, ...]
) -> None:
    state = STATES[name]
    after = replace(state, phase="ended")
    assert step(state, CancelCmd(call=CALL), CAPS) == (
        after,
        (AnswerCaller(call=CALL, answer=COMPLETED), *effects),
    )


def test_cancel_notifies_attached_waiters_and_never_pushes() -> None:
    state, effects = run(
        replace(TURN, waiters=((TASK_ID, OTHER_CALL, None),)), CancelCmd(call=CALL)
    )
    assert (state.task, state.waiters) == (CANCELLED, ())
    assert effects == [
        Interrupt(),
        Record(task=CANCELLED),
        Notify(calls=(OTHER_CALL,), task=CANCELLED),
        AnswerCaller(call=CALL, answer=CANCELLED),
        Close(),
    ]


INTERRUPTED = replace(RUNNING, status="interrupted")


@pytest.mark.parametrize(
    ("name", "after", "effects"),
    [
        *(
            (
                name,
                ThreadState(phase="ended", task=INTERRUPTED),
                (Interrupt(), Record(task=INTERRUPTED), Close()),
            )
            for name in ("running", "unstarted", "waiting")
        ),
        ("idle", replace(IDLE, phase="ended"), (Close(),)),
        (
            "closed",
            ThreadState(phase="ended", task=replace(STARTING, status="interrupted")),
            (Record(task=replace(STARTING, status="interrupted")),),
        ),
    ],
)
def test_owner_gone(name: str, after: ThreadState, effects: tuple[Effect, ...]) -> None:
    assert step(STATES[name], OwnerGone(), CAPS) == (after, effects)


IDLE_SINCE = replace(IDLE, idle_since=5.0)
CLOSED_SINCE = replace(CLOSED_SETTLED, idle_since=5.0)


@pytest.mark.parametrize(
    ("state", "now", "caps", "after", "effects"),
    [
        pytest.param(IDLE, 5.0, CAPS, IDLE_SINCE, (), id="first_tick_starts_the_clock"),
        pytest.param(IDLE_SINCE, 104.0, CAPS, IDLE_SINCE, (), id="before_the_timeout"),
        pytest.param(
            IDLE_SINCE, 105.0, CAPS, replace(IDLE_SINCE, phase="ended"), (Close(),), id="timeout"
        ),
        pytest.param(
            IDLE_SINCE,
            500.0,
            CAPS,
            replace(IDLE_SINCE, phase="ended"),
            (Close(),),
            id="past_timeout",
        ),
        pytest.param(
            CLOSED_SINCE, 105.0, CAPS, replace(CLOSED_SINCE, phase="ended"), (), id="closed_timeout"
        ),
        pytest.param(CLOSED_SINCE, 6.0, CAPS, CLOSED_SINCE, (), id="closed_before_the_timeout"),
        pytest.param(TURN, 1e9, CAPS, TURN, (), id="running"),
        pytest.param(OPENING, 1e9, CAPS, OPENING, (), id="opening"),
        pytest.param(CHECKING, 1e9, CAPS, CHECKING, (), id="checking"),
    ],
)
def test_idle_tick(
    state: ThreadState, now: float, caps: Caps, after: ThreadState, effects: tuple[Effect, ...]
) -> None:
    assert step(state, IdleTick(now=now), caps) == (after, effects)


def test_a_send_and_the_next_settle_reset_the_idle_clock() -> None:
    state, _ = run(IDLE_SINCE, send("auto"))
    assert (state.phase, state.idle_since) == ("running", None)
    state, _ = run(state, TurnStarted(turn_id="t2"), ended("t2"))
    assert (state.phase, state.idle_since) == ("idle", None)


@pytest.mark.parametrize(
    ("state", "item", "task"),
    [
        pytest.param(
            TURN,
            EffectFailed(effect=Prompt(text="x"), kind="crashed"),
            failed("crashed"),
            id="prompt",
        ),
        pytest.param(TURN, EffectFailed(effect=Open(), kind="auth"), failed("auth"), id="open"),
        pytest.param(
            TURN,
            EffectFailed(effect=Respond(reply=ANSWER_Q1), kind="protocol"),
            failed("protocol"),
            id="respond",
        ),
        pytest.param(
            TURN,
            EffectFailed(effect=Record(task=RUNNING), kind="crashed"),
            failed("crashed"),
            id="record",
        ),
        pytest.param(
            CHECKING,
            EffectFailed(effect=Check(text="x"), kind="crashed"),
            failed("crashed"),
            id="check",
        ),
        pytest.param(TURN, HarnessFailed(kind="crashed"), failed("crashed"), id="harness_crash"),
        pytest.param(
            WAITING,
            HarnessFailed(kind="usage_limit", reset_at=123.0),
            failed("usage_limit", reset_at=123.0),
            id="usage_limit",
        ),
        pytest.param(
            TURN,
            HarnessFailed(kind="crashed", reset_at=123.0),
            failed("crashed"),
            id="reset_only_for_limits",
        ),
        pytest.param(
            replace(TURN, queue=tuple(Queued(task=None, text=text) for text in ("a", "b", "c"))),
            HarnessFailed(kind="crashed"),
            failed("crashed", dropped=3),
            id="dropped_sends_counted",
        ),
    ],
)
def test_a_failure_settles_the_task_closes_and_pushes(
    state: ThreadState, item: Input, task: Task
) -> None:
    after = ThreadState(phase="ended", task=task)
    assert step(state, item, CAPS) == (after, (Record(task=task), Push(task=task), Close()))


def test_a_harness_failure_while_idle_ends_the_thread_and_keeps_the_result() -> None:
    assert step(IDLE, HarnessFailed(kind="crashed"), CAPS) == (
        replace(IDLE, phase="ended"),
        (Close(),),
    )


def test_a_rejected_steer_goes_ahead_of_sends_queued_after_it() -> None:
    state, effects = step(TURN, send("steer"), CAPS)
    state, _ = step(state, replace(send("queue"), text="later"), CAPS)
    after, out = step(state, EffectFailed(effect=effects[0], kind="steer_rejected"), CAPS)
    assert (after.phase, after.queue, out) == (
        "running",
        (Queued(task=FOLLOW_UP, text="more"), Queued(task=FOLLOW_UP, text="later")),
        QUEUED,
    )


def test_a_failed_interrupt_is_ignored() -> None:
    state, effects = step(TURN, send("restart"), CAPS)
    assert step(state, EffectFailed(effect=effects[0], kind="crashed"), CAPS) == (state, ())


def test_a_failed_final_push_returns_the_result_to_pending() -> None:
    state, effects = step(TURN, HarnessFailed(kind="crashed"), CAPS)
    push = next(effect for effect in effects if isinstance(effect, Push))
    after, out = step(state, EffectFailed(effect=push, kind="crashed"), CAPS)
    assert (after.phase, after.task.delivery, out) == (
        "ended",
        "pending",
        (Record(task=after.task),),
    )


def test_a_failed_notify_pushes_instead() -> None:
    state, effects = step(replace(TURN, waiters=((TASK_ID, CALL, None),)), ended(), CAPS)
    after, out = step(state, EffectFailed(effect=effects[-1], kind="crashed"), CAPS)
    task = replace(after.task, delivery="pushed")
    assert (after.task, out) == (task, (Record(task=task), Push(task=task)))


@pytest.mark.parametrize(
    ("state", "effect"),
    [
        (WAITING, Push(task=ASKED)),
        (IDLE, Push(task=replace(FOLLOW_UP, status="completed"))),
        (TURN, AnswerCaller(call=CALL, answer=RUNNING)),
        (IDLE, Close()),
    ],
    ids=["question_push", "other_task_push", "answer_caller", "close"],
)
def test_failed_effects_that_change_nothing(state: ThreadState, effect: Effect) -> None:
    assert step(state, EffectFailed(effect=effect, kind="crashed"), CAPS) == (state, ())


def test_a_schema_task_checks_its_output_before_settling() -> None:
    state, effects = step(TURN, ended(), SCHEMA)
    assert (state, effects) == (CHECKING, (Check(text="draft"),))
    state, effects = step(state, OutputChecked(value={"ok": True}), SCHEMA)
    task = replace(settled("completed", delivery="pushed"), result_json={"ok": True})
    assert (state, effects) == (
        ThreadState(phase="idle", task=task),
        (Record(task=task), Push(task=task)),
    )


def test_a_rejected_output_prompts_the_correction_until_the_cap() -> None:
    state = TURN
    for _ in range(CORRECTION_CAP):
        state, _ = run(state, ended(), caps=SCHEMA)
        state, effects = step(state, OutputChecked(correction="fix it"), SCHEMA)
        assert effects == (Prompt(text="fix it"),)
        state, _ = run(
            state, TurnStarted(turn_id="t1"), Message(turn_id="t1", text="draft"), caps=SCHEMA
        )
    state, _ = run(state, ended(), OutputChecked(correction="fix it"), caps=SCHEMA)
    assert (state.phase, state.task.status, state.task.failure) == (
        "ended",
        "failed",
        "output_invalid",
    )


def test_a_send_queued_during_the_check_runs_once_the_output_passes() -> None:
    state, _ = run(CHECKING, send("queue"), OutputChecked(value={}), caps=SCHEMA)
    assert (state.phase, state.task.status, state.queue) == ("running", "running", ())


@pytest.mark.parametrize("outcome", ["failed", "interrupted"])
def test_a_schema_turn_that_did_not_complete_settles_unchecked(outcome: Outcome) -> None:
    state, effects = step(TURN, ended(outcome=outcome), SCHEMA)
    assert (state.phase, state.task.status) == ("idle", outcome)
    assert not any(isinstance(effect, Check) for effect in effects)


@pytest.mark.parametrize("name", ["running", "idle"])
def test_an_output_verdict_outside_a_check_is_ignored(name: str) -> None:
    assert step(STATES[name], OutputChecked(value={}), SCHEMA) == (STATES[name], ())


@pytest.mark.parametrize("status", ["running", "waiting"])
def test_a_fresh_supervisor_marks_an_unfinished_task_lost(status: Status) -> None:
    task = replace(RUNNING, status=status, pending=(Q1,) if status == "waiting" else ())
    assert initial_state(task) == ThreadState(phase="closed", task=lost(task))


def test_an_effect_error_becomes_a_failure_of_its_kind() -> None:
    assert EffectFailed.from_error(Open(), HarnessError("auth")).kind == "auth"
    assert EffectFailed.from_error(Open(), RuntimeError("boom")).kind == "crashed"


EVENTS_AND_SIGNALS: list[Input] = [
    TurnStarted(turn_id="t2"),
    Message(turn_id="t1", text="x"),
    ToolCall(turn_id="t1", name="Read", summary="x"),
    Q2,
    A1,
    ended(),
    ended("t0"),
    HarnessFailed(kind="crashed", reset_at=1.0),
    HarnessFailed(kind="usage_limit", reset_at=1.0),
    OwnerGone(),
    IdleTick(now=1e9),
    SessionOpened(),
    OutputChecked(value={}),
    OutputChecked(correction="fix it"),
    EffectFailed(effect=Prompt(text="x"), kind="crashed"),
    EffectFailed(effect=Push(task=COMPLETED), kind="crashed"),
]
SAMPLE_INPUTS: list[Input] = [
    *EVENTS_AND_SIGNALS,
    *(send(mode) for mode in get_args(SendMode)),
    send("queue", call=None),
    SendCmd(call=CALL, text="more", mode="auto", now=2.0),
    reply(ANSWER_Q1),
    reply(ALLOW_P1),
    CancelCmd(call=CALL),
    wait(),
    wait(NEXT_ID),
    NoteCmd(call=CALL, text="progress", expires_at=1.0),
    EffectFailed(effect=AddNote(call=CALL, text="progress", expires_at=1.0), kind="crashed"),
    EffectFailed(effect=Steer(send=send("steer")), kind="crashed"),
    EffectFailed(effect=Steer(send=send("steer")), kind="steer_rejected"),
]


def consistent(state: ThreadState) -> bool:
    task = state.task
    if (task.failure is not None and task.status != "failed") or (
        task.reset_at is not None and task.failure != "usage_limit"
    ):
        return False
    match state.phase:
        case "opening":
            return task.status == "starting" and bool(state.queue)
        case "running":
            return task.status in ("running", "waiting")
        case "checking":
            return task.status == "running" and state.turn_id is None
        case "idle" | "ended":
            return task.status in TERMINAL and state.turn_id is None and not state.queue
        case "closed":
            return task.status in {"starting", *TERMINAL} and state.turn_id is None
        case _:
            raise AssertionError(state.phase)


@pytest.mark.parametrize("item", SAMPLE_INPUTS, ids=lambda item: type(item).__name__)
@pytest.mark.parametrize("name", list(STATES))
def test_every_phase_and_input_keeps_phase_and_status_consistent(name: str, item: Input) -> None:
    for caps in (CAPS, NO_STEER, SCHEMA, replace(CAPS, can_push=False)):
        state, _ = step(STATES[name], item, caps)
        assert consistent(state), (name, item, state)


@pytest.mark.parametrize("item", EVENTS_AND_SIGNALS, ids=lambda item: type(item).__name__)
def test_an_ended_thread_ignores_every_event_and_signal(item: Input) -> None:
    assert step(ENDED, item, CAPS) == (ENDED, ())


def test_new_task_starts_undelivered_with_no_result() -> None:
    assert (STARTING.status, STARTING.delivery, STARTING.result, STARTING.failure) == (
        "starting",
        "pending",
        None,
        None,
    )


@pytest.mark.parametrize("status", get_args(Status))
def test_lost_fails_only_an_unsettled_task(status: Status) -> None:
    task = replace(STARTING, status=status, pending=(Q1,) if status == "waiting" else ())
    marked = lost(task)
    if status in TERMINAL:
        assert marked == task
    else:
        assert (marked.status, marked.failure, marked.pending) == ("failed", "supervisor_lost", ())


def shell(
    state: ThreadState, item: Input, caps: Caps, failing: dict[type, FailureKind]
) -> tuple[ThreadState, list[Effect], list[Effect]]:
    """Step item as the supervisor must: a failed effect outside BEST_EFFORT stops its batch,
    and every failure is stepped before the next input."""
    reached: list[Effect] = []
    failed_effects: list[Effect] = []
    inputs: list[Input] = [item]
    while inputs:
        state, effects = step(state, inputs.pop(0), caps)
        failures: list[Input] = []
        for effect in effects:
            reached.append(effect)
            kind = failing.get(type(effect))
            if kind is None:
                continue
            failed_effects.append(effect)
            failures.append(EffectFailed(effect=effect, kind=kind))
            if not isinstance(effect, BEST_EFFORT):
                break
        inputs[:0] = failures
    return state, reached, failed_effects


def answers(reached: list[Effect]) -> list[object]:
    return [effect.answer for effect in reached if isinstance(effect, AnswerCaller)]


def test_a_restart_whose_interrupt_fails_still_prompts_and_answers() -> None:
    state, reached, _ = shell(TURN, send("restart"), CAPS, {Interrupt: "crashed"})
    assert Prompt(text="more") in reached
    assert answers(reached) == [Sent(delivery="restarted", task_id=TASK_ID)]
    assert (state.phase, state.task.status, state.turn_id) == ("running", "running", None)


def test_a_cancel_whose_interrupt_fails_still_records_answers_and_closes() -> None:
    _, reached, _ = shell(TURN, CancelCmd(call=CALL), CAPS, {Interrupt: "crashed"})
    assert Close() in reached and Record(task=CANCELLED) in reached
    assert answers(reached) == [CANCELLED]


def test_a_failure_whose_close_fails_still_records_and_pushes() -> None:
    state, reached, _ = shell(TURN, HarnessFailed(kind="crashed"), CAPS, {Close: "crashed"})
    assert Record(task=state.task) in reached and Push(task=state.task) in reached


def test_a_rejected_steer_is_queued_and_answered_queued() -> None:
    state, reached, _ = shell(TURN, send("steer"), CAPS, {Steer: "steer_rejected"})
    assert answers(reached) == [Sent(delivery="queued", task_id=NEXT_ID)]
    assert state.queue[0] == Queued(task=FOLLOW_UP, text="more")


@pytest.mark.parametrize(
    ("state", "item", "effect"),
    [
        (CLOSED_SETTLED, send("auto"), Open),
        (IDLE, send("auto"), Prompt),
        (WAITING, reply(ANSWER_Q1), Respond),
    ],
    ids=["open", "prompt", "respond"],
)
def test_a_failed_session_effect_still_answers_its_caller(
    state: ThreadState, item: Input, effect: type
) -> None:
    after, reached, _ = shell(state, item, CAPS, {effect: "crashed"})
    assert len(answers(reached)) == 1
    assert (after.phase, after.task.status) == ("ended", "failed")


def test_a_steer_without_a_new_task_id_fails_before_its_text_can_be_lost() -> None:
    item = SendCmd(call=CALL, text="more", mode="steer", now=2.0)
    state, reached, _ = shell(TURN, item, CAPS, {})
    assert (state.phase, state.task.failure) == ("ended", "protocol")
    assert not any(isinstance(effect, Steer) for effect in reached)
    assert len(answers(reached)) == 1


def test_a_steer_rejected_after_its_turn_settled_starts_a_follow_up() -> None:
    state, effects = step(TURN, send("steer"), CAPS)
    state, _ = run(state, ended())
    after, out = step(state, EffectFailed(effect=effects[0], kind="steer_rejected"), CAPS)
    assert (after.task.id, sent("started", NEXT_ID) in out) == (NEXT_ID, True)


def test_a_steer_failing_otherwise_fails_the_task_and_counts_the_send() -> None:
    state, reached, _ = shell(TURN, send("steer"), CAPS, {Steer: "crashed"})
    assert (state.phase, state.task.status, state.task.dropped_sends) == ("ended", "failed", 1)
    assert answers(reached) == [state.task]


def test_dropped_sends_counts_sends_not_queue_entries() -> None:
    state = TURN
    for _ in range(QUEUE_CAP + 3):
        state, _ = step(state, send("queue"), CAPS)
    state, _ = step(state, HarnessFailed(kind="crashed"), CAPS)
    assert state.task.dropped_sends == QUEUE_CAP


FUZZ_CAPS = [
    Caps(
        can_steer=steer,
        can_push=push,
        has_schema=schema,
        idle_close_s=10,
        prices={},
    )
    for steer, push, schema in product((True, False), repeat=3)
]


def fuzz_input(rng: random.Random, state: ThreadState, serial: int, clock: float) -> Input:
    call = CallId(f"c{serial}")
    request_id = RequestId(f"r{rng.randint(0, 3)}")
    turn = state.turn_id or f"u{serial}"
    choice = rng.choices(range(16), weights=[6, 3, 3, 1, 2, 2, 2, 1, 2, 0.3, 2, 2, 0.4, 2, 2, 1])[0]
    if rng.random() < 0.1:
        return UsageUpdated(
            turn_id=turn,
            usage=Usage(
                harness="fake",
                model="fake",
                billing="metered",
                status="partial",
                input_tokens=serial,
                cache_read_tokens=0,
                cache_write_tokens=0,
                output_tokens=serial,
                reasoning_tokens=None,
                reported_cost_usd=0.01 * serial,
            ),
        )
    match choice:
        case 0:
            mode = rng.choice(get_args(SendMode))
            needs_id = True
            return SendCmd(
                call=call,
                text=f"s{serial}",
                mode=mode,
                now=clock,
                new_task_id=TaskId(f"t{serial}") if needs_id else None,
            )
        case 1:
            return TurnStarted(turn_id=f"u{serial}")
        case 2:
            outcome: Outcome = rng.choice(["completed", "completed", "failed", "interrupted"])
            return TurnEnded(turn_id=turn, outcome=outcome, usage=None)
        case 3:
            return TurnEnded(
                turn_id=f"u{rng.randint(0, serial)}", outcome="interrupted", usage=None
            )
        case 4:
            return Question(
                request_id=request_id, turn_id=rng.choice([turn, "old"]), text="?", choices=()
            )
        case 5:
            return Approval(
                request_id=request_id, turn_id=rng.choice([turn, "old"]), action="a", detail="d"
            )
        case 6:
            answer = rng.choice(
                [
                    Answer(request_id=request_id, text="x"),
                    Decision(request_id=request_id, verdict="deny"),
                ]
            )
            return ReplyCmd(call=call, reply=answer)
        case 7:
            return CancelCmd(call=call)
        case 8:
            return WaitCmd(call=call, task_id=state.task.id)
        case 9:
            return OwnerGone()
        case 10:
            return IdleTick(now=clock)
        case 11:
            return SessionOpened()
        case 12:
            return HarnessFailed(kind=rng.choice(["crashed", "usage_limit"]), reset_at=5.0)
        case 13:
            return Message(turn_id=turn, text=f"m{serial}")
        case 14:
            return rng.choice([OutputChecked(value={"k": serial}), OutputChecked(correction="fix")])
        case _:
            return WaitCmd(call=call, task_id=TaskId("older"))


def fuzz_violations(seed: int) -> list[str]:
    """Run one random sequence through a shell that follows the batch contract; list what broke."""
    rng = random.Random(seed)
    caps = FUZZ_CAPS[seed % len(FUZZ_CAPS)]
    state = initial_state(STARTING)
    clock = 0.0
    problems: list[str] = []
    answered: dict[CallId, int] = {}
    calls: set[CallId] = set()
    waits: set[CallId] = set()
    sends: dict[str, CallId] = {}
    delivered: set[str] = set()
    refused: set[CallId] = set()
    dropped: dict[TaskId, int] = {}
    for serial in range(45):
        clock += rng.choice([0.0, 1.0, 20.0])
        caps = replace(caps, now=clock, stall_s=10)
        item = fuzz_input(rng, state, serial, clock)
        if isinstance(item, SendCmd | ReplyCmd | CancelCmd) and item.call is not None:
            calls.add(item.call)
        if isinstance(item, SendCmd) and item.call is not None:
            sends[item.text] = item.call
        if isinstance(item, WaitCmd):
            waits.add(item.call)
        inputs: list[Input] = [item]
        while inputs:
            state, effects = step(state, inputs.pop(0), caps)
            if state.phase == "ended" and state.task.status not in TERMINAL:
                problems.append("ended with an unfinished task")
            if state.waiters and state.task.status in TERMINAL:
                problems.append("a waiter survived settle")
            dropped[state.task.id] = state.task.dropped_sends
            failures: list[Input] = []
            for effect in effects:
                fails = rng.random() < 0.1
                match effect:
                    case AnswerCaller(call=call, answer=answer):
                        answered[call] = answered.get(call, 0) + 1
                        if isinstance(answer, Refusal):
                            refused.add(call)
                    case Notify(calls=notified):
                        for call in notified:
                            answered[call] = answered.get(call, 0) + 1
                    case Prompt(text=text):
                        delivered.add(text)
                    case Steer(send=steered) if not fails:
                        delivered.add(steered.text)
                    case _:
                        pass
                if not fails:
                    continue
                rejected = isinstance(effect, Steer) and rng.random() < 0.5
                kind: FailureKind = "steer_rejected" if rejected else "crashed"
                failures.append(EffectFailed(effect=effect, kind=kind))
                if not isinstance(effect, BEST_EFFORT):
                    break
            inputs[:0] = failures
    problems += [f"{call} answered {count} times" for call, count in answered.items() if count > 1]
    problems += [f"{call} never answered" for call in calls if call not in answered]
    attached = state.task.status not in TERMINAL and state.phase != "ended"
    problems += [
        f"waiter {call} never answered"
        for call in waits
        if call not in answered
        and not (attached and any(waiter == call for _, waiter, _ in state.waiters))
    ]
    queued = {entry.text for entry in state.queue}
    lost = [
        text
        for text, call in sends.items()
        if text not in delivered and text not in queued and call not in refused
    ]
    if len(lost) != sum(dropped.values()):
        problems.append(f"lost {lost} but dropped_sends counts {sum(dropped.values())}")
    return problems


def broken_sequences(seeds: range) -> dict[int, list[str]]:
    return {seed: problems for seed in seeds if (problems := fuzz_violations(seed))}


def test_random_sequences_under_the_batch_contract_keep_every_promise() -> None:
    assert broken_sequences(range(2000)) == {}


@pytest.mark.perf
def test_many_random_sequences_under_the_batch_contract_keep_every_promise() -> None:
    assert broken_sequences(range(20_000)) == {}


def test_a_failed_delivery_after_starting_the_next_task_stays_recoverable() -> None:
    state, _ = step(TURN, send("queue"), CAPS)
    after, effects = step(state, ended(), CAPS)
    pushed = next(effect for effect in effects if isinstance(effect, Push))
    recovered, effects = step(after, EffectFailed(effect=pushed, kind="crashed"), CAPS)
    assert recovered.task.id == NEXT_ID
    assert effects == (Record(task=replace(pushed.task, delivery="pending")),)


def test_deadline_is_unread_and_distinct_from_manual_cancel() -> None:
    from delegate.machine import Deadline

    after, effects = step(TURN, Deadline(), CAPS)
    assert after.task.status == "cancelled"
    assert after.task.delivery == "pending"
    assert after.task.failure == "deadline"
    assert len([effect for effect in effects if isinstance(effect, Push)]) == 1
    manual, effects = step(TURN, CancelCmd(call=CALL), CAPS)
    assert manual.task.delivery == "read"
    assert manual.task.failure is None
    assert not any(isinstance(effect, Push) for effect in effects)


def test_send_before_dependency_ready_does_not_open() -> None:
    state = initial_state(replace(STARTING, after=(NEXT_ID,)))
    after, effects = step(state, send("queue"), CAPS)
    assert not any(isinstance(effect, Open | Prompt) for effect in effects)
    assert after.task.id == TASK_ID
    assert after.queue[0].task.id == NEXT_ID


def test_observers_register_without_consuming_delivery() -> None:
    from delegate.machine import WatchCmd

    after, effects = step(TURN, WatchCmd(call=CALL, task_id=TASK_ID), CAPS)
    assert after.observers == ((TASK_ID, CALL),)
    assert after.task == TURN.task
    assert effects == ()
    known = replace(COMPLETED, id=NEXT_ID)
    same, effects = step(TURN, WatchCmd(call=CALL, task_id=NEXT_ID, known=known), CAPS)
    assert same == TURN
    assert effects == (AnswerCaller(call=CALL, answer=known),)


def test_observers_answer_their_terminal_record_while_the_next_task_runs() -> None:
    state, _ = step(TURN, send("queue"), CAPS)
    state = replace(state, observers=((TASK_ID, CALL), (NEXT_ID, OTHER_CALL)))
    after, effects = step(state, ended(), CAPS)
    assert after.task.id == NEXT_ID
    assert after.observers == ((NEXT_ID, OTHER_CALL),)
    answers = [effect for effect in effects if isinstance(effect, AnswerCaller)]
    assert len(answers) == 1
    assert answers[0].call == CALL
    assert answers[0].answer.id == TASK_ID
    assert answers[0].answer.status == "completed"
    assert answers[0].answer.delivery == "pushed"


def test_wait_gone_removes_only_its_waiter_and_observer() -> None:
    from delegate.machine import WaitGone

    state = replace(
        TURN,
        observers=((TASK_ID, CALL), (NEXT_ID, OTHER_CALL)),
        waiters=((TASK_ID, CALL, None), (NEXT_ID, OTHER_CALL, None)),
    )
    after, effects = step(state, WaitGone(call=CALL), CAPS)
    assert after.observers == ((NEXT_ID, OTHER_CALL),)
    assert after.waiters == ((NEXT_ID, OTHER_CALL, None),)
    assert effects == ()


def test_finished_at_is_stamped_once_in_state_and_delivery_effects() -> None:
    first, effects = step(TURN, ended(), replace(CAPS, now=10.0))
    assert first.task.finished_at == 10.0
    assert all(
        effect.task.finished_at == 10.0 for effect in effects if isinstance(effect, Record | Push)
    )
    second, effects = step(first, wait(), replace(CAPS, now=20.0))
    assert second.task.finished_at == 10.0
    assert all(
        effect.task.finished_at == 10.0 for effect in effects if isinstance(effect, Record | Notify)
    )
    running, _ = step(TURN, TurnStarted(turn_id="t2"), replace(CAPS, now=20.0))
    assert running.task.finished_at is None


def test_silent_continuation_keeps_report_once() -> None:
    state, _ = step(TURN, TurnStarted(turn_id="next", continuation=True), CAPS)
    state, _ = step(state, TurnEnded(turn_id="next", outcome="completed", usage=None), CAPS)
    assert state.task.result == "draft"


@pytest.mark.parametrize("name", ["afterthought-notice", "afterthought-emoji"])
def test_a_recorded_afterthought_is_the_result_with_a_notice(name: str) -> None:
    import json
    from pathlib import Path

    kinds = {"TurnStarted": TurnStarted, "ToolCall": ToolCall, "Message": Message}
    path = Path(__file__).parent / "fixtures" / "dogfood" / f"{name}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    events = [
        kinds[row["type"]](**{key: value for key, value in row.items() if key != "type"})
        if row["type"] in kinds
        else ended("t", row["outcome"])
        for row in rows
    ]
    state, _ = run(UNSTARTED, *events)
    messages = [row["text"] for row in rows if row["type"] == "Message"]
    assert state.task.status == "completed"
    assert state.task.result == messages[-1]
    assert state.task.earlier_report is True


@pytest.mark.parametrize(
    ("earlier", "last", "flagged"),
    [
        (800, 200, True),
        (800, 201, False),
        (199, 1, False),
        (200, 50, True),
        (200, 51, False),
        (0, 5, False),
    ],
)
def test_the_earlier_report_notice_needs_a_much_longer_earlier_message(
    earlier: int, last: int, flagged: bool
) -> None:
    messages = [Message(turn_id="t", text="x" * size) for size in (earlier, last) if size]
    state, _ = run(UNSTARTED, TurnStarted(turn_id="t"), *messages, ended("t"))
    assert state.task.result == "x" * last
    assert state.task.earlier_report is flagged


@pytest.mark.parametrize("name", list(STATES))
def test_a_note_is_answered_in_every_phase(name: str) -> None:
    state = STATES[name]
    after, effects = step(state, NoteCmd(call=CALL, text="progress", expires_at=1.0), CAPS)
    assert after == state
    if state.task.status in TERMINAL:
        fields = {"task_id": state.task.id}
        assert effects == (
            AnswerCaller(call=CALL, answer=Refusal(kind="note_no_task", fields=fields)),
        )
    else:
        assert effects == (AddNote(call=CALL, text="progress", expires_at=1.0),)


def test_a_failed_note_write_answers_without_failing_the_task() -> None:
    after, effects = step(
        TURN,
        EffectFailed(effect=AddNote(call=CALL, text="progress", expires_at=1.0), kind="crashed"),
        CAPS,
    )
    assert after == TURN
    assert effects == (AnswerCaller(call=CALL, answer=Refusal(kind="note_unrecorded", fields={})),)


def test_a_note_racing_settlement_is_serialized() -> None:
    _, effects = step(TURN, NoteCmd(call=CALL, text="progress", expires_at=1.0), CAPS)
    assert effects == (AddNote(call=CALL, text="progress", expires_at=1.0),)
    after, effects = run(TURN, ended(), NoteCmd(call=CALL, text="progress", expires_at=1.0))
    assert after.task.status == "completed"
    assert effects[-1] == AnswerCaller(
        call=CALL, answer=Refusal(kind="note_no_task", fields={"task_id": TASK_ID})
    )
