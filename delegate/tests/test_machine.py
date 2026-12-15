from dataclasses import replace
from typing import Literal, get_args

import pytest

from delegate.machine import (
    PENDING_CAP,
    QUEUE_CAP,
    AnswerCaller,
    CancelCmd,
    Caps,
    Close,
    Effect,
    EffectFailed,
    IdleTick,
    Input,
    Interrupt,
    Notify,
    Open,
    OwnerGone,
    Prompt,
    Push,
    Record,
    ReplyCmd,
    Respond,
    SendCmd,
    Sent,
    SessionClosed,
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
)
from delegate.usage import Price

TASK_ID = TaskId("a41c")
NEXT_ID = TaskId("c9d0")
THREAD_ID = ThreadId("b7e2")
CALL = CallId("c1")
OTHER_CALL = CallId("c2")
Q1 = Question(request_id=RequestId("q1"), text="which branch?", choices=())
Q2 = Question(request_id=RequestId("q2"), text="which file?", choices=())
A1 = Approval(request_id=RequestId("p1"), action="shell", detail="make clean")
CAPS = Caps(can_steer=True, can_resume=True, can_push=True, idle_close_s=100, prices={})
NO_STEER = replace(CAPS, can_steer=False)

SUPERVISOR = ProcRef(pid=61200, start_key="k", host="h", started=1.0)
STARTING = replace(
    new_task(task_id=TASK_ID, thread_id=THREAD_ID, title="t", role="review", created=1.0),
    supervisor=SUPERVISOR,
)
RUNNING = replace(STARTING, status="running")
COMPLETED = replace(STARTING, status="completed", result="done")
FOLLOW_UP = replace(
    new_task(task_id=NEXT_ID, thread_id=THREAD_ID, title="t", role="review", created=2.0),
    supervisor=SUPERVISOR,
)

CLOSED = initial_state(STARTING)
CLOSED_SETTLED = initial_state(COMPLETED)
OPENING = ThreadState(phase="opening", task=STARTING, queue=("brief",))
TURN = ThreadState(phase="running", task=RUNNING, turn_id="t1", last_message="draft")
UNSTARTED = ThreadState(phase="running", task=RUNNING)
ASKED = replace(RUNNING, status="waiting", pending=(Q1,))
WAITING = ThreadState(phase="waiting", task=ASKED, turn_id="t1")
APPROVING = replace(WAITING, task=replace(ASKED, pending=(A1,)))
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
    "idle": IDLE,
    "ended": ENDED,
}


def send(mode: SendMode, *, call: CallId | None = CALL) -> SendCmd:
    return SendCmd(call=call, text="more", mode=mode, new_task_id=NEXT_ID, now=2.0)


Outcome = Literal["completed", "failed", "interrupted"]


def ended(
    turn_id: str = "t1", outcome: Outcome = "completed", usage: Usage | None = None
) -> TurnEnded:
    return TurnEnded(turn_id=turn_id, outcome=outcome, usage=usage)


def sent(delivery: SendDelivery, task_id: TaskId = TASK_ID) -> AnswerCaller:
    return AnswerCaller(call=CALL, answer=Sent(delivery=delivery, task_id=task_id))


def refused(refusal: Refusal) -> AnswerCaller:
    return AnswerCaller(call=CALL, answer=refusal)


def run(state: ThreadState, *items: Input, caps: Caps = CAPS) -> tuple[ThreadState, list[Effect]]:
    effects: list[Effect] = []
    for item in items:
        state, out = step(state, item, caps)
        effects.extend(out)
    return state, effects


def restarted(state: ThreadState) -> ThreadState:
    return replace(state, phase="running", task=RUNNING, turn_id=None)


BLOCKED = Refusal(
    kind="send_blocked", fields={"thread_id": THREAD_ID, "task_id": TASK_ID, "request_ids": "q1"}
)
NO_TURN = Refusal(kind="no_running_turn", fields={"task_id": TASK_ID})
STARTED = replace(FOLLOW_UP, status="running")

SEND_TABLE = [
    ("running_auto_steers", TURN, "auto", CAPS, TURN, (Steer(text="more"), sent("steered"))),
    ("running_steer_steers", TURN, "steer", CAPS, TURN, (Steer(text="more"), sent("steered"))),
    (
        "running_auto_queues_without_steering",
        TURN,
        "auto",
        NO_STEER,
        replace(TURN, queue=("more",)),
        (sent("queued"),),
    ),
    (
        "running_queue_queues",
        TURN,
        "queue",
        CAPS,
        replace(TURN, queue=("more",)),
        (sent("queued"),),
    ),
    (
        "running_steer_restarts_without_steering",
        TURN,
        "steer",
        NO_STEER,
        restarted(TURN),
        (Interrupt(), Prompt(text="more"), sent("restarted")),
    ),
    (
        "running_restart_restarts",
        TURN,
        "restart",
        CAPS,
        restarted(TURN),
        (Interrupt(), Prompt(text="more"), sent("restarted")),
    ),
    (
        "unstarted_auto_queues",
        UNSTARTED,
        "auto",
        CAPS,
        replace(UNSTARTED, queue=("more",)),
        (sent("queued"),),
    ),
    (
        "unstarted_steer_queues",
        UNSTARTED,
        "steer",
        CAPS,
        replace(UNSTARTED, queue=("more",)),
        (sent("queued"),),
    ),
    (
        "unstarted_restart_queues",
        UNSTARTED,
        "restart",
        CAPS,
        replace(UNSTARTED, queue=("more",)),
        (sent("queued"),),
    ),
    (
        "opening_auto_queues",
        OPENING,
        "auto",
        CAPS,
        replace(OPENING, queue=("brief", "more")),
        (sent("queued"),),
    ),
    (
        "opening_restart_queues",
        OPENING,
        "restart",
        CAPS,
        replace(OPENING, queue=("brief", "more")),
        (sent("queued"),),
    ),
    ("question_blocks_auto_steer", WAITING, "auto", CAPS, WAITING, (refused(BLOCKED),)),
    ("question_blocks_steer", WAITING, "steer", CAPS, WAITING, (refused(BLOCKED),)),
    (
        "question_lets_queue",
        WAITING,
        "queue",
        CAPS,
        replace(WAITING, queue=("more",)),
        (sent("queued"),),
    ),
    (
        "question_lets_auto_queue_without_steering",
        WAITING,
        "auto",
        NO_STEER,
        replace(WAITING, queue=("more",)),
        (sent("queued"),),
    ),
    (
        "question_lets_restart",
        WAITING,
        "restart",
        CAPS,
        restarted(WAITING),
        (Interrupt(), Record(task=RUNNING), Prompt(text="more"), sent("restarted")),
    ),
    (
        "approval_lets_steer",
        APPROVING,
        "steer",
        CAPS,
        APPROVING,
        (Steer(text="more"), sent("steered")),
    ),
    ("idle_steer_refused", IDLE, "steer", CAPS, IDLE, (refused(NO_TURN),)),
    ("idle_restart_refused", IDLE, "restart", CAPS, IDLE, (refused(NO_TURN),)),
    (
        "idle_auto_starts_a_new_task",
        IDLE,
        "auto",
        CAPS,
        ThreadState(phase="running", task=STARTED),
        (Record(task=STARTED), Prompt(text="more"), sent("started", NEXT_ID)),
    ),
    (
        "idle_queue_starts_a_new_task",
        IDLE,
        "queue",
        CAPS,
        ThreadState(phase="running", task=STARTED),
        (Record(task=STARTED), Prompt(text="more"), sent("started", NEXT_ID)),
    ),
    (
        "closed_settled_auto_reopens_with_a_new_task",
        CLOSED_SETTLED,
        "auto",
        CAPS,
        ThreadState(phase="opening", task=FOLLOW_UP, queue=("more",)),
        (Record(task=FOLLOW_UP), Open(), sent("started", NEXT_ID)),
    ),
    ("closed_steer_refused", CLOSED_SETTLED, "steer", CAPS, CLOSED_SETTLED, (refused(NO_TURN),)),
    ("ended_send_ignored", ENDED, "auto", CAPS, ENDED, ()),
]


@pytest.mark.parametrize(
    ("state", "mode", "caps", "after", "effects"),
    [row[1:] for row in SEND_TABLE],
    ids=[row[0] for row in SEND_TABLE],
)
def test_send(
    state: ThreadState,
    mode: SendMode,
    caps: Caps,
    after: ThreadState,
    effects: tuple[Effect, ...],
) -> None:
    assert step(state, send(mode), caps) == (after, effects)


def test_the_brief_opens_a_new_thread_and_is_prompted_once_open() -> None:
    state, effects = run(CLOSED, send("queue", call=None))
    assert (state, effects) == (replace(OPENING, queue=("more",)), [Open()])
    state, effects = run(state, SessionOpened())
    assert (state, effects) == (UNSTARTED, [Record(task=RUNNING), Prompt(text="more")])


def test_session_opened_prompts_the_first_queued_send_and_keeps_the_rest() -> None:
    state = replace(OPENING, queue=("brief", "more"))
    after = replace(UNSTARTED, queue=("more",))
    assert step(state, SessionOpened(), CAPS) == (
        after,
        (Record(task=RUNNING), Prompt(text="brief")),
    )


@pytest.mark.parametrize("name", ["running", "idle", "closed"])
def test_session_opened_outside_opening_changes_nothing(name: str) -> None:
    assert step(STATES[name], SessionOpened(), CAPS) == (STATES[name], ())


def test_a_full_queue_joins_the_send_to_its_last_entry() -> None:
    queue = tuple(f"m{index}" for index in range(QUEUE_CAP))
    state, effects = step(replace(TURN, queue=queue), send("queue"), CAPS)
    assert state.queue == (*queue[:-1], f"m{QUEUE_CAP - 1}\n\nmore")
    assert effects == (sent("queued"),)


def settled(status: Status, result: str = "draft", delivery: Delivery = "pending") -> Task:
    return replace(RUNNING, status=status, result=result, delivery=delivery)


@pytest.mark.parametrize("outcome", get_args(Outcome))
def test_the_current_turn_end_settles_the_task_with_its_last_message_and_pushes(
    outcome: Outcome,
) -> None:
    task = settled(outcome, delivery="pushed")
    after = ThreadState(phase="idle", task=task)
    assert step(TURN, ended(outcome=outcome), CAPS) == (after, (Record(task=task), Push(task=task)))


def test_a_turn_end_without_push_records_and_leaves_delivery_pending() -> None:
    task = settled("completed")
    after = ThreadState(phase="idle", task=task)
    caps = replace(CAPS, can_push=False)
    assert step(TURN, ended(), caps) == (after, (Record(task=task),))


def test_a_turn_end_with_waiters_notifies_them_instead_of_pushing() -> None:
    task = settled("completed", delivery="read")
    state = replace(TURN, waiters=(CALL, OTHER_CALL))
    after = ThreadState(phase="idle", task=task)
    effects = (Record(task=task), Notify(calls=(CALL, OTHER_CALL), task=task))
    assert step(state, ended(), CAPS) == (after, effects)


def test_a_turn_end_with_a_queued_send_prompts_it_on_the_same_task() -> None:
    state = replace(TURN, queue=("more", "later"))
    after = replace(TURN, queue=("later",), turn_id=None)
    assert step(state, ended(), CAPS) == (after, (Record(task=RUNNING), Prompt(text="more")))


def test_a_turn_end_while_a_question_is_open_settles_and_drops_the_question() -> None:
    task = replace(ASKED, status="completed", pending=(), delivery="pushed")
    assert step(WAITING, ended(), CAPS) == (
        ThreadState(phase="idle", task=task),
        (Record(task=task), Push(task=task)),
    )


@pytest.mark.parametrize(
    ("state", "turn_id"),
    [(TURN, "t0"), (UNSTARTED, "t1"), (IDLE, "t1"), (OPENING, "t1"), (CLOSED, "t1")],
    ids=["other_turn", "no_turn_running", "idle", "opening", "closed"],
)
def test_a_stale_turn_end_without_usage_is_dropped(state: ThreadState, turn_id: str) -> None:
    assert step(state, ended(turn_id), CAPS) == (state, ())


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
    assert (state, effects) == (
        restarted(TURN),
        [Interrupt(), Prompt(text="more"), sent("restarted")],
    )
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
    assert step(state, ended("t1", "interrupted"), CAPS) == (state, ())
    assert state.turn_id == "t2"


@pytest.mark.parametrize("name", ["idle", "opening", "closed", "ended"])
def test_turn_started_outside_a_turn_is_ignored(name: str) -> None:
    assert step(STATES[name], TurnStarted(turn_id="t9"), CAPS) == (STATES[name], ())


@pytest.mark.parametrize(
    "item", [Message(turn_id="t1", text="x"), ToolCall(turn_id="t1", name="Read", summary="x")]
)
@pytest.mark.parametrize("name", ["idle", "opening", "unstarted"])
def test_turn_output_outside_its_turn_is_ignored(name: str, item: Input) -> None:
    assert step(STATES[name], item, CAPS) == (STATES[name], ())


def test_a_question_waits_the_task_and_pushes_it() -> None:
    after = ThreadState(phase="waiting", task=ASKED, turn_id="t1", last_message="draft")
    assert step(TURN, Q1, CAPS) == (after, (Record(task=ASKED), Push(task=ASKED)))


def test_a_question_goes_to_attached_waiters_and_releases_them() -> None:
    state = replace(TURN, waiters=(CALL,))
    after = ThreadState(phase="waiting", task=ASKED, turn_id="t1", last_message="draft")
    effects = (Record(task=ASKED), Notify(calls=(CALL,), task=ASKED))
    assert step(state, Q1, CAPS) == (after, effects)


def test_several_requests_stay_open_together_and_a_repeat_is_ignored() -> None:
    state, _ = run(WAITING, Q2, A1, Q1)
    assert (state.phase, state.task.status, state.task.pending) == (
        "waiting",
        "waiting",
        (Q1, Q2, A1),
    )


def test_a_request_past_the_cap_fails_the_task_as_a_protocol_error() -> None:
    pending = tuple(
        Question(request_id=RequestId(f"q{index}"), text="?", choices=())
        for index in range(PENDING_CAP)
    )
    state = replace(WAITING, task=replace(ASKED, pending=pending))
    task = replace(RUNNING, status="failed", failure="protocol", delivery="pushed")
    after = ThreadState(phase="ended", task=task)
    assert step(state, A1, CAPS) == (after, (Close(), Record(task=task), Push(task=task)))


@pytest.mark.parametrize("name", ["idle", "opening", "closed"])
def test_a_request_outside_a_turn_is_ignored(name: str) -> None:
    assert step(STATES[name], Q1, CAPS) == (STATES[name], ())


def reply(answer: Answer | Decision) -> ReplyCmd:
    return ReplyCmd(call=CALL, reply=answer)


ANSWER_Q1 = Answer(request_id=RequestId("q1"), text="main")
ALLOW_P1 = Decision(request_id=RequestId("p1"), verdict="allow_once")


def test_answering_the_last_question_resumes_the_turn() -> None:
    effects = (
        Respond(reply=ANSWER_Q1),
        Record(task=RUNNING),
        AnswerCaller(call=CALL, answer=RUNNING),
    )
    assert step(WAITING, reply(ANSWER_Q1), CAPS) == (
        replace(WAITING, phase="running", task=RUNNING),
        effects,
    )


def test_answering_one_of_several_requests_keeps_the_task_waiting() -> None:
    state = replace(WAITING, task=replace(ASKED, pending=(Q1, Q2)))
    task = replace(ASKED, pending=(Q2,))
    effects = (Respond(reply=ANSWER_Q1), Record(task=task), AnswerCaller(call=CALL, answer=task))
    assert step(state, reply(ANSWER_Q1), CAPS) == (replace(state, task=task), effects)


def test_a_decision_resolves_an_approval() -> None:
    effects = (
        Respond(reply=ALLOW_P1),
        Record(task=RUNNING),
        AnswerCaller(call=CALL, answer=RUNNING),
    )
    assert step(APPROVING, reply(ALLOW_P1), CAPS) == (
        replace(APPROVING, phase="running", task=RUNNING),
        effects,
    )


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
    refusal = Refusal(kind=kind, fields={"task_id": TASK_ID, "request_id": request_id})
    assert step(state, reply(answer), CAPS) == (state, (refused(refusal),))


def wait(task_id: TaskId = TASK_ID) -> WaitCmd:
    return WaitCmd(call=CALL, task_id=task_id)


@pytest.mark.parametrize("name", ["running", "unstarted", "opening", "closed"])
def test_a_waiter_attaches_to_an_unsettled_task(name: str) -> None:
    state = STATES[name]
    assert step(state, wait(), CAPS) == (replace(state, waiters=(CALL,)), ())


def test_a_waiter_after_settle_is_answered_at_once_and_marks_the_result_read() -> None:
    task = replace(COMPLETED, delivery="read")
    effects = (Record(task=task), Notify(calls=(CALL,), task=task))
    assert step(IDLE, wait(), CAPS) == (replace(IDLE, task=task), effects)


def test_a_waiter_on_a_read_result_is_answered_without_a_record() -> None:
    state = replace(IDLE, task=replace(COMPLETED, delivery="read"))
    assert step(state, wait(), CAPS) == (state, (Notify(calls=(CALL,), task=state.task),))


def test_a_waiter_on_a_waiting_task_is_answered_at_once() -> None:
    assert step(WAITING, wait(), CAPS) == (WAITING, (Notify(calls=(CALL,), task=ASKED),))


def test_a_waiter_for_an_older_task_gets_the_current_one_without_attaching() -> None:
    assert step(TURN, wait(NEXT_ID), CAPS) == (TURN, (Notify(calls=(CALL,), task=RUNNING),))


def test_a_waiter_attached_before_settle_is_answered_at_settle() -> None:
    state, effects = run(TURN, wait(), ended())
    task = settled("completed", delivery="read")
    assert (state, effects) == (
        ThreadState(phase="idle", task=task),
        [Record(task=task), Notify(calls=(CALL,), task=task)],
    )


CANCELLED = replace(RUNNING, status="cancelled")
CANCEL_TABLE = [
    (
        "running",
        TURN,
        ThreadState(phase="ended", task=CANCELLED),
        (Interrupt(), Close(), Record(task=CANCELLED), AnswerCaller(call=CALL, answer=CANCELLED)),
    ),
    (
        "during_restart",
        restarted(TURN),
        ThreadState(phase="ended", task=CANCELLED),
        (Interrupt(), Close(), Record(task=CANCELLED), AnswerCaller(call=CALL, answer=CANCELLED)),
    ),
    (
        "waiting",
        WAITING,
        ThreadState(phase="ended", task=CANCELLED),
        (Interrupt(), Close(), Record(task=CANCELLED), AnswerCaller(call=CALL, answer=CANCELLED)),
    ),
    (
        "opening",
        OPENING,
        ThreadState(phase="ended", task=replace(STARTING, status="cancelled")),
        (
            Close(),
            Record(task=replace(STARTING, status="cancelled")),
            AnswerCaller(call=CALL, answer=replace(STARTING, status="cancelled")),
        ),
    ),
    (
        "idle",
        IDLE,
        replace(IDLE, phase="ended"),
        (Close(), AnswerCaller(call=CALL, answer=COMPLETED)),
    ),
    (
        "closed_settled",
        CLOSED_SETTLED,
        replace(CLOSED_SETTLED, phase="ended"),
        (AnswerCaller(call=CALL, answer=COMPLETED),),
    ),
    ("ended", ENDED, ENDED, ()),
]


@pytest.mark.parametrize(
    ("state", "after", "effects"),
    [row[1:] for row in CANCEL_TABLE],
    ids=[row[0] for row in CANCEL_TABLE],
)
def test_cancel(state: ThreadState, after: ThreadState, effects: tuple[Effect, ...]) -> None:
    assert step(state, CancelCmd(call=CALL), CAPS) == (after, effects)


def test_cancel_during_a_restart_then_its_stale_end_changes_nothing() -> None:
    state, _ = run(TURN, send("restart"), CancelCmd(call=CALL))
    assert step(state, ended("t1", "interrupted"), CAPS) == (state, ())
    assert (state.phase, state.task.status) == ("ended", "cancelled")


def test_cancel_notifies_attached_waiters_and_never_pushes() -> None:
    task = replace(CANCELLED, delivery="read")
    state, effects = run(replace(TURN, waiters=(OTHER_CALL,)), CancelCmd(call=CALL))
    assert (state.task, state.waiters) == (task, ())
    assert effects == [
        Interrupt(),
        Close(),
        Record(task=task),
        Notify(calls=(OTHER_CALL,), task=task),
        AnswerCaller(call=CALL, answer=task),
    ]


INTERRUPTED = replace(RUNNING, status="interrupted")
OWNER_GONE_TABLE = [
    (
        "running",
        TURN,
        ThreadState(phase="ended", task=INTERRUPTED),
        (Interrupt(), Close(), Record(task=INTERRUPTED)),
    ),
    (
        "waiting",
        WAITING,
        ThreadState(phase="ended", task=INTERRUPTED),
        (Interrupt(), Close(), Record(task=INTERRUPTED)),
    ),
    ("idle", IDLE, replace(IDLE, phase="ended"), (Close(),)),
    (
        "closed",
        CLOSED,
        ThreadState(phase="ended", task=replace(STARTING, status="interrupted")),
        (Record(task=replace(STARTING, status="interrupted")),),
    ),
]


@pytest.mark.parametrize(
    ("state", "after", "effects"),
    [row[1:] for row in OWNER_GONE_TABLE],
    ids=[row[0] for row in OWNER_GONE_TABLE],
)
def test_owner_gone(state: ThreadState, after: ThreadState, effects: tuple[Effect, ...]) -> None:
    assert step(state, OwnerGone(), CAPS) == (after, effects)


IDLE_TABLE = [
    ("first_tick_starts_the_clock", IDLE, 5.0, CAPS, replace(IDLE, idle_since=5.0), ()),
    (
        "before_the_timeout",
        replace(IDLE, idle_since=5.0),
        104.0,
        CAPS,
        replace(IDLE, idle_since=5.0),
        (),
    ),
    (
        "at_the_timeout_with_resume",
        replace(IDLE, idle_since=5.0),
        105.0,
        CAPS,
        replace(IDLE, phase="ended", idle_since=5.0),
        (Close(),),
    ),
    (
        "at_the_timeout_without_resume",
        replace(IDLE, idle_since=5.0),
        500.0,
        replace(CAPS, can_resume=False),
        replace(IDLE, idle_since=5.0),
        (),
    ),
    (
        "closed_at_the_timeout",
        replace(CLOSED_SETTLED, idle_since=5.0),
        105.0,
        CAPS,
        replace(CLOSED_SETTLED, phase="ended", idle_since=5.0),
        (),
    ),
    (
        "closed_before_the_timeout",
        replace(CLOSED_SETTLED, idle_since=5.0),
        6.0,
        CAPS,
        replace(CLOSED_SETTLED, idle_since=5.0),
        (),
    ),
    ("running", TURN, 1e9, CAPS, TURN, ()),
    ("waiting", WAITING, 1e9, CAPS, WAITING, ()),
    ("opening", OPENING, 1e9, CAPS, OPENING, ()),
]


@pytest.mark.parametrize(
    ("state", "now", "caps", "after", "effects"),
    [row[1:] for row in IDLE_TABLE],
    ids=[row[0] for row in IDLE_TABLE],
)
def test_idle_tick(
    state: ThreadState, now: float, caps: Caps, after: ThreadState, effects: tuple[Effect, ...]
) -> None:
    assert step(state, IdleTick(now=now), caps) == (after, effects)


def test_a_send_and_the_next_settle_reset_the_idle_clock() -> None:
    state, _ = run(replace(IDLE, idle_since=5.0), send("auto"))
    assert (state.phase, state.idle_since) == ("running", None)
    state, _ = run(state, TurnStarted(turn_id="t2"), ended("t2"))
    assert (state.phase, state.idle_since) == ("idle", None)


def failed(kind: FailureKind, reset_at: float | None = None) -> Task:
    return replace(RUNNING, status="failed", failure=kind, reset_at=reset_at, delivery="pushed")


@pytest.mark.parametrize(
    "effect",
    [
        Open(),
        Prompt(text="x"),
        Steer(text="x"),
        Interrupt(),
        Respond(reply=ANSWER_Q1),
        Record(task=RUNNING),
    ],
)
def test_a_failed_session_effect_fails_the_task_and_closes(effect: Effect) -> None:
    task = failed("crashed")
    after = ThreadState(phase="ended", task=task)
    effects = (Close(), Record(task=task), Push(task=task))
    assert step(TURN, EffectFailed(effect=effect, kind="crashed"), CAPS) == (after, effects)


@pytest.mark.parametrize(
    "effect",
    [Push(task=replace(COMPLETED, delivery="pushed")), Notify(calls=(CALL,), task=COMPLETED)],
)
def test_a_failed_delivery_puts_the_result_back_to_pending(effect: Effect) -> None:
    state = replace(IDLE, task=replace(COMPLETED, delivery="pushed"))
    assert step(state, EffectFailed(effect=effect, kind="crashed"), CAPS) == (
        IDLE,
        (Record(task=COMPLETED),),
    )


@pytest.mark.parametrize(
    ("state", "effect"),
    [
        (WAITING, Push(task=ASKED)),
        (IDLE, Push(task=replace(FOLLOW_UP, status="completed"))),
        (TURN, AnswerCaller(call=CALL, answer=RUNNING)),
        (IDLE, Close()),
        (ENDED, Prompt(text="x")),
    ],
    ids=["question_push", "other_task_push", "answer_caller", "close", "after_end"],
)
def test_failed_effects_that_change_nothing(state: ThreadState, effect: Effect) -> None:
    assert step(state, EffectFailed(effect=effect, kind="crashed"), CAPS) == (state, ())


def test_a_usage_limit_fails_the_task_with_its_reset_time() -> None:
    task = failed("usage_limit", reset_at=123.0)
    item = HarnessFailed(kind="usage_limit", reset_at=123.0)
    assert step(WAITING, item, CAPS) == (
        ThreadState(phase="ended", task=task),
        (Close(), Record(task=task), Push(task=task)),
    )


def test_a_reset_time_is_kept_only_for_a_usage_limit() -> None:
    state, _ = run(TURN, HarnessFailed(kind="crashed", reset_at=123.0))
    assert (state.task.failure, state.task.reset_at) == ("crashed", None)


def test_a_session_closing_mid_turn_fails_the_task_as_crashed() -> None:
    task = failed("crashed")
    assert step(TURN, SessionClosed(), CAPS) == (
        ThreadState(phase="ended", task=task),
        (Close(), Record(task=task), Push(task=task)),
    )


def test_a_session_closing_while_idle_ends_the_thread_and_keeps_the_result() -> None:
    assert step(IDLE, SessionClosed(), CAPS) == (replace(IDLE, phase="ended"), (Close(),))


def test_an_effect_error_becomes_a_failure_of_its_kind() -> None:
    assert EffectFailed.from_error(Open(), HarnessError("auth")).kind == "auth"
    assert EffectFailed.from_error(Open(), RuntimeError("boom")).kind == "crashed"


SAMPLE_INPUTS: list[Input] = [
    *(send(mode) for mode in get_args(SendMode)),
    send("queue", call=None),
    TurnStarted(turn_id="t2"),
    Message(turn_id="t1", text="x"),
    ToolCall(turn_id="t1", name="Read", summary="x"),
    Q2,
    A1,
    ended(),
    ended("t0"),
    HarnessFailed(kind="crashed", reset_at=1.0),
    HarnessFailed(kind="usage_limit", reset_at=1.0),
    reply(ANSWER_Q1),
    reply(ALLOW_P1),
    CancelCmd(call=CALL),
    wait(),
    OwnerGone(),
    IdleTick(now=1e9),
    SessionOpened(),
    SessionClosed(),
    EffectFailed(effect=Prompt(text="x"), kind="crashed"),
    EffectFailed(effect=Push(task=COMPLETED), kind="crashed"),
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
            return task.status == "running" and not task.pending
        case "waiting":
            return task.status == "waiting" and bool(task.pending)
        case "idle" | "ended":
            return task.status in TERMINAL and state.turn_id is None and not state.queue
        case "closed":
            return task.status in {"starting", *TERMINAL} and state.turn_id is None
        case _:
            raise AssertionError(state.phase)


@pytest.mark.parametrize("item", SAMPLE_INPUTS, ids=lambda item: type(item).__name__)
@pytest.mark.parametrize("name", list(STATES))
def test_every_phase_and_input_keeps_phase_and_status_consistent(name: str, item: Input) -> None:
    for caps in (CAPS, NO_STEER, replace(CAPS, can_resume=False, can_push=False)):
        state, _ = step(STATES[name], item, caps)
        assert consistent(state), (name, item, state)


@pytest.mark.parametrize("item", SAMPLE_INPUTS, ids=lambda item: type(item).__name__)
def test_an_ended_thread_ignores_every_input(item: Input) -> None:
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
