import json

import pytest
from conftest import World


def pushes(inbox: list[dict]) -> list[str]:
    return [entry["text"] for entry in inbox if "text" in entry]


@pytest.mark.slow
def test_a_result_is_pushed_once_and_wait_then_shows_a_pointer(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@say the answer")
    world.settled(task_id)
    [pushed] = pushes(orchestrator.wait_inbox(1))
    assert pushed.startswith(f"Delegated task {task_id} (t)")
    assert pushed.endswith("[completed]:\nthe answer")
    assert world.task(task_id).delivery == "pushed"
    ran = orchestrator.dg("wait", task_id)
    assert ran.json["text"].endswith(f"Use dg status {task_id} to read the result.")
    assert "the answer" not in ran.json["text"]
    assert ran.json["tasks"][0]["result"] is None
    assert orchestrator.dg("status", task_id).json["task"]["result"] == "the answer"


def test_an_attached_wait_takes_the_result_and_nothing_is_pushed(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@gate\n@say waited for")
    orchestrator.background("wait", task_id)
    world.until(lambda: world.logged(task_id, "input=WaitCmd"))
    world.gate(task_id)
    [done] = orchestrator.wait_inbox(1)
    envelope = json.loads(done["stdout"])
    assert envelope["text"].endswith("[completed]:\nwaited for")
    assert world.task(task_id).delivery == "read"
    assert not world.logged(task_id, "Push")


@pytest.mark.slow
def test_an_approval_is_not_pushed_but_a_question_is(world: World) -> None:
    orchestrator = world.orchestrator()
    approval = orchestrator.delegate("@approve deploy")
    question = orchestrator.delegate("@ask ready?")
    [asked] = pushes(orchestrator.wait_inbox(1))
    assert asked.startswith(f"Delegated task {question} is blocked on a question")
    world.until(lambda: world.task(approval).status == "waiting")
    assert not world.logged(approval, "Push")
    ran = orchestrator.dg("wait", approval)
    assert f"dg approve {approval} --request r1" in ran.json["text"]


def test_a_wait_after_a_push_keeps_the_result_marked_pushed() -> None:
    from dataclasses import replace

    from delegate.machine import Caps, Notify, ThreadState, WaitCmd, new_task, step
    from delegate.types import CallId, TaskId, ThreadId

    started = new_task(
        task_id=TaskId("a41c"), thread_id=ThreadId("b7e2"), title="t", role="review", created=0.0
    )
    pushed = replace(started, status="completed", result="done", delivery="pushed")
    caps = Caps(
        can_steer=True,
        can_push=True,
        has_schema=False,
        idle_close_s=100,
        prices={},
    )
    after, effects = step(
        ThreadState(phase="idle", task=pushed),
        WaitCmd(call=CallId("c1"), task_id=pushed.id),
        caps,
    )
    assert after.task.delivery == "pushed"
    assert effects == (Notify(calls=(CallId("c1"),), task=pushed),)


@pytest.mark.slow
def test_cancel_preserves_fifo_and_settled_predecessor(world: World) -> None:
    owner = world.orchestrator()
    first = owner.delegate("@gate")
    world.started(first)
    second, third = [
        owner.dg("send", first, input=text).json["task_id"]
        for text in ("@gate\n@say second", "@say third")
    ]
    assert len({first, second, third}) == 3
    assert owner.dg("cancel", first).code == 0
    world.started(second)
    assert owner.dg("cancel", first).code == 0
    assert world.task(third).status == "starting"
    world.gate(second)
    assert world.settled(second).result == "second"
    assert world.settled(third).result == "third"
