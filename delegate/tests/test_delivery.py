import json
import time

from conftest import World


def pushes(inbox: list[dict]) -> list[str]:
    return [entry["text"] for entry in inbox if "text" in entry]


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
    task_id = orchestrator.delegate("@sleep 1\n@say waited for")
    orchestrator.background("wait", task_id)
    [done] = orchestrator.wait_inbox(1)
    envelope = json.loads(done["stdout"])
    assert envelope["text"].endswith("[completed]:\nwaited for")
    assert world.task(task_id).delivery == "read"
    time.sleep(0.3)
    assert pushes(orchestrator.inbox()) == []


def test_an_approval_is_not_pushed_but_a_question_is(world: World) -> None:
    orchestrator = world.orchestrator()
    approval = orchestrator.delegate("@approve deploy")
    question = orchestrator.delegate("@ask ready?")
    [asked] = pushes(orchestrator.wait_inbox(1))
    assert asked.startswith(f"Delegated task {question} is blocked on a question")
    deadline = time.monotonic() + 10
    while world.task(approval).status != "waiting":
        assert time.monotonic() < deadline
        time.sleep(0.02)
    time.sleep(0.3)
    assert len(pushes(orchestrator.inbox())) == 1
    ran = orchestrator.dg("wait", approval)
    assert f"dg approve {approval} --request r1" in ran.json["text"]
