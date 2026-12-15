import pytest
from conftest import World


@pytest.mark.parametrize(
    ("selection", "expected"),
    [
        ("-1:", ["third"]),
        ("-3:", ["second", "third", "third"]),
        (":", ["first", "second", "third", "third"]),
        ("0", ["first"]),
        ("::2", ["first", "third"]),
    ],
)
def test_status_message_slice(world: World, selection: str, expected: list[str]) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@say first\n@say second\n@say third")
    world.settled(task_id)
    result = orchestrator.dg("status", task_id, f"--messages={selection}")
    assert result.code == 0, result
    assert result.json["messages"] == expected
    assert result.json["task"]["result"] == "third"
    text = orchestrator.dg("status", task_id, f"--messages={selection}", json_output=False)
    for message in expected:
        assert message in text.stdout
    follow = orchestrator.dg("send", task_id, input="@say fourth").json["task_id"]
    world.settled(follow)
    assert orchestrator.dg("status", follow, "--messages=:").json["messages"] == [
        "fourth",
        "fourth",
    ]


def test_status_rejects_invalid_slice(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@say done")
    result = orchestrator.dg("status", task_id, "--messages=::0")
    assert result.json["error"]["kind"] == "bad_arguments"


def test_wait_without_ids_returns_next_owned_event(world: World) -> None:
    orchestrator = world.orchestrator()
    other = world.orchestrator()
    other.delegate("@say unrelated")
    first = orchestrator.delegate("@gate")
    second = orchestrator.delegate("@ask ready?")
    result = orchestrator.dg("wait", "--timeout", "3")
    assert result.code == 3, result
    assert any(
        task["id"] == second and task["status"] == "waiting" for task in result.json["tasks"]
    )
    assert world.task(first).status == "running"


def test_wait_all_returns_early_on_approval(world: World) -> None:
    orchestrator = world.orchestrator()
    first = orchestrator.delegate("@gate")
    second = orchestrator.delegate("@gate\n@approve deploy")
    waiting = orchestrator.background("wait", first, second, "--all", "--timeout", "10")
    world.until(lambda: world.logged(second, "input=WaitCmd"))
    world.gate(second)
    world.until(
        lambda: any(entry.get("background") == waiting for entry in orchestrator.inbox()),
        timeout_s=3,
    )


def test_status_shows_recent_activity_while_running(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@say inspecting files\n@gate")
    world.until(lambda: "inspecting files" in world.thread_file(task_id, "events.jsonl"))
    result = orchestrator.dg("status", task_id)
    assert result.json["activity"]["text"] == "inspecting files"
    assert 0 <= result.json["activity"]["age_s"] < 5
    text = orchestrator.dg("status", task_id, json_output=False)
    assert "inspecting files" in text.stdout
    assert "ago" in text.stdout


def test_send_adopts_only_after_owner_exits(world: World) -> None:
    first = world.orchestrator()
    second = world.orchestrator()
    task_id = first.delegate("@say original")
    world.settled(task_id)
    refused = second.dg("send", task_id, input="@say stolen")
    assert refused.json["error"]["kind"] == "owner_alive"
    first.kill()
    assert world.all_gone()
    listing = second.dg("ls", "--all").json["tasks"]
    assert next(task for task in listing if task["task_id"] == task_id)["owner_gone"]
    sent = second.dg("send", task_id, input="continue")
    assert sent.code == 0, sent
    assert world.settled(sent.json["task_id"]).result == "turns=2"
    assert world.store.thread(world.task(task_id).thread_id).owner.proc.pid == second.proc.pid
    assert not next(
        task for task in second.dg("ls", "--all").json["tasks"] if task["task_id"] == task_id
    )["owner_gone"]
