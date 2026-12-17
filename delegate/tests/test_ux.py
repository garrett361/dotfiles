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
@pytest.mark.slow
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


@pytest.mark.slow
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


@pytest.mark.slow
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


@pytest.mark.slow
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

    from delegate.types import ToolCall

    task = world.task(task_id)
    world.store.append_event(
        task.thread_id, ToolCall(turn_id="test", name="read", summary="source.py"), task.id
    )
    assert orchestrator.dg("status", task_id).json["activity"]["text"] == "read: source.py"


@pytest.mark.slow
def test_send_adopts_only_after_owner_exits(world: World) -> None:
    first = world.orchestrator()
    second = world.orchestrator()
    task_id = first.delegate("@say original")
    world.settled(task_id)
    refused = second.dg("send", task_id, input="@say stolen")
    assert refused.json["error"]["kind"] == "owner_alive"
    first.kill()
    assert world.all_gone()
    listing = second.dg("ls", "--all", "--verbose").json["tasks"]
    assert next(task for task in listing if task["task_id"] == task_id)["owner_gone"]
    sent = second.dg("send", task_id, input="continue")
    assert sent.code == 0, sent
    assert world.settled(sent.json["task_id"]).result == "turns=2"
    assert world.store.thread(world.task(task_id).thread_id).owner.proc.pid == second.proc.pid
    assert not next(
        task
        for task in second.dg("ls", "--all", "--verbose").json["tasks"]
        if task["task_id"] == task_id
    )["owner_gone"]


@pytest.mark.slow
def test_send_adopts_a_thread_whose_owner_died_with_its_supervisor_alive(world: World) -> None:
    from dataclasses import replace

    first = world.orchestrator()
    task_id = first.delegate("@gate\n@say done")
    world.started(task_id)
    store = world.store
    thread = store.thread(world.task(task_id).thread_id)
    dead = replace(thread.owner.proc, pid=99999999, start_key="gone")
    store.save(replace(thread, owner=replace(thread.owner, proc=dead)))

    second = world.orchestrator()
    refused = second.dg("send", task_id, "--delivery", "steer", input="also check")
    assert refused.json["error"]["kind"] == "no_running_turn"
    assert store.thread(thread.id).owner.proc.pid == dead.pid
    sent = second.dg("send", task_id, input="@say also check")
    assert sent.code == 0, sent
    assert (sent.json["outcome"], sent.json["task_id"] != task_id) == ("queued", True)

    world.gate(task_id)
    finished = world.settled(task_id)
    assert finished.status == "completed"
    assert "done" in (finished.result or "")
    assert world.settled(sent.json["task_id"]).result == "also check"
    assert store.thread(thread.id).owner.proc.pid == second.proc.pid


def test_send_reads_a_brief_file(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@say first")
    world.settled(task_id)
    brief = world.root / "follow.md"
    brief.write_text("@say from file")
    sent = orchestrator.dg("send", task_id, "--brief-file", str(brief))
    assert sent.code == 0, sent
    assert world.settled(sent.json["task_id"]).result == "from file"


@pytest.mark.slow
def test_answer_option_is_case_insensitive(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@ask choose|Yes|No")
    world.until(lambda: world.task(task_id).status == "waiting")
    answer = orchestrator.dg("answer", task_id, "--option", "yEs")
    assert answer.code == 0, answer
    assert world.settled(task_id).result == "answer=Yes"


def test_capabilities_flags_approval_capable_workers(world: World) -> None:
    targets = world.orchestrator().dg("capabilities", "--verbose").json["targets"]
    assert not any(target["may_request_approval"] for target in targets)


def test_unknown_route_kind_is_a_config_issue(world: World) -> None:
    from pathlib import Path

    path = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    with path.open("a") as config:
        config.write('\n[routes.invalid]\nkind = "unknown"\n')
    result = world.orchestrator().dg("config", "check")
    assert result.code != 0, result
    assert "invalid_value" in result.stdout


def test_reply_rendering_is_shared() -> None:
    from delegate.delegate import answered
    from delegate.machine import Sent
    from delegate.types import TaskId

    envelope, text = answered(
        Sent(delivery="queue", outcome="queued", task_id=TaskId("abcd")), "dg wait abcd"
    )
    assert envelope["task_id"] == "abcd"
    assert text == "queued abcd\nnext: dg wait abcd"


@pytest.mark.slow
def test_gc_removes_only_old_settled_inactive_threads(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@say done")
    world.settled(task_id)
    assert orchestrator.dg("gc", "--older-than", "0s").code == 0
    assert world.store.exists(task_id)
    assert orchestrator.dg("close", task_id).code == 0
    running = orchestrator.delegate("@gate")
    assert orchestrator.dg("gc", "--older-than", "14d").code == 0
    assert world.store.exists(task_id)
    assert orchestrator.dg("gc", "--older-than", "0s").code == 0
    assert not world.store.exists(task_id)
    assert world.store.exists(running)


def test_schema_correction_succeeds_end_to_end(world: World) -> None:
    from pathlib import Path

    prompts = world.root / "prompts"
    (prompts / "base").mkdir(parents=True)
    (prompts / "base" / "output_rejected.md").write_text('{detail}\n@json {{"x": 3}}\n')
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(f'prompts_dir = "{prompts}"\n' + config.read_text())
    schema = world.root / "schema.json"
    schema.write_text('{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}')
    task_id = world.orchestrator().delegate('@json {"x": "bad"}', "--output-schema", str(schema))
    task = world.settled(task_id)
    assert task.status == "completed"
    assert task.result_json == {"x": 3}
    assert task.usage.turns == 2
    assert world.store.rejected(task.id)["output"] == '{"x": "bad"}'


@pytest.mark.slow
def test_concurrent_adoptions_share_the_new_owner(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import importlib

    operations = importlib.import_module("delegate.delegate")
    first = world.orchestrator()
    second = world.orchestrator()
    task_id = first.delegate("@say original")
    world.settled(task_id)
    other = second.delegate("@say other")
    world.settled(other)
    thread = world.store.thread(world.task(task_id).thread_id)
    owner = world.store.thread(world.task(other).thread_id).owner
    first.kill()
    world.until(lambda: not operations.supervisor_alive(world.store, thread.id))
    original = operations.end_thread

    async def delayed(*args: object, **kwargs: object) -> None:
        await asyncio.sleep(0.05)
        await original(*args, **kwargs)

    monkeypatch.setattr(operations, "end_thread", delayed)
    store = world.store

    async def scenario() -> list:
        return await asyncio.gather(
            operations.adopt(store, thread, owner), operations.adopt(store, thread, owner)
        )

    adopted = asyncio.run(scenario())
    assert all(result.owner == owner for result in adopted)
