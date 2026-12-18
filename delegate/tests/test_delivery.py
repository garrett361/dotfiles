import json
from dataclasses import replace
from pathlib import Path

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
    path = world.store.task_dir(task_id) / "result.txt"
    assert pushed == f"result\t{task_id}\tcompleted\t\\N\t\\N\t{path}\n"
    assert path.read_text() == "the answer"
    for command in ("wait", "status", "wait"):
        assert orchestrator.dg(command, task_id, json_output=False).stdout == pushed
    assert world.task(task_id).delivery == "pushed"


def test_an_attached_wait_takes_the_result_and_nothing_is_pushed(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@gate\n@say waited for")
    orchestrator.background("wait", task_id)
    world.until(lambda: world.logged(task_id, "input=WaitCmd"))
    world.gate(task_id)
    [done] = orchestrator.wait_inbox(1)
    envelope = json.loads(done["stdout"])
    assert Path(envelope["path"]).read_text() == "waited for"
    assert world.task(task_id).delivery == "read"
    assert not world.logged(task_id, "Push")


@pytest.mark.slow
def test_an_approval_is_not_pushed_but_a_question_is(world: World) -> None:
    orchestrator = world.orchestrator()
    approval = orchestrator.delegate("@approve deploy")
    question = orchestrator.delegate("@ask ready?")
    [asked] = pushes(orchestrator.wait_inbox(1))
    assert asked.startswith(f"question\t{question}\twaiting\t")
    world.until(lambda: world.task(approval).status == "waiting")
    assert not world.logged(approval, "Push")
    ran = orchestrator.dg("wait", approval)
    assert f"dg approve {approval.rpartition('.')[0]} --request=r1" == ran.payload["approve"]


def test_a_wait_after_a_push_keeps_the_result_marked_pushed() -> None:
    from dataclasses import replace

    from delegate.machine import Caps, Notify, ThreadState, WaitCmd, new_task, step
    from delegate.types import CallId, TaskId, ThreadId

    started = new_task(task_id=TaskId("a41c"), thread_id=ThreadId("b7e2"), title="t", created=0.0)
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
        owner.dg("queue", first.rpartition(".")[0], input=text).json["task_id"]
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


def test_wait_preserves_selection_order_and_exact_files(world: World) -> None:
    from pathlib import Path

    owner = world.orchestrator()
    small = "s" * 200
    large = "L" * 2000
    a = owner.delegate(f"@gate\n@say {small}")
    b = owner.delegate(f"@gate\n@say {large}")
    owner.background("wait", a, b, "--all")
    world.until(lambda: world.logged(a, "input=WaitCmd") and world.logged(b, "input=WaitCmd"))
    world.gate(a)
    world.gate(b)
    [done] = owner.wait_inbox(1)
    records = [json.loads(line) for line in done["stdout"].splitlines()]
    assert [(row["task_id"], Path(row["path"]).read_text()) for row in records] == [
        (a, small),
        (b, large),
    ]


def test_messages_preserve_large_text_without_claiming_delivery(world: World) -> None:
    owner = world.orchestrator()
    exact = "exact bytes no newline"
    huge = "H" * 2000
    task_id = owner.delegate(f"@say {exact}\n@say {huge}")
    world.settled(task_id)
    before = world.task(task_id).delivery
    raw = owner.dg("messages", task_id, "0", json_output=False)
    assert raw.stdout == f"0\t{exact}\n"
    assert world.task(task_id).delivery == before
    assert owner.dg("messages", task_id, "1").json == {"index": 1, "text": huge}
    multi = owner.dg("messages", task_id, "0:2", json_output=False)
    assert multi.stdout == f"0\t{exact}\n1\t{huge}\n"


def test_running_limit_names_all_counts_and_waits(world: World) -> None:
    owner = world.orchestrator()
    for _ in range(8):
        owner.delegate("@gate")
    result = owner.dg("start", "fake", input="@say unused")
    assert result.error["kind"] == "running_limit"
    message = result.error["message"]
    assert "8 running" in message and "1 requested" in message and "max_running (8)" in message
    assert "0 free" in message
    assert result.error["next"] == "dg wait"


def test_running_limit_for_an_orchestrator_that_pulls_points_to_wait() -> None:
    from delegate.prompts.render import render_error
    from delegate.types import Refusal

    fields = {"running": "5", "requested": "3", "limit": "6", "free": "1"}
    text = render_error(Refusal(kind="running_limit", fields=fields), audience_harness=None)
    assert text.next.strip() == "dg wait"
    assert "1 free" in text.message


def test_capabilities_exposes_running_limit(world: World) -> None:
    assert world.orchestrator().dg("capabilities").json["max_running"] == 8


def test_digest_bounds_long_fields(world: World) -> None:
    import json

    owner = world.orchestrator()
    schema = world.root / "output.json"
    schema.write_text('{"type":"object"}')
    task = owner.dg(
        "start",
        "fake",
        "--group",
        "g",
        "--output-schema",
        str(schema),
        input="@json " + json.dumps({"items": ["value"] * 500}),
    ).json["task_id"]
    world.settled(task)
    result = owner.dg("group", "g", "--fields", "items", json_output=False)
    assert len(result.stdout) < 1000
    path = Path(result.stdout.rstrip().split("\t")[-1])
    assert json.loads(path.read_text()) == {"items": ["value"] * 500}


def test_targets_advertise_late_followups(world: World) -> None:
    result = world.orchestrator().dg("capabilities")
    assert all(target["can_resume"] for target in result.payload["targets"])


def test_ended_thread_hint_names_a_fresh_delegation(world: World) -> None:
    owner = world.orchestrator()
    task = owner.delegate("@say done")
    world.settled(task)
    owner.dg("close", task.rpartition(".")[0])
    world.store.save(replace(world.store.thread(world.task(task).thread_id), native_id=None))
    result = owner.dg("queue", task.rpartition(".")[0], input="again")
    assert result.error["next"] == "dg capabilities"


def test_delegation_reports_effective_depth(world: World) -> None:
    owner = world.orchestrator()
    result = owner.dg("start", "fake", "--max-depth", "2", input="@say done")
    assert result.json["depth"] == 1
    assert result.json["max_depth"] == 2


def test_unpriced_usage_has_no_zero_cost_column(world: World) -> None:
    from dataclasses import replace

    from delegate.usage import UsageTotals

    owner = world.orchestrator()
    task = owner.delegate("@say done")
    world.settled(task)
    world.store.save(replace(world.task(task), usage=UsageTotals(turns=1, unpriced_turns=1)))
    result = owner.dg("usage")
    assert result.json["unpriced_turns"] == 1
    assert result.payload["total"]["unpriced_turns"] == 1


def test_orchestrator_scratch_is_private_and_collectible(world: World) -> None:
    from dataclasses import replace
    from pathlib import Path

    from delegate.listing import collect
    from delegate.store import proc_adapter, write_atomic

    owner = world.orchestrator()
    first = owner.dg("capabilities").payload["orchestrator_scratch"]
    other = world.orchestrator().dg("capabilities").payload["orchestrator_scratch"]
    assert first != other
    scratch = Path(first)
    assert scratch.is_dir() and scratch.is_relative_to(world.store.root)
    assert scratch.stat().st_mode & 0o777 == 0o700
    (scratch / "brief.md").write_text("brief")
    assert owner.dg("capabilities").payload["orchestrator_scratch"] == first
    collect(world.store, 0, apply=True)
    assert scratch.exists()
    proc_file = scratch.parent / "owner.json"
    proc = proc_adapter().validate_json(proc_file.read_bytes())
    write_atomic(proc_file, proc_adapter().dump_json(replace(proc, pid=2147483647)).decode())
    collect(world.store, 0, apply=True)
    assert not scratch.exists()


def test_multi_delegation_reports_depth_and_delivery(world: World) -> None:
    owner = world.orchestrator()
    result = owner.dg("start", "fake", "rigid", "--max-depth", "2", input="@say done")
    assert [
        (item["target"], item["delivery"], item["depth"], item["max_depth"])
        for item in result.records
    ] == [("fake", "push", 1, 2), ("rigid", "push", 1, 2)]


def test_projection_failure_leaves_an_attached_result_pending(world: World) -> None:
    owner = world.orchestrator()
    task = owner.delegate("@gate\n@say retry")
    views = world.store.task_dir(task) / "views"
    views.touch()
    owner.background("wait", task, "--fields", "missing")
    world.until(lambda: world.logged(task, "input=WaitCmd"))
    world.gate(task)
    [failed] = owner.wait_inbox(1)
    assert failed["code"] == 5 and not failed["stdout"]
    assert world.task(task).delivery == "pending"
    views.unlink()
    assert owner.dg("wait", "--fields", "missing").payload == {"missing": None}
    assert world.task(task).delivery == "read"
