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
    assert pushed.startswith(f"{task_id} [completed] t")
    assert pushed.endswith("\nthe answer")
    assert world.task(task_id).delivery == "pushed"
    ran = orchestrator.dg("wait", task_id)
    assert ran.json["text"].endswith(f"(use dg status {task_id})")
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
    assert envelope["text"].endswith("\nwaited for")
    assert world.task(task_id).delivery == "read"
    assert not world.logged(task_id, "Push")


@pytest.mark.slow
def test_an_approval_is_not_pushed_but_a_question_is(world: World) -> None:
    orchestrator = world.orchestrator()
    approval = orchestrator.delegate("@approve deploy")
    question = orchestrator.delegate("@ask ready?")
    [asked] = pushes(orchestrator.wait_inbox(1))
    assert asked.startswith(f"{question} waiting on question")
    world.until(lambda: world.task(approval).status == "waiting")
    assert not world.logged(approval, "Push")
    ran = orchestrator.dg("wait", approval)
    assert f"dg approve {approval.partition('.')[0]} --request r1" in ran.json["text"]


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
        owner.dg("queue", first.partition(".")[0], input=text).json["task_id"]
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


def test_large_sibling_spills_independently_to_readable_exact_file(world: World) -> None:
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
    envelope = json.loads(done["stdout"])
    by_id = {row["id"]: row for row in envelope["tasks"]}
    assert "usage" not in by_id[a] and "usage" not in by_id[b]
    assert "result_path" not in by_id[a] and by_id[a]["result"] == small
    assert Path(by_id[b]["result_path"]).read_text() == large
    assert "tokens" not in envelope["text"]
    verbose = owner.dg("status", a, "--verbose")
    assert "usage" in verbose.json["task"]


def test_single_messages_selection_preserves_stdout_bytes_and_spills_losslessly(
    world: World,
) -> None:
    from delegate.stats import read_output

    owner = world.orchestrator()
    exact = "exact bytes no newline"
    huge = "H" * 2000
    task_id = owner.delegate(f"@say {exact}\n@say {huge}")
    world.settled(task_id)
    before = world.task(task_id).delivery
    raw = owner.dg("messages", task_id, "0", json_output=False)
    assert raw.stdout == exact
    assert world.task(task_id).delivery == before
    spilled = owner.dg("messages", task_id, "1")
    assert list(read_output(world.store.root / "metrics"))[-1]["spilled"] == 1
    assert spilled.json["messages"] == []
    assert "result_path" in spilled.json
    assert Path(spilled.json["result_path"]).read_text() == huge
    multi = owner.dg("messages", task_id, "0:2", json_output=False)
    assert multi.stdout == f"{exact}\n\n{huge}"
    assert exact in multi.stdout


def test_running_limit_names_all_counts_and_waits(world: World) -> None:
    owner = world.orchestrator()
    for _ in range(8):
        owner.delegate("@gate")
    result = owner.dg("start", "fake", input="@say unused")
    assert result.json["error"]["kind"] == "running_limit"
    message = result.json["error"]["message"]
    assert "8 running" in message and "1 requested" in message and "max_running (8)" in message
    assert "0 free" in message
    assert result.json["error"]["next"] == "delivery=push"
    assert "dg wait" not in result.json["error"]["next"]


def test_running_limit_for_an_orchestrator_that_pulls_points_to_wait() -> None:
    from delegate.prompts.render import render_error
    from delegate.types import Refusal

    fields = {"running": "5", "requested": "3", "limit": "6", "free": "1"}
    text = render_error(
        Refusal(kind="running_limit", fields=fields), audience_harness=None, prompts_dir=None
    )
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
    assert "result_path=" in result.stdout


def test_push_status_and_capabilities_do_not_advise_wait(world: World) -> None:
    owner = world.orchestrator()
    task = owner.delegate("@gate")
    assert owner.dg("status", task).json["next"] == ""
    caps = owner.dg("capabilities", "--verbose").json["orchestrator"]
    assert caps["delivery"] == "push"
    assert caps["wait_command"] == ""


def test_claude_delivery_uses_pull_delivery_facts(tmp_path: Path) -> None:
    from delegate.config import Config
    from delegate.harnesses.claude import ClaudeHarness
    from delegate.model import Owner
    from delegate.owner import proc_ref
    from delegate.targets import delivery

    owner = Owner(proc=proc_ref(), harness="claude", session="s", parent_thread=None)
    line = delivery(owner, {"claude": ClaudeHarness(tmp_path)}, ["abcd"], Config())
    assert "delivery=pull" in line
    assert "wait=dg wait" in line
    assert "task_ids=abcd" in line


def test_targets_advertise_late_followups(world: World) -> None:
    result = world.orchestrator().dg("capabilities", "--verbose")
    assert all(target["can_resume"] for target in result.json["targets"])


def test_ended_thread_hint_names_a_fresh_delegation(world: World) -> None:
    owner = world.orchestrator()
    task = owner.delegate("@say done")
    world.settled(task)
    owner.dg("close", task.partition(".")[0])
    world.store.save(replace(world.store.thread(world.task(task).thread_id), native_id=None))
    result = owner.dg("queue", task.partition(".")[0], input="again")
    assert result.json["error"]["next"] == "dg start TARGET --title TITLE --brief-file FILE"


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
    result = owner.dg("usage", json_output=False)
    assert "$0.0000 real" not in result.stdout
    assert "unpriced real" in result.stdout


def test_orchestrator_scratch_is_private_and_collectible(world: World) -> None:
    from dataclasses import replace
    from pathlib import Path

    from delegate.listing import collect
    from delegate.store import proc_adapter, write_atomic

    owner = world.orchestrator()
    first = owner.dg("capabilities", "--verbose").json["orchestrator_scratch"]
    other = world.orchestrator().dg("capabilities", "--verbose").json["orchestrator_scratch"]
    assert first != other
    scratch = Path(first)
    assert scratch.is_dir() and scratch.is_relative_to(world.store.root)
    assert scratch.stat().st_mode & 0o777 == 0o700
    (scratch / "brief.md").write_text("brief")
    assert owner.dg("capabilities", "--verbose").json["orchestrator_scratch"] == first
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
    assert result.json["delivery"].startswith("delivery=push task_ids=")
    assert result.json["next"] == ""
    assert all(task["depth"] == 1 and task["max_depth"] == 2 for task in result.json["tasks"])


def test_unpriced_result_labels_are_explicit() -> None:
    from dataclasses import replace

    from test_machine import TURN

    from delegate.prompts.render import render_delivery
    from delegate.usage import UsageTotals

    task = replace(
        TURN.task, status="completed", result="done", usage=UsageTotals(unpriced_turns=1)
    )
    text = render_delivery(
        [task], budget_bytes=1000, audience_harness=None, prompts_dir=None, verbose=True
    )
    assert "unpriced" in text and "$0.0000" not in text
