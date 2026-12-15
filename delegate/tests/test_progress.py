from dataclasses import replace

import pytest
from conftest import World
from test_machine import APPROVING, CAPS, Q1, TURN, WAITING

from delegate.machine import IdleTick, Notify, Push, Record, ReplyCmd, ThreadState, WaitCmd, step
from delegate.types import Answer, CallId, Message, TurnStarted


@pytest.mark.parametrize(
    "state", [TURN, WAITING, APPROVING], ids=["running", "question", "approval"]
)
def test_stall_table(state: ThreadState) -> None:
    started, _ = step(state, TurnStarted(turn_id="t1"), replace(CAPS, now=10))
    assert started.task.last_event_at == 10
    before, effects = step(started, IdleTick(now=609), replace(CAPS, now=609))
    assert not effects
    after, effects = step(before, IdleTick(now=610), replace(CAPS, now=610))
    if state.task.status == "waiting":
        assert after.task.stall_at is None
        assert not effects
    else:
        assert after.task.stall_at == 610
        assert any(isinstance(effect, Push) for effect in effects)
        same, effects = step(after, IdleTick(now=611), replace(CAPS, now=611))
        assert same == after and not effects
        again, effects = step(same, IdleTick(now=1210), replace(CAPS, now=1210))
        assert again.task.stall_at == 1210
        assert any(isinstance(effect, Push) for effect in effects)
        resumed, effects = step(again, Message(turn_id="t1", text="back"), replace(CAPS, now=1211))
        assert resumed.task.stall_at is None
        assert resumed.task.last_event_at == 1211
        assert any(isinstance(effect, Record) for effect in effects)


def test_answer_resets_silence() -> None:
    waiting, _ = step(WAITING, TurnStarted(turn_id="t1"), replace(CAPS, now=1))
    resumed, _ = step(
        waiting,
        ReplyCmd(call=CallId("reply"), reply=Answer(request_id=Q1.request_id, text="yes")),
        replace(CAPS, now=1000),
    )
    assert resumed.task.last_event_at == 1000
    after, effects = step(resumed, IdleTick(now=1001), replace(CAPS, now=1001))
    assert after.task.stall_at is None and not effects


def test_wait_receives_stall_once_per_interval() -> None:
    state, _ = step(TURN, TurnStarted(turn_id="t1"), replace(CAPS, now=1))
    state, _ = step(state, IdleTick(now=601), replace(CAPS, now=601))
    command = WaitCmd(call=CallId("wait"), task_id=state.task.id, caller="owner")
    delivered, effects = step(state, command, CAPS)
    assert any(isinstance(effect, Notify) for effect in effects)
    waiting, effects = step(delivered, command, CAPS)
    assert not effects
    assert waiting.waiters


@pytest.mark.slow
def test_stall_reaches_push_wait_status_and_group(world: World) -> None:
    world.configure("stall_s = 0.1")
    owner = world.orchestrator()
    task_id = owner.delegate("@gate\n@say done", "--group", "workers")
    world.started(task_id)
    world.until(lambda: world.task(task_id).stall_at is not None)
    assert any("silent" in entry["text"] for entry in owner.wait_inbox(1))
    for args in [("wait", task_id, "--timeout", "1"), ("wait", "--timeout", "1")]:
        result = owner.dg(*args)
        assert not result.json["timed_out"]
        assert "silent" in result.json["text"]
    for args in [("status", task_id), ("ls",), ("ls", "--group", "workers")]:
        result = owner.dg(*args, json_output=False)
        assert "silent 0m" in result.stdout
    world.gate(task_id)
    world.settled(task_id)
    assert world.task(task_id).stall_at is None


def test_stall_receipts_do_not_accumulate_in_question_history() -> None:
    state, _ = step(TURN, TurnStarted(turn_id="t1"), replace(CAPS, now=1))
    for interval in range(1, 21):
        now = 1 + interval * 600
        state, _ = step(state, IdleTick(now=now), replace(CAPS, now=now))
        state, _ = step(
            state, WaitCmd(call=CallId("wait"), task_id=state.task.id, caller="owner"), CAPS
        )
    assert state.task.seen_requests == ()
    assert state.task.seen_stalls == (("owner", 12001),)


def test_target_stall_interval_overrides_global_limit(world: World) -> None:
    from pathlib import Path

    world.configure("stall_s = 1200")
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(
        config.read_text().replace("[targets.fake]\n", "[targets.fake]\nstall_s = 0.1\n")
    )
    owner = world.orchestrator()
    task_id = owner.delegate("@gate")
    world.started(task_id)
    world.until(lambda: world.task(task_id).stall_at is not None, timeout_s=2)
