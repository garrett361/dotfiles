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
        ReplyCmd(
            call=CallId("reply"),
            task_id=waiting.task.id,
            reply=Answer(request_id=Q1.request_id, text="yes"),
        ),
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
    assert owner.wait_inbox(1)[0]["text"].startswith(f"stall\t{task_id}\t")
    for args in [
        ("wait", task_id, "--timeout", "1"),
        ("wait", "--timeout", "1"),
        ("status", task_id),
    ]:
        result = owner.dg(*args)
        assert result.json["kind"] == "stall"
        assert result.payload["silent_s"] >= 0
    assert owner.dg("group", "workers").json["path"] is None
    world.gate(task_id)
    world.settled(task_id)
    assert world.task(task_id).stall_at is None


@pytest.mark.slow
def test_a_stall_notice_names_the_delegated_task_the_worker_waits_on(world: World) -> None:
    import shlex
    import sys

    world.configure("stall_s = 2")
    owner = world.orchestrator()
    inner = (
        f"echo '@sleep 30' | {shlex.quote(sys.executable)} -m delegate "
        "start fake --title child --json"
    )
    overseer = owner.delegate(f"@shell {inner}\n@say waiting\n@sleep 25", "--max-depth", "2")
    thread = world.task(overseer).thread_id
    world.until(
        lambda: any(
            task.thread_id != thread
            and world.store.thread(task.thread_id).owner.parent_thread == thread
            for task in world.store.tasks().tasks
        )
    )
    child = next(
        task.id
        for task in world.store.tasks().tasks
        if task.thread_id != thread
        and world.store.thread(task.thread_id).owner.parent_thread == thread
    )
    world.until(lambda: world.task(overseer).stall_at is not None)
    notice = owner.wait_inbox(1)[0]
    assert notice["text"].startswith(f"stall\t{overseer}\t")
    waited = owner.dg("wait", overseer)
    [dependency] = waited.payload["waiting_on"]
    assert dependency["task_id"] == child and dependency["age_s"] >= 0


def test_stall_receipts_do_not_accumulate_in_question_history() -> None:
    state, _ = step(TURN, TurnStarted(turn_id="t1"), replace(CAPS, now=1))
    for interval in range(1, 21):
        now = 1 + interval * 600
        state, _ = step(state, IdleTick(now=now), replace(CAPS, now=now))
        state, _ = step(
            state, WaitCmd(call=CallId("wait"), task_id=state.task.id, caller="owner"), CAPS
        )
    assert state.task.seen_requests == ()
    assert dict(state.task.seen_stalls) == {"owner": 12001, "push": 12001}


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


def test_stall_push_waits_for_ready_and_is_delivered_once() -> None:
    caps = replace(CAPS, now=1, completion_ready=False, batch_push=True)
    state, _ = step(TURN, TurnStarted(turn_id="t1"), caps)
    stalled, effects = step(state, IdleTick(now=601), replace(caps, now=601))
    assert not any(isinstance(effect, Push) for effect in effects)
    ready = replace(caps, now=602, completion_ready=True)
    delivered, effects = step(stalled, IdleTick(now=602), ready)
    assert len([effect for effect in effects if isinstance(effect, Push)]) == 1
    _, effects = step(delivered, IdleTick(now=603), replace(ready, now=603))
    assert not any(isinstance(effect, Push) for effect in effects)
    resumed, _ = step(stalled, Message(turn_id="t1", text="back"), ready)
    _, effects = step(resumed, IdleTick(now=603), replace(ready, now=603))
    assert not any(isinstance(effect, Push) for effect in effects)


def test_stall_age_is_fixed_at_detection(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    from pathlib import Path

    from test_store import created

    from delegate.output import observations, push_text, stall_path

    store = world.store
    task = replace(created(store), status="running", last_event_at=1, stall_at=46)
    monkeypatch.setattr("time.time", lambda: 90)
    path = stall_path(store, task)
    assert json.loads(Path(path).read_bytes()) == {
        "silent_s": 45,
        "waiting_on": [],
    }
    child = created(store)
    monkeypatch.setattr(store, "delegated_running", lambda _: (child,))
    assert observations(store, task)[0]["path"] == path
    assert push_text(store, [task]).endswith(f"\t{path}\n")
    renewed = stall_path(store, replace(task, stall_at=91))
    assert json.loads(Path(renewed).read_bytes())["waiting_on"][0]["task_id"] == child.id


def test_unchanged_usage_heartbeat_does_not_reset_silence() -> None:
    from test_live_usage import report

    from delegate.types import UsageUpdated

    event = UsageUpdated(turn_id="t1", usage=report(100))
    state, _ = step(TURN, event, replace(CAPS, now=1))
    repeated, _ = step(state, event, replace(CAPS, now=30))
    assert repeated.task.last_event_at == 1
    advanced, _ = step(repeated, replace(event, usage=report(101)), replace(CAPS, now=31))
    assert advanced.task.last_event_at == 31


@pytest.mark.parametrize("brief,kind", [("@burst 1\n@gate", "message"), ("@gate", "tool")])
@pytest.mark.slow
def test_status_shows_latest_activity(world: World, brief: str, kind: str) -> None:
    owner = world.orchestrator()
    task_id = owner.delegate(brief, "--group", "workers")
    if kind == "tool":
        from delegate.types import ToolCall

        world.started(task_id)
        task = world.task(task_id)
        world.store.append_event(
            task.thread_id, ToolCall(turn_id="t1", name="search", summary="scanning"), task.id
        )
    world.until(
        lambda: any(
            event["type"] in ("Message", "ToolCall")
            for event in world.store.task_events(world.task(task_id))
        )
    )
    assert owner.dg("status", task_id).payload["activity"]["kind"] == kind


@pytest.mark.parametrize("kind", ["started", "usage"])
def test_activity_includes_latest_worker_events(world: World, kind: str) -> None:
    owner = world.orchestrator()
    task_id = owner.delegate("@usage 20 2\n@gate" if kind == "usage" else "@gate")
    world.started(task_id)
    if kind == "usage":
        world.until(lambda: world.task(task_id).usage.input_tokens == 20)
    row = owner.dg("status", task_id).payload
    assert row["activity"]["kind"] == kind
