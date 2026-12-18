import json
import os
import select
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import World
from test_store import created, fresh_task, thread

from delegate.store import EventTail, hostname, is_running, proc_ref
from delegate.types import (
    Approval,
    Event,
    HarnessFailed,
    Message,
    ProcRef,
    Question,
    RequestId,
    Send,
    TaskId,
    ToolCall,
    TurnEnded,
    TurnStarted,
    Usage,
    UsageUpdated,
)

ROOT = Path(__file__).resolve().parents[1]
WATCH_KEYS = ("kind", "task_id", "status", "at", "path", "offset")


def finished(world: World, *, status: str = "completed") -> TaskId:
    task = created(world.store)
    failure = None if status == "completed" else "protocol"
    world.store.save(replace(task, status=status, finished_at=time.time(), failure=failure))
    return task.id


def record(world: World, task_id: TaskId, event: Event | Send) -> None:
    task = world.store.task(task_id)
    world.store.append_event(task.thread_id, event, task.id)


def shown(record: dict) -> bool:
    return record.get("type") in {
        "TurnStarted",
        "TurnEnded",
        "ToolCall",
        "Message",
        "Send",
        "Question",
        "Approval",
        "HarnessFailed",
    }


def dead_ref() -> ProcRef:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        return proc_ref(child.pid)
    finally:
        child.kill()
        child.wait()


def state_snapshot(world: World) -> dict[str, bytes]:
    root = Path(world.env["DG_STATE_DIR"])
    output_metrics = root / "metrics" / "output"
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file() and not path.is_relative_to(output_metrics)
    }


def usage_update(turn: str = "t1") -> UsageUpdated:
    return UsageUpdated(
        turn_id=turn,
        usage=Usage(
            harness="fake",
            model="scripted",
            billing="unknown",
            status="complete",
            input_tokens=1,
            cache_read_tokens=0,
            cache_write_tokens=0,
            output_tokens=1,
            reasoning_tokens=None,
            reported_cost_usd=None,
        ),
    )


def read_line(proc: subprocess.Popen[bytes], timeout: float = 10.0) -> str:
    assert proc.stdout is not None
    ready, _, _ = select.select([proc.stdout], [], [], timeout)
    assert ready, "watch printed no line"
    line = proc.stdout.readline()
    assert line, "watch exited"
    return line.decode()


def watching(world: World, task_id: TaskId, *flags: str) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [sys.executable, "-m", "delegate", "watch", task_id.rpartition(".")[0], "--json", *flags],
        cwd=ROOT,
        env=world.env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )


def lines(ran: subprocess.CompletedProcess[str] | object) -> list[dict[str, object]]:
    stdout = ran.stdout
    return [json.loads(line) for line in stdout.splitlines()]


def test_each_event_is_one_record_with_its_byte_offset(world: World) -> None:
    task_id = finished(world, status="failed")
    record(world, task_id, TurnStarted(turn_id="t1"))
    record(world, task_id, ToolCall(turn_id="t1", name="rg", summary="flush src/"))
    record(world, task_id, Message(turn_id="t1", text="the lock is released\nbefore the flush"))
    record(
        world,
        task_id,
        Question(
            request_id=RequestId("q"),
            turn_id="t1",
            text="which branch?",
            choices=("main",),
        ),
    )
    record(
        world,
        task_id,
        Approval(
            request_id=RequestId("p"),
            turn_id="t1",
            action="shell",
            detail="rm -r build",
        ),
    )
    record(world, task_id, HarnessFailed(kind="crashed"))
    record(world, task_id, TurnEnded(turn_id="t1", outcome="failed", usage=None))

    ran = world.shell().dg("watch", task_id.rpartition(".")[0])
    assert (ran.code, ran.stderr) == (0, "")
    found = lines(ran)
    assert [row["kind"] for row in found] == [
        "turn_started",
        "tool",
        "message",
        "question",
        "approval",
        "failed",
        "turn_ended",
        "result",
    ]
    assert all(tuple(row) == WATCH_KEYS for row in found)
    assert all(row["task_id"] == task_id for row in found)
    assert all(row["status"] is None for row in found[:-1])
    assert (found[-1]["status"], found[-1]["at"], found[-1]["offset"]) == (
        "failed",
        world.task(task_id).finished_at,
        None,
    )

    log = world.store.thread_dir(world.task(task_id).thread_id) / "events.jsonl"
    data = log.read_bytes()
    for row in found[:-1]:
        offset = row["offset"]
        assert isinstance(offset, int) and offset >= 0
        end = data.index(b"\n", offset)
        assert json.loads(data[offset:end])["at"] == row["at"]
        assert row["path"] == str(log)


def test_the_log_record_carries_the_event_fields_verbatim(world: World) -> None:
    task_id = finished(world)
    record(world, task_id, Message(turn_id="t1", text="First\nSecond"))
    record(world, task_id, Send(text="redirect", delivery="steered"))
    record(world, task_id, Send(text="follow", delivery="started"))

    ran = world.shell().dg("watch", task_id.rpartition(".")[0])
    assert ran.code == 0
    found = lines(ran)
    assert [row["kind"] for row in found] == ["message", "steer", "followup", "result"]
    log = Path(found[0]["path"])
    first = json.loads(log.read_bytes()[found[0]["offset"] :].split(b"\n", 1)[0])
    assert first == {
        "type": "Message",
        "at": found[0]["at"],
        "task_id": task_id,
        "turn_id": "t1",
        "text": "First\nSecond",
        "continuation": False,
    }


def test_tsv_escapes_newlines_and_nulls_exactly(world: World) -> None:
    task_id = finished(world)
    record(world, task_id, Message(turn_id="t1", text="First\nSecond"))

    ran = world.shell().dg("watch", task_id.rpartition(".")[0], json_output=False)
    assert (ran.code, ran.stderr) == (0, "")
    log = world.store.thread_dir(world.task(task_id).thread_id) / "events.jsonl"
    data = log.read_bytes()
    end = data.index(b"\n")
    at = json.loads(data[:end])["at"]
    path = world.store.task_dir(task_id) / "result.txt"
    assert ran.stdout == (
        f"message\t{task_id}\t\\N\t{at}\t{log}\t0\nresult\t{task_id}\tcompleted\t{world.task(task_id).finished_at}\t{path}\t\\N\n"
    )


def test_only_the_last_twenty_recorded_events_are_flushed(world: World) -> None:
    task_id = finished(world)
    for index in range(30):
        record(world, task_id, Message(turn_id="t1", text=f"report {index}"))

    ran = world.shell().dg("watch", task_id.rpartition(".")[0])
    assert ran.code == 0
    found = lines(ran)
    assert [row["kind"] for row in found] == ["message"] * 20 + ["result"]
    texts = []
    log = Path(found[0]["path"]).read_bytes()
    for row in found[:-1]:
        offset = row["offset"]
        texts.append(json.loads(log[offset:].split(b"\n", 1)[0])["text"])
    assert texts == [f"report {index}" for index in range(10, 30)]


def test_a_quiet_final_record_is_the_result_path_status_uses(world: World) -> None:
    task_id = finished(world)

    ran = world.shell().dg("watch", task_id.rpartition(".")[0])
    assert (ran.code, ran.stderr) == (0, "")
    [row] = lines(ran)
    assert row == {
        "kind": "result",
        "task_id": task_id,
        "status": "completed",
        "at": world.task(task_id).finished_at,
        "path": str(world.store.task_dir(task_id) / "result.txt"),
        "offset": None,
    }


def test_a_dead_supervisor_is_reported_lost_without_writing_state(world: World) -> None:
    task = replace(created(world.store), status="running", supervisor=dead_ref())
    world.store.save(task)
    before = state_snapshot(world)

    ran = world.shell().dg("watch", task.id.rpartition(".")[0])
    assert (ran.code, ran.stderr) == (0, "")
    [row] = lines(ran)
    assert (row["kind"], row["task_id"], row["status"], row["path"], row["offset"]) == (
        "lost",
        task.id,
        None,
        None,
        None,
    )
    assert isinstance(row["at"], (int, float)) and row["at"] > 0
    assert state_snapshot(world) == before


def test_a_starting_task_without_a_recorded_supervisor_is_not_lost(world: World) -> None:
    task = created(world.store)
    assert task.status == "starting" and task.supervisor is None
    from delegate.listing import watch_lost

    assert not watch_lost(world.store, task)


def test_an_unknown_worker_is_refused_on_stderr(world: World) -> None:
    ran = world.shell().dg("watch", "ffff", json_output=False)
    assert (ran.code, ran.stdout) == (5, "")
    cells = ran.stderr.rstrip("\n").split("\t")
    assert cells[0] == "unknown_worker" and len(cells) == 4


def test_recent_keeps_the_tasks_events_when_a_later_task_fills_the_window(world: World) -> None:
    parent = thread(world.store)
    first = replace(
        fresh_task(world.store.new_task_id(parent.id), parent.id),
        status="completed",
        finished_at=2.5,
    )
    second = replace(
        fresh_task(world.store.new_task_id(parent.id, 2), parent.id),
        status="completed",
        created=3.0,
        finished_at=3.5,
    )
    world.store.create(parent, first, "first", "first")
    world.store.create(parent, second, "second", "second")
    world.store.append_event(parent.id, Message(turn_id="one", text="first report"), first.id)
    for index in range(40):
        world.store.append_event(
            parent.id, Message(turn_id="two", text=f"later {index} " + "x" * 4000), second.id
        )
    tail = EventTail(world.store, first, displayable=shown)
    assert [event["text"] for event in tail.recent()] == ["first report"]


def test_recent_finds_a_record_longer_than_the_window(world: World) -> None:
    task = created(world.store)
    world.store.append_event(
        task.thread_id, Message(turn_id="t1", text="head " + "x" * 70000), task.id
    )
    tail = EventTail(world.store, task, displayable=shown)
    [found] = tail.recent()
    assert found["text"].startswith("head ")


def test_recent_skips_usage_updates_when_counting_the_tail(world: World) -> None:
    task = created(world.store)
    for index in range(20):
        world.store.append_event(
            task.thread_id, Message(turn_id="t1", text=f"report {index}"), task.id
        )
    for _ in range(40):
        world.store.append_event(task.thread_id, usage_update(), task.id)
    tail = EventTail(world.store, task, displayable=shown)
    assert [event["text"] for event in tail.recent()] == [f"report {index}" for index in range(20)]


def test_recent_and_appended_records_carry_their_absolute_byte_offset(world: World) -> None:
    task = created(world.store)
    path = world.store.thread_dir(task.thread_id) / "events.jsonl"
    tail = EventTail(world.store, task, displayable=shown)
    assert tail.recent() == ()
    first = json.dumps(
        {"type": "Message", "at": 2.5, "task_id": task.id, "turn_id": "t1", "text": "early"}
    )
    path.write_bytes((first + "\n").encode())
    [early] = tail.recent()
    assert early["offset"] == 0
    second = json.dumps(
        {"type": "Message", "at": 2.6, "task_id": task.id, "turn_id": "t1", "text": "late"}
    )
    with path.open("a") as file:
        file.write(second + "\n")
    [late] = tail.appended()
    assert late["offset"] == len(first) + 1
    assert late["text"] == "late"
    assert tail.appended() == ()


def test_appended_keeps_a_partial_final_line_for_the_next_read(world: World) -> None:
    task = created(world.store)
    path = world.store.thread_dir(task.thread_id) / "events.jsonl"
    tail = EventTail(world.store, task, displayable=shown)
    assert tail.recent() == ()
    line = json.dumps(
        {
            "type": "Message",
            "at": 2.5,
            "task_id": task.id,
            "turn_id": "t1",
            "text": "late",
        }
    )
    path.write_bytes(line.encode())
    assert tail.appended() == ()
    assert (tail.offset, tail.pending) == (len(line), line.encode())
    path.write_bytes((line + "\n").encode())
    [found] = tail.appended()
    assert found["text"] == "late"
    assert found["offset"] == 0
    assert tail.appended() == ()


def test_events_without_a_task_id_are_ignored(world: World) -> None:
    task = created(world.store)
    path = world.store.thread_dir(task.thread_id) / "events.jsonl"
    path.write_text(json.dumps({"type": "Message", "at": task.created, "text": "other"}) + "\n")
    assert world.store.task_events(task) == []
    assert EventTail(world.store, task).recent() == ()


def test_a_foreign_supervisor_is_not_lost(world: World) -> None:
    from delegate.listing import watch_lost

    supervisor = replace(dead_ref(), host=hostname() + "-elsewhere")
    task = replace(created(world.store, supervisor=supervisor), status="running")
    world.store.save(task)
    assert not watch_lost(world.store, task)


def test_a_dead_supervisor_is_lost(world: World) -> None:
    from delegate.listing import watch_lost

    task = replace(created(world.store, supervisor=dead_ref()), status="running")
    world.store.save(task)
    assert watch_lost(world.store, task)


def test_a_live_latest_supervisor_keeps_an_older_task_from_being_lost(world: World) -> None:
    from delegate.listing import watch_lost

    task = replace(created(world.store, supervisor=dead_ref()), status="running")
    world.store.save(task)
    later = replace(
        fresh_task(world.store.new_task_id(task.thread_id, 2), task.thread_id),
        supervisor=proc_ref(),
        created=task.created + 1,
    )
    world.store.save(later)
    assert not watch_lost(world.store, task)


def test_watch_exits_zero_and_silent_on_ctrl_c(world: World) -> None:
    task = replace(created(world.store), status="running")
    world.store.save(task)
    world.store.append_event(task.thread_id, TurnStarted(turn_id="t1"), task.id)
    proc = watching(world, task.id)
    try:
        [first] = [json.loads(line) for line in read_line(proc).splitlines()]
        assert first["kind"] == "turn_started"
        proc.send_signal(signal.SIGINT)
        assert proc.wait(timeout=10) == 0
        out = proc.stdout.read().decode() if proc.stdout is not None else ""
        err = proc.stderr.read().decode() if proc.stderr is not None else ""
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert (out, err) == ("", "")


@pytest.mark.slow
def test_watch_follows_appended_events_until_the_task_settles(world: World) -> None:
    owner = world.orchestrator()
    task_id = owner.delegate("@gate")
    world.started(task_id)
    proc = watching(world, TaskId(task_id))
    try:
        [started] = [json.loads(line) for line in read_line(proc).splitlines()]
        assert started["kind"] == "turn_started"
        task = world.task(task_id)
        world.store.append_event(
            task.thread_id, ToolCall(turn_id="t1", name="rg", summary="flush src/"), task.id
        )
        [tool] = [json.loads(line) for line in read_line(proc).splitlines()]
        assert tool["kind"] == "tool" and tool["offset"] > started["offset"]
        world.gate(task_id)
        while (row := json.loads(read_line(proc)))["kind"] != "result":
            assert row["kind"] in {"message", "turn_ended"}
        assert row["status"] == "completed"
        assert (row["offset"], row["at"]) == (None, world.task(task_id).finished_at)
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    settled = world.task(task_id)
    assert settled.status == "completed"
    assert settled.delivery != "read"


@pytest.mark.slow
def test_watch_reports_steers_and_follow_ups_for_their_task(world: World) -> None:
    owner = world.orchestrator()
    first = owner.delegate("@gate\n@say first")
    world.started(first)
    steered = owner.dg("steer", first.rpartition(".")[0], input="also check shutdown")
    assert (steered.code, steered.json["outcome"]) == (0, "steered")
    world.until(
        lambda: any(
            event.get("type") == "Send" for event in world.store.task_events(world.task(first))
        )
    )
    [send] = [
        event for event in world.store.task_events(world.task(first)) if event.get("type") == "Send"
    ]
    assert send["text"].endswith("also check shutdown")
    assert (send["delivery"], send["task_id"]) == ("steered", first)
    world.gate(first)
    assert world.settled(first).status == "completed"
    first_view = owner.dg("watch", first.rpartition(".")[0])
    first_rows = [json.loads(line) for line in first_view.stdout.splitlines()]
    assert [row["kind"] for row in first_rows].count("steer") == 1
    second = owner.dg("queue", first.rpartition(".")[0], input="@say second").json["task_id"]
    world.settled(second)
    [follow] = [
        event
        for event in world.store.task_events(world.task(second))
        if event.get("type") == "Send"
    ]
    assert follow["text"].endswith("@say second")
    assert (follow["delivery"], follow["task_id"]) == ("started", second)
    second_view = owner.dg("watch", second.rpartition(".")[0])
    second_rows = [json.loads(line) for line in second_view.stdout.splitlines()]
    assert [row["kind"] for row in second_rows].count("followup") == 1
    assert "steer" not in {row["kind"] for row in second_rows}
    assert all(
        event.get("text") != "@say second" for event in world.store.task_events(world.task(first))
    )


@pytest.mark.slow
def test_watch_reports_a_lost_task_without_writing_its_state(world: World) -> None:
    owner = world.orchestrator()
    task_id = owner.delegate("@gate")
    world.started(task_id)
    supervisor = world.task(task_id).supervisor
    assert supervisor is not None
    os.kill(supervisor.pid, signal.SIGKILL)
    world.until(lambda: not is_running(supervisor))
    before = state_snapshot(world)
    proc = watching(world, TaskId(task_id))
    try:
        while (row := json.loads(read_line(proc, timeout=5.0)))["kind"] != "lost":
            assert row["kind"] in {"turn_started", "tool", "message"}
        assert (row["status"], row["path"], row["offset"]) == (None, None, None)
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert state_snapshot(world) == before
