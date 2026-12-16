import asyncio
import io
import json
import shlex
import sys
import time
from collections.abc import Callable

import pytest
from conftest import World

from delegate.control import (
    CONTROL_VERSION,
    CancelRequest,
    CloseRequest,
    NoteRequest,
    Response,
    SendRequest,
    WaitRequest,
    call,
    encode,
    socket_path,
    version_refusal,
)
from delegate.delegate import note
from delegate.machine import Effect, Input, NoteCmd, Record, SendCmd, ThreadState
from delegate.model import Owner, Task
from delegate.store import Store
from delegate.supervisor import Deps, Shell, supervise
from delegate.types import CallId, Event, Note, Refusal, Send, TaskId, ThreadId


def shell_note(text: str) -> str:
    return shlex.join([sys.executable, "-m", "delegate", "note", text, "--json"])


def notes_in(world: World, task_id: str) -> list[dict]:
    task = world.task(task_id)
    return [event for event in world.store.thread_events(task.thread_id) if event["type"] == "Note"]


def wait_note(world: World, task_id: str) -> dict:
    deadline = time.monotonic() + 15
    while not (found := notes_in(world, task_id)):
        assert time.monotonic() < deadline, world.thread_file(task_id, "events.jsonl")
        time.sleep(0.02)
    return found[-1]


def worker_owner(store: Store, task: Task) -> Owner:
    thread = store.thread(task.thread_id)
    return Owner(proc=thread.owner.proc, harness="fake", parent_thread=thread.id)


def in_process(world: World, brief: str, clock: Callable[[], float]) -> tuple[Store, Deps, Task]:
    from test_failure_paths import in_process as prepared

    return prepared(world, brief, clock)


async def until(check: Callable[[], bool], timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not check():
        assert time.monotonic() < deadline
        await asyncio.sleep(0.01)


def test_a_leaf_worker_records_a_note_on_its_task(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate(f"@shell {shell_note('step one')}\n@gate")
    world.started(task_id)
    event = wait_note(world, task_id)
    assert (event["task_id"], event["text"]) == (task_id, "step one")
    assert world.task(task_id).status == "running"
    orchestrator.dg("cancel", task_id)
    world.settled(task_id)


def test_a_follow_up_session_notes_the_follow_up_task(world: World) -> None:
    orchestrator = world.orchestrator()
    first = orchestrator.delegate(f"@shell {shell_note('first')}\n@say first")
    world.settled(first)
    sent = orchestrator.dg("send", first, input=f"@shell {shell_note('second')}\n@say second")
    assert sent.code == 0, sent
    second = sent.json["task_id"]
    world.settled(second)
    found = [(event["task_id"], event["text"]) for event in notes_in(world, first)]
    assert found == [(first, "first"), (second, "second")]


def test_a_note_after_settlement_is_refused_against_the_settled_task(world: World) -> None:
    store, deps, task = in_process(world, "@say done", time.time)
    thread_id = task.thread_id

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            running = group.create_task(supervise(thread_id, deps))
            await until(lambda: store.task(task.id).status == "completed")
            response = await call(
                socket_path(store.root, thread_id, deps.environ),
                NoteRequest(text="late", note_id="a" * 32),
            )
            assert response.refusal is not None
            assert response.refusal.kind == "note_no_task"
            assert response.refusal.fields == {"task_id": task.id}
            assert store.task(task.id).status == "completed"
            await call(socket_path(store.root, thread_id, deps.environ), CloseRequest())
            await running

    asyncio.run(scenario())


def test_an_active_note_is_written_before_the_caller_is_answered(world: World) -> None:
    store, deps, task = in_process(world, "@gate", time.time)
    thread_id = task.thread_id

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            running = group.create_task(supervise(thread_id, deps))
            await until(lambda: store.task(task.id).status == "running")
            response = await call(
                socket_path(store.root, thread_id, deps.environ),
                NoteRequest(text="step two", note_id="b" * 32),
            )
            assert response.task is not None
            assert response.task.id == task.id
            [event] = [event for event in store.thread_events(thread_id) if event["type"] == "Note"]
            assert (event["task_id"], event["text"]) == (task.id, "step two")
            await call(socket_path(store.root, thread_id, deps.environ), CancelRequest())
            await running
            assert store.task(task.id).status == "cancelled"

    asyncio.run(scenario())


def test_a_failed_note_write_is_refused_and_never_fails_the_task(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, deps, task = in_process(world, "@gate", time.time)
    thread_id = task.thread_id
    original = store.append_event

    def append_event(
        thread_id: ThreadId, event: Event | Send, task_id: TaskId | None = None
    ) -> None:
        if isinstance(event, Note):
            raise OSError("note")
        original(thread_id, event, task_id)

    monkeypatch.setattr(store, "append_event", append_event)

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            running = group.create_task(supervise(thread_id, deps))
            await until(lambda: store.task(task.id).status == "running")
            response = await call(
                socket_path(store.root, thread_id, deps.environ),
                NoteRequest(text="dropped", note_id="c" * 32),
            )
            assert response.refusal is not None
            assert response.refusal.kind == "note_unrecorded"
            assert store.task(task.id).status == "running"
            assert not [
                event for event in store.thread_events(thread_id) if event["type"] == "Note"
            ]
            await call(socket_path(store.root, thread_id, deps.environ), CancelRequest())
            await running
            assert store.task(task.id).status == "cancelled"

    asyncio.run(scenario())


def test_a_note_write_that_landed_before_an_error_is_reported_recorded(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, deps, task = in_process(world, "@gate", time.time)
    thread_id = task.thread_id
    thread = store.thread(thread_id)
    original = store.append_event

    def append_then_fail(
        thread: ThreadId, event: Event | Send, task_id: TaskId | None = None
    ) -> None:
        original(thread, event, task_id)
        if isinstance(event, Note) and event.note_id is not None:
            raise OSError("after write")

    monkeypatch.setattr(store, "append_event", append_then_fail)

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            running = group.create_task(supervise(thread_id, deps))
            await until(lambda: store.task(task.id).status == "running")
            found = await note(store, thread, "landed", environ=world.env)
            assert isinstance(found, Task)
            assert found.id == task.id
            await call(socket_path(store.root, thread_id, deps.environ), CancelRequest())
            await running

    asyncio.run(scenario())
    notes = [event for event in store.thread_events(thread_id) if event["type"] == "Note"]
    assert [(event["task_id"], event["text"]) for event in notes] == [(task.id, "landed")]


def test_a_note_whose_lock_stays_held_is_reported_uncertain(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    import delegate.delegate as delegate_module

    store, _, task = in_process(world, "@gate", time.time)
    thread = store.thread(task.thread_id)
    note_id = "e" * 32
    monkeypatch.setattr(delegate_module, "NOTE_LOCK_S", 0.05)
    held = threading.Event()
    release = threading.Event()

    def hold() -> None:
        with store.note_lock(thread.id):
            held.set()
            release.wait(5)

    writer = threading.Thread(target=hold)
    writer.start()
    assert held.wait(5)
    try:
        result = delegate_module.settle_note(store, thread, note_id)
    finally:
        release.set()
        writer.join()
    assert result == Refusal(kind="note_uncertain", fields={})
    assert not [event for event in store.thread_events(thread.id) if event["type"] == "Note"]


def test_an_unreachable_supervisor_refuses_a_note(world: World) -> None:
    store, _, task = in_process(world, "unused", time.time)
    thread = store.thread(task.thread_id)
    refused = asyncio.run(note(store, thread, "late", environ=world.env))
    assert refused == Refusal(kind="note_unrecorded", fields={})


def test_a_control_version_reply_refuses_a_note(world: World) -> None:
    store, _, task = in_process(world, "unused", time.time)
    thread = store.thread(task.thread_id)

    async def scenario() -> Refusal:
        path = socket_path(store.root, thread.id, world.env)

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            await reader.readline()
            writer.write(encode(version_refusal()))
            await writer.drain()
            writer.close()

        server = await asyncio.start_unix_server(handle, path=str(path))
        try:
            return await note(store, thread, "late", environ=world.env)
        finally:
            server.close()
            await server.wait_closed()

    assert asyncio.run(scenario()) == Refusal(kind="note_unrecorded", fields={})


def test_a_note_timeout_refuses_without_waiting_for_the_supervisor(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    import delegate.delegate as delegate_module

    store, _, task = in_process(world, "unused", time.time)
    thread = store.thread(task.thread_id)
    monkeypatch.setattr(delegate_module, "NOTE_TIMEOUT_S", 0.05)

    async def scenario() -> Refusal:
        path = socket_path(store.root, thread.id, world.env)
        finished = asyncio.Event()

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            await finished.wait()
            writer.close()

        server = await asyncio.start_unix_server(handle, path=str(path))
        try:
            return await note(store, thread, "late", environ=world.env)
        finally:
            finished.set()
            server.close()
            await server.wait_closed()

    assert asyncio.run(scenario()) == Refusal(kind="note_unrecorded", fields={})


def test_a_drained_note_is_written_and_answered(world: World) -> None:
    store, deps, task = in_process(world, "@gate", time.time)
    thread = store.thread(task.thread_id)

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            shell = Shell(thread, deps, group, io.StringIO())
            call_id = CallId("note")
            future: asyncio.Future = asyncio.get_running_loop().create_future()
            shell.calls[call_id] = future
            shell.inputs.put_nowait(NoteCmd(call=call_id, text="drained"))
            await shell.drain(ThreadState(phase="running", task=task))
            response = await future
            assert response.task is not None and response.task.id == task.id
            assert [event for event in store.thread_events(thread.id) if event["type"] == "Note"]

    asyncio.run(scenario())


NOTE_TEXT = [("", "note_empty"), ("one\ntwo", "note_newline"), ("x" * 201, "note_too_long")]


@pytest.mark.parametrize(("text", "kind"), NOTE_TEXT)
def test_invalid_note_text_is_read_only(
    world: World,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    text: str,
    kind: str,
) -> None:
    from test_failfast import local_cli, snapshot

    store, _, task = in_process(world, "unused", time.time)
    owner = worker_owner(store, task)
    before = snapshot(world)
    code, result = local_cli(world, ("note", text), monkeypatch, capsys, owner=owner)
    assert code == 5, result
    assert result["error"]["kind"] == kind
    assert snapshot(world) == before


def test_a_root_orchestrator_and_a_plain_shell_are_refused(world: World) -> None:
    root = world.orchestrator().dg("note", "step")
    assert root.code == 5, root
    assert root.json["error"]["kind"] == "note_root"
    plain = world.shell().dg("note", "step")
    assert plain.code == 5, plain
    assert plain.json["error"]["kind"] == "note_plain"


def test_hidden_ancestry_is_refused(
    world: World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from test_failfast import local_cli, snapshot

    _store, _, task = in_process(world, "unused", time.time)
    refusal = Refusal(kind="lineage_mismatch", fields={"thread_id": task.thread_id})
    before = snapshot(world)
    code, result = local_cli(world, ("note", "step"), monkeypatch, capsys, owner=refusal)
    assert code == 5, result
    assert result["error"]["kind"] == "note_hidden"
    assert task.thread_id in result["error"]["message"]
    assert snapshot(world) == before


def test_a_leaf_worker_runs_the_cli_and_records_its_note(
    world: World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from test_failfast import local_cli

    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@gate")
    world.started(task_id)
    store = world.store
    owner = worker_owner(store, store.task(TaskId(task_id)))
    code, result = local_cli(world, ("note", "through cli"), monkeypatch, capsys, owner=owner)
    assert code == 0, result
    assert result["task_id"] == task_id
    event = wait_note(world, task_id)
    assert (event["task_id"], event["text"]) == (task_id, "through cli")
    assert world.task(task_id).status == "running"
    orchestrator.dg("cancel", task_id)
    world.settled(task_id)


def test_status_shows_the_latest_note(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate(f"@shell {shell_note('halfway')}\n@say done")
    world.settled(task_id)
    human = orchestrator.dg("status", task_id, json_output=False)
    assert "note: halfway" in human.stdout
    envelope = orchestrator.dg("status", task_id)
    assert envelope.json["note"] == "halfway"


def test_ls_shows_notes_for_unsettled_tasks_only(world: World) -> None:
    orchestrator = world.orchestrator()
    running = orchestrator.delegate(f"@shell {shell_note('working')}\n@gate")
    world.started(running)
    wait_note(world, running)
    done = orchestrator.delegate(f"@shell {shell_note('finished')}\n@say done")
    world.settled(done)
    human = orchestrator.dg("ls", json_output=False)
    assert "note: working" in human.stdout
    assert "note: finished" not in human.stdout
    rows = {row["task_id"]: row for row in orchestrator.dg("ls").json["tasks"]}
    assert rows[running]["note"] == "working"
    assert rows[done]["note"] is None
    orchestrator.dg("cancel", running)
    world.settled(running)


def test_wait_attaches_a_note_to_a_failed_result(world: World) -> None:
    orchestrator = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    task_id = orchestrator.delegate(f"@shell {shell_note('dying')}\n@fail")
    world.settled(task_id)
    ran = world.shell().dg("wait", task_id, json_output=False)
    assert "note: dying" in ran.stdout
    assert "[failed]" in ran.stdout


def test_wait_does_not_attach_a_note_to_a_completed_result(world: World) -> None:
    orchestrator = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    task_id = orchestrator.delegate(f"@shell {shell_note('done note')}\n@say done")
    world.settled(task_id)
    ran = world.shell().dg("wait", task_id, json_output=False)
    assert "done note" not in ran.stdout
    assert "done" in ran.stdout


def test_wait_attaches_a_note_to_a_question_and_an_approval(world: World) -> None:
    orchestrator = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    question = orchestrator.delegate(f"@shell {shell_note('asking')}\n@ask ready?")
    approval = orchestrator.delegate(f"@shell {shell_note('approving')}\n@approve deploy")
    world.until(lambda: world.task(question).status == "waiting")
    world.until(lambda: world.task(approval).status == "waiting")
    asked = world.shell().dg("wait", question, json_output=False)
    assert "note: asking" in asked.stdout and "ready?" in asked.stdout
    approved = world.shell().dg("wait", approval, json_output=False)
    assert "note: approving" in approved.stdout and "deploy" in approved.stdout
    orchestrator.dg("cancel", question)
    orchestrator.dg("cancel", approval)
    world.settled(question)
    world.settled(approval)


def test_wait_attaches_a_note_to_a_stall(world: World) -> None:
    world.configure("stall_s = 1")
    orchestrator = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    task_id = orchestrator.delegate(f"@shell {shell_note('stuck')}\n@gate")
    world.started(task_id)
    wait_note(world, task_id)
    world.until(lambda: world.task(task_id).stall_at is not None)
    ran = world.shell().dg("wait", task_id, json_output=False)
    assert "note: stuck" in ran.stdout
    orchestrator.dg("cancel", task_id)
    world.settled(task_id)


def test_another_tasks_note_never_rides_on_a_wake_up(world: World) -> None:
    orchestrator = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    noted = orchestrator.delegate(f"@shell {shell_note('secret')}\n@say noted")
    world.settled(noted)
    target = orchestrator.delegate("@fail")
    world.settled(target)
    ran = world.shell().dg("wait", target, json_output=False)
    assert "secret" not in ran.stdout


def test_a_note_does_not_wake_a_wait(world: World) -> None:
    store, deps, task = in_process(world, "@gate", time.time)
    thread_id = task.thread_id

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            running = group.create_task(supervise(thread_id, deps))
            await until(lambda: store.task(task.id).status == "running")
            path = socket_path(store.root, thread_id, deps.environ)
            waiter = group.create_task(call(path, WaitRequest(task_id=task.id)))
            await asyncio.sleep(0.2)
            assert not waiter.done()
            waiting = await call(path, NoteRequest(text="still working", note_id="d" * 32))
            assert waiting.task is not None
            await asyncio.sleep(0.1)
            assert not waiter.done()
            await call(path, CancelRequest())
            response = await waiter
            assert response.task is not None and response.task.status == "cancelled"
            await running

    asyncio.run(scenario())


def test_supervisor_pushes_carry_the_note_on_a_question_and_a_failure(world: World) -> None:
    orchestrator = world.orchestrator()
    asked = orchestrator.delegate(f"@shell {shell_note('push asking')}\n@ask ready?")
    failed = orchestrator.delegate(f"@shell {shell_note('push failing')}\n@fail")
    world.until(lambda: world.task(asked).status == "waiting")
    world.settled(failed)
    pushed = "\n".join(entry["text"] for entry in orchestrator.wait_inbox(2))
    assert "push asking" in pushed
    assert "push failing" in pushed


def test_a_completion_push_never_carries_a_note(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate(f"@shell {shell_note('quiet note')}\n@say done")
    world.settled(task_id)
    [pushed] = [entry["text"] for entry in orchestrator.wait_inbox(1)]
    assert "quiet note" not in pushed
    assert "done" in pushed


def test_mcp_status_and_wait_carry_notes(world: World) -> None:
    from test_mcp import call, connected

    orchestrator = world.orchestrator()
    failed = orchestrator.delegate(f"@shell {shell_note('mcp fail')}\n@fail")
    done = orchestrator.delegate(f"@shell {shell_note('mcp done')}\n@say done")
    world.settled(failed)
    world.settled(done)

    async def scenario() -> tuple[dict, dict, dict]:
        async with connected(world) as client:
            failed_status = await call(client, "task_status", taskId=failed)
            done_status = await call(client, "task_status", taskId=done)
            waited = await call(client, "wait", taskIds=[done])
            return failed_status, done_status, waited

    failed_status, done_status, waited = asyncio.run(scenario())
    assert failed_status["note"] == "mcp fail"
    assert done_status["note"] == "mcp done"
    assert waited["tasks"][0]["note"] is None


def test_mcp_wait_never_carries_a_note_for_a_cancelled_stall(world: World) -> None:
    from test_mcp import call as mcp_call
    from test_mcp import connected

    world.configure("stall_s = 1")
    orchestrator = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    running = orchestrator.delegate(f"@shell {shell_note('still working')}\n@gate")
    cancelled = orchestrator.delegate(f"@shell {shell_note('stale note')}\n@gate")
    world.started(running)
    world.started(cancelled)
    wait_note(world, running)
    wait_note(world, cancelled)
    world.until(lambda: world.task(running).stall_at is not None)
    world.until(lambda: world.task(cancelled).stall_at is not None)
    orchestrator.dg("cancel", cancelled)
    world.settled(cancelled)
    assert world.task(cancelled).stall_at is not None

    async def scenario() -> tuple[dict, dict]:
        async with connected(world) as client:
            alive = await mcp_call(client, "wait", taskIds=[running])
            gone = await mcp_call(client, "wait", taskIds=[cancelled])
            return alive, gone

    alive, gone = asyncio.run(scenario())
    assert alive["tasks"][0]["note"] == "still working"
    assert alive["tasks"][0]["silentSince"] is not None
    assert gone["tasks"][0]["note"] is None
    orchestrator.dg("cancel", running)
    world.settled(running)


def test_a_timed_out_queued_note_is_never_written(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    import delegate.delegate as delegate_module

    store, deps, task = in_process(world, "@gate", time.time)
    thread_id = task.thread_id
    thread = store.thread(thread_id)
    monkeypatch.setattr(delegate_module, "NOTE_TIMEOUT_S", 0.1)
    real_carry_out = Shell.carry_out
    entered = asyncio.Event()
    release = asyncio.Event()

    async def gated(self: Shell, effect: Effect, state: ThreadState, item: Input) -> None:
        if isinstance(effect, Record) and isinstance(item, SendCmd) and not entered.is_set():
            entered.set()
            await release.wait()
        await real_carry_out(self, effect, state, item)

    monkeypatch.setattr(Shell, "carry_out", gated)

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            running = group.create_task(supervise(thread_id, deps))
            await until(lambda: store.task(task.id).status == "running")
            path = socket_path(store.root, thread_id, deps.environ)
            queued = group.create_task(call(path, SendRequest(text="@say after", mode="queue")))
            await asyncio.wait_for(entered.wait(), 5)
            refused = await note(store, thread, "dropped", environ=world.env)
            assert refused == Refusal(kind="note_unrecorded", fields={})
            release.set()
            sent = await queued
            assert sent.sent is not None
            followup = sent.sent.task_id
            log = store.thread_dir(thread_id) / "supervisor.log"
            await until(lambda: "input=NoteCmd" in log.read_text())
            world.gate(task.id)
            await until(lambda: store.task(followup).status == "completed")
            await call(path, CancelRequest())
            await running

    asyncio.run(scenario())
    assert not [
        event
        for event in store.thread_events(thread_id)
        if event["type"] == "Note" and event["text"] == "dropped"
    ]


def test_a_lost_ack_after_append_reports_the_recorded_note(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    import delegate.delegate as delegate_module

    store, deps, task = in_process(world, "@gate", time.time)
    thread_id = task.thread_id
    thread = store.thread(thread_id)
    monkeypatch.setattr(delegate_module, "NOTE_TIMEOUT_S", 0.1)
    real_answer = Shell.answer
    dropped: list[CallId] = []

    def drop_note_answer(self: Shell, call_id: CallId, reply: Response) -> bool:
        if not dropped and reply.task is not None and reply.task.id == task.id:
            dropped.append(call_id)
            return False
        return real_answer(self, call_id, reply)

    monkeypatch.setattr(Shell, "answer", drop_note_answer)

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            running = group.create_task(supervise(thread_id, deps))
            await until(lambda: store.task(task.id).status == "running")
            found = await note(store, thread, "kept", environ=world.env)
            assert isinstance(found, Task)
            assert found.id == task.id
            assert len(dropped) == 1
            await call(socket_path(store.root, thread_id, deps.environ), CancelRequest())
            await running

    asyncio.run(scenario())
    notes = [event for event in store.thread_events(thread_id) if event["type"] == "Note"]
    assert [(event["task_id"], event["text"]) for event in notes] == [(task.id, "kept")]


def test_a_drained_revoked_note_is_refused(world: World) -> None:
    store, deps, task = in_process(world, "@gate", time.time)
    thread = store.thread(task.thread_id)
    note_id = "a" * 32
    store.revoke_note(thread.id, note_id)

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            shell = Shell(thread, deps, group, io.StringIO())
            call_id = CallId("note")
            future: asyncio.Future = asyncio.get_running_loop().create_future()
            shell.calls[call_id] = future
            shell.inputs.put_nowait(NoteCmd(call=call_id, text="dropped", note_id=note_id))
            await shell.drain(ThreadState(phase="running", task=task))
            response = await future
            assert response.refusal == Refusal(kind="note_unrecorded", fields={})
            assert not [
                event for event in store.thread_events(thread.id) if event["type"] == "Note"
            ]

    asyncio.run(scenario())


def test_a_note_request_without_an_id_is_refused(world: World) -> None:
    store, deps, task = in_process(world, "@gate", time.time)
    thread_id = task.thread_id

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            running = group.create_task(supervise(thread_id, deps))
            await until(lambda: store.task(task.id).status == "running")
            path = socket_path(store.root, thread_id, deps.environ)
            reader, writer = await asyncio.open_unix_connection(str(path))
            writer.write(
                json.dumps(
                    {"protocol_version": CONTROL_VERSION, "op": "note", "text": "old"}
                ).encode()
                + b"\n"
            )
            await writer.drain()
            assert await reader.readline() == b""
            writer.close()
            await call(path, CancelRequest())
            await running

    asyncio.run(scenario())
    assert not [event for event in store.thread_events(thread_id) if event["type"] == "Note"]
