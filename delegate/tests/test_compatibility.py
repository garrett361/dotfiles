import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from conftest import World

from delegate.control import CloseRequest, call
from delegate.store import NotFound, Store
from delegate.types import RequestId, TaskId, ThreadId


def test_every_request_round_trips_through_the_current_adapter(tmp_path: Path) -> None:
    from test_store import created

    from delegate.control import (
        CancelRequest,
        CloseRequest,
        ReownRequest,
        ReplyRequest,
        SendRequest,
        WaitRequest,
        WatchRequest,
        encode,
        request_adapter,
    )

    store = Store(tmp_path)
    thread = store.thread(created(store).thread_id)
    assert thread.owner.parent_thread is None
    requests = [
        SendRequest(task_id="a41c", text="hello", delivery="queue"),
        SendRequest(task_id="a41c", text="hello", delivery="queue", schema={"type": "object"}),
        ReplyRequest(task_id=TaskId("a41c"), request_id=RequestId("r1")),
        CancelRequest(task_id="a41c"),
        WaitRequest(task_id=TaskId("1234")),
        CloseRequest(),
        ReownRequest(thread=thread),
        WatchRequest(task_id=TaskId("1234")),
    ]
    for request in requests:
        raw = json.loads(encode(request))
        raw.pop("protocol_version")
        assert request_adapter().validate_python(raw) == request


def test_ls_includes_old_bare_task_ids(world: World) -> None:
    from test_store import fresh_task, thread

    from delegate.waiting import outstanding

    store = world.store
    owner = world.orchestrator()
    first = owner.delegate("@say done")
    worker = thread(store, store.thread(world.settled(first).thread_id).owner)
    task = fresh_task(TaskId("a1b2"), worker.id)
    (store.tasks_dir / task.id).mkdir()
    store.create(worker, task, "old", "old")
    path = store.thread_dir(worker.id) / "thread.json"
    record = json.loads(path.read_text())
    del record["next_task"]
    path.write_text(json.dumps(record))

    listing = world.shell().dg("ls").json
    assert "a1b2" in [row["task_id"] for row in listing["tasks"]]

    assert task.id not in outstanding(store, worker.owner)
    with store.lock(worker.owner):
        store.join_group(worker.owner, "old", task.id)
    assert owner.dg("cancel", "--group", "old").json["tasks"] == []


@pytest.mark.parametrize("record", ["task", "thread"])
def test_unreadable_history_is_skipped(world: World, record: str) -> None:
    owner = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    good, bad = (owner.delegate("@say done") for _ in range(2))
    task = world.settled(bad)
    assert owner.dg("close", bad.rpartition(".")[0]).code == 0
    folder = (
        world.store.task_dir(task.id)
        if record == "task"
        else world.store.thread_dir(task.thread_id)
    )
    (folder / f"{record}.json").write_text("{")
    listing = owner.dg("ls").json
    assert [row["task_id"] for row in listing["tasks"]] == [good]
    assert listing["unreadable"] == [bad]
    wrong = owner.dg("cancel", bad.replace("fake.", "wrong."))
    assert wrong.json["error"]["next"] == f"dg cancel {bad}"
    assert [row["id"] for row in owner.dg("wait", good, bad, "--all").json["tasks"]] == [good]
    assert owner.dg("status", bad).json["error"]["kind"] == "unknown_task"
    assert owner.dg("wait", "--all").json["tasks"] == []


def test_gc_removes_unreadable_tasks_and_their_threads(world: World) -> None:
    from delegate.store import proc_adapter, proc_ref

    owner = world.orchestrator()
    thread = world.store.thread_dir(ThreadId("abcd"))
    task = world.store.task_dir(TaskId("1234"))
    thread.mkdir()
    task.mkdir()
    path = task / "task.json"
    live = proc_adapter().dump_python(proc_ref(), mode="json")
    path.write_text(json.dumps({"thread_id": "abcd", "supervisor": live}))
    assert world.store.tasks().unreadable == ("1234",)
    assert owner.dg("gc", "threads", "--older-than", "0s", "--apply").code == 0
    assert path.is_file() and thread.is_dir()

    path.write_text(json.dumps({"thread_id": "abcd"}))
    assert owner.dg("gc", "threads", "--older-than", "0s", "--apply").code == 0
    assert not task.exists()
    assert not list(thread.iterdir())


@pytest.mark.parametrize("eof", [True, False])
def test_previous_supervisor_refuses_with_upgrade_guidance(eof: bool) -> None:
    from delegate.control import CancelRequest, Unreachable

    async def scenario() -> None:
        async def previous(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            await reader.readline()
            if not eof:
                writer.write(b'{"task":null}\n')
            await writer.drain()
            writer.close()

        with TemporaryDirectory(dir="/tmp") as folder:
            path = Path(folder) / "control.sock"
            server = await asyncio.start_unix_server(previous, path=str(path))
            async with server:
                if eof:
                    with pytest.raises(Unreachable):
                        await call(path, CloseRequest())
                result = await call(
                    path, CancelRequest(task_id=TaskId("abcd")) if eof else CloseRequest()
                )
        assert result.refusal is not None
        assert result.refusal.kind == "control_version"

    asyncio.run(scenario())


def test_control_requires_an_addressed_task() -> None:
    from pydantic import ValidationError

    from delegate.control import request_adapter, response_adapter

    requests = request_adapter()
    for body in ({"op": "send", "delivery": "queue", "text": "next"}, {"op": "cancel"}):
        with pytest.raises(ValidationError):
            requests.validate_python(body)
        assert requests.validate_python(dict(body, task_id="a")).task_id == "a"
    receipt = {"sent": {"task_id": "b", "delivery": "queue", "outcome": "started"}}
    responses = response_adapter()
    assert responses.dump_python(responses.validate_python(receipt), exclude_none=True) == receipt
    with pytest.raises(ValidationError):
        responses.validate_python({"sent": {"task_id": "a", "delivery": "restarted"}})


def test_hex_worker_keeps_numbered_tasks(world: World) -> None:
    from dataclasses import replace

    from test_store import fresh_task, thread

    store = world.store
    worker = replace(thread(store), id=ThreadId("a1b2"))
    store.thread_dir(worker.id).mkdir()
    task = fresh_task(store.new_task_id(worker.id), worker.id)
    store.create(worker, task, "old", "old")
    assert world.shell().dg("status", "a1b2.1").json["task"]["id"] == task.id
    assert store.current("a1b2") == "a1b2.1"
    with pytest.raises(NotFound):
        store.task(TaskId("wrong.a1b2.1"))
