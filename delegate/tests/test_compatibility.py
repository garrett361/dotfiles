import json
from pathlib import Path

from conftest import World

from delegate.store import Store
from delegate.types import RequestId, TaskId, ThreadId


def test_every_request_round_trips_through_the_current_adapter(tmp_path: Path) -> None:
    from test_store import created

    from delegate.control import (
        CancelRequest,
        CloseRequest,
        NoteRequest,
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
        NoteRequest(text="note", expires_at=1.0),
    ]
    for request in requests:
        raw = json.loads(encode(request))
        raw.pop("protocol_version")
        assert request_adapter().validate_python(raw) == request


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
    assert owner.dg("gc", "--older-than", "0s").code == 0
    assert path.is_file() and thread.is_dir()

    path.write_text(json.dumps({"thread_id": "abcd"}))
    assert owner.dg("gc", "--older-than", "0s").code == 0
    assert not task.exists()
    assert not thread.exists()
