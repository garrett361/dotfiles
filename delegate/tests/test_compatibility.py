import json
from pathlib import Path

import pytest

from delegate.store import Store
from delegate.types import TaskId, ThreadId

FIXTURES = Path(__file__).parent / "fixtures" / "state"


@pytest.mark.parametrize("version", ["7f", "188c733"])
def test_previous_records_remain_readable(tmp_path: Path, version: str) -> None:
    records = json.loads((FIXTURES / f"{version}.json").read_text())
    store = Store(tmp_path)
    thread_dir = store.thread_dir(ThreadId("abcd"))
    task_dir = store.task_dir(TaskId("1234"))
    thread_dir.mkdir()
    task_dir.mkdir()
    (thread_dir / "thread.json").write_text(json.dumps(records["thread"]))
    (task_dir / "task.json").write_text(json.dumps(records["task"]))
    (thread_dir / "events.jsonl").write_text(json.dumps(records["event"]) + "\n")
    assert store.task(TaskId("1234")).result == "done"
    assert store.thread(ThreadId("abcd")).target.name == "example"
    assert len(store.tasks().tasks) == 1
    assert store.thread_events(ThreadId("abcd"))[0]["text"] == "done"
    if "group" in records:
        path = store.group_path(store.thread(ThreadId("abcd")).owner, "example")
        path.parent.mkdir()
        path.write_text(json.dumps(records["group"]))
        assert store.group(store.thread(ThreadId("abcd")).owner, "example").members == ("1234",)


def test_written_records_have_schema_version(tmp_path: Path) -> None:
    from test_store import created

    from delegate.types import Message

    store = Store(tmp_path)
    task = created(store)
    store.append_event(task.thread_id, Message(turn_id="t1", text="hello"), task.id)
    owner = store.thread(task.thread_id).owner
    with store.lock(owner):
        store.join_group(owner, "example", task.id)
    paths = [
        store.task_dir(task.id) / "task.json",
        store.thread_dir(task.thread_id) / "thread.json",
        store.group_path(owner, "example"),
        store.thread_dir(task.thread_id) / "events.jsonl",
    ]
    for path in paths:
        assert json.loads(path.read_text())["schema_version"] == 1


@pytest.mark.parametrize("kind", ["task", "thread", "group", "event"])
def test_future_version_refused(tmp_path: Path, kind: str) -> None:
    from test_store import created

    store = Store(tmp_path)
    task = created(store)
    owner = store.thread(task.thread_id).owner
    with store.lock(owner):
        store.join_group(owner, "example", task.id)
    paths = {
        "task": store.task_dir(task.id) / "task.json",
        "thread": store.thread_dir(task.thread_id) / "thread.json",
        "group": store.group_path(owner, "example"),
        "event": store.thread_dir(task.thread_id) / "events.jsonl",
    }
    path = paths[kind]
    record = (
        json.loads(path.read_text()) if path.exists() else {"type": "Message", "text": "future"}
    )
    path.write_text(json.dumps({**record, "schema_version": 999}))
    before = path.read_bytes()
    with pytest.raises(Exception, match=r"schema_version.*999"):
        if kind == "task":
            store.task(task.id)
        elif kind == "thread":
            store.thread(task.thread_id)
        elif kind == "group":
            store.group(owner, "example")
        else:
            store.thread_events(task.thread_id)
    assert path.read_bytes() == before
