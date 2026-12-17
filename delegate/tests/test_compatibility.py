import json
from pathlib import Path

import pytest
from conftest import World

from delegate.store import Store
from delegate.types import RequestId, TaskId, ThreadId

FIXTURES = Path(__file__).parent / "fixtures" / "state"


@pytest.mark.parametrize("version", ["7f", "188c733"])
def test_previous_threads_events_and_groups_remain_readable(tmp_path: Path, version: str) -> None:
    records = json.loads((FIXTURES / f"{version}.json").read_text())
    store = Store(tmp_path)
    thread_dir = store.thread_dir(ThreadId("abcd"))
    thread_dir.mkdir()
    (thread_dir / "thread.json").write_text(json.dumps(records["thread"]))
    (thread_dir / "events.jsonl").write_text(json.dumps(records["event"]) + "\n")
    assert store.thread(ThreadId("abcd")).target.name == "example"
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


@pytest.mark.parametrize("version", ["7f", "188c733"])
def test_legacy_task_events_keep_their_messages(tmp_path: Path, version: str) -> None:
    from test_store import fresh_task

    records = json.loads((FIXTURES / f"{version}.json").read_text())
    store = Store(tmp_path)
    task = fresh_task(TaskId("1234"), ThreadId("abcd"))
    folder = store.thread_dir(task.thread_id)
    folder.mkdir()
    (folder / "events.jsonl").write_text(json.dumps(records["event"]) + "\n")
    assert [event["text"] for event in store.task_events(task)] == ["done"]


@pytest.mark.parametrize("version", ["7f", "188c733"])
@pytest.mark.slow
def test_commands_accept_previous_threads_and_events(world: World, version: str) -> None:
    import asyncio

    from test_mcp import call, connected

    owner = world.orchestrator()
    task_id = owner.delegate("@say done")
    world.settled(task_id)
    task = world.task(task_id)
    folder = world.store.thread_dir(task.thread_id)
    current_thread = json.loads((folder / "thread.json").read_text())
    records = json.loads((FIXTURES / f"{version}.json").read_text())
    records["thread"].update(
        {
            key: current_thread[key]
            for key in ("id", "owner", "cwd", "native_id", "created", "config_dir")
        }
    )
    records["thread"]["target"].update(
        {
            key: current_thread["target"][key]
            for key in ("name", "harness", "route", "model", "options")
        }
    )
    records["event"]["at"] = task.created + 1
    if "task_id" in records["event"]:
        records["event"]["task_id"] = task.id
    (folder / "thread.json").write_text(json.dumps(records["thread"]))
    (folder / "events.jsonl").write_text(json.dumps(records["event"]) + "\n")
    for args in [
        ("capabilities",),
        ("models",),
        ("status", task_id),
        ("ls",),
        ("usage",),
        ("wait", task_id, "--timeout", "1"),
        ("config", "check"),
    ]:
        result = owner.dg(*args)
        assert result.json["ok"], (args, result)
        assert "Traceback" not in result.stderr
    assert owner.dg("status", task_id, "--messages", ":").json["messages"] == ["done"]

    async def check() -> None:
        async with connected(world) as client:
            result = await call(client, "task_status", taskId=task_id, messages=":")
            assert result["messages"] == ["done"]

    asyncio.run(check())
    for args in [
        ("answer", task_id),
        ("approve", task_id),
        ("deny", task_id),
        ("cancel", task_id),
        ("close", task_id),
    ]:
        result = owner.dg(*args, input="yes")
        assert result.json.get("error", {}).get("kind") != "internal", (args, result)
        assert "Traceback" not in result.stderr
    result = owner.dg("send", task_id, input="@say resumed")
    assert result.json.get("error", {}).get("kind") != "internal", result
    new_id = owner.delegate("@say next")
    world.settled(new_id)
    assert owner.dg("gc").json["ok"]


def test_future_version_is_a_clear_cli_refusal(world: World) -> None:
    owner = world.orchestrator()
    task_id = owner.delegate("@say done")
    world.settled(task_id)
    path = world.store.task_dir(TaskId(task_id)) / "task.json"
    record = json.loads(path.read_text())
    path.write_text(json.dumps({**record, "schema_version": 999}))
    before = path.read_bytes()
    try:
        for args in [("status", task_id), ("ls",), ("wait", task_id, "--timeout", "0")]:
            result = owner.dg(*args)
            assert not result.json["ok"]
            assert result.json["error"]["kind"] == "state_version"
            assert "newer dg version" in result.json["error"]["message"]
            assert "Traceback" not in result.stderr
            assert path.read_bytes() == before
    finally:
        path.write_text(json.dumps(record))


def test_encoded_requests_omit_absent_fields() -> None:
    from delegate.control import CancelRequest, ReplyRequest, SendRequest, WaitRequest, encode

    send = encode(SendRequest(task_id="a41c", text="hello", delivery="queue"))
    assert b'"schema"' not in send
    lines = [
        send,
        encode(ReplyRequest(request_id=RequestId("r1"))),
        encode(CancelRequest(task_id="a41c")),
        encode(WaitRequest(task_id=TaskId("1234"))),
    ]
    assert all(b":null" not in line for line in lines)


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
        ReplyRequest(request_id=RequestId("r1")),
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


def test_future_translator_record_is_preserved(tmp_path: Path) -> None:
    from delegate.config import RouteConfig
    from delegate.routes.gemini_translator import GeminiTranslatorRoute
    from delegate.state_version import UnsupportedVersion

    route = GeminiTranslatorRoute(RouteConfig(name="example", kind="gemini-translator"), tmp_path)
    route.folder.mkdir()
    record = json.dumps({"schema_version": 999, "pid": 1, "port": 1, "fingerprint": "future"})
    route.record_path.write_text(record)
    with pytest.raises(UnsupportedVersion):
        route.record()
    assert route.record_path.read_text() == record


def test_gc_removes_unreadable_tasks_and_their_threads(world: World) -> None:
    from delegate.store import proc_adapter, proc_ref

    owner = world.orchestrator()
    records = json.loads((FIXTURES / "7f.json").read_text())
    thread = world.store.thread_dir(ThreadId("abcd"))
    task = world.store.task_dir(TaskId("1234"))
    thread.mkdir()
    task.mkdir()
    (thread / "thread.json").write_text(json.dumps(records["thread"]))
    path = task / "task.json"
    live = proc_adapter().dump_python(proc_ref(), mode="json")
    path.write_text(json.dumps({**records["task"], "supervisor": live}))
    assert world.store.tasks().unreadable == ("1234",)
    assert owner.dg("gc", "--older-than", "0s").code == 0
    assert path.is_file() and thread.is_dir()

    path.write_text(json.dumps(records["task"]))
    assert owner.dg("gc", "--older-than", "0s").code == 0
    assert not task.exists()
    assert not thread.exists()
