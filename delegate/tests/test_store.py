import fcntl
import importlib
import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from delegate.config import Target
from delegate.machine import lost, new_task
from delegate.model import Owner, Status, Task, Thread
from delegate.store import (
    Corrupt,
    LockHeld,
    LockNotHeld,
    NotFound,
    Store,
    hostname,
    is_running,
    owner_key,
    proc_ref,
    state_dir,
)
from delegate.types import (
    Approval,
    ProcRef,
    Question,
    RequestId,
    TaskId,
    ThreadId,
    TurnEnded,
    Usage,
)
from delegate.usage import UsageTotals

QUESTION = Question(request_id=RequestId("q1"), turn_id="t1", text="which?", choices=("a", "b"))


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "state")


@pytest.fixture
def dead_proc() -> Iterator[ProcRef]:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        ref = proc_ref(child.pid)
    finally:
        child.kill()
        child.wait()
    yield ref


def owner(pid: int = 51122) -> Owner:
    return Owner(
        proc=ProcRef(pid=pid, start_key="boot:100", host=hostname(), started=1797283001.2),
        harness="claude",
        parent_thread=None,
    )


def thread(store: Store, by: Owner | None = None) -> Thread:
    return Thread(
        id=store.new_thread_id("astra"),
        target=Target(name="astra", harness="codex", model="gpt", effort="high"),
        cwd=Path("/work/repo"),
        owner=by or owner(),
        runtime_mode="auto",
        depth=1,
        max_depth=1,
        created=1797283001.5,
    )


def fresh_task(task_id: TaskId, thread_id: ThreadId) -> Task:
    return new_task(task_id=task_id, thread_id=thread_id, title="t", created=2.0)


def created(store: Store, supervisor: ProcRef | None = None, by: Owner | None = None) -> Task:
    record = thread(store, by)
    task = replace(fresh_task(store.new_task_id(record.id), record.id), supervisor=supervisor)
    store.create(record, task, "Review the diff.", "Review the diff.")
    return task


def mode(path: Path) -> int:
    return path.stat().st_mode & 0o777


def test_records_round_trip_through_owner_only_files(store: Store) -> None:
    record = thread(store)
    task = replace(
        fresh_task(store.new_task_id(record.id), record.id),
        status="waiting",
        supervisor=ProcRef(pid=1, start_key="boot:7", host="login1", started=2.5),
        pending=(
            QUESTION,
            Approval(
                request_id=RequestId("p1"), turn_id="t1", action="shell", detail="rm -r build"
            ),
        ),
        result="done",
        result_json={"findings": [{"line": 3}]},
        usage=UsageTotals(turns=2, input_tokens=10, cost_usd=0.5),
    )
    store.create(record, task, "Review the diff.", "Review the diff.")
    store.append_event(record.id, TurnEnded(turn_id="t1", outcome="completed", usage=None))
    with store.lock(owner()):
        pass
    assert store.thread(record.id) == record
    assert store.task(task.id) == task
    assert store.brief(task.id) == "Review the diff."
    files = [
        store.thread_dir(record.id) / "thread.json",
        store.thread_dir(record.id) / "events.jsonl",
        store.task_dir(task.id) / "task.json",
        store.locks_dir / f"{owner_key(owner())}.lock",
    ]
    assert [mode(path) for path in files] == [0o600] * 4
    folders = [store.root, store.threads_dir, store.tasks_dir, store.task_dir(task.id)]
    assert [mode(path) for path in folders] == [0o700] * 4


def test_a_failed_write_keeps_the_old_record_and_no_temporary_file(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = created(store)
    folder = store.task_dir(task.id)
    before = sorted(path.name for path in folder.iterdir())

    def refuse(*_: object) -> None:
        raise OSError

    monkeypatch.setattr(os, "replace", refuse)
    with pytest.raises(OSError):
        store.save(replace(task, title="changed"))
    assert store.task(task.id) == task
    assert sorted(path.name for path in folder.iterdir()) == before


BAD_IDS = {"traversal": "../a41c", "too short": "a4", "upper case": "A41C", "absent": "ffff"}


@pytest.mark.parametrize("bad", BAD_IDS.values(), ids=BAD_IDS.keys())
def test_malformed_or_unknown_ids_are_not_found(store: Store, bad: str) -> None:
    if bad != "ffff":
        task = created(store)
        for folder, source in (
            (store.tasks_dir, store.task_dir(task.id) / "task.json"),
            (store.threads_dir, store.thread_dir(task.thread_id) / "thread.json"),
        ):
            decoy = folder / bad
            decoy.mkdir(exist_ok=True)
            (decoy / source.name).write_bytes(source.read_bytes())
    with pytest.raises(NotFound):
        store.task(TaskId(bad))
    with pytest.raises(NotFound):
        store.thread(ThreadId(bad))


def test_old_records_ignore_removed_fields_and_default_missing_ones(store: Store) -> None:
    task = created(store)
    path = store.task_dir(task.id) / "task.json"
    raw = json.loads(path.read_text())
    del raw["dropped_sends"]
    path.write_text(
        json.dumps(dict(raw, thread_phase="ended", after=["abcd"], unsuccessful_inputs=["abcd"]))
    )
    assert store.task(task.id) == task
    thread = store.thread(task.thread_id)
    path = store.thread_dir(thread.id) / "thread.json"
    path.write_text(json.dumps(dict(json.loads(path.read_text()), removed=True)))
    assert store.thread(thread.id) == thread
    store.record_procs(thread.id, [owner().proc])
    path = path.with_name("procs.jsonl")
    path.write_text("{\n" + json.dumps(dict(json.loads(path.read_text()), removed=True)))
    assert store.procs(thread.id) == [owner().proc]


CORRUPTIONS: dict[str, Callable[[dict[str, object]], object]] = {
    "not JSON": lambda _: "{",
    "a missing status": lambda r: {k: v for k, v in r.items() if k != "status"},
    "a failure on a completed task": lambda r: {**r, "status": "completed", "failure": "crashed"},
    "a question on a running task": lambda r: {
        **r,
        "status": "running",
        "pending": [{"request_id": "q", "text": "?", "choices": []}],
    },
    "a reset time without a usage limit": lambda r: {
        **r,
        "status": "failed",
        "failure": "crashed",
        "reset_at": 5.0,
    },
}


@pytest.mark.parametrize("change", CORRUPTIONS.values(), ids=CORRUPTIONS.keys())
def test_a_bad_record_is_corrupt_and_listings_skip_and_report_it(
    store: Store, change: Callable[[dict[str, object]], object]
) -> None:
    good, bad = created(store), created(store)
    path = store.task_dir(bad.id) / "task.json"
    changed = change(json.loads(path.read_text()))
    path.write_text(changed if isinstance(changed, str) else json.dumps(changed))
    with pytest.raises(Corrupt):
        store.task(bad.id)
    listing = store.tasks(owner())
    assert (listing.tasks, listing.unreadable) == ((good,), (bad.id,))


def test_a_task_holds_a_failure_only_when_failed_and_a_reset_time_only_on_a_usage_limit() -> None:
    task = fresh_task(TaskId("a41c"), ThreadId("b7e2"))
    limited = replace(task, status="failed", failure="usage_limit", reset_at=9.0)
    assert limited.reset_at == 9.0
    with pytest.raises(ValueError):
        replace(limited, status="completed")
    with pytest.raises(ValueError):
        replace(limited, failure="crashed")
    with pytest.raises(ValueError):
        replace(task, pending=(QUESTION,))


def test_concurrent_id_creation_never_collides(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from delegate import store as storage

    draw = storage.next_letters
    ready = threading.Barrier(2, timeout=5)

    def collide(letters: str) -> str:
        if not letters:
            ready.wait()
        return draw(letters)

    monkeypatch.setattr(storage, "next_letters", collide)
    with ThreadPoolExecutor(max_workers=2) as pool:
        ids = list(pool.map(lambda _: store.new_thread_id("astra"), range(400)))
    assert len(set(ids)) == 400
    assert {path.name for path in store.threads_dir.iterdir()} == {
        worker.removeprefix("astra.") for worker in ids
    }


def test_worker_selects_the_first_unfinished_then_last_task(store: Store) -> None:
    first = created(store)
    worker = first.thread_id
    (store.task_dir(first.id) / "task.json").write_text("{")
    first = replace(first, id=store.new_task_id(worker, 2))
    store.save(first)
    later = replace(first, id=store.new_task_id(worker, 10))
    store.save(later)
    stray = store.tasks_dir / "a.bak"
    stray.mkdir()
    (stray / "task.json").write_text("{}")
    assert store.current(worker) == first.id
    store.save(replace(first, status="completed"))
    assert store.current(worker) == later.id
    store.save(replace(later, status="completed"))
    assert store.current(worker) == later.id


def test_gc_never_reissues_a_task_id(store: Store) -> None:
    from delegate.listing import collect

    first = created(store)
    assert collect(store, 0, apply=True) == [first.thread_id]
    assert not store.exists(first.id)
    assert created(store).id == "astra.b.1"


def claim(store: Store, by: Owner, request: str, task_id: TaskId) -> TaskId:
    with store.lock(by):
        if existing := store.request_claim(by, RequestId(request)):
            return existing
        store.claim_request(by, RequestId(request), task_id)
        return task_id


def test_a_repeated_request_id_yields_the_first_task(store: Store) -> None:
    first, second = created(store), created(store)
    assert claim(store, owner(), "fix-1", first.id) == first.id
    assert claim(store, owner(), "fix-1", second.id) == first.id
    assert claim(store, owner(pid=7), "fix-1", second.id) == second.id


def test_a_claim_whose_task_was_never_created_is_replaced(store: Store) -> None:
    task = created(store)
    never_created = store.new_task_id(task.thread_id, 2)
    assert claim(store, owner(), "fix-1", never_created) == never_created
    assert claim(store, owner(), "fix-1", task.id) == task.id


def test_concurrent_request_claims_agree_on_one_task(store: Store) -> None:
    candidates = [created(store).id for _ in range(16)]
    with ThreadPoolExecutor(max_workers=16) as pool:
        winners = set(pool.map(lambda t: claim(store, owner(), "r", t), candidates))
    assert len(winners) == 1
    assert winners <= set(candidates)


LOCKED_CALLS: dict[str, Callable[[Store, TaskId], object]] = {
    "claim_request": lambda s, t: s.claim_request(owner(), RequestId("r"), t),
    "lose_if_dead": lambda s, t: s.lose_if_dead(t, lost),
}


@pytest.mark.parametrize("call", LOCKED_CALLS.values(), ids=LOCKED_CALLS.keys())
def test_calls_that_need_the_owner_lock_refuse_without_it(
    store: Store, call: Callable[[Store, TaskId], object]
) -> None:
    task = created(store)
    with pytest.raises(LockNotHeld):
        call(store, task.id)


def test_taking_a_lock_this_thread_holds_raises_instead_of_waiting(store: Store) -> None:
    task = created(store)
    with store.lock(owner()):
        with pytest.raises(LockHeld):
            store.mark_lost(task.id, lost)
        assert store.lose_if_dead(task.id, lost) == task


def test_a_malformed_request_id_is_refused(store: Store) -> None:
    with pytest.raises(NotFound):
        claim(store, owner(), "../escape", TaskId("a41c"))


def lock_is_free(store: Store, by: Owner) -> bool:
    path = store.locks_dir / f"{owner_key(by)}.lock"
    with path.open("a") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(file, fcntl.LOCK_UN)
        return True


def test_the_owner_lock_excludes_other_holders_of_that_owner_only(store: Store) -> None:
    with store.lock(owner()):
        assert not lock_is_free(store, owner())
        assert lock_is_free(store, owner(pid=7))
    assert lock_is_free(store, owner())


@pytest.mark.linux
def test_psutils_private_unshifted_start_time_still_exists() -> None:
    import psutil

    start = psutil.Process()._proc.create_time(monotonic=True)
    assert isinstance(start, float)
    assert start > 0


@pytest.mark.parametrize(
    "module",
    [
        pytest.param("psutil._psosx", marks=pytest.mark.macos),
        pytest.param("psutil._pslinux", marks=pytest.mark.linux),
    ],
)
def test_a_clock_step_leaves_a_live_process_running(
    monkeypatch: pytest.MonkeyPatch, module: str
) -> None:
    me = proc_ref()
    platform = importlib.import_module(module)
    stepped = platform.boot_time() - 5.0
    monkeypatch.setattr(platform, "boot_time", lambda: stepped)
    if hasattr(platform, "INIT_BOOT_TIME"):
        monkeypatch.setattr(platform, "INIT_BOOT_TIME", stepped + 10.0)
    assert is_running(me)
    assert proc_ref() == me


def test_a_process_is_identified_by_its_start_not_its_wall_clock_time(dead_proc: ProcRef) -> None:
    me = proc_ref()
    assert is_running(replace(me, started=me.started - 3600))
    assert replace(me, started=0.0) == me
    assert not is_running(replace(me, start_key=me.start_key + "0"))
    assert not is_running(dead_proc)


LOSSES: dict[str, tuple[Callable[[ProcRef], ProcRef | None], Status, bool]] = {
    "dead supervisor here": (lambda dead: dead, "starting", True),
    "pid reused by another process": (
        lambda _: replace(proc_ref(), start_key="another-start"),
        "running",
        True,
    ),
    "live supervisor": (lambda _: proc_ref(), "running", False),
    "supervisor on another host": (
        lambda dead: replace(dead, host=hostname() + "-elsewhere"),
        "running",
        False,
    ),
    "no supervisor recorded": (lambda _: None, "starting", False),
    "settled task": (lambda dead: dead, "completed", False),
}


@pytest.mark.parametrize(("supervisor", "status", "marked"), LOSSES.values(), ids=LOSSES.keys())
@pytest.mark.parametrize("held", [False, True], ids=["mark_lost", "lose_if_dead under the lock"])
def test_a_task_is_marked_lost_only_when_its_supervisor_is_provably_dead_here(
    store: Store,
    dead_proc: ProcRef,
    supervisor: Callable[[ProcRef], ProcRef | None],
    status: Status,
    marked: bool,
    held: bool,
) -> None:
    task = replace(created(store, supervisor=supervisor(dead_proc)), status=status)
    store.save(task)
    if held:
        with store.lock(owner()):
            result = store.lose_if_dead(task.id, lost)
    else:
        result = store.mark_lost(task.id, lost)
    assert store.task(task.id) == result
    assert (result.status, result.failure) == (
        ("failed", "supervisor_lost") if marked else (status, None)
    )


def test_tasks_filter_by_owner(store: Store) -> None:
    mine = [created(store), created(store)]
    created(store, by=owner(pid=7))
    assert sorted(t.id for t in store.tasks(owner()).tasks) == sorted(t.id for t in mine)
    assert len(store.tasks().tasks) == 3


def test_events_append_as_typed_json_lines(store: Store) -> None:
    task = created(store)
    usage = Usage(
        harness="fake",
        model="m",
        billing="api",
        status="complete",
        input_tokens=3,
        cache_read_tokens=0,
        cache_write_tokens=0,
        output_tokens=1,
        reasoning_tokens=None,
        reported_cost_usd=None,
    )
    store.append_event(task.thread_id, TurnEnded(turn_id="t1", outcome="completed", usage=usage))
    store.append_event(task.thread_id, TurnEnded(turn_id="t2", outcome="failed", usage=None))
    lines = (store.thread_dir(task.thread_id) / "events.jsonl").read_text().splitlines()
    records = [json.loads(line) for line in lines]
    assert [(r["type"], r["turn_id"], r["outcome"]) for r in records] == [
        ("TurnEnded", "t1", "completed"),
        ("TurnEnded", "t2", "failed"),
    ]
    assert records[0]["usage"]["input_tokens"] == 3


def test_the_state_directory_comes_from_the_environment_or_the_default(tmp_path: Path) -> None:
    assert state_dir({"DG_STATE_DIR": str(tmp_path)}) == tmp_path
    assert state_dir({}) == Path("~/.local/state/delegate").expanduser()


def test_groups_of_the_same_name_keep_each_orchestrators_files_apart(store: Store) -> None:
    first, second = owner(51122), owner(51123)
    folders = []
    for by in (first, second):
        task = created(store, by=by)
        with store.lock(by):
            store.join_group(by, "notes", task.id)
        scratch = store.scratch(task.id)
        assert scratch.name == task.id.removeprefix("astra.") and scratch.is_dir()
        (scratch.parent / "mean.md").write_text(f"written for {by.proc.pid}")
        folders.append(scratch.parent)
    assert folders[0] != folders[1]
    assert [(folder / "mean.md").read_text() for folder in folders] == [
        "written for 51122",
        "written for 51123",
    ]


def test_metrics_name_the_group_of_an_owner_scoped_folder(store: Store) -> None:
    from delegate.metrics import Recorder

    by = owner()
    task = created(store, by=by)
    with store.lock(by):
        store.join_group(by, "neon notes", task.id)
    recorder = Recorder(store.root / "metrics", store, store.thread(task.thread_id), "1", None)
    assert recorder.common(task, 1.0, 2.0)["group"] == "neon notes"


@pytest.mark.parametrize("daemon_stopped", [False, True])
def test_gc_keeps_records_after_failed_cleanup(
    store: Store, monkeypatch: pytest.MonkeyPatch, daemon_stopped: bool
) -> None:
    from delegate.listing import collect

    task = created(store)
    store.stop_daemon = lambda _: daemon_stopped
    stop = Mock(return_value=[proc_ref()] if daemon_stopped else [])
    monkeypatch.setattr("delegate.listing.stop", stop)
    errors = []
    assert collect(store, 0, apply=True, errors=errors) == []
    assert [error.fields["subject"] for error in errors] == [task.thread_id]
    stop.assert_called_once_with(store.procs(task.thread_id))
    assert store.task(task.id) == task
    assert store.thread(task.thread_id).owner == owner()


def test_gc_skips_creation(store: Store) -> None:
    from delegate.listing import collect

    worker = thread(store)
    task = fresh_task(store.new_task_id(worker.id), worker.id)
    store.save(worker)
    assert collect(store, 0, apply=True) == []
    store.save(task)
    assert store.task(task.id) == task


def test_gc_collects_abandoned_creation(store: Store) -> None:
    from delegate.listing import collect

    worker = thread(store)
    folder = store.task_dir(store.new_task_id(worker.id))
    store.save(worker)
    os.utime(folder, (1, 1))
    assert collect(store, 0, apply=True) == [worker.id]
    assert not folder.exists()


def test_gc_skips_changed_membership(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    from delegate.listing import collect

    task = created(store)
    selected = store.inactive_folders()
    later = replace(task, id=store.new_task_id(task.thread_id, 2), status="completed")
    store.save(later)
    monkeypatch.setattr(store, "inactive_folders", lambda: selected)
    assert collect(store, 0, apply=True) == []
    assert store.task(later.id) == later


@pytest.mark.parametrize("follow_up", [False, True])
def test_failed_creation_releases_task_folder(store: Store, follow_up: bool) -> None:
    worker = thread(store)
    task = fresh_task(TaskId(f"{worker.id}.1"), worker.id)
    with pytest.raises(TypeError):
        if follow_up:
            store.follow_up(task, "brief", {"bad": object()})
        else:
            store.new_task_id(worker.id)
            store.create(worker, task, "brief", "prompt", {"bad": object()})
    assert store.new_task_id(worker.id) == task.id


def test_letters_are_global_and_ignore_hex_ids(store: Store) -> None:
    (store.threads_dir / "a1b2").mkdir()
    (store.threads_dir / "abcdef").mkdir()
    legacy = store.threads_dir / "fcaa"
    legacy.mkdir()
    (legacy / "thread.json").write_text('{"id":"fcaa"}')
    assert store.new_thread_id("one") == "one.a"
    (store.threads_dir / "z").mkdir()
    assert store.new_thread_id("two") == "two.aa"
    assert store.new_thread_id("one") == "one.ab"
    (legacy / "thread.json").unlink()
    assert store.new_thread_id("one") == "one.ac"
    (legacy / "thread.json").write_text('{"id":"two.fcaa"}')
    assert store.new_thread_id("one") == "one.fcab"


def test_gc_keeps_worker_prefix_without_tasks(store: Store) -> None:
    from delegate.listing import collect

    worker = thread(store)
    store.save(worker)
    assert collect(store, 0) == [worker.id]
    assert collect(store, 0, apply=True) == [worker.id]
