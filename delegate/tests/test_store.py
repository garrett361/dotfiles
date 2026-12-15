import fcntl
import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

from delegate import store as store_module
from delegate.config import Target
from delegate.machine import lost, new_task
from delegate.model import Owner, Task, Thread
from delegate.store import NotFound, Store, hostname, proc_ref, state_dir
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
        proc=ProcRef(pid=pid, started=1797283001.2, host=hostname()),
        harness="claude",
        parent_thread=None,
    )


def thread(store: Store, supervisor: ProcRef | None = None, by: Owner | None = None) -> Thread:
    return Thread(
        id=store.new_thread_id(),
        target=Target(name="astra", harness="codex", model="gpt", options={"effort": "high"}),
        cwd=Path("/work/repo"),
        owner=by or owner(),
        runtime_mode="auto",
        interaction_mode="default",
        depth=1,
        max_depth=1,
        supervisor=supervisor,
    )


def created(store: Store, supervisor: ProcRef | None = None, by: Owner | None = None) -> Task:
    record = thread(store, supervisor, by)
    task = new_task(task_id=store.new_task_id(), thread_id=record.id, title="t", role="review")
    store.create(record, task, "Review the diff.")
    return task


def mode(path: Path) -> int:
    return path.stat().st_mode & 0o777


def test_records_round_trip_through_owner_only_files(store: Store) -> None:
    record = thread(store, supervisor=ProcRef(pid=1, started=2.5, host="login1"))
    task = replace(
        new_task(task_id=store.new_task_id(), thread_id=record.id, title="t", role="review"),
        status="waiting",
        pending=(
            Question(request_id=RequestId("q1"), text="which?", choices=("a", "b")),
            Approval(request_id=RequestId("p1"), action="shell", detail="rm -r build"),
        ),
        result="done",
        result_json={"findings": [{"line": 3}]},
        usage=UsageTotals(turns=2, input_tokens=10, cost_usd=0.5),
    )
    store.create(record, task, "Review the diff.")
    assert store.thread(record.id) == record
    assert store.task(task.id) == task
    assert store.brief(task.id) == "Review the diff."
    files = [store.thread_dir(record.id) / "thread.json", store.task_dir(task.id) / "task.json"]
    assert [mode(path) for path in files] == [0o600, 0o600]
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
    with pytest.raises(NotFound):
        store.task(TaskId(bad))
    with pytest.raises(NotFound):
        store.thread(ThreadId(bad))


def test_concurrent_id_creation_never_collides(store: Store) -> None:
    with ThreadPoolExecutor(max_workers=16) as pool:
        ids = list(pool.map(lambda _: store.new_task_id(), range(400)))
    assert len(set(ids)) == 400
    assert {path.name for path in store.tasks_dir.iterdir()} == set(ids)


def test_an_id_collision_retries_with_a_fresh_id(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    drawn = iter(["aaaa", "aaaa", "aaaa", "bbbb"])
    monkeypatch.setattr(store_module.secrets, "token_hex", lambda _: next(drawn))
    assert [store.new_task_id(), store.new_task_id()] == ["aaaa", "bbbb"]


def test_a_repeated_request_id_yields_the_first_task(store: Store) -> None:
    first, second = TaskId("a41c"), TaskId("b000")
    request = RequestId("fix-1")
    assert store.claim_request(owner(), request, first) == first
    assert store.claim_request(owner(), request, second) == first
    assert store.claim_request(owner(pid=7), request, second) == second


def test_concurrent_request_claims_agree_on_one_task(store: Store) -> None:
    candidates = [TaskId(f"{n:04x}") for n in range(32)]
    with ThreadPoolExecutor(max_workers=16) as pool:
        winners = set(
            pool.map(lambda t: store.claim_request(owner(), RequestId("r"), t), candidates)
        )
    assert len(winners) == 1
    assert winners <= set(candidates)


def test_a_malformed_request_id_is_refused(store: Store) -> None:
    with pytest.raises(NotFound):
        store.claim_request(owner(), RequestId("../escape"), TaskId("a41c"))


def lock_is_free(store: Store, by: Owner) -> bool:
    path = store.locks_dir / f"{store_module.owner_key(by)}.lock"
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


def alive_proc() -> ProcRef:
    return proc_ref()


def reused_pid() -> ProcRef:
    return replace(proc_ref(), started=proc_ref().started - 3600)


def other_host() -> ProcRef:
    return ProcRef(pid=1, started=0.0, host=hostname() + "-elsewhere")


LOSSES: dict[str, tuple[Callable[[ProcRef], ProcRef | None], str, bool]] = {
    "dead supervisor here": (lambda dead: dead, "starting", True),
    "pid reused by another process": (lambda _: reused_pid(), "running", True),
    "live supervisor": (lambda _: alive_proc(), "running", False),
    "supervisor on another host": (lambda _: other_host(), "running", False),
    "no supervisor recorded": (lambda _: None, "starting", False),
    "settled task": (lambda dead: dead, "completed", False),
}


@pytest.mark.parametrize(("supervisor", "status", "marked"), LOSSES.values(), ids=LOSSES.keys())
def test_a_task_is_marked_lost_only_when_its_supervisor_is_provably_dead_here(
    store: Store,
    dead_proc: ProcRef,
    supervisor: Callable[[ProcRef], ProcRef | None],
    status: str,
    marked: bool,
) -> None:
    task = created(store, supervisor=supervisor(dead_proc))
    task = replace(task, status=status)
    store.save(task)
    result = store.mark_lost(task.id, lost)
    assert store.task(task.id) == result
    assert (result.status, result.failure) == (
        ("failed", "supervisor_lost") if marked else (status, None)
    )


def test_tasks_filter_by_owner(store: Store) -> None:
    mine = [created(store), created(store)]
    created(store, by=owner(pid=7))
    assert sorted(t.id for t in store.tasks(owner())) == sorted(t.id for t in mine)
    assert len(store.tasks()) == 3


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
