"""dg wait --tree: nested approvals and stalls surfaced to the waiting orchestrator."""

import asyncio
import contextlib
import json
import shlex
import shutil
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import World
from test_cli import in_terminal
from test_failure_paths import in_process
from test_mcp import call, connected
from test_note import shell_note
from test_store import created, owner
from test_upgrade_process import LAUNCH, previous_project

from delegate import delegate as operations
from delegate import supervisor as supervisor_module
from delegate.delegate import (
    RECEIPTS_FILE,
    TreeWatch,
    WaitResult,
    claim_notices,
    read_receipts,
)
from delegate.harnesses.fake import META_SESSION
from delegate.machine import Notify
from delegate.model import TERMINAL, Task, Thread
from delegate.store import Store, proc_ref
from delegate.supervisor import Deps, supervise
from delegate.types import (
    Approval,
    NestedNotice,
    Note,
    Question,
    Refusal,
    RequestId,
    TaskId,
    ThreadId,
)

PYTHON = shlex.quote(sys.executable)
EXIT_OK, EXIT_FAILED, EXIT_WAITING, EXIT_TIMEOUT, EXIT_REFUSED = 0, 1, 3, 4, 5


def delegate_line(brief: str, target: str = "fake") -> str:
    """A worker's shell command that delegates brief once more, returning at once."""
    escaped = brief.replace("\\", "\\\\").replace("\n", "\\n")
    return (
        f"printf %b {shlex.quote(escaped)} | {PYTHON} -m delegate delegate {target}"
        " --title child --json > /dev/null"
    )


async def until(check: Callable[[], bool], timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not check():
        assert time.monotonic() < deadline, check
        await asyncio.sleep(0.01)


def subtree_threads(store: Store, roots: set[ThreadId]) -> frozenset[ThreadId]:
    watch = TreeWatch(store=store, roots=frozenset(roots))
    watch.refresh_threads()
    return watch.watched_threads()


def nested_notices(store: Store, roots: set[ThreadId]) -> tuple[NestedNotice, ...]:
    return TreeWatch(store=store, roots=frozenset(roots)).scan()


def tree_world(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("DG_STATE_DIR", "DG_CONFIG_DIR", "DG_RUNTIME_DIR", "DG_FAKE"):
        monkeypatch.setenv(name, world.env[name])
    world.configure("max_depth = 3")


def in_process_tree(
    world: World, monkeypatch: pytest.MonkeyPatch, brief: str
) -> tuple[Store, Deps, Task]:
    tree_world(world, monkeypatch)
    store, deps, direct = in_process(world, brief, time.time)
    store.save(replace(store.thread(direct.thread_id), config_dir=Path(world.env["DG_CONFIG_DIR"])))
    return store, deps, direct


def tasks_below(world: World, task_id: str) -> list[Task]:
    thread = world.task(task_id).thread_id
    below = subtree_threads(world.store, {thread})
    return [task for task in world.store.tasks().tasks if task.thread_id in below]


def child_tasks(world: World, task_id: str) -> list[Task]:
    """The tasks delegated directly under task_id, whatever their status."""
    thread = world.task(task_id).thread_id
    return [
        task
        for task in world.store.tasks().tasks
        if task.thread_id != thread
        and world.store.thread(task.thread_id).owner.parent_thread == thread
    ]


def grandchild_tasks(world: World, task_id: str) -> list[Task]:
    """The tasks two levels under task_id, whatever their status."""
    thread = world.task(task_id).thread_id
    return [
        task
        for task in tasks_below(world, task_id)
        if world.store.thread(task.thread_id).owner.parent_thread != thread
    ]


def waiting_child(world: World, task_id: str) -> Task:
    """The nested task under task_id, once it is blocked on a permission approval."""

    def blocked(task: Task) -> bool:
        return task.status == "waiting" and any(
            isinstance(request, Approval) for request in task.pending
        )

    world.until(lambda: any(blocked(task) for task in tasks_below(world, task_id)))
    return next(task for task in tasks_below(world, task_id) if blocked(task))


def stalling_target(world: World, name: str = "twitchy", stall_s: float = 5.0) -> str:
    """A target whose workers stall after stall_s of silence."""
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    sessions = world.root / "sessions"
    config.write_text(
        config.read_text() + f"\n[targets.{name}]\n"
        'harness = "fake"\n'
        'model = "scripted"\n'
        f'options = {{ sessions = "{sessions}" }}\n'
        f"stall_s = {stall_s}\n"
    )
    return name


def under(store: Store, parent: ThreadId, pid: int) -> Task:
    return created(store, by=replace(owner(pid=pid), parent_thread=parent))


def approval(request_id: str, turn_id: str = "t1", action: str = "shell") -> Approval:
    return Approval(request_id=RequestId(request_id), turn_id=turn_id, action=action, detail=action)


def test_the_walk_reaches_any_depth_through_settled_threads(tmp_path: Path) -> None:
    store = Store(tmp_path / "state")
    root = created(store)
    middle = under(store, root.thread_id, 51123)
    grand = under(store, middle.thread_id, 51124)
    stranger = created(store)
    store.save(replace(middle, status="completed", result="done", delivery="read"))
    assert subtree_threads(store, {root.thread_id}) == frozenset(
        {middle.thread_id, grand.thread_id}
    )
    assert subtree_threads(store, {middle.thread_id}) == frozenset({grand.thread_id})
    assert stranger.thread_id not in subtree_threads(store, {root.thread_id})
    shutil.rmtree(store.thread_dir(middle.thread_id))
    assert subtree_threads(store, {root.thread_id}) == frozenset()


def test_a_claimed_notice_includes_the_latest_note(tmp_path: Path) -> None:
    store = Store(tmp_path / "state")
    root = created(store)
    child = under(store, root.thread_id, 51123)
    store.save(replace(child, status="waiting", pending=(approval("r1"),)))
    store.append_event(child.thread_id, Note(text="early"), child.id)
    candidates = nested_notices(store, {root.thread_id})
    store.append_event(child.thread_id, Note(text="latest"), child.id)
    [notice] = claim_notices(store, owner(51190), candidates)
    assert notice.note == "latest"


def test_overlapping_roots_report_a_nested_task_once(tmp_path: Path) -> None:
    store = Store(tmp_path / "state")
    root = created(store)
    middle = under(store, root.thread_id, 51123)
    grand = under(store, middle.thread_id, 51124)
    observer = owner(51190)
    store.save(replace(grand, status="waiting", pending=(approval("r1"),)))
    candidates = nested_notices(store, {root.thread_id, middle.thread_id})
    assert [notice.task_id for notice in candidates] == [grand.id]
    assert [notice.task_id for notice in claim_notices(store, observer, candidates)] == [grand.id]


def test_each_pending_approval_becomes_a_notice_and_a_question_does_not(
    tmp_path: Path,
) -> None:
    store = Store(tmp_path / "state")
    root = created(store)
    grand = under(store, root.thread_id, 51123)
    store.save(
        replace(grand, status="waiting", pending=(approval("r1"), approval("r2", turn_id="t9")))
    )
    notices = nested_notices(store, {root.thread_id})
    assert [(notice.kind, notice.request_id, notice.turn_id) for notice in notices] == [
        ("approval", "r1", "t1"),
        ("approval", "r2", "t9"),
    ]
    assert all(
        notice.task_id == grand.id
        and notice.thread_id == grand.thread_id
        and notice.parent_thread == root.thread_id
        and notice.target == "astra"
        for notice in notices
    )
    store.save(
        replace(
            grand,
            status="waiting",
            pending=(Question(request_id=RequestId("q1"), turn_id="t1", text="?", choices=("a",)),),
        )
    )
    assert nested_notices(store, {root.thread_id}) == ()


def test_a_stall_becomes_a_notice_unless_the_task_waits_on_its_own_children(
    tmp_path: Path,
) -> None:
    store = Store(tmp_path / "state")
    root = created(store)
    grand = under(store, root.thread_id, 51123)
    store.save(replace(grand, status="running", stall_at=1010.0, last_event_at=1000.0))
    [notice] = nested_notices(store, {root.thread_id})
    assert (notice.kind, notice.stall_at, notice.silent_since) == ("stall", 1010.0, 1000.0)
    child = under(store, grand.thread_id, 51124)
    assert nested_notices(store, {root.thread_id}) == ()
    store.save(replace(child, status="completed", result="done"))
    [again] = nested_notices(store, {root.thread_id})
    assert again.task_id == grand.id


def test_a_cleared_approval_is_dropped_without_a_receipt(tmp_path: Path) -> None:
    store = Store(tmp_path / "state")
    root = created(store)
    grand = under(store, root.thread_id, 51123)
    observer = owner(51190)
    store.save(replace(grand, status="waiting", pending=(approval("r1"),)))
    candidates = nested_notices(store, {root.thread_id})
    assert candidates
    store.save(replace(grand, status="running", pending=()))
    assert claim_notices(store, observer, candidates) == ()
    assert read_receipts(store.orchestrator_folder(observer)) == frozenset()


def test_receipts_dedup_per_observer_and_per_stall_interval(tmp_path: Path) -> None:
    store = Store(tmp_path / "state")
    root = created(store)
    grand = under(store, root.thread_id, 51123)
    observer = owner(51190)
    other = owner(51191)
    store.save(replace(grand, status="waiting", pending=(approval("r1"),)))
    candidates = nested_notices(store, {root.thread_id})
    [notice] = claim_notices(store, observer, candidates)
    assert notice.kind == "approval"
    assert claim_notices(store, observer, candidates) == ()
    [again] = claim_notices(store, other, candidates)
    assert again.task_id == grand.id
    store.save(replace(grand, status="running", stall_at=1010.0, last_event_at=1000.0))
    [stalled] = claim_notices(store, observer, nested_notices(store, {root.thread_id}))
    assert stalled.kind == "stall"
    store.save(replace(grand, status="running", stall_at=2020.0, last_event_at=1000.0))
    [renewed] = claim_notices(store, observer, nested_notices(store, {root.thread_id}))
    assert renewed.stall_at == 2020.0


def test_a_seen_notice_does_not_rewrite_the_owner_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Store(tmp_path / "state")
    root = created(store)
    grand = under(store, root.thread_id, 51123)
    observer = owner(51190)
    store.save(replace(grand, status="waiting", pending=(approval("r1"),)))
    candidates = nested_notices(store, {root.thread_id})
    [notice] = claim_notices(store, observer, candidates)
    assert notice.kind == "approval"
    from delegate import store as store_module

    writes = []
    real = store_module.write_atomic

    def counting(path: Path, data: str) -> None:
        if path.name == "owner.json":
            writes.append(path)
        real(path, data)

    monkeypatch.setattr(store_module, "write_atomic", counting)
    assert claim_notices(store, observer, candidates) == ()
    assert writes == []


def test_a_later_turn_reusing_a_request_id_is_a_new_notice(tmp_path: Path) -> None:
    store = Store(tmp_path / "state")
    root = created(store)
    grand = under(store, root.thread_id, 51123)
    observer = owner(51190)
    store.save(replace(grand, status="waiting", pending=(approval("r1", turn_id="t1"),)))
    [first] = claim_notices(store, observer, nested_notices(store, {root.thread_id}))
    assert first.turn_id == "t1"
    store.save(replace(grand, status="waiting", pending=(approval("r1", turn_id="t9"),)))
    [second] = claim_notices(store, observer, nested_notices(store, {root.thread_id}))
    assert second.turn_id == "t9"


def test_concurrent_claims_deliver_a_notice_once(tmp_path: Path) -> None:
    store = Store(tmp_path / "state")
    root = created(store)
    grand = under(store, root.thread_id, 51123)
    observer = owner(51190)
    store.save(replace(grand, status="waiting", pending=(approval("r1"),)))
    candidates = nested_notices(store, {root.thread_id})
    barrier = threading.Barrier(2)

    def claim() -> tuple[NestedNotice, ...]:
        barrier.wait()
        return claim_notices(store, observer, candidates)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: claim(), range(2)))
    assert sorted(result == () for result in results) == [False, True]


def test_a_missing_or_corrupt_receipts_file_reads_as_empty(tmp_path: Path) -> None:
    store = Store(tmp_path / "state")
    observer = owner(51190)
    folder = store.orchestrator_folder(observer)
    assert read_receipts(folder) == frozenset()
    (folder / RECEIPTS_FILE).write_text("{")
    assert read_receipts(folder) == frozenset()


@pytest.mark.slow
def test_a_nested_approval_wakes_a_tree_wait_once(world: World) -> None:
    orchestrator = world.orchestrator()
    brief = f"@shell {shell_note('early')}\n@shell {shell_note('latest')}\n@approve deploy"
    direct = orchestrator.delegate(f"@shell {delegate_line(brief)}\n@gate", "--max-depth", "2")
    child = waiting_child(world, direct).id
    before = (world.store.task_dir(TaskId(child)) / "task.json").read_bytes()
    ran = orchestrator.dg("wait", direct, "--tree", "--timeout", "10")
    assert ran.code == EXIT_WAITING
    [notice] = ran.json["notices"]
    assert notice["note"] == "latest"
    assert "latest" in ran.json["text"] and "early" not in ran.json["text"]
    assert len(ran.json["text"].splitlines()) == 1
    assert notice["task_id"] == child
    assert notice["thread_id"] == world.task(child).thread_id
    assert notice["parent_thread"] == world.task(direct).thread_id
    assert (notice["kind"], notice["action"], notice["request_id"]) == ("approval", "deploy", "r1")
    assert notice["target"] == "fake"
    assert f"dg approve {child} --request r1" in ran.json["text"]
    assert f"under thread {world.task(direct).thread_id}" in ran.json["text"]
    assert ran.json["tasks"] == []
    assert ran.json["next"] == f"dg status {child}"
    assert (world.store.task_dir(TaskId(child)) / "task.json").read_bytes() == before
    assert world.task(child).seen_requests == ()
    again = orchestrator.dg("wait", direct, "--tree", "--timeout", "0.5")
    assert (again.code, again.json["notices"], again.json["timed_out"]) == (EXIT_TIMEOUT, [], True)


@pytest.mark.slow
def test_a_nested_stall_wakes_a_tree_wait_with_the_stall_exit_code(world: World) -> None:
    stalling_target(world)
    orchestrator = world.orchestrator()
    brief = f"@shell {shell_note('early')}\n@shell {shell_note('latest')}\n@sleep 30"
    direct = orchestrator.delegate(
        f"@shell {delegate_line(brief, 'twitchy')}\n@gate", "--max-depth", "2"
    )
    world.until(lambda: any(task.stall_at is not None for task in tasks_below(world, direct)))
    stalled = next(task for task in tasks_below(world, direct) if task.stall_at is not None)
    ran = orchestrator.dg("wait", direct, "--tree", "--timeout", "10")
    assert ran.code == EXIT_OK
    [notice] = ran.json["notices"]
    assert notice["note"] == "latest"
    assert "latest" in ran.json["text"] and "early" not in ran.json["text"]
    assert len(ran.json["text"].splitlines()) == 1
    assert (notice["kind"], notice["task_id"]) == ("stall", stalled.id)
    assert notice["stall_at"] == stalled.stall_at
    assert notice["silent_since"] == stalled.last_event_at
    assert "has been silent" in ran.json["text"]
    assert world.task(direct).stall_at is None


@pytest.mark.slow
def test_a_new_stall_interval_is_a_new_notice(world: World) -> None:
    stalling_target(world)
    orchestrator = world.orchestrator()
    child_brief = "@gate\n@say back\n@sleep 30"
    direct = orchestrator.delegate(
        f"@shell {delegate_line(child_brief, 'twitchy')}\n@gate",
        "--max-depth",
        "2",
    )
    world.until(lambda: tasks_below(world, direct))
    child = tasks_below(world, direct)[0].id
    world.until(lambda: world.task(child).stall_at is not None)
    first = orchestrator.dg("wait", direct, "--tree", "--timeout", "10")
    assert first.code == EXIT_OK
    [first_notice] = first.json["notices"]
    world.gate(child)
    world.until(lambda: world.task(child).stall_at not in (None, first_notice["stall_at"]))
    second = orchestrator.dg("wait", direct, "--tree", "--timeout", "10")
    assert second.code == EXIT_OK
    [second_notice] = second.json["notices"]
    assert second_notice["task_id"] == child
    assert second_notice["stall_at"] != first_notice["stall_at"]


@pytest.mark.slow
def test_a_stalled_overseer_with_running_children_is_noticed_only_through_them(
    world: World,
) -> None:
    stalling_target(world)
    orchestrator = world.orchestrator()
    grand_line = delegate_line("@sleep 30", "twitchy")
    middle_brief = f"@shell {grand_line}\n@gate"
    direct = orchestrator.delegate(
        f"@shell {delegate_line(middle_brief, 'twitchy')}\n@gate", "--max-depth", "3"
    )
    world.until(lambda: grandchild_tasks(world, direct))
    grand = grandchild_tasks(world, direct)[0].id
    middle = child_tasks(world, direct)[0].id
    world.until(
        lambda: world.task(grand).stall_at is not None and world.task(middle).stall_at is not None,
        timeout_s=25,
    )
    ran = orchestrator.dg("wait", direct, "--tree", "--timeout", "10")
    assert ran.code == EXIT_OK
    [notice] = ran.json["notices"]
    assert (notice["kind"], notice["task_id"]) == ("stall", grand)


@pytest.mark.slow
def test_a_settled_middle_thread_still_leads_to_its_grandchild(world: World) -> None:
    orchestrator = world.orchestrator()
    middle_brief = f"@shell {delegate_line('@approve deploy')}\n@say mid done"
    direct = orchestrator.delegate(
        f"@shell {delegate_line(middle_brief)}\n@gate", "--max-depth", "3"
    )
    grand = waiting_child(world, direct).id
    middle = child_tasks(world, direct)[0]
    assert world.settled(middle.id).status == "completed"
    ran = orchestrator.dg("wait", direct, "--tree", "--timeout", "10")
    assert ran.code == EXIT_WAITING
    [notice] = ran.json["notices"]
    assert (notice["task_id"], notice["parent_thread"]) == (grand, middle.thread_id)


@pytest.mark.slow
def test_a_descendant_created_during_the_wait_is_noticed(world: World) -> None:
    orchestrator = world.orchestrator()
    direct = orchestrator.delegate(
        f"@gate\n@shell {delegate_line('@approve deploy')}\n@sleep 30", "--max-depth", "2"
    )
    world.started(direct)
    pid = orchestrator.background("wait", direct, "--tree", "--timeout", "15")
    world.gate(direct)
    child = waiting_child(world, direct).id
    deadline = time.monotonic() + 20
    while not any(row.get("background") == pid for row in orchestrator.inbox()):
        assert time.monotonic() < deadline, pid
        time.sleep(0.02)
    [answer] = [row for row in orchestrator.inbox() if row.get("background") == pid]
    envelope = json.loads(answer["stdout"])
    assert envelope["ok"] is True
    assert [notice["task_id"] for notice in envelope["notices"]] == [child]


@pytest.mark.slow
def test_all_tree_waits_wake_on_a_nested_approval(world: World) -> None:
    orchestrator = world.orchestrator()
    direct = orchestrator.delegate(
        f"@shell {delegate_line('@approve deploy')}\n@gate", "--max-depth", "2"
    )
    other = orchestrator.delegate("@gate")
    child = waiting_child(world, direct).id
    ran = orchestrator.dg("wait", "--all", "--tree", direct, other, "--timeout", "10")
    assert ran.code == EXIT_WAITING
    assert {task["id"] for task in ran.json["tasks"]} == {direct, other}
    assert all(task["status"] in ("starting", "running") for task in ran.json["tasks"])
    assert [notice["task_id"] for notice in ran.json["notices"]] == [child]


@pytest.mark.slow
def test_a_group_tree_wait_wakes_on_a_nested_approval(world: World) -> None:
    orchestrator = world.orchestrator()
    direct = orchestrator.delegate(
        f"@shell {delegate_line('@approve deploy')}\n@gate",
        "--group",
        "crew",
        "--max-depth",
        "2",
    )
    child = waiting_child(world, direct).id
    ran = orchestrator.dg("wait", "--group", "crew", "--tree", "--timeout", "10")
    assert ran.code == EXIT_WAITING
    assert ran.json["tasks"] == []
    assert [notice["task_id"] for notice in ran.json["notices"]] == [child]


@pytest.mark.slow
def test_a_tree_wait_times_out_like_a_plain_wait(world: World) -> None:
    orchestrator = world.orchestrator()
    direct = orchestrator.delegate("@gate")
    ran = orchestrator.dg("wait", direct, "--tree", "--timeout", "0.5")
    assert (ran.code, ran.json["timed_out"], ran.json["notices"]) == (EXIT_TIMEOUT, True, [])


def test_a_tree_wait_does_not_notice_a_directly_selected_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Store(tmp_path / "state")
    direct = created(store, supervisor=proc_ref())
    nested = under(store, direct.thread_id, 51123)
    observer = owner(51190)
    waiting = replace(nested, status="waiting", pending=(approval("r1"),))
    store.save(waiting)

    async def ready(
        store: Store, task_id: str, caller: str | None = None, *, upgrade: object = None
    ) -> Task:
        if task_id == nested.id:
            return waiting
        await asyncio.Event().wait()
        raise AssertionError

    monkeypatch.setattr(operations, "wait_one", ready)
    result = asyncio.run(
        operations.wait(
            store,
            [direct.id, nested.id],
            any_=True,
            timeout_s=1,
            observer=observer,
        )
    )
    assert isinstance(result, WaitResult)
    assert [task.id for task in result.tasks] == [nested.id]
    assert result.notices == ()
    assert read_receipts(store.orchestrator_folder(observer)) == frozenset()


def test_a_tree_wait_polls_before_its_first_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Store(tmp_path / "state")
    direct = created(store, supervisor=proc_ref())
    nested = under(store, direct.thread_id, 51123)
    observer = owner(51190)
    store.save(replace(nested, status="waiting", pending=(approval("r1"),)))
    monkeypatch.setattr(operations, "TREE_POLL_S", 60.0)
    result = asyncio.run(
        operations.wait(store, [direct.id], any_=True, timeout_s=0.2, observer=observer)
    )
    assert isinstance(result, WaitResult)
    assert result.timed_out is False
    assert [notice.request_id for notice in result.notices or ()] == ["r1"]


@pytest.mark.slow
def test_a_plain_wait_ignores_nested_events(world: World) -> None:
    orchestrator = world.orchestrator()
    direct = orchestrator.delegate(
        f"@shell {delegate_line('@approve deploy')}\n@gate", "--max-depth", "2"
    )
    waiting_child(world, direct)
    ran = orchestrator.dg("wait", direct, "--timeout", "0.5")
    assert ran.code == EXIT_TIMEOUT
    assert "notices" not in ran.json


@pytest.mark.slow
def test_repeated_tree_waits_still_return_a_waiting_direct_task(world: World) -> None:
    orchestrator = world.orchestrator()
    direct = orchestrator.delegate("@ask ready?")
    world.until(lambda: world.task(direct).status == "waiting")
    for _ in range(2):
        ran = orchestrator.dg("wait", direct, "--tree", "--timeout", "10")
        assert ran.code == EXIT_WAITING
        assert [task["id"] for task in ran.json["tasks"]] == [direct]
        assert ran.json["tasks"][0]["status"] == "waiting"
        assert ran.json["notices"] == []
        assert ran.json["next"] == f"dg answer {direct} --request r1"


@pytest.mark.slow
def test_an_approval_answered_before_the_wait_is_not_noticed(world: World) -> None:
    orchestrator = world.orchestrator()
    direct = orchestrator.delegate(
        f"@shell {delegate_line('@approve deploy')}\n@gate", "--max-depth", "2"
    )
    child = waiting_child(world, direct).id
    code, output = in_terminal(world, ["approve", child, "--request", "r1", "--json"])
    assert code == 0, output
    world.settled(child)
    ran = orchestrator.dg("wait", direct, "--tree", "--timeout", "0.5")
    assert (ran.code, ran.json["notices"]) == (EXIT_TIMEOUT, [])


@pytest.mark.slow
def test_two_observers_each_get_a_nested_notice_once(world: World) -> None:
    one = world.orchestrator()
    two = world.orchestrator()
    direct = one.delegate(f"@shell {delegate_line('@approve deploy')}\n@gate", "--max-depth", "2")
    child = waiting_child(world, direct).id
    a = one.dg("wait", direct, "--tree", "--timeout", "10")
    b = two.dg("wait", direct, "--tree", "--timeout", "10")
    assert (a.code, b.code) == (EXIT_WAITING, EXIT_WAITING)
    assert [notice["task_id"] for notice in a.json["notices"]] == [child]
    assert [notice["task_id"] for notice in b.json["notices"]] == [child]
    again = one.dg("wait", direct, "--tree", "--timeout", "0.5")
    assert (again.code, again.json["notices"]) == (EXIT_TIMEOUT, [])
    folders = sorted((world.store.root / "orchestrators").iterdir())
    assert len(folders) == 2
    assert all((folder / RECEIPTS_FILE).is_file() for folder in folders)


@pytest.mark.slow
def test_concurrent_tree_waits_deliver_a_nested_notice_once(world: World) -> None:
    orchestrator = world.orchestrator()
    child_brief = "@gate\n@approve deploy"
    direct = orchestrator.delegate(
        f"@shell {delegate_line(child_brief)}\n@gate", "--max-depth", "2"
    )
    world.until(lambda: tasks_below(world, direct))
    child = tasks_below(world, direct)[0].id
    pids = {orchestrator.background("wait", direct, "--tree", "--timeout", "6") for _ in range(2)}
    world.gate(child)
    deadline = time.monotonic() + 20
    while len(found := [row for row in orchestrator.inbox() if row.get("background") in pids]) < 2:
        assert time.monotonic() < deadline, found
        time.sleep(0.02)
    envelopes = [json.loads(row["stdout"]) for row in found]
    with_notices = [envelope for envelope in envelopes if envelope["notices"]]
    assert len(with_notices) == 1
    assert [notice["task_id"] for notice in with_notices[0]["notices"]] == [child]


@pytest.mark.slow
def test_tree_without_an_owner_is_refused_before_side_effects(world: World) -> None:
    orchestrator = world.orchestrator()
    direct = orchestrator.delegate("@gate")
    ran = world.shell().dg("wait", direct, "--tree", "--timeout", "1")
    assert ran.code == EXIT_REFUSED
    assert ran.json["error"]["kind"] == "tree_owner_required"
    assert ran.json["error"]["next"] == "dg wait"
    assert not (world.store.root / "orchestrators").exists()


@pytest.mark.slow
def test_a_nested_task_on_an_older_build_still_notices(world: World) -> None:
    old = previous_project(world.root)
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text("[targets.fake]" + config.read_text().split("[targets.fake]")[1])
    launch = world.root / "launch.py"
    launch.write_text(LAUNCH)
    command = shlex.join(
        [sys.executable, str(launch), str(old), str(world.root), "delegate", "fake", "--json"]
    )
    orchestrator = world.orchestrator()
    direct = orchestrator.delegate(
        f"@shell echo '@approve deploy' | {command} > /dev/null\n@gate", "--max-depth", "2"
    )
    child = waiting_child(world, direct).id
    ran = orchestrator.dg("wait", direct, "--tree", "--timeout", "10")
    assert ran.code == EXIT_WAITING
    [notice] = ran.json["notices"]
    assert (notice["task_id"], notice["kind"], notice["request_id"]) == (
        child,
        "approval",
        "r1",
    )


@pytest.mark.slow
@pytest.mark.parametrize("question", [False, True])
def test_cli_and_mcp_report_the_same_nested_notice(world: World, question: bool) -> None:
    orchestrator = world.orchestrator()
    brief = f"@shell {shell_note('deploying')}\n@approve deploy"
    action = "@ask ready?" if question else "@gate"
    direct = orchestrator.delegate(f"@shell {delegate_line(brief)}\n{action}", "--max-depth", "2")
    child = waiting_child(world, direct).id
    if question:
        world.until(lambda: world.task(direct).status == "waiting")

    async def scenario() -> dict:
        async with connected(world) as client:
            return await call(
                client,
                "wait",
                {META_SESSION: "parity"},
                taskIds=[direct],
                tree=True,
                timeoutMs=10000,
            )

    ran = orchestrator.dg("wait", direct, "--tree", "--timeout", "10")
    served = asyncio.run(scenario())
    assert ran.code == EXIT_WAITING
    [notice] = ran.json["notices"]
    [result] = served["notices"]
    assert (result["taskId"], result["kind"], result["requestId"]) == (
        notice["task_id"],
        notice["kind"],
        notice["request_id"],
    )
    assert (result["parentThreadId"], result["target"], result["action"]) == (
        notice["parent_thread"],
        notice["target"],
        notice["action"],
    )
    assert result["line"] in ran.json["text"]
    assert result["note"] == notice["note"] == "deploying"
    expected = f"dg answer {direct} --request r1" if question else f"dg status {child}"
    assert ran.json["next"] == served["next"] == expected
    assert notice["task_id"] == child


@pytest.mark.slow
def test_two_sessions_of_one_server_each_get_a_nested_notice_once(world: World) -> None:
    async def scenario() -> tuple[dict, dict, dict]:
        async with connected(world) as client:
            one = {META_SESSION: "s-one"}
            two = {META_SESSION: "s-two"}
            started = await call(
                client,
                "delegate_task",
                one,
                task=f"@shell {delegate_line('@approve deploy')}\n@gate",
                target="fake",
                maxDepth=2,
            )
            direct = started["taskId"]
            first = await call(client, "wait", one, taskIds=[direct], tree=True, timeoutMs=20000)
            second = await call(client, "wait", two, taskIds=[direct], tree=True, timeoutMs=20000)
            third = await call(client, "wait", one, taskIds=[direct], tree=True, timeoutMs=500)
            return first, second, third

    first, second, third = asyncio.run(scenario())
    assert len(first["notices"]) == 1
    assert len(second["notices"]) == 1
    assert first["notices"][0]["taskId"] == second["notices"][0]["taskId"]
    assert (third["notices"], third["timedOut"]) == ([], True)


@pytest.mark.slow
@pytest.mark.parametrize("any_", [True, False])
def test_a_direct_result_wins_a_simultaneous_nested_wake_and_is_delivered_once(
    world: World, monkeypatch: pytest.MonkeyPatch, any_: bool
) -> None:
    release = asyncio.Event()
    notified = asyncio.Event()
    entered = threading.Event()
    real = supervisor_module.Shell.carry_out
    real_drainable = operations.drainable

    async def holding(shell: object, effect: object, state: object, item: object) -> object:
        if isinstance(effect, Notify):
            notified.set()
            await release.wait()
        return await real(shell, effect, state, item)

    def noting(
        store: Store,
        task_id: TaskId,
        waiter: asyncio.Task[Task | Refusal],
        caller: str | None,
    ) -> bool:
        drain = real_drainable(store, task_id, waiter, caller)
        if drain:
            entered.set()
        return drain

    monkeypatch.setattr(supervisor_module.Shell, "carry_out", holding)
    monkeypatch.setattr(operations, "drainable", noting)
    child_brief = "@gate\n@approve deploy"
    nested = f"@shell {delegate_line(child_brief)}\n@gate\n@say done"
    store, deps, direct = in_process_tree(world, monkeypatch, nested)
    owner = store.thread(direct.thread_id).owner

    async def scenario() -> tuple[object, str]:
        async with asyncio.TaskGroup() as group:
            running = group.create_task(supervise(ThreadId(direct.thread_id), deps))
            await until(lambda: tasks_below(world, direct.id))
            child = tasks_below(world, direct.id)[0].id
            waited = group.create_task(
                operations.wait(
                    store,
                    [direct.id],
                    any_=any_,
                    timeout_s=None,
                    observer=owner,
                )
            )
            await until(lambda: world.logged(direct.id, "input=WaitCmd"))
            world.gate(direct.id)
            await notified.wait()
            world.gate(child)
            receipts = store.orchestrator_folder(owner) / RECEIPTS_FILE
            await until(entered.is_set)
            assert not receipts.exists()
            assert store.task(direct.id).status == "completed"
            assert store.task(direct.id).delivery == "read"
            assert not waited.done()
            release.set()
            result = await waited
            running.cancel()
            return result, child

    result, child = asyncio.run(scenario())
    assert result.timed_out is False
    assert [task.id for task in result.tasks] == [direct.id]
    assert (result.tasks[0].result, result.tasks[0].status) == ("done", "completed")
    [notice] = result.notices
    assert (notice.task_id, notice.kind, notice.request_id) == (TaskId(child), "approval", "r1")
    assert not world.logged(direct.id, "Push")


@pytest.mark.slow
@pytest.mark.parametrize("any_", [True, False])
def test_a_direct_result_and_a_concurrent_nested_approval_are_both_delivered(
    world: World, monkeypatch: pytest.MonkeyPatch, any_: bool
) -> None:
    child_brief = "@gate\n@approve deploy"
    nested = f"@shell {delegate_line(child_brief)}\n@gate"
    store, deps, direct = in_process_tree(world, monkeypatch, nested)
    owner = store.thread(direct.thread_id).owner
    real = operations.TreeWatch.scan

    def gated(self: operations.TreeWatch) -> tuple[NestedNotice, ...]:
        if self.store.task(direct.id).status not in TERMINAL:
            return ()
        return real(self)

    monkeypatch.setattr(operations.TreeWatch, "scan", gated)
    monkeypatch.setattr(operations, "TREE_POLL_S", 60.0)

    async def scenario() -> tuple[object, str, object]:
        async with asyncio.TaskGroup() as group:
            running = group.create_task(supervise(ThreadId(direct.thread_id), deps))
            await until(lambda: tasks_below(world, direct.id))
            child = tasks_below(world, direct.id)[0].id
            waited = group.create_task(
                operations.wait(
                    store,
                    [direct.id],
                    any_=any_,
                    timeout_s=2,
                    observer=owner,
                )
            )
            world.gate(child)
            await until(lambda: store.task(TaskId(child)).status == "waiting")
            world.gate(direct.id)
            await until(lambda: store.task(direct.id).status in TERMINAL)
            result = await waited
            again = await operations.wait(
                store,
                [direct.id],
                any_=True,
                timeout_s=1,
                observer=owner,
            )
            running.cancel()
            return result, child, again

    result, child, again = asyncio.run(scenario())
    assert result.timed_out is False
    assert [task.id for task in result.tasks] == [direct.id]
    assert result.tasks[0].status == "completed"
    [notice] = result.notices
    assert (notice.task_id, notice.kind, notice.request_id) == (TaskId(child), "approval", "r1")
    assert again.notices == ()


@pytest.mark.slow
def test_all_tree_waits_poll_when_a_direct_result_arrives(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    child_brief = "@gate\n@approve deploy"
    nested = f"@shell {delegate_line(child_brief)}\n@gate"
    store, deps, direct = in_process_tree(world, monkeypatch, nested)
    owner = store.thread(direct.thread_id).owner
    orchestrator = world.orchestrator()
    other = orchestrator.delegate("@gate")
    world.started(other)
    real = operations.TreeWatch.scan

    def gated(self: operations.TreeWatch) -> tuple[NestedNotice, ...]:
        if self.store.task(direct.id).status not in TERMINAL:
            return ()
        return real(self)

    monkeypatch.setattr(operations.TreeWatch, "scan", gated)
    monkeypatch.setattr(operations, "TREE_POLL_S", 60.0)

    async def scenario() -> tuple[WaitResult, str]:
        async with asyncio.TaskGroup() as group:
            running = group.create_task(supervise(ThreadId(direct.thread_id), deps))
            await until(lambda: tasks_below(world, direct.id))
            child = tasks_below(world, direct.id)[0].id
            waited = group.create_task(
                operations.wait(
                    store,
                    [direct.id, other],
                    any_=False,
                    timeout_s=2,
                    observer=owner,
                )
            )
            world.gate(child)
            await until(lambda: store.task(TaskId(child)).status == "waiting")
            world.gate(direct.id)
            await until(lambda: store.task(direct.id).status in TERMINAL)
            result = await waited
            running.cancel()
            return result, child

    result, child = asyncio.run(scenario())
    assert result.timed_out is False
    assert {task.id for task in result.tasks} == {direct.id, TaskId(other)}
    [notice] = result.notices
    assert (notice.task_id, notice.kind, notice.request_id) == (TaskId(child), "approval", "r1")


@pytest.mark.parametrize("trigger", ["deadline", "cancel"])
def test_an_abandoned_tree_wait_leaves_the_nested_notice_unclaimed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trigger: str
) -> None:
    store = Store(tmp_path / "state")
    direct = created(store, supervisor=proc_ref())
    nested = under(store, direct.thread_id, 51123)
    observer = owner(51190)
    store.save(replace(nested, status="waiting", pending=(approval("r1"),)))
    real = operations.TreeWatch.scan
    entered = threading.Event()
    release = threading.Event()

    def slow_scan(self: operations.TreeWatch) -> tuple[NestedNotice, ...]:
        if threading.current_thread() is not threading.main_thread():
            entered.set()
            release.wait(5)
        return real(self)

    monkeypatch.setattr(operations.TreeWatch, "scan", slow_scan)
    monkeypatch.setattr(operations, "TREE_POLL_S", 60.0)

    async def scenario() -> WaitResult | None:
        if trigger == "deadline":
            result = await operations.wait(
                store, [direct.id], any_=True, timeout_s=0.2, observer=observer
            )
            release.set()
            return result
        async with asyncio.TaskGroup() as group:
            task = group.create_task(
                operations.wait(store, [direct.id], any_=True, timeout_s=None, observer=observer)
            )
            assert await asyncio.to_thread(entered.wait, 2)
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        release.set()
        return None

    result = asyncio.run(scenario())
    if trigger == "deadline":
        assert entered.is_set()
    assert read_receipts(store.orchestrator_folder(observer)) == frozenset()
    if trigger == "deadline":
        assert isinstance(result, WaitResult)
        assert result.timed_out is True
        assert result.notices == ()
    again = asyncio.run(
        operations.wait(store, [direct.id], any_=True, timeout_s=2, observer=observer)
    )
    assert again.notices is not None
    assert [notice.request_id for notice in again.notices] == ["r1"]


@pytest.mark.slow
@pytest.mark.parametrize(
    ("brief", "status", "code"),
    [("@gate\n@say done", "completed", EXIT_OK), ("@gate\n@fail", "failed", EXIT_FAILED)],
)
def test_all_tree_wait_exits_waiting_for_a_nested_approval_beside_a_read_result(
    world: World, brief: str, status: str, code: int
) -> None:
    orchestrator = world.orchestrator()
    done = orchestrator.delegate(brief)
    orchestrator.background("wait", done, "--tree")
    world.until(lambda: world.logged(done, "input=WaitCmd"))
    world.gate(done)
    [finished] = orchestrator.wait_inbox(1)
    settled = json.loads(finished["stdout"])["tasks"][0]
    assert (settled["status"], finished["code"]) == (status, code)
    assert world.task(done).delivery == "read"
    direct = orchestrator.delegate(
        f"@shell {delegate_line('@approve deploy')}\n@gate", "--max-depth", "2"
    )
    child = waiting_child(world, direct).id
    ran = orchestrator.dg("wait", "--all", done, direct, "--tree", "--timeout", "10")
    assert ran.code == EXIT_WAITING
    assert [notice["task_id"] for notice in ran.json["notices"]] == [child]
    assert [task["id"] for task in ran.json["tasks"]] == [done, direct]


def test_a_warm_tree_scan_reads_only_watched_task_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Store(tmp_path / "state")
    root = created(store, supervisor=proc_ref())
    child = under(store, root.thread_id, 51123)
    nested = under(store, child.thread_id, 51124)
    store.save(replace(nested, status="waiting", pending=(approval("r1"),)))
    unrelated = [created(store, by=owner(60000 + index)) for index in range(20)]
    watch = TreeWatch(store=store, roots=frozenset({root.thread_id}))
    assert [notice.task_id for notice in watch.scan()] == [nested.id]
    tasks: list[TaskId] = []
    threads: list[ThreadId] = []
    real_task, real_thread = store.task, store.thread

    def reading_task(task_id: TaskId) -> Task:
        tasks.append(task_id)
        return real_task(task_id)

    def reading_thread(thread_id: ThreadId) -> Thread:
        threads.append(thread_id)
        return real_thread(thread_id)

    monkeypatch.setattr(store, "task", reading_task)
    monkeypatch.setattr(store, "thread", reading_thread)
    assert [notice.task_id for notice in watch.scan()] == [nested.id]
    assert sorted(tasks) == sorted([child.id, nested.id])
    assert set(tasks).isdisjoint(task.id for task in unrelated)
    assert threads == []


def test_a_tree_scan_discovers_changed_and_new_parent_links(tmp_path: Path) -> None:
    store = Store(tmp_path / "state")
    root = created(store, supervisor=proc_ref())
    elsewhere = created(store, supervisor=proc_ref())
    moved = under(store, elsewhere.thread_id, 51123)
    store.save(replace(moved, status="waiting", pending=(approval("r1"),)))
    watch = TreeWatch(store=store, roots=frozenset({root.thread_id}))
    assert watch.scan() == ()
    record = store.thread(moved.thread_id)
    store.save(replace(record, owner=replace(record.owner, parent_thread=root.thread_id)))
    assert [notice.task_id for notice in watch.scan()] == [moved.id]
    late = under(store, root.thread_id, 51124)
    store.save(replace(late, status="waiting", pending=(approval("r2"),)))
    assert {notice.task_id for notice in watch.scan()} == {moved.id, late.id}
