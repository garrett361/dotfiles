import asyncio
import contextlib
import fcntl
import json
import math
import os
from collections.abc import Generator, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from delegate.control import WaitRequest
from delegate.listing import readable_tasks
from delegate.machine import lost, unseen
from delegate.model import TERMINAL, Owner, Task, Thread
from delegate.output import request_path, stall_path
from delegate.store import TASK_ID, Corrupt, NotFound, Store, owner_key, storage_key, write_atomic
from delegate.tasks import (
    RETRY_S,
    Services,
    Spawner,
    Upgrader,
    ask,
    is_outstanding,
    own_build_id,
    supervisor_alive,
    upgrade_spawn,
)
from delegate.types import (
    Approval,
    NestedNotice,
    Refusal,
    TaskId,
    ThreadId,
)

TREE_POLL_S = 1.0
RECEIPTS_FILE = "tree-receipts.json"


@dataclass(frozen=True, kw_only=True, slots=True)
class WaitResult:
    tasks: tuple[Task, ...]
    timed_out: bool
    refusals: tuple[Refusal, ...] = ()
    notices: tuple[NestedNotice, ...] | None = None


def ready(task: Task) -> bool:
    return task.status in TERMINAL or task.status == "waiting"


def claim_dead(store: Store, task_id: TaskId, fields: tuple[str, ...] = ()) -> Task | None:
    with store.lock_thread_owner(store.task(task_id).thread_id):
        task = store.task(task_id)
        if supervisor_alive(store, task.thread_id):
            return None
        task = lost(task)
        if task.delivery == "read":
            return replace(task, result=None, result_json=None)
        if task.delivery == "pending":
            store.result_path(task, fields)
            store.save(replace(task, delivery="read"))
        return task


def thread_upgrade(store: Store, task_id: TaskId, services: Services | None) -> Upgrader:
    """A waited task's spawner, resolved only once its supervisor turns out stale."""

    def resolve() -> Spawner | None:
        return upgrade_spawn(services, store.thread(store.task(task_id).thread_id))

    return resolve


async def wait_one(
    store: Store,
    task_id: TaskId,
    caller: str | None = None,
    *,
    upgrade: Upgrader | None = None,
    fields: tuple[str, ...] = (),
) -> Task | Refusal:
    while True:
        task = store.task(task_id)
        reply = await ask(
            store, task, WaitRequest(task_id=task_id, caller=caller, fields=fields), upgrade=upgrade
        )
        if isinstance(reply, Refusal):
            return reply
        if reply is not None:
            if reply.refusal is not None:
                return reply.refusal
            if reply.task is not None:
                return reply.task
        try:
            claimed = await asyncio.to_thread(claim_dead, store, task_id, fields)
        except OSError as error:
            return Refusal(
                kind="storage_failed", fields={"subject": task_id, "error": type(error).__name__}
            )
        if claimed is not None:
            return claimed
        await asyncio.sleep(RETRY_S)


def task_notices(
    store: Store, task: Task, thread: Thread, *, running: bool | None = None
) -> tuple[NestedNotice, ...]:
    """The events a tree wait wakes on for one nested task, read from its records alone."""
    parent = thread.owner.parent_thread
    if parent is None:
        return ()
    approvals = tuple(
        NestedNotice(
            task_id=task.id,
            thread_id=thread.id,
            parent_thread=parent,
            target=thread.target.name,
            kind="approval",
            action=request.action,
            request_id=request.request_id,
            turn_id=request.turn_id,
        )
        for request in task.pending
        if isinstance(request, Approval)
    )
    if approvals:
        return approvals
    if (
        task.stall_at is not None
        and task.last_event_at is not None
        and task.status == "running"
        and not (store.delegated_running(task.thread_id) if running is None else running)
    ):
        return (
            NestedNotice(
                task_id=task.id,
                thread_id=thread.id,
                parent_thread=parent,
                target=thread.target.name,
                kind="stall",
                stall_at=task.stall_at,
                silent_since=task.last_event_at,
            ),
        )
    return ()


class TreeWatch:
    """One wait's cache of the thread records and task locations under its roots."""

    def __init__(self, *, store: Store, roots: frozenset[ThreadId]) -> None:
        self.store = store
        self.roots = roots
        self.threads: dict[ThreadId, tuple[tuple[int, int, int], Thread]] = {}
        self.task_threads: dict[TaskId, ThreadId] = {}

    def scan(self) -> tuple[NestedNotice, ...]:
        """Refresh changed records and return the pending notices of the watched subtree."""
        self.refresh_threads()
        watched = self.watched_threads()
        records = self.read_tasks(watched)
        running = self.running_parents(records)
        found: list[NestedNotice] = []
        for thread_id, tasks in records.items():
            thread = self.threads[ThreadId(storage_key(thread_id))][1]
            for task in tasks:
                found.extend(task_notices(self.store, task, thread, running=thread_id in running))
        return tuple(found)

    def refresh_threads(self) -> None:
        fresh: dict[ThreadId, tuple[tuple[int, int, int], Thread]] = {}
        for folder in self.store.threads_dir.glob("*"):
            thread_id = ThreadId(folder.name)
            try:
                path = self.store.thread_dir(thread_id) / "thread.json"
                stat = path.stat()
            except (NotFound, OSError):
                continue
            stamp = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
            cached = self.threads.get(thread_id)
            if cached is not None and cached[0] == stamp:
                fresh[thread_id] = cached
                continue
            with contextlib.suppress(NotFound, Corrupt):
                fresh[thread_id] = (stamp, self.store.thread(thread_id))
        self.threads = fresh

    def watched_threads(self) -> frozenset[ThreadId]:
        children: dict[ThreadId, list[ThreadId]] = {}
        for _, thread in self.threads.values():
            parent = thread.owner.parent_thread
            if parent is not None:
                children.setdefault(parent, []).append(thread.id)
        found: set[ThreadId] = set()
        frontier = list(self.roots)
        while frontier:
            for child in children.get(frontier.pop(), ()):
                if child not in found:
                    found.add(child)
                    frontier.append(child)
        return frozenset(found)

    def read_tasks(self, watched: frozenset[ThreadId]) -> dict[ThreadId, list[Task]]:
        held: dict[ThreadId, list[Task]] = {}
        seen: set[TaskId] = set()
        with os.scandir(self.store.tasks_dir) as entries:
            for entry in entries:
                if not entry.is_dir(follow_symlinks=False):
                    continue
                task_id = TaskId(entry.name)
                seen.add(task_id)
                cached = self.task_threads.get(task_id)
                if cached is not None and cached not in watched:
                    continue
                try:
                    task = self.store.task(task_id)
                except (NotFound, Corrupt):
                    self.task_threads.pop(task_id, None)
                    continue
                self.task_threads[task_id] = task.thread_id
                if task.thread_id in watched:
                    held.setdefault(task.thread_id, []).append(task)
        for gone in set(self.task_threads) - seen:
            self.task_threads.pop(gone, None)
        return held

    def running_parents(self, records: Mapping[ThreadId, list[Task]]) -> frozenset[ThreadId]:
        return frozenset(
            parent
            for thread_id, tasks in records.items()
            if any(task.status not in TERMINAL for task in tasks)
            and (parent := self.threads[ThreadId(storage_key(thread_id))][1].owner.parent_thread)
            is not None
        )


def receipt_key(notice: NestedNotice) -> str:
    if notice.kind == "approval":
        return f"approval:{notice.task_id}:{notice.turn_id}:{notice.request_id}"
    return f"stall:{notice.task_id}:{notice.stall_at}"


def read_receipts(folder: Path) -> frozenset[str]:
    try:
        record = json.loads((folder / RECEIPTS_FILE).read_text())
    except (OSError, ValueError):
        return frozenset()
    found = record.get("receipts") if isinstance(record, dict) else None
    return frozenset(found) if isinstance(found, list) else frozenset()


def write_receipts(folder: Path, keys: frozenset[str]) -> None:
    write_atomic(folder / RECEIPTS_FILE, json.dumps({"receipts": sorted(keys)}))


@contextlib.contextmanager
def receipts_lock(store: Store, folder: Path) -> Generator[bool, None, None]:
    """The observer's own lock file, taken without blocking and never Store.lock."""
    store.locks_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(store.locks_dir / f"{folder.name}-receipts.lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            try:
                yield True
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def claim_notices(
    store: Store, observer: Owner, candidates: Sequence[NestedNotice]
) -> tuple[NestedNotice, ...]:
    """The candidates still active and unseen by this observer, receipted under its lock."""
    if not candidates:
        return ()
    folder = store.orchestrator_path(observer)
    with receipts_lock(store, folder) as locked:
        if not locked:
            return ()
        known = read_receipts(folder)
        fresh = [notice for notice in candidates if receipt_key(notice) not in known]
        if not fresh:
            return ()
        active = []
        for notice in sorted(fresh, key=lambda item: item.task_id):
            try:
                task = store.task(notice.task_id)
                current = task_notices(store, task, store.thread(task.thread_id))
            except (NotFound, Corrupt):
                continue
            if receipt_key(notice) in {receipt_key(found) for found in current}:
                if notice.kind == "approval":
                    request = next(
                        req for req in task.pending if req.request_id == notice.request_id
                    )
                    path = request_path(store, task, request)
                else:
                    path = stall_path(store, task)
                active.append(replace(notice, result_path=path))
        if not active:
            return ()
        folder = store.orchestrator_folder(observer)
        write_receipts(folder, known | {receipt_key(notice) for notice in active})
        return tuple(active)


def drainable(
    store: Store,
    task_id: TaskId,
    waiter: asyncio.Task[Task | Refusal],
    caller: str | None,
) -> bool:
    """Whether a still-pending direct waiter should be drained now rather than cancelled."""
    if waiter.done():
        return True
    task = store.task(task_id)
    if unseen(task, caller) and (task.pending or task.stall_at is not None):
        return True
    return task.status in TERMINAL


def outstanding(store: Store, owner: Owner) -> tuple[str, ...]:
    return tuple(
        task.id
        for task, thread in sorted(
            readable_tasks(store)[0], key=lambda pair: (pair[0].created, pair[0].id)
        )
        if TASK_ID.fullmatch(task.id)
        and owner_key(thread.owner) == owner_key(owner)
        and is_outstanding(task)
    )


async def wait(
    store: Store,
    task_ids: Sequence[str],
    *,
    any_: bool,
    timeout_s: float | None,
    caller: str | None = None,
    services: Services | None = None,
    observer: Owner | None = None,
    fields: tuple[str, ...] = (),
) -> WaitResult | Refusal:
    """Until the tasks settle or ask something, or until timeout_s passes."""
    if timeout_s is not None and (not math.isfinite(timeout_s) or timeout_s < 0):
        return Refusal(kind="bad_arguments", fields={"detail": str(timeout_s)})
    ids = []
    for task_id in dict.fromkeys(task_ids):
        try:
            found = store.task(TaskId(task_id))
            store.thread(found.thread_id)
        except Corrupt:
            continue
        except NotFound:
            return Refusal(kind="unknown_task", fields={"task_id": task_id})
        if caller is None or not any_ or is_outstanding(found):
            ids.append(found.id)
    if ids:
        await asyncio.to_thread(own_build_id)
    loop = asyncio.get_running_loop()
    tree = observer is not None
    roots = (
        frozenset(store.task(task_id).thread_id for task_id in ids) if tree and ids else frozenset()
    )
    notices: tuple[NestedNotice, ...] | None = () if tree else None
    watch = TreeWatch(store=store, roots=roots) if tree else None
    async with asyncio.TaskGroup() as group:
        waits = [
            group.create_task(
                wait_one(
                    store,
                    task_id,
                    caller,
                    upgrade=thread_upgrade(store, task_id, services),
                    fields=fields,
                )
            )
            for task_id in ids
        ]
        deadline = None if timeout_s is None else loop.time() + timeout_s
        pending = set(waits)
        done = set()
        timed_out = False
        poll = tree
        selected = frozenset(ids)

        def needs_input(finished: Iterable[asyncio.Task[Task | Refusal]]) -> bool:
            return any(
                isinstance(result := waiter.result(), Refusal)
                or result.status == "waiting"
                or result.stall_at is not None
                for waiter in finished
            )

        while pending:
            remaining = None if deadline is None else max(0, deadline - loop.time())
            timeout = remaining
            if tree:
                interval = TREE_POLL_S if remaining is None else min(remaining, TREE_POLL_S)
                timeout = 0 if poll else interval
            poll = False
            settled, pending = await asyncio.wait(
                pending, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
            )
            done.update(settled)
            events = set(settled)
            unseen: tuple[NestedNotice, ...] = ()
            if tree:
                candidates: tuple[NestedNotice, ...] = ()
                if roots:
                    assert watch is not None
                    scan = group.create_task(asyncio.to_thread(watch.scan))
                    await asyncio.wait(
                        {scan},
                        timeout=None if deadline is None else max(0, deadline - loop.time()),
                    )
                    if scan.done():
                        candidates = tuple(
                            notice for notice in scan.result() if notice.task_id not in selected
                        )
                    else:
                        scan.cancel()
                late = {waiter for waiter in pending if waiter.done()}
                pending.difference_update(late)
                done.update(late)
                events |= late
                if candidates:
                    known = read_receipts(store.orchestrator_path(observer))
                    unseen = tuple(
                        notice for notice in candidates if receipt_key(notice) not in known
                    )
            if unseen or (events and (any_ or needs_input(events))):
                ready = {
                    waiter
                    for task_id, waiter in zip(ids, waits, strict=True)
                    if waiter in pending and drainable(store, task_id, waiter, caller)
                }
                if ready:
                    drained, _ = await asyncio.wait(
                        ready,
                        timeout=None if deadline is None else max(0, deadline - loop.time()),
                    )
                    done.update(drained)
                    pending.difference_update(drained)
                    events |= drained
            if (
                tree
                and unseen
                and not any(isinstance(waiter.result(), Refusal) for waiter in events)
            ):
                claimed = claim_notices(store, observer, unseen)
                if claimed:
                    notices = claimed
                    break
            if not events:
                if deadline is not None and loop.time() >= deadline:
                    timed_out = True
                    break
                continue
            if not (any_ or needs_input(events)) and pending:
                continue
            break
        for unfinished in pending:
            unfinished.cancel()
    results: list[Task] = []
    refusals = []
    for task_id, waited in zip(ids, waits, strict=True):
        if any_ and waited not in done:
            continue
        found = waited.result() if waited in done else store.task(task_id)
        if isinstance(found, Refusal):
            refusals.append(found)
        else:
            results.append(found)
    return WaitResult(
        tasks=tuple(results), timed_out=timed_out, notices=notices, refusals=tuple(refusals)
    )
