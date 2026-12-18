import shutil
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass

from delegate.config import Config
from delegate.model import TERMINAL, Owner, Task, Thread
from delegate.procs import stop
from delegate.stats import OutputSummary
from delegate.store import (
    TASK_KEY,
    Corrupt,
    NotFound,
    Store,
    owner_key,
    provably_dead,
    storage_errors,
    storage_key,
)
from delegate.supervisor import LOCK_FILE, exclusive
from delegate.tasks import remove_group_scratch, root_owner, settle_lost
from delegate.types import Refusal, TaskId, ThreadId
from delegate.usage import UsageTotals


def messages(events: Sequence[Mapping], selection: str) -> tuple[tuple[int, str], ...] | Refusal:
    texts = tuple(enumerate(event["text"] for event in events if event["type"] == "Message"))
    try:
        if ":" not in selection:
            index = int(selection)
            return (texts[index],) if -len(texts) <= index < len(texts) else ()
        parts = selection.split(":")
        if len(parts) > 3:
            raise ValueError(selection)
        return texts[slice(*(int(part) if part else None for part in parts))]
    except ValueError:
        return Refusal(kind="bad_arguments", fields={"detail": selection})


WATCH_KINDS = {
    "TurnStarted": "turn_started",
    "TurnEnded": "turn_ended",
    "ToolCall": "tool",
    "Message": "message",
    "Question": "question",
    "Approval": "approval",
    "HarnessFailed": "failed",
}


def watch_item(record: Mapping) -> str | None:
    if type(record.get("at")) not in (int, float):
        return None
    if record.get("type") == "Send":
        return (
            "steer" if record.get("delivery") in ("steered", "prompt", "restarted") else "followup"
        )
    return WATCH_KINDS.get(record.get("type"))


def watch_lost(store: Store, task: Task) -> bool:
    """Whether the task's thread is provably lost here, without status's writes or cleanup."""
    if task.status in TERMINAL or not provably_dead(task.supervisor):
        return False
    latest = store.latest(task.thread_id)
    return latest.supervisor is None or provably_dead(latest.supervisor)


def group_members(store: Store, owner: Owner | None, name: str) -> tuple[TaskId, ...] | Refusal:
    if owner is None:
        return Refusal(kind="owner_not_found", fields={})
    try:
        return tuple(
            task_id for task_id in store.group(owner, name).members if store.exists(task_id)
        )
    except NotFound:
        return Refusal(kind="group_unknown", fields={"group": name})


def readable_tasks(store: Store) -> tuple[list[tuple[Task, Thread]], tuple[str, ...]]:
    listing = store.tasks()
    entries = []
    unreadable = list(listing.unreadable)
    for task in listing.tasks:
        try:
            thread = store.thread(task.thread_id)
            root_owner(store, thread.owner)
        except (NotFound, Corrupt):
            unreadable.append(task.id)
        else:
            entries.append((task, thread))
    return entries, tuple(unreadable)


def listed(
    store: Store, owner: Owner | None, members: tuple[TaskId, ...] | None = None
) -> tuple[list[tuple[Task, Thread]], tuple[str, ...]]:
    """Tasks newest first with their threads: the owner's tree, or every one without an owner."""
    entries, unreadable = readable_tasks(store)
    key = None if owner is None else owner_key(root_owner(store, owner))
    selected = [
        (task, thread)
        for task, thread in entries
        if (members is None or task.id in members)
        and (key is None or owner_key(root_owner(store, thread.owner)) == key)
    ]
    return sorted(selected, key=lambda entry: (-entry[0].created, entry[0].id)), unreadable


def clear_scratch(
    store: Store, *, apply: bool = False, errors: list[Refusal] | None = None
) -> list[TaskId]:
    cleared = []
    for task in store.tasks().tasks:
        if task.status in TERMINAL:
            path = store.scratch(task.id)
            if path.is_symlink():
                continue
            with storage_errors(task.id, errors):
                if apply:
                    if path.exists():
                        shutil.rmtree(path)
                    path.mkdir(mode=0o700, exist_ok=True)
                cleared.append(task.id)
    return cleared


def collect(
    store: Store, older_than_s: float, *, apply: bool = False, errors: list[Refusal] | None = None
) -> list[ThreadId]:
    """Delete inactive threads on this host and their tasks."""
    cutoff = time.time() - older_than_s
    latest: dict[ThreadId, Task] = {}
    if older_than_s == 0:
        threads, task_ids = store.inactive_folders()
    else:
        threads = set()
        task_ids = {}
        by_thread: dict[ThreadId, list[Task]] = {}
        for task in store.tasks().tasks:
            by_thread.setdefault(task.thread_id, []).append(task)
        for thread_id, tasks in by_thread.items():
            newest = max(tasks, key=lambda task: task.created)
            if newest.supervisor is not None and not provably_dead(newest.supervisor):
                continue
            if newest.created > cutoff or any(task.status not in TERMINAL for task in tasks):
                continue
            threads.add(thread_id)
            latest[thread_id] = newest
            task_ids.update((task.id, thread_id) for task in tasks)
    if apply:
        removed = set()
        for thread_id in threads:
            folder = store.thread_dir(thread_id)
            if folder.is_symlink():
                continue
            with (
                storage_errors(thread_id, errors),
                suppress(FileNotFoundError, NotFound, Corrupt),
                exclusive(folder / LOCK_FILE) as held,
            ):
                if not held:
                    continue
                if not any(path.name != LOCK_FILE for path in folder.iterdir()):
                    (folder / LOCK_FILE).unlink()
                    continue
                if thread_id in latest:
                    newest = latest[thread_id]
                    if store.task(newest.id).supervisor != newest.supervisor:
                        continue
                else:
                    prefix = f"{storage_key(thread_id)}."
                    current = {
                        path.name
                        for path in store.tasks_dir.glob(f"{prefix}*/")
                        if TASK_KEY.fullmatch(path.name) and not path.is_symlink()
                    }
                    if current != {task for task in task_ids if task.startswith(prefix)}:
                        continue
                daemon_stopped = store.stop_daemon(thread_id)
                survivors = stop(store.procs(thread_id))
                if not daemon_stopped or survivors:
                    continue
                for path in folder.glob("*"):
                    if path.is_dir() and not path.is_symlink():
                        shutil.rmtree(path)
                    else:
                        path.unlink(missing_ok=True)
                removed.add(thread_id)
        for task_id, thread in task_ids.items():
            if thread in threads and thread not in removed:
                continue
            with storage_errors(thread or task_id, errors), suppress(FileNotFoundError):
                remove_group_scratch(store, task_id)
                shutil.rmtree(store.task_dir(task_id))
        threads = removed
        store.prune_groups()
        store.prune_orchestrator_scratch(cutoff)
        for report in (store.root / "reports").glob("*/"):
            if not report.is_symlink() and report.stat().st_mtime <= cutoff:
                with storage_errors(str(report), errors):
                    shutil.rmtree(report)
    return sorted(threads)


@dataclass(frozen=True, kw_only=True, slots=True)
class Bucket:
    """Usage summed over the tasks of one harness and model, or of all of them."""

    harness: str
    model: str
    tasks: int
    usage: UsageTotals


def usage(
    store: Store,
    owner: Owner | None,
    members: tuple[TaskId, ...] | None = None,
) -> tuple[Bucket, tuple[Bucket, ...]]:
    """The total and one bucket per (harness, model), over the owner's tree or every task."""
    entries, _ = listed(store, owner, members)
    groups: dict[tuple[str, str], list[Task]] = {}
    for task, thread in entries:
        model = thread.usage_model or thread.target.model
        groups.setdefault((thread.target.harness, model), []).append(settle_lost(store, task))
    buckets = tuple(
        Bucket(
            harness=harness,
            model=model,
            tasks=len(tasks),
            usage=sum((task.usage for task in tasks), UsageTotals()),
        )
        for (harness, model), tasks in sorted(groups.items())
    )
    total = Bucket(
        harness="",
        model="",
        tasks=len(entries),
        usage=sum((bucket.usage for bucket in buckets), UsageTotals()),
    )
    return total, buckets


LS_FIELDS = {
    "task_id",
    "parent_worker_id",
    "target",
    "status",
    "age_s",
    "title",
    "group",
    "worker_id",
    "owner_gone",
    "depth",
    "harness",
    "model",
    "permissions",
    "pinned_permissions",
    "created_at",
    "host",
    "activity",
    "silent_s",
    "requests",
    "usage",
}


def usage_json(usage: UsageTotals) -> dict[str, object]:
    from delegate.usage import reasoning_details

    return {
        **asdict(usage),
        **reasoning_details(usage),
        "unpriced_model": usage.unpriced_model or None,
    }


def bucket_json(bucket: Bucket) -> dict[str, object]:
    return {
        "harness": bucket.harness or None,
        "model": bucket.model or None,
        "tasks": bucket.tasks,
        **usage_json(bucket.usage),
    }


def listing_row(
    store: Store, task: Task, thread: Thread, now: float, keys: Sequence[str]
) -> dict[str, object]:
    from delegate.output import activity

    return {
        "worker_id": thread.id,
        "owner_gone": "owner_gone" in keys and provably_dead(thread.owner.proc),
        "depth": thread.depth,
        "harness": thread.target.harness,
        "model": thread.target.model,
        "permissions": thread.runtime_mode,
        "pinned_permissions": thread.target.permissions,
        "created_at": task.created,
        "host": task.supervisor.host if task.supervisor else None,
        "activity": activity(store.task_events(task))
        if "activity" in keys and task.status not in TERMINAL
        else None,
        "silent_s": max(0, int(now - task.last_event_at))
        if task.status == "running" and task.stall_at is not None and task.last_event_at is not None
        else None,
        "requests": [
            {"kind": type(req).__name__.lower(), "request_id": req.request_id}
            for req in task.pending
        ],
        "usage": usage_json(task.usage),
    }


def output_summary(
    config: Config,
    store: Store,
    environ: Mapping[str, str],
    *,
    owner: Owner | None,
) -> OutputSummary:
    from delegate.metrics import metrics_dir
    from delegate.stats import InvalidMetrics, aggregate_output, read_output

    root = metrics_dir(config, store.root, environ)
    try:
        return aggregate_output(
            read_output(root),
            owner=owner.harness if owner else None,
            session=owner.session if owner else None,
        )
    except (InvalidMetrics, OSError):
        return aggregate_output(())
