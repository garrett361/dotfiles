import json
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from delegate.config import Config
from delegate.model import TERMINAL, Owner, Task, Thread, WatchItem
from delegate.procs import stop
from delegate.prompts.keys import PromptKey
from delegate.prompts.render import SPILL_CHARS, render
from delegate.stats import OutputSummary
from delegate.store import (
    TASK_ID,
    Corrupt,
    NotFound,
    Store,
    hostname,
    owner_key,
    provably_dead,
    task_adapter,
)
from delegate.supervisor import LOCK_FILE, exclusive
from delegate.tasks import is_outstanding, remove_group_scratch, root_owner, settle_lost
from delegate.types import Approval, Question, Refusal, TaskId, ThreadId
from delegate.usage import UsageTotals

PANE_TIMEOUT_S = 5.0


@dataclass(frozen=True, kw_only=True, slots=True)
class Activity:
    kind: str
    text: str
    age_s: float


ACTIVITY_KINDS = {
    "TurnStarted": "started",
    "Message": "message",
    "ToolCall": "tool",
    "UsageUpdated": "usage",
    "Question": "question",
    "Approval": "approval",
}
MESSAGE_OR_TOOL_KINDS = {"Message": "message", "ToolCall": "tool"}


def event_activity(events: Sequence[Mapping], kinds: Mapping[str, str]) -> Activity | None:
    for event in reversed(events):
        kind = kinds.get(event["type"])
        if kind is not None:
            text = (
                f"{event['name']}: {event['summary']}"
                if event["type"] == "ToolCall"
                else event.get("text", event.get("action", kind))
            )
            return Activity(kind=kind, text=text[:240], age_s=max(0, time.time() - event["at"]))
    return None


def last_activity(events: Sequence[Mapping]) -> Activity | None:
    return event_activity(events, ACTIVITY_KINDS)


def last_message_or_tool(events: Sequence[Mapping]) -> Activity | None:
    return event_activity(events, MESSAGE_OR_TOOL_KINDS)


def activity(events: Sequence[Mapping], task: Task) -> Activity | None:
    if task.status in TERMINAL:
        return None
    return last_activity(events)


def empty_result(store: Store, task: Task) -> bool:
    """Whether a settled task kept no final message, read from its record."""
    return task.status in TERMINAL and store.task(task.id).result is None


def messages(events: Sequence[Mapping], selection: str) -> tuple[str, ...] | Refusal:
    texts = tuple(event["text"] for event in events if event["type"] == "Message")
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


def watch_item(record: Mapping) -> WatchItem | None:
    """One recorded event as the live view shows it, or None for an event it skips."""
    at = record.get("at")
    if not isinstance(at, (int, float)) or isinstance(at, bool):
        return None
    kind = record.get("type")
    if kind == "TurnStarted":
        return WatchItem(at=at, kind="turn_started")
    if kind == "TurnEnded":
        return WatchItem(at=at, kind="turn_ended", text=str(record.get("outcome") or ""))
    if kind == "ToolCall":
        return WatchItem(
            at=at,
            kind="tool",
            name=str(record.get("name") or ""),
            text=str(record.get("summary") or ""),
        )
    if kind == "Message":
        return WatchItem(at=at, kind="message", text=str(record.get("text") or ""))
    if kind == "Note":
        return WatchItem(at=at, kind="note", text=str(record.get("text") or ""))
    if kind == "Send":
        delivery = record.get("delivery")
        return WatchItem(
            at=at,
            kind="steer" if delivery in ("steered", "prompt", "restarted") else "followup",
            text=str(record.get("text") or ""),
        )
    if kind == "Question":
        return WatchItem(at=at, kind="question", text=str(record.get("text") or ""))
    if kind == "Approval":
        return WatchItem(
            at=at,
            kind="approval",
            name=str(record.get("action") or ""),
            text=str(record.get("detail") or ""),
        )
    if kind == "HarnessFailed":
        return WatchItem(at=at, kind="failed", text=str(record.get("kind") or ""))
    return None


def watch_pane(
    task_id: TaskId,
    *,
    environ: Mapping[str, str],
    config_dir: Path | None,
    json_output: bool,
) -> Refusal | None:
    """Open the same view in a tmux pane split beside this one, or refuse outside tmux."""
    refused = Refusal(kind="pane_unavailable", fields={"task_id": task_id})
    if not environ.get("TMUX"):
        return refused
    argv = [sys.executable, "-m", "delegate"]
    if config_dir is not None:
        argv += ["--config-dir", str(config_dir.expanduser().resolve())]
    argv += ["watch", task_id.partition(".")[0], "--pane-child"]
    if json_output:
        argv.append("--json")
    command = ["tmux", "split-window", "-h"]
    pane = environ.get("TMUX_PANE")
    if pane:
        command += ["-t", pane]
    for name in ("DG_STATE_DIR", "DG_CONFIG_DIR"):
        value = environ.get(name)
        if value:
            command += ["-e", f"{name}={Path(value).expanduser().resolve()}"]
    try:
        subprocess.run(
            [*command, *argv],
            check=True,
            timeout=PANE_TIMEOUT_S,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return refused
    return None


def watch_lost(store: Store, task: Task) -> bool:
    """Whether the task's thread is provably lost here, without status's writes or cleanup."""
    if task.status in TERMINAL or not provably_dead(task.supervisor):
        return False
    latest = store.latest(task.thread_id)
    return latest.supervisor is None or provably_dead(latest.supervisor)


TASK_METADATA = {
    "created",
    "finished_at",
    "last_event_at",
    "timeout_s",
    "supervisor",
    "answered",
    "seen_requests",
    "seen_stalls",
    "dropped_sends",
}


def task_metadata(task: Task) -> dict[str, object]:
    data = task_adapter().dump_python(task, mode="json", include=TASK_METADATA, exclude_none=True)
    supervisor = data.get("supervisor")
    if isinstance(supervisor, dict) and supervisor.get("host") == hostname():
        supervisor.pop("host")
    return data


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
    return sorted(selected, key=lambda entry: entry[0].created, reverse=True), unreadable


def clear_scratch(store: Store, *, apply: bool = False) -> list[TaskId]:
    cleared = []
    for task in store.tasks().tasks:
        if task.status in TERMINAL:
            path = store.scratch(task.id)
            if path.is_symlink():
                continue
            if apply:
                shutil.rmtree(path, ignore_errors=True)
                path.mkdir(mode=0o700, exist_ok=True)
            cleared.append(task.id)
    return cleared


def collect(store: Store, older_than_s: float, *, apply: bool = False) -> list[ThreadId]:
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
                    prefix = f"{thread_id}."
                    current = {
                        path.name
                        for path in store.tasks_dir.glob(f"{prefix}*/")
                        if TASK_ID.fullmatch(path.name) and not path.is_symlink()
                    }
                    if current != {task for task in task_ids if task.startswith(prefix)}:
                        continue
                daemon_stopped = store.stop_daemon(thread_id)
                survivors = stop(store.procs(thread_id))
                if not daemon_stopped or survivors:
                    continue
                for path in folder.glob("*"):
                    if path.is_dir() and not path.is_symlink():
                        shutil.rmtree(path, ignore_errors=True)
                    else:
                        path.unlink(missing_ok=True)
                removed.add(thread_id)
        for task_id, thread in task_ids.items():
            if thread in threads and thread not in removed:
                continue
            remove_group_scratch(store, task_id)
            shutil.rmtree(store.task_dir(task_id), ignore_errors=True)
        threads = removed
        store.prune_groups()
        store.prune_orchestrator_scratch(cutoff)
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


LS_HISTORY_LIMIT = 3
LS_DEFAULT_LIMIT = 15
OUTPUT_COMMANDS_LIMIT = 5


def spill_result(
    directory: Path, payload: str, *, suffix: str = ".txt", tag: str | None = None
) -> tuple[str, str]:
    """Atomically write a large payload to a private task file and return its path and preview."""
    import hashlib

    from delegate.prompts.render import PREVIEW_CHARS
    from delegate.store import write_atomic

    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    digest = hashlib.sha256(f"{tag or ''}\0{payload}".encode()).hexdigest()[:12]
    target = directory / f"result-{digest}{suffix}"
    write_atomic(target, payload)
    preview = payload[:PREVIEW_CHARS]
    if len(payload) > PREVIEW_CHARS:
        preview = preview.rstrip() + "..."
    return str(target.resolve()), preview


def spill_message(
    store: Store, task_id: TaskId, message: str, selection: str
) -> tuple[str, str] | None:
    if len(message) <= SPILL_CHARS:
        return None
    return spill_result(store.task_dir(task_id), message, tag=f"message:{selection}")


def spill_payload(
    store: Store,
    task_id: TaskId,
    text: str | None,
    data: Mapping[str, object] | None,
    fields: Sequence[str] | None,
) -> tuple[str, str] | None:
    payload = json.dumps(data, ensure_ascii=False) if data is not None else text
    if (
        payload is None
        or max(
            len(payload.encode()),
            len(json.dumps(payload, ensure_ascii=False)) - 2,
            len(text or ""),
        )
        <= SPILL_CHARS
    ):
        return None
    return spill_result(
        store.task_dir(task_id),
        payload,
        suffix=".json" if data is not None else ".txt",
        tag=",".join(fields) if fields else None,
    )


LS_COMPACT = ("task_id", "target", "status", "age_s", "title", "asks", "note")
LS_FIELDS = {
    *LS_COMPACT,
    "thread_id",
    "parent_thread",
    "owner_gone",
    "depth",
    "harness",
    "model",
    "permissions",
    "plan",
    "pinned_permissions",
    "silent",
    "activity",
    "started_at",
    "usage",
    "host",
}


def started_at(created: float) -> str:
    return datetime.fromtimestamp(created).astimezone().isoformat(timespec="seconds")


def request_text(request: Question | Approval) -> str:
    return request.text if isinstance(request, Question) else request.action


def silence(config: Config, task: Task) -> str:
    if task.status != "running" or task.stall_at is None or task.last_event_at is None:
        return ""
    from delegate.prompts.render import duration_text

    return render(
        PromptKey.SILENT,
        audience_harness=None,
        prompts_dir=config.prompts_dir,
        duration=duration_text(time.time() - task.last_event_at),
    )


def listing_row(
    store: Store, config: Config, task: Task, thread: Thread, owner_dead: bool, now: float
) -> dict[str, object]:
    active = task.status not in TERMINAL
    latest = activity(store.task_events(task, tail_bytes=65536), task) if active else None
    note = store.latest_note(task) if active else None
    return {
        "task_id": task.id,
        "thread_id": task.thread_id,
        "parent_thread": thread.owner.parent_thread,
        "owner_gone": owner_dead,
        "depth": thread.depth,
        "title": task.title,
        "target": thread.target.name,
        "harness": thread.target.harness,
        "model": thread.target.model,
        "permissions": thread.runtime_mode,
        "plan": thread.interaction_mode == "plan",
        "pinned_permissions": thread.target.permissions,
        "status": task.status,
        "silent": silence(config, task),
        "activity": asdict(latest) if latest is not None else None,
        "note": note,
        "age_s": round(now - task.created),
        "started_at": started_at(task.created),
        "usage": asdict(task.usage),
        "host": task.supervisor.host
        if task.supervisor and task.supervisor.host != hostname()
        else "",
        "asks": "; ".join(request_text(request) for request in task.pending),
    }


def listing_entries(
    store: Store,
    owner: Owner | None,
    members: tuple[TaskId, ...] | None,
    group: str | None,
    fields: Sequence[str] | None,
    pending: Owner | None,
) -> tuple[list[tuple[Task, Thread]], tuple[str, ...]] | Refusal:
    entries, unreadable = listed(store, owner, members)
    if group is not None and fields is not None:
        accepted: set[str] = set()
        for task, _ in entries:
            accepted.update(task.result_json or {})
            properties = (store.schema(task.id) or {}).get("properties")
            if isinstance(properties, dict):
                accepted.update(properties)
        if unknown := set(fields) - accepted:
            return Refusal(
                kind="fields_unknown",
                fields={
                    "group": group,
                    "fields": ", ".join(sorted(unknown)),
                    "accepted": ", ".join(sorted(accepted)) or "none",
                },
            )
    entries = [(settle_lost(store, task), thread) for task, thread in entries]
    if pending is not None:
        entries = [
            (task, thread)
            for task, thread in entries
            if owner_key(thread.owner) == owner_key(pending)
            and (is_outstanding(task) or task.pending)
        ]
    return entries, unreadable


@dataclass(frozen=True, kw_only=True, slots=True)
class EntrySelection:
    shown: tuple[tuple[Task, Thread], ...]
    omitted_history: int
    overflow_actionable: int


def dead_owners(entries: Sequence[tuple[Task, Thread]]) -> dict[TaskId, bool]:
    return {task.id: provably_dead(thread.owner.proc) for task, thread in entries}


def select_entries(
    entries: Sequence[tuple[Task, Thread]],
    *,
    owner_dead: Mapping[TaskId, bool],
    status: str | None = None,
    target: str | None = None,
    limit: int | None = None,
    verbose: bool = False,
    history_limit: int = 10,
) -> EntrySelection:
    """Partition into never-hidden actionable rows and recent settled history, applying budgets."""
    actionable: list[tuple[Task, Thread]] = []
    history: list[tuple[Task, Thread]] = []
    for task, thread in entries:
        if (status is not None and task.status != status) or (
            target is not None and thread.target.name != target
        ):
            continue
        if (
            task.status not in TERMINAL
            or task.pending
            or (task.delivery == "pending" and not owner_dead[task.id])
        ):
            actionable.append((task, thread))
        else:
            history.append((task, thread))
    history.sort(
        key=lambda pair: max(pair[0].last_event_at or 0, pair[0].finished_at or 0, pair[0].created),
        reverse=True,
    )
    if verbose:
        shown_actionable, shown_history = actionable, history
    elif limit is not None:
        shown_actionable = actionable[:limit]
        shown_history = history[: max(0, limit - len(shown_actionable))]
    else:
        shown_actionable = actionable[:LS_DEFAULT_LIMIT]
        shown_history = history[: min(history_limit, LS_DEFAULT_LIMIT - len(shown_actionable))]
    return EntrySelection(
        shown=tuple([*shown_actionable, *shown_history]),
        omitted_history=len(history) - len(shown_history),
        overflow_actionable=len(actionable) - len(shown_actionable),
    )


def output_summary(
    config: Config,
    store: Store,
    environ: Mapping[str, str],
    *,
    owner: Owner | None,
    verbose: bool = False,
) -> OutputSummary:
    """Read and aggregate dg's own output metrics, bounded unless verbose."""
    from delegate.metrics import metrics_dir
    from delegate.stats import InvalidMetrics, aggregate_output, read_output

    root = metrics_dir(config, store.root, environ)
    limit = None if verbose else OUTPUT_COMMANDS_LIMIT
    try:
        return aggregate_output(
            read_output(root),
            owner=owner.harness if owner else None,
            session=owner.session if owner else None,
            limit=limit,
        )
    except (InvalidMetrics, OSError):
        return aggregate_output((), limit=limit)
