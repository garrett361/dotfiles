"""Thread and task folders, written atomically."""

import contextlib
import fcntl
import hashlib
import json
import os
import re
import secrets
import shutil
import socket
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Generator, Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from delegate.config import NATIVE_ROUTE, Limits, Target
from delegate.model import TERMINAL, Group, Owner, Task, Thread
from delegate.modes import runtime_rank
from delegate.state_version import SCHEMA_VERSION, unversioned, versioned
from delegate.state_version import UnsupportedVersion as UnsupportedVersion
from delegate.types import (
    FORBID,
    Effort,
    Event,
    InteractionMode,
    NativeSessionId,
    Permissions,
    PlanWindow,
    ProcRef,
    RequestId,
    Send,
    TaskId,
    ThreadId,
)

if TYPE_CHECKING:
    from pydantic import TypeAdapter

STATE_ENV = "DG_STATE_DIR"
DEFAULT_STATE = Path("~/.local/state/delegate")
ID = re.compile(r"[0-9a-f]{4,16}")
REQUEST = re.compile(r"[A-Za-z0-9._-]{1,64}")
UNSAFE = re.compile(r"[^A-Za-z0-9._-]")
BRIEF_FILE = "brief.md"
TASK_FILE = "task.json"
BUILD_FILE = "build.json"
RESULT_FILE = "result.md"
PROMPT_FILE = "prompt.md"
SCHEMA_FILE = "schema.json"
REJECTED_FILE = "rejected.json"
READ_FILE = "read-receipt"
ID_ATTEMPTS = 32
PROC = Path("/proc")
BOOT_ID = PROC / "sys" / "kernel" / "random" / "boot_id"
START_TICKS_FIELD = 19
OWNER_ONLY = 0o600
NOTE_SCAN_BYTES = 65536


class NotFound(LookupError):
    """No thread or task folder by that id, or the id is malformed."""


class Corrupt(ValueError):
    """A record file that does not parse or does not match its record type."""


class LockNotHeld(RuntimeError):
    """A store call that must run under the owner's lock ran without it."""


class LockHeld(RuntimeError):
    """This thread asked for an owner lock it already holds, which would wait forever."""


@dataclass(frozen=True, kw_only=True, slots=True)
class Listing:
    """Every readable task, and the ids of task or thread records that could not be read."""

    tasks: tuple[Task, ...]
    unreadable: tuple[str, ...]


def state_dir(environ: Mapping[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    return Path(env.get(STATE_ENV) or DEFAULT_STATE).expanduser()


def hostname() -> str:
    return socket.gethostname()


def start_key(pid: int) -> str:
    """When pid started, immune to clock steps: boot id and start ticks on Linux, else the
    unshifted start time psutil keeps privately for its own pid-reuse check (psutil pinned < 8)."""
    if sys.platform.startswith("linux"):
        fields = (PROC / str(pid) / "stat").read_text().rpartition(")")[2].split()
        return f"{BOOT_ID.read_text().strip()}:{fields[START_TICKS_FIELD]}"
    import psutil

    return repr(psutil.Process(pid)._proc.create_time(monotonic=True))


def proc_ref(pid: int | None = None) -> ProcRef:
    """A reference to a live process on this host, by default this one."""
    import psutil

    process = psutil.Process(pid)
    return ProcRef(
        pid=process.pid,
        start_key=start_key(process.pid),
        host=hostname(),
        started=process.create_time(),
        pgid=os.getpgid(process.pid),
    )


def is_running(proc: ProcRef) -> bool:
    """False only when the process is provably gone: no such pid, a pid reused since, or a
    zombie, which a long-lived parent such as dg mcp holds until it reaps it."""
    import psutil

    try:
        if start_key(proc.pid) != proc.start_key:
            return False
        return psutil.Process(proc.pid).status() != psutil.STATUS_ZOMBIE
    except (FileNotFoundError, ProcessLookupError, psutil.NoSuchProcess):
        return False
    except psutil.AccessDenied:
        return True


def provably_dead(proc: ProcRef | None) -> bool:
    return proc is not None and proc.host == hostname() and not is_running(proc)


def owner_key(owner: Owner) -> str:
    proc = owner.proc
    return UNSAFE.sub("_", f"{proc.host}-{proc.pid}-{proc.start_key}")


def write_atomic(path: Path, data: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as file:
            file.write(data)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


@dataclass(frozen=True, kw_only=True, slots=True)
class StoredTargetV1:
    __pydantic_config__ = FORBID

    name: str
    harness: str
    route: str = NATIVE_ROUTE
    model: str
    options: Mapping[str, str] = field(default_factory=dict)
    effort: Effort | None = None
    mode: Permissions | None = None
    mode_limit: Permissions = "full-access"
    ignore_mode_ceiling: bool = False
    note: str = ""
    stall_s: float | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class StoredLimitsV1:
    __pydantic_config__ = FORBID

    max_mode: Permissions = "auto"
    default_runtime_mode: Permissions = "auto"
    max_depth: int = 1
    max_running: int = 8
    idle_close_s: int = 120
    stall_s: float = 600
    result_budget_bytes: int = 16_000
    max_cost_usd: float | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class StoredThreadV1:
    __pydantic_config__ = FORBID

    id: ThreadId
    target: StoredTargetV1
    cwd: Path
    owner: Owner
    runtime_mode: Permissions
    interaction_mode: InteractionMode
    depth: int
    max_depth: int
    created: float
    native_id: NativeSessionId | None = None
    usage_model: str | None = None
    limits: StoredLimitsV1 = field(default_factory=StoredLimitsV1)
    config_dir: Path | None = None


def thread_from_v1(stored: StoredThreadV1) -> Thread:
    cap = stored.target.mode_limit
    pinned = stored.target.mode
    if pinned is None and stored.target.ignore_mode_ceiling is True:
        pinned = cap
    if pinned is not None:
        pinned = min(pinned, cap, key=runtime_rank)
    target = Target(
        name=stored.target.name,
        harness=stored.target.harness,
        route=stored.target.route,
        model=stored.target.model,
        options=stored.target.options,
        effort=stored.target.effort,
        permissions=pinned,
        note=stored.target.note,
        stall_s=stored.target.stall_s,
    )
    limits = Limits(
        max_permissions=min(stored.limits.max_mode, cap, key=runtime_rank),
        unknown_parent_permissions=stored.limits.default_runtime_mode,
        max_depth=stored.limits.max_depth,
        max_running=stored.limits.max_running,
        idle_close_s=stored.limits.idle_close_s,
        stall_s=stored.limits.stall_s,
        result_budget_bytes=stored.limits.result_budget_bytes,
        max_cost_usd=stored.limits.max_cost_usd,
    )
    return Thread(
        id=stored.id,
        target=target,
        cwd=stored.cwd,
        owner=stored.owner,
        runtime_mode=min(stored.runtime_mode, cap, key=runtime_rank),
        interaction_mode=stored.interaction_mode,
        depth=stored.depth,
        max_depth=stored.max_depth,
        created=stored.created,
        native_id=stored.native_id,
        usage_model=stored.usage_model,
        limits=limits,
        config_dir=stored.config_dir,
    )


def thread_to_v1(thread: Thread) -> StoredThreadV1:
    target = StoredTargetV1(
        name=thread.target.name,
        harness=thread.target.harness,
        route=thread.target.route,
        model=thread.target.model,
        options=thread.target.options,
        effort=thread.target.effort,
        mode=thread.target.permissions,
        note=thread.target.note,
        stall_s=thread.target.stall_s,
    )
    limits = StoredLimitsV1(
        max_mode=thread.limits.max_permissions,
        default_runtime_mode=thread.limits.unknown_parent_permissions,
        max_depth=thread.limits.max_depth,
        max_running=thread.limits.max_running,
        idle_close_s=thread.limits.idle_close_s,
        stall_s=thread.limits.stall_s,
        result_budget_bytes=thread.limits.result_budget_bytes,
        max_cost_usd=thread.limits.max_cost_usd,
    )
    return StoredThreadV1(
        id=thread.id,
        target=target,
        cwd=thread.cwd,
        owner=thread.owner,
        runtime_mode=thread.runtime_mode,
        interaction_mode=thread.interaction_mode,
        depth=thread.depth,
        max_depth=thread.max_depth,
        created=thread.created,
        native_id=thread.native_id,
        usage_model=thread.usage_model,
        limits=limits,
        config_dir=thread.config_dir,
    )


@cache
def thread_adapter() -> "TypeAdapter[Thread]":
    from pydantic import TypeAdapter

    return TypeAdapter(Thread)


@cache
def thread_v1_adapter() -> "TypeAdapter[StoredThreadV1]":
    from pydantic import TypeAdapter

    return TypeAdapter(StoredThreadV1)


@cache
def task_adapter() -> "TypeAdapter[Task]":
    from pydantic import TypeAdapter

    return TypeAdapter(Task)


@cache
def group_adapter() -> "TypeAdapter[Group]":
    from pydantic import TypeAdapter

    return TypeAdapter(Group)


@cache
def proc_adapter() -> "TypeAdapter[ProcRef]":
    from pydantic import TypeAdapter

    return TypeAdapter(ProcRef)


@cache
def event_adapter() -> "TypeAdapter[Event | Send]":
    from pydantic import TypeAdapter

    return TypeAdapter(Event | Send)


class Store:
    """One owner-only folder per thread and per task; the supervisor writes after creation."""

    def __init__(self, root: Path, *, initialize: bool = True) -> None:
        self.root = root
        self.threads_dir = root / "threads"
        self.tasks_dir = root / "tasks"
        self.locks_dir = root / "locks"
        self.requests_dir = root / "requests"
        self.held: dict[str, int] = {}
        if initialize:
            self.initialize()

    def orchestrator_path(self, owner: Owner) -> Path:
        """The owner's folder path, which may not exist yet."""
        key = hashlib.sha256((owner_key(owner) + ":" + (owner.session or "")).encode()).hexdigest()
        return self.root / "orchestrators" / key

    def orchestrator_folder(self, owner: Owner) -> Path:
        """The owner's folder, created with its process record; scratch and receipts live in it."""
        folder = self.orchestrator_path(owner)
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        folder.chmod(0o700)
        write_atomic(folder / "owner.json", proc_adapter().dump_json(owner.proc).decode())
        return folder

    def orchestrator_scratch(self, owner: Owner) -> Path:
        scratch = self.orchestrator_folder(owner) / "scratch"
        scratch.mkdir(mode=0o700, exist_ok=True)
        scratch.chmod(0o700)
        return scratch

    def prune_orchestrator_scratch(self, cutoff: float) -> None:
        for folder in (self.root / "orchestrators").glob("*"):
            if folder.is_symlink() or not folder.is_dir():
                continue
            try:
                proc = proc_adapter().validate_json((folder / "owner.json").read_bytes())
                if provably_dead(proc) and folder.stat().st_mtime <= cutoff:
                    shutil.rmtree(folder)
            except (OSError, ValueError):
                continue

    def initialize(self) -> None:
        for folder in (
            self.root,
            self.threads_dir,
            self.tasks_dir,
            self.locks_dir,
            self.requests_dir,
        ):
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            folder.chmod(0o700)

    def save_plan(self, harness: str, windows: tuple[PlanWindow, ...], observed_at: float) -> None:
        path = self.root / "plans" / f"{harness}.json"
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_atomic(
            path,
            json.dumps(
                {
                    "schema_version": SCHEMA_VERSION,
                    "observed_at": observed_at,
                    "windows": [asdict(window) for window in windows],
                }
            ),
        )

    def plans(self) -> dict[str, object]:
        result = {}
        for path in sorted((self.root / "plans").glob("*.json")):
            try:
                result[path.stem] = unversioned(path.read_bytes())
            except (OSError, ValueError):
                continue
        return result

    def group_folder(self, owner: Owner, name: str) -> Path:
        from urllib.parse import quote

        folder = quote(name, safe="").replace(".", "%2E")
        return self.root / "groups" / owner_key(owner) / folder

    def group_path(self, owner: Owner, name: str) -> Path:
        key = hashlib.sha256((owner_key(owner) + ":" + name).encode()).hexdigest()
        return self.root / "groups" / f"{key}.json"

    def group(self, owner: Owner, name: str) -> Group:
        path = self.group_path(owner, name)
        if not path.exists():
            raise NotFound(name)
        return group_adapter().validate_python(unversioned(path.read_bytes()))

    def join_group(self, owner: Owner, name: str, task_id: TaskId) -> None:
        self.require_lock(owner)
        path = self.group_path(owner, name)
        group = self.group(owner, name) if path.exists() else Group(name=name, owner=owner)
        if task_id in group.members:
            return
        path.parent.mkdir(mode=0o700, exist_ok=True)
        folder = self.group_folder(owner, name) / task_id
        folder.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        scratch = self.task_dir(task_id) / "scratch"
        if not scratch.is_symlink():
            scratch.rename(folder)
            scratch.symlink_to(folder.resolve(), target_is_directory=True)
        write_atomic(
            path,
            versioned(group_adapter().dump_json(replace(group, members=(*group.members, task_id)))),
        )

    def prune_groups(self) -> None:
        for path in (self.root / "groups").glob("*.json"):
            try:
                group = group_adapter().validate_python(unversioned(path.read_bytes()))
                with self.lock(group.owner):
                    group = group_adapter().validate_python(unversioned(path.read_bytes()))
                    members = tuple(task_id for task_id in group.members if self.exists(task_id))
                    if not members:
                        path.unlink()
                    elif members != group.members:
                        write_atomic(
                            path,
                            versioned(group_adapter().dump_json(replace(group, members=members))),
                        )
            except (FileNotFoundError, ValueError):
                continue

    def thread_dir(self, thread_id: ThreadId) -> Path:
        return self.folder(self.threads_dir, thread_id)

    def task_dir(self, task_id: TaskId) -> Path:
        return self.folder(self.tasks_dir, task_id)

    def folder(self, parent: Path, record_id: str) -> Path:
        if not ID.fullmatch(record_id):
            raise NotFound(record_id)
        return parent / record_id

    def reserve(self, parent: Path) -> str:
        self.initialize()
        for attempt in range(ID_ATTEMPTS):
            record_id = secrets.token_hex(2 + attempt // 8)
            try:
                (parent / record_id).mkdir(mode=0o700)
            except FileExistsError:
                continue
            return record_id
        raise FileExistsError(parent)

    def new_thread_id(self) -> ThreadId:
        """Reserve a thread folder by exclusive mkdir, retrying on a collision."""
        return ThreadId(self.reserve(self.threads_dir))

    def unused_task_id(self) -> TaskId:
        """A task id with no folder yet, for a task that may start later and make it then."""
        for attempt in range(ID_ATTEMPTS):
            record_id = secrets.token_hex(2 + attempt // 8)
            if not (self.tasks_dir / record_id).exists():
                return TaskId(record_id)
        raise FileExistsError(self.tasks_dir)

    def new_task_id(self) -> TaskId:
        """Reserve a task folder by exclusive mkdir, retrying on a collision."""
        return TaskId(self.reserve(self.tasks_dir))

    def create(
        self,
        thread: Thread,
        task: Task,
        brief: str,
        prompt: str,
        schema: Mapping[str, object] | None = None,
    ) -> None:
        """Write a delegated task's files: thread, brief, first prompt, schema, then the task."""
        self.save(thread)
        folder = self.task_dir(task.id)
        write_atomic(folder / BRIEF_FILE, brief)
        write_atomic(folder / PROMPT_FILE, prompt)
        if schema is not None:
            write_atomic(folder / SCHEMA_FILE, json.dumps(schema))
        self.scratch(task.id).mkdir(mode=0o700, exist_ok=True)
        self.save(task)

    def follow_up(self, task: Task, brief: str, schema: Mapping[str, object] | None = None) -> None:
        """Create a follow-up task's folder exclusively, then its brief, prompt and record."""
        folder = self.task_dir(task.id)
        folder.mkdir(mode=0o700)
        write_atomic(folder / BRIEF_FILE, brief)
        write_atomic(folder / PROMPT_FILE, brief)
        if schema is not None:
            write_atomic(folder / SCHEMA_FILE, json.dumps(schema))
        self.scratch(task.id).mkdir(mode=0o700, exist_ok=True)
        self.save(task)

    def scratch(self, task_id: TaskId) -> Path:
        path = self.task_dir(task_id) / "scratch"
        if path.is_symlink():
            resolved = path.resolve()
            if (
                resolved.is_relative_to((self.root / "groups").resolve())
                and resolved.name == task_id
            ):
                return resolved
        return path

    def exists(self, task_id: TaskId) -> bool:
        return (self.task_dir(task_id) / TASK_FILE).exists()

    def prompt(self, task_id: TaskId) -> str:
        return (self.task_dir(task_id) / PROMPT_FILE).read_text()

    def schema(self, task_id: TaskId) -> Mapping[str, object] | None:
        path = self.task_dir(task_id) / SCHEMA_FILE
        return json.loads(path.read_text()) if path.exists() else None

    def reject(self, task_id: TaskId, output: str | None, problem: str) -> None:
        """Keep a structured result that failed its schema, and why, for status to show."""
        record = {"output": output, "problem": problem, "schema_version": SCHEMA_VERSION}
        write_atomic(self.task_dir(task_id) / REJECTED_FILE, json.dumps(record))

    def rejected(self, task_id: TaskId) -> Mapping[str, str | None] | None:
        path = self.task_dir(task_id) / REJECTED_FILE
        return unversioned(path.read_text()) if path.exists() else None

    def save(self, record: Thread | Task) -> None:
        """Write the record's file through a temporary file and os.replace."""
        if isinstance(record, Thread):
            path = self.thread_dir(record.id) / "thread.json"
            data = thread_v1_adapter().dump_json(thread_to_v1(record), indent=2)
        else:
            path = self.task_dir(record.id) / TASK_FILE
            data = task_adapter().dump_json(record, indent=2)
            if record.result is not None:
                write_atomic(self.task_dir(record.id) / RESULT_FILE, record.result)
        write_atomic(path, versioned(data))
        if isinstance(record, Task):
            for dependency in record.after:
                folder = self.task_dir(dependency) / "reducers"
                with contextlib.suppress(FileNotFoundError):
                    folder.mkdir(mode=0o700, exist_ok=True)
                    receipt = folder / record.id
                    if not receipt.exists():
                        write_atomic(receipt, record.id)

    def reducers(self, task_id: TaskId) -> tuple[Task, ...]:
        found = []
        for receipt in (self.task_dir(task_id) / "reducers").glob("*"):
            try:
                candidate = self.task(TaskId(receipt.name))
            except NotFound:
                continue
            if task_id in candidate.after:
                found.append(candidate)
        return tuple(found)

    def thread(self, thread_id: ThreadId) -> Thread:
        path = self.thread_dir(thread_id) / "thread.json"
        try:
            record = unversioned(path.read_text())
        except FileNotFoundError as error:
            raise NotFound(thread_id) from error
        except ValueError as error:
            raise Corrupt(thread_id) from error
        target = record.get("target")
        if (
            isinstance(target, dict)
            and "ignore_mode_ceiling" in target
            and type(target["ignore_mode_ceiling"]) is not bool
        ):
            raise Corrupt(thread_id)
        try:
            return thread_from_v1(thread_v1_adapter().validate_python(record))
        except ValueError as error:
            raise Corrupt(thread_id) from error

    def task(self, task_id: TaskId) -> Task:
        try:
            record = unversioned((self.task_dir(task_id) / TASK_FILE).read_text())
            task = task_adapter().validate_python(record)
        except FileNotFoundError as error:
            raise NotFound(task_id) from error
        except ValueError as error:
            raise Corrupt(task_id) from error
        if (
            task.status in TERMINAL
            and task.delivery == "pending"
            and (self.task_dir(task_id) / READ_FILE).exists()
        ):
            return replace(task, delivery="read")
        return task

    def brief(self, task_id: TaskId) -> str:
        return (self.task_dir(task_id) / BRIEF_FILE).read_text()

    def active_tasks(self) -> Generator[Task]:
        with os.scandir(self.tasks_dir) as entries:
            for entry in entries:
                if not entry.is_dir():
                    continue
                try:
                    task = self.task(TaskId(entry.name))
                except (Corrupt, NotFound):
                    continue
                if task.status not in TERMINAL:
                    yield task

    def tasks(self, owner: Owner | None = None) -> Listing:
        """Every created task, optionally only those whose thread belongs to owner."""
        found: list[Task] = []
        unreadable: list[str] = []
        owners: dict[ThreadId, Owner] = {}
        for path in sorted(self.tasks_dir.glob("*/task.json")):
            try:
                task = self.task(TaskId(path.parent.name))
                if owner is not None and task.thread_id not in owners:
                    owners[task.thread_id] = self.thread(task.thread_id).owner
            except (Corrupt, NotFound):
                unreadable.append(path.parent.name)
                continue
            if owner is None or owners[task.thread_id] == owner:
                found.append(task)
        return Listing(tasks=tuple(found), unreadable=tuple(unreadable))

    def inactive_folders(self) -> tuple[set[ThreadId], set[TaskId]]:
        """Find folders without a live supervisor even when task schemas have changed."""
        threads = {
            ThreadId(p.name)
            for p in self.threads_dir.glob("*/")
            if ID.fullmatch(p.name) and not p.is_symlink()
        }
        tasks: dict[TaskId, ThreadId | None] = {}
        active: set[ThreadId] = set()
        for folder in self.tasks_dir.glob("*/"):
            if not ID.fullmatch(folder.name) or folder.is_symlink():
                continue
            task_id = TaskId(folder.name)
            tasks[task_id] = None
            try:
                record = unversioned((folder / TASK_FILE).read_bytes())
                thread_id = record.get("thread_id")
                if not isinstance(thread_id, str) or not ID.fullmatch(thread_id):
                    continue
                tasks[task_id] = ThreadId(thread_id)
                supervisor = record.get("supervisor")
                if supervisor is not None and not provably_dead(
                    proc_adapter().validate_python(supervisor)
                ):
                    active.add(ThreadId(thread_id))
            except (OSError, ValueError):
                continue
        for thread in threads.difference(tasks.values()):
            if any(not provably_dead(proc) for proc in self.procs(thread)):
                active.add(thread)
        return threads - active, {task for task, thread in tasks.items() if thread not in active}

    def latest(self, thread_id: ThreadId) -> Task:
        """The most recently created task, which need not be the thread's active task."""
        tasks = [task for task in self.tasks().tasks if task.thread_id == thread_id]
        if not tasks:
            raise NotFound(thread_id)
        return max(tasks, key=lambda task: task.created)

    def delegated_running(self, thread_id: ThreadId) -> tuple[Task, ...]:
        """The not-yet-settled tasks in threads whose owner delegated from this thread."""
        return tuple(
            task
            for task in self.active_tasks()
            if self.thread(task.thread_id).owner.parent_thread == thread_id
        )

    def append_event(
        self, thread_id: ThreadId, event: Event | Send, task_id: TaskId | None = None
    ) -> None:
        record = {
            "type": type(event).__name__,
            "at": time.time(),
            "task_id": task_id,
            "schema_version": SCHEMA_VERSION,
        }
        record |= event_adapter().dump_python(event, mode="json")
        path = self.thread_dir(thread_id) / "events.jsonl"
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, OWNER_ONLY)
        with os.fdopen(fd, "a") as file:
            file.write(json.dumps(record) + "\n")

    def task_events(self, task: Task, *, tail_bytes: int | None = None) -> list[dict]:
        events = self.thread_events(task.thread_id, tail_bytes=tail_bytes)
        boundary = float("inf")
        if any("task_id" not in event for event in events):
            boundary = min(
                (
                    other.created
                    for other in self.tasks().tasks
                    if other.thread_id == task.thread_id and other.created > task.created
                ),
                default=boundary,
            )
        return [
            event
            for event in events
            if event.get("task_id") == task.id
            or ("task_id" not in event and task.created <= event.get("at", 0) < boundary)
        ]

    def latest_note(self, task: Task) -> str | None:
        """The newest Note event for task, scanning back from the end of its log."""
        path = self.thread_dir(task.thread_id) / "events.jsonl"
        try:
            position = path.stat().st_size
        except FileNotFoundError:
            return None
        with path.open("rb") as file:
            tail = b""
            while position > 0:
                size = min(NOTE_SCAN_BYTES, position)
                position -= size
                file.seek(position)
                lines = (file.read(size) + tail).split(b"\n")
                tail = lines[0] if position else b""
                for line in reversed(lines[1:] if position else lines):
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    at = event.get("at")
                    if (
                        isinstance(at, (int, float))
                        and not isinstance(at, bool)
                        and at < task.created
                    ):
                        return None
                    if event.get("type") == "Note" and event.get("task_id") == task.id:
                        text = event.get("text")
                        return text if isinstance(text, str) else None
        return None

    def thread_events(self, thread_id: ThreadId, *, tail_bytes: int | None = None) -> list[dict]:
        path = self.thread_dir(thread_id) / "events.jsonl"
        if not path.exists():
            return []
        if tail_bytes is None:
            lines = path.read_bytes().splitlines()
        else:
            with path.open("rb") as file:
                file.seek(0, os.SEEK_END)
                offset = max(0, file.tell() - tail_bytes)
                file.seek(offset)
                lines = file.read(tail_bytes).splitlines()
                if offset:
                    lines = lines[1:]
        events = []
        for line in lines:
            try:
                event = unversioned(line)
            except ValueError:
                continue
            events.append(event)
        return events

    def record_procs(self, thread_id: ThreadId, procs: Iterable[ProcRef]) -> None:
        """Append processes a session started to procs.jsonl, before anything is sent to them."""
        lines = "".join(versioned(proc_adapter().dump_json(proc)) + "\n" for proc in procs)
        path = self.thread_dir(thread_id) / "procs.jsonl"
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, OWNER_ONLY)
        with os.fdopen(fd, "a") as file:
            file.write(lines)

    def procs(self, thread_id: ThreadId) -> list[ProcRef]:
        path = self.thread_dir(thread_id) / "procs.jsonl"
        if not path.exists():
            return []
        return [
            proc_adapter().validate_python(unversioned(line))
            for line in path.read_text().splitlines()
        ]

    def record_build(self, thread_id: ThreadId, supervisor: ProcRef, build: str) -> None:
        """Remember which build the thread's supervisor runs, in a file older builds never read."""
        record = {"pid": supervisor.pid, "start_key": supervisor.start_key, "build_id": build}
        write_atomic(self.thread_dir(thread_id) / BUILD_FILE, versioned(json.dumps(record)))

    def build_of(self, thread_id: ThreadId, supervisor: ProcRef) -> str | None:
        """The build the thread's supervisor recorded, or None when none or another process did."""
        try:
            record = unversioned((self.thread_dir(thread_id) / BUILD_FILE).read_text())
        except (OSError, ValueError, UnsupportedVersion):
            return None
        if record.get("pid") != supervisor.pid or record.get("start_key") != supervisor.start_key:
            return None
        build = record.get("build_id")
        return build if isinstance(build, str) else None

    @contextlib.contextmanager
    def lock(self, owner: Owner, *, admission: bool = False) -> Generator[None, None, None]:
        """Hold the owner's file lock; lose_if_dead and claim_request require it, not reentrant."""
        self.initialize()
        key = owner_key(owner) + ("-admission" if admission else "")
        if self.held.get(key) == threading.get_ident():
            raise LockHeld(key)
        fd = os.open(self.locks_dir / f"{key}.lock", os.O_RDWR | os.O_CREAT, OWNER_ONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            self.held[key] = threading.get_ident()
            try:
                yield
            finally:
                del self.held[key]
        finally:
            os.close(fd)

    def require_lock(self, owner: Owner) -> None:
        if self.held.get(owner_key(owner)) != threading.get_ident():
            raise LockNotHeld(owner_key(owner))

    def claim_request(self, owner: Owner, request_id: RequestId, task_id: TaskId) -> TaskId:
        """Under the owner's lock: the task request_id already names, else task_id, now claimed."""
        self.require_lock(owner)
        if not REQUEST.fullmatch(request_id):
            raise NotFound(request_id)
        folder = self.requests_dir / owner_key(owner)
        folder.mkdir(mode=0o700, exist_ok=True)
        path = folder / request_id
        with contextlib.suppress(FileNotFoundError):
            claimed = TaskId(path.read_text())
            if ID.fullmatch(claimed) and (self.tasks_dir / claimed / TASK_FILE).exists():
                return claimed
        write_atomic(path, task_id)
        return task_id

    def lose_if_dead(self, task_id: TaskId, lose: Callable[[Task], Task]) -> Task:
        """Under the owner's lock: save lose(task) only if its supervisor is provably dead here."""
        task = self.task(task_id)
        self.require_lock(self.thread(task.thread_id).owner)
        if not provably_dead(task.supervisor):
            return task
        marked = lose(task)
        if marked != task:
            self.save(marked)
        return marked

    def mark_lost(self, task_id: TaskId, lose: Callable[[Task], Task]) -> Task:
        """lose_if_dead under the owner's lock, for a caller that does not hold it."""
        with self.lock(self.thread(self.task(task_id).thread_id).owner):
            return self.lose_if_dead(task_id, lose)

    def mark_read(self, task_id: TaskId) -> Task | None:
        """Under the owner's lock: the settled task with its undelivered result, claimed once
        for this reader through a receipt no supervisor owns."""
        with self.lock(self.thread(self.task(task_id).thread_id).owner):
            task = self.task(task_id)
            if task.status not in TERMINAL or task.delivery != "pending":
                return None
            write_atomic(self.task_dir(task_id) / READ_FILE, task_id)
            return replace(task, delivery="read")


class EventTail:
    """A task's recorded events: its recent tail, then each record appended later."""

    def __init__(
        self,
        store: Store,
        task: Task,
        *,
        recent: int = 20,
        window: int = 65536,
        displayable: Callable[[Mapping], bool] | None = None,
    ) -> None:
        self.store = store
        self.task = task
        self.recent_count = recent
        self.window = window
        self.displayable = displayable if displayable is not None else lambda record: True
        self.path = store.thread_dir(task.thread_id) / "events.jsonl"
        self.offset = 0
        self.pending = b""
        self.boundary: float | None = None

    def belongs(self, event: Mapping) -> bool:
        if event.get("task_id") == self.task.id:
            return True
        if "task_id" in event:
            return False
        boundary = self.boundary
        if boundary is None:
            boundary = min(
                (
                    other.created
                    for other in self.store.tasks().tasks
                    if other.thread_id == self.task.thread_id and other.created > self.task.created
                ),
                default=float("inf"),
            )
            self.boundary = boundary
        return self.task.created <= event.get("at", 0) < boundary

    def recent(self) -> tuple[dict, ...]:
        try:
            size = self.path.stat().st_size
        except FileNotFoundError:
            self.offset = 0
            self.pending = b""
            return ()
        window = self.window
        with self.path.open("rb") as file:
            while True:
                start = max(0, size - window)
                file.seek(start)
                data = file.read(size - start)
                cut = data.rfind(b"\n")
                complete = data[: cut + 1] if cut >= 0 else b""
                self.pending = data[cut + 1 :]
                if start:
                    complete = complete[complete.find(b"\n") + 1 :]
                found = [
                    record
                    for line in complete.split(b"\n")
                    if line and (record := self._record(line)) is not None
                ]
                if len(found) >= self.recent_count or start == 0:
                    self.offset = size
                    return tuple(found[-self.recent_count :])
                window *= 2

    def appended(self) -> tuple[dict, ...]:
        try:
            with self.path.open("rb") as file:
                file.seek(0, os.SEEK_END)
                size = file.tell()
                if size < self.offset:
                    self.offset = 0
                    self.pending = b""
                if size == self.offset:
                    return ()
                file.seek(self.offset)
                data = self.pending + file.read(size - self.offset)
        except FileNotFoundError:
            return ()
        self.offset = size
        lines = data.split(b"\n")
        self.pending = lines.pop()
        return tuple(
            record for line in lines if line and (record := self._record(line)) is not None
        )

    def _record(self, line: bytes) -> dict | None:
        try:
            record = unversioned(line)
        except ValueError:
            return None
        return record if self.belongs(record) and self.displayable(record) else None
