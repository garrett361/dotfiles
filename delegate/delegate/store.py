"""Thread and task folders, written atomically."""

import contextlib
import fcntl
import json
import os
import re
import secrets
import socket
import tempfile
import time
from collections.abc import Callable, Generator, Mapping
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from delegate.model import Owner, Task, Thread
from delegate.types import Event, ProcRef, RequestId, TaskId, ThreadId

if TYPE_CHECKING:
    from pydantic import TypeAdapter

STATE_ENV = "DG_STATE_DIR"
DEFAULT_STATE = Path("~/.local/state/delegate")
ID = re.compile(r"[0-9a-f]{4,16}")
REQUEST = re.compile(r"[A-Za-z0-9._-]{1,64}")
UNSAFE = re.compile(r"[^A-Za-z0-9._-]")
ID_ATTEMPTS = 32
START_TOLERANCE_S = 0.5


class NotFound(LookupError):
    """No thread or task folder by that id, or the id is malformed."""


def state_dir(environ: Mapping[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    return Path(env.get(STATE_ENV) or DEFAULT_STATE).expanduser()


def hostname() -> str:
    return socket.gethostname()


def proc_ref(pid: int | None = None) -> ProcRef:
    """A reference to a live process on this host, by default this one."""
    import psutil

    process = psutil.Process(pid)
    return ProcRef(pid=process.pid, started=process.create_time(), host=hostname())


def is_running(proc: ProcRef) -> bool:
    """False only when the process is provably gone: no such pid, or a pid reused since."""
    import psutil

    try:
        started = psutil.Process(proc.pid).create_time()
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied:
        return True
    return abs(started - proc.started) < START_TOLERANCE_S


def provably_dead(proc: ProcRef | None) -> bool:
    return proc is not None and proc.host == hostname() and not is_running(proc)


def owner_key(owner: Owner) -> str:
    proc = owner.proc
    return f"{UNSAFE.sub('_', proc.host)}-{proc.pid}-{round(proc.started * 1000)}"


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


def create_exclusive(path: Path, data: str) -> bool:
    """Write path with data only if it does not exist yet; False if another writer won."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as file:
            file.write(data)
        os.link(tmp, path)
    except FileExistsError:
        return False
    finally:
        os.unlink(tmp)
    return True


@cache
def thread_adapter() -> "TypeAdapter[Thread]":
    from pydantic import TypeAdapter

    return TypeAdapter(Thread)


@cache
def task_adapter() -> "TypeAdapter[Task]":
    from pydantic import TypeAdapter

    return TypeAdapter(Task)


@cache
def event_adapter() -> "TypeAdapter[Event]":
    from pydantic import TypeAdapter

    return TypeAdapter(Event)


class Store:
    """One owner-only folder per thread and per task; the supervisor writes after creation."""

    def __init__(self, root: Path) -> None:
        self.root = root
        for folder in (root, self.threads_dir, self.tasks_dir, self.locks_dir, self.requests_dir):
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            folder.chmod(0o700)

    @property
    def threads_dir(self) -> Path:
        return self.root / "threads"

    @property
    def tasks_dir(self) -> Path:
        return self.root / "tasks"

    @property
    def locks_dir(self) -> Path:
        return self.root / "locks"

    @property
    def requests_dir(self) -> Path:
        return self.root / "requests"

    def thread_dir(self, thread_id: ThreadId) -> Path:
        return self.folder(self.threads_dir, thread_id)

    def task_dir(self, task_id: TaskId) -> Path:
        return self.folder(self.tasks_dir, task_id)

    def folder(self, parent: Path, record_id: str) -> Path:
        if not ID.fullmatch(record_id):
            raise NotFound(record_id)
        return parent / record_id

    def reserve(self, parent: Path) -> str:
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

    def new_task_id(self) -> TaskId:
        """Reserve a task folder by exclusive mkdir, retrying on a collision."""
        return TaskId(self.reserve(self.tasks_dir))

    def create(self, thread: Thread, task: Task, brief: str) -> None:
        self.save(thread)
        write_atomic(self.task_dir(task.id) / "brief.md", brief)
        self.save(task)

    def save(self, record: Thread | Task) -> None:
        """Write the record's file through a temporary file and os.replace."""
        if isinstance(record, Thread):
            path = self.thread_dir(record.id) / "thread.json"
            data = thread_adapter().dump_json(record, indent=2)
        else:
            path = self.task_dir(record.id) / "task.json"
            data = task_adapter().dump_json(record, indent=2)
        write_atomic(path, data.decode())

    def thread(self, thread_id: ThreadId) -> Thread:
        path = self.thread_dir(thread_id) / "thread.json"
        try:
            return thread_adapter().validate_json(path.read_text())
        except FileNotFoundError as error:
            raise NotFound(thread_id) from error

    def task(self, task_id: TaskId) -> Task:
        path = self.task_dir(task_id) / "task.json"
        try:
            return task_adapter().validate_json(path.read_text())
        except FileNotFoundError as error:
            raise NotFound(task_id) from error

    def brief(self, task_id: TaskId) -> str:
        return (self.task_dir(task_id) / "brief.md").read_text()

    def tasks(self, owner: Owner | None = None) -> list[Task]:
        """Every created task, optionally only those whose thread belongs to owner."""
        found = [
            self.task(TaskId(path.parent.name))
            for path in sorted(self.tasks_dir.glob("*/task.json"))
        ]
        if owner is None:
            return found
        thread_ids = {task.thread_id for task in found}
        owned = {thread_id for thread_id in thread_ids if self.thread(thread_id).owner == owner}
        return [task for task in found if task.thread_id in owned]

    def append_event(self, thread_id: ThreadId, event: Event) -> None:
        record = {"type": type(event).__name__, "at": time.time()}
        record |= event_adapter().dump_python(event, mode="json")
        with (self.thread_dir(thread_id) / "events.jsonl").open("a") as file:
            file.write(json.dumps(record) + "\n")

    @contextlib.contextmanager
    def lock(self, owner: Owner) -> Generator[None, None, None]:
        """Hold the owner's file lock: the delegate-time checks, the create and lost marking."""
        path = self.locks_dir / f"{owner_key(owner)}.lock"
        with path.open("a") as file:
            fcntl.flock(file, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(file, fcntl.LOCK_UN)

    def claim_request(self, owner: Owner, request_id: RequestId, task_id: TaskId) -> TaskId:
        """The task that owns request_id: task_id if this call claimed it, else the earlier one."""
        if not REQUEST.fullmatch(request_id):
            raise NotFound(request_id)
        folder = self.requests_dir / owner_key(owner)
        folder.mkdir(mode=0o700, exist_ok=True)
        path = folder / request_id
        if create_exclusive(path, task_id):
            return task_id
        return TaskId(path.read_text())

    def mark_lost(self, task_id: TaskId, lose: Callable[[Task], Task]) -> Task:
        """Save lose(task) under the owner's lock, only if its supervisor is provably dead here."""
        thread = self.thread(self.task(task_id).thread_id)
        with self.lock(thread.owner):
            task = self.task(task_id)
            thread = self.thread(task.thread_id)
            if not provably_dead(thread.supervisor):
                return task
            marked = lose(task)
            if marked != task:
                self.save(marked)
            return marked
