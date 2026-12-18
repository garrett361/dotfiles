"""Thread and task folders, written atomically."""

import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
import socket
import stat
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from delegate.model import TERMINAL, Group, Owner, Task, Thread
from delegate.types import (
    Event,
    PlanWindow,
    ProcRef,
    Refusal,
    RequestId,
    Send,
    SendReserved,
    TaskId,
    ThreadId,
)

if TYPE_CHECKING:
    from pydantic import TypeAdapter

STATE_ENV = "DG_STATE_DIR"
DEFAULT_STATE = Path("~/.local/state/delegate")
HEX_ID = r"[0-9a-f]{4,16}"
WORKER_ID = re.compile(rf"(?:{HEX_ID}|.+\.[a-z]+)")
WORKER_KEY = re.compile(rf"(?:{HEX_ID}|[a-z]+)")
TASK_KEY = re.compile(rf"{WORKER_KEY.pattern}\.[1-9][0-9]*")
TASK_ID = re.compile(rf"{WORKER_ID.pattern}\.[1-9][0-9]*")
REQUEST = re.compile(r"[A-Za-z0-9._-]{1,64}")
UNSAFE = re.compile(r"[^A-Za-z0-9._-]")
BRIEF_FILE = "brief.md"
TASK_FILE = "task.json"
CREATION_GRACE_S = 60
BUILD_FILE = "build.json"
RESULT_FILE = "result.txt"
PROMPT_FILE = "prompt.md"
SCHEMA_FILE = "schema.json"
REJECTED_FILE = "rejected.json"
PROC = Path("/proc")
BOOT_ID = PROC / "sys" / "kernel" / "random" / "boot_id"
START_TICKS_FIELD = 19
OWNER_ONLY = 0o600


def storage_key(record_id: str) -> str:
    if TASK_ID.fullmatch(record_id):
        return ".".join(record_id.rsplit(".", 2)[-2:])
    return record_id.rpartition(".")[2] if WORKER_ID.fullmatch(record_id) else record_id


def legacy_hex_folder(folder: Path) -> bool:
    if not re.fullmatch("[a-f]{4,16}", folder.name):
        return False
    with contextlib.suppress(OSError, ValueError):
        worker = parse_record((folder / "thread.json").read_bytes()).get("id")
        return not (isinstance(worker, str) and re.fullmatch(rf".+\.{folder.name}", worker))
    return True


def next_letters(letters: str) -> str:
    stem = letters.rstrip("z")
    if not stem:
        return "a" * (len(letters) + 1)
    return stem[:-1] + chr(ord(stem[-1]) + 1) + "a" * (len(letters) - len(stem))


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
    zombie, which a long-lived parent holds until it reaps it."""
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


def parse_record(data: str | bytes) -> dict:
    record = json.loads(data)
    if not isinstance(record, dict):
        raise ValueError("record")
    return record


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


@contextlib.contextmanager
def storage_errors(subject: str, errors: list[Refusal] | None) -> Generator[None, None, None]:
    try:
        yield
    except OSError as error:
        if errors is None:
            raise
        errors.append(
            Refusal(
                kind="storage_failed", fields={"subject": subject, "error": type(error).__name__}
            )
        )


def publish(path: Path, data: str) -> str:
    payload = data.encode()
    if not path.exists():
        fd, tmp = tempfile.mkstemp(dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as file:
                file.write(payload)
            with contextlib.suppress(FileExistsError):
                os.link(tmp, path)
        finally:
            os.unlink(tmp)
    if path.is_symlink() or path.read_bytes() != payload:
        raise FileExistsError(path)
    return str(path.absolute())


def json_text(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


@cache
def thread_adapter() -> "TypeAdapter[Thread]":
    from pydantic import TypeAdapter

    return TypeAdapter(Thread)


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
def event_adapter() -> "TypeAdapter[Event | Send | SendReserved]":
    from pydantic import TypeAdapter

    return TypeAdapter(Event | Send | SendReserved)


class Store:
    """One owner-only folder per thread and per task; the supervisor writes after creation."""

    stop_daemon: Callable[[ThreadId], bool] = staticmethod(lambda _: True)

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
                proc = proc_adapter().validate_json(
                    (folder / "owner.json").read_bytes(), extra="ignore"
                )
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
                    "observed_at": observed_at,
                    "windows": [asdict(window) for window in windows],
                }
            ),
        )

    def plans(self) -> dict[str, object]:
        result = {}
        for path in sorted((self.root / "plans").glob("*.json")):
            try:
                result[path.stem] = parse_record(path.read_bytes())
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
        return group_adapter().validate_json(path.read_bytes(), extra="ignore")

    def join_group(self, owner: Owner, name: str, task_id: TaskId) -> None:
        self.require_lock(owner)
        path = self.group_path(owner, name)
        group = self.group(owner, name) if path.exists() else Group(name=name, owner=owner)
        if task_id in group.members:
            return
        path.parent.mkdir(mode=0o700, exist_ok=True)
        folder = self.group_folder(owner, name) / storage_key(task_id)
        folder.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        scratch = self.task_dir(task_id) / "scratch"
        if not scratch.is_symlink():
            scratch.rename(folder)
            scratch.symlink_to(folder.resolve(), target_is_directory=True)
        write_atomic(
            path,
            group_adapter().dump_json(replace(group, members=(*group.members, task_id))).decode(),
        )

    def prune_groups(self) -> None:
        for path in (self.root / "groups").glob("*.json"):
            try:
                group = group_adapter().validate_json(path.read_bytes(), extra="ignore")
                with self.lock(group.owner):
                    group = group_adapter().validate_json(path.read_bytes(), extra="ignore")
                    members = tuple(task_id for task_id in group.members if self.exists(task_id))
                    if not members:
                        path.unlink()
                    elif members != group.members:
                        write_atomic(
                            path,
                            group_adapter().dump_json(replace(group, members=members)).decode(),
                        )
            except (FileNotFoundError, ValueError):
                continue

    def thread_dir(self, thread_id: ThreadId) -> Path:
        return self.folder(self.threads_dir, thread_id)

    def task_dir(self, task_id: TaskId) -> Path:
        return self.folder(self.tasks_dir, task_id)

    def folder(self, parent: Path, record_id: str) -> Path:
        key = storage_key(record_id)
        if not WORKER_KEY.fullmatch(key) and not (
            parent == self.tasks_dir and TASK_KEY.fullmatch(key)
        ):
            raise NotFound(record_id)
        return parent / key

    def new_thread_id(self, target: str) -> ThreadId:
        self.initialize()
        letters = max(
            (
                p.name
                for p in self.threads_dir.glob("*/")
                if re.fullmatch("[a-z]+", p.name) and not legacy_hex_folder(p)
            ),
            key=lambda name: (len(name), name),
            default="",
        )
        while True:
            letters = next_letters(letters)
            try:
                (self.threads_dir / letters).mkdir(mode=0o700)
            except FileExistsError:
                continue
            return ThreadId(f"{target}.{letters}")

    def new_task_id(self, worker: ThreadId, number: int = 1) -> TaskId:
        task_id = TaskId(f"{worker}.{number}")
        self.task_dir(task_id).mkdir(mode=0o700)
        return task_id

    def worker_id(self, worker: str, number: str) -> str:
        with contextlib.suppress(NotFound, Corrupt, OSError):
            return self.thread(ThreadId(worker)).id
        with contextlib.suppress(NotFound, Corrupt, OSError):
            return self.task(TaskId(f"{worker}.{number}")).thread_id
        return worker

    def current(self, worker: str) -> TaskId:
        latest, active = 0, None
        for path in self.tasks_dir.glob(f"{storage_key(worker)}.*/task.json"):
            task_id = TaskId(path.parent.name)
            if not TASK_KEY.fullmatch(task_id):
                continue
            try:
                task = self.task(task_id)
            except (Corrupt, NotFound):
                continue
            number = int(task_id.partition(".")[2])
            latest = max(latest, number)
            if task.status not in TERMINAL and (active is None or number < active):
                active = number
        if not latest:
            raise NotFound(worker)
        return TaskId(f"{worker}.{active or latest}")

    @contextlib.contextmanager
    def creating_task(self, task_id: TaskId) -> Generator[Path]:
        folder = self.task_dir(task_id)
        try:
            yield folder
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise

    def create(
        self,
        thread: Thread,
        task: Task,
        brief: str,
        prompt: str,
        schema: Mapping[str, object] | None = None,
        group: str | None = None,
    ) -> None:
        """Write a delegated task's files: thread, brief, first prompt, schema, then the task."""
        with self.creating_task(task.id) as folder:
            self.save(thread)
            write_atomic(folder / BRIEF_FILE, brief)
            write_atomic(folder / PROMPT_FILE, prompt)
            if schema is not None:
                write_atomic(folder / SCHEMA_FILE, json.dumps(schema))
            self.scratch(task.id).mkdir(mode=0o700, exist_ok=True)
            if group is not None:
                self.join_group(thread.owner, group, task.id)
            self.save(task)

    def follow_up(
        self,
        task: Task,
        brief: str,
        schema: Mapping[str, object] | None = None,
        reserved: SendReserved | None = None,
    ) -> None:
        """Create a follow-up task's folder exclusively, then its brief, prompt and record."""
        self.task_dir(task.id).mkdir(mode=0o700)
        with self.creating_task(task.id) as folder:
            write_atomic(folder / BRIEF_FILE, brief)
            write_atomic(folder / PROMPT_FILE, brief)
            if schema is not None:
                write_atomic(folder / SCHEMA_FILE, json.dumps(schema))
            self.scratch(task.id).mkdir(mode=0o700, exist_ok=True)
            if reserved:
                self.append_event(task.thread_id, reserved, task.id)
            self.save(task)

    def scratch(self, task_id: TaskId) -> Path:
        path = self.task_dir(task_id) / "scratch"
        if path.is_symlink():
            resolved = path.resolve()
            if resolved.is_relative_to(
                (self.root / "groups").resolve()
            ) and resolved.name == storage_key(task_id):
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
        record = {"output": output, "problem": problem}
        write_atomic(self.task_dir(task_id) / REJECTED_FILE, json.dumps(record))

    def rejected(self, task_id: TaskId) -> Mapping[str, str | None] | None:
        path = self.task_dir(task_id) / REJECTED_FILE
        return parse_record(path.read_text()) if path.exists() else None

    def report(self, command: str, data: object) -> str:
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        reports = self.root / "reports"
        reports.mkdir(mode=0o700, exist_ok=True)
        folder = Path(tempfile.mkdtemp(dir=reports))
        return publish(folder / f"{command}.json", json_text(data))

    def view_path(self, task: Task, key: str) -> Path:
        folder = self.task_dir(task.id) / "views"
        folder.mkdir(mode=0o700, exist_ok=True)
        return folder / f"{hashlib.sha256(key.encode()).hexdigest()}.json"

    def view(self, task: Task, data: object) -> str:
        text = json_text(data)
        return publish(self.view_path(task, text), text)

    def projection(self, task: Task, fields: Sequence[str]) -> str:
        return self.view(task, {key: (task.result_json or {}).get(key) for key in fields})

    def published_result(self, task: Task) -> str | None:
        if task.status not in TERMINAL:
            return None
        name = "failure.json"
        if task.status == "completed":
            name = "result.json" if task.result_json is not None else RESULT_FILE
        with contextlib.suppress(NotFound, OSError, ValueError):
            path = self.task_dir(task.id) / name
            if stat.S_ISREG(path.lstat().st_mode) and os.access(path, os.R_OK):
                return str(path.absolute())
        return None

    def result_path(self, task: Task, fields: Sequence[str] | None = None) -> str:
        folder = self.task_dir(task.id)
        if task.status != "completed":
            failure = {
                "failure": task.failure,
                "detail": task.failure_detail,
                "partial": task.result,
                "rejected": self.rejected(task.id) if task.failure == "output_invalid" else None,
            }
            return publish(folder / "failure.json", json_text(failure))
        path = publish(folder / RESULT_FILE, task.result or "")
        if task.result_json is not None:
            path = publish(folder / "result.json", json_text(task.result_json))
        if fields:
            return self.projection(task, fields)
        return path

    def save(self, record: Thread | Task) -> None:
        """Write the record's file through a temporary file and os.replace."""
        if isinstance(record, Thread):
            path = self.thread_dir(record.id) / "thread.json"
            data = thread_adapter().dump_json(record, indent=2)
        else:
            path = self.task_dir(record.id) / TASK_FILE
            data = task_adapter().dump_json(record, indent=2)
        write_atomic(path, data.decode())

    def thread(self, thread_id: ThreadId) -> Thread:
        path = self.thread_dir(thread_id) / "thread.json"
        try:
            return thread_adapter().validate_json(path.read_bytes(), extra="ignore")
        except FileNotFoundError as error:
            raise NotFound(thread_id) from error
        except ValueError as error:
            raise Corrupt(thread_id) from error

    def task(self, task_id: TaskId) -> Task:
        try:
            return task_adapter().validate_json(
                (self.task_dir(task_id) / TASK_FILE).read_bytes(), extra="ignore"
            )
        except FileNotFoundError as error:
            raise NotFound(task_id) from error
        except ValueError as error:
            raise Corrupt(task_id) from error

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
            except (Corrupt, NotFound, OSError):
                worker, dot, number = path.parent.name.partition(".")
                unreadable.append(f"{self.worker_id(worker, number)}{dot}{number}")
                continue
            if owner is None or owners[task.thread_id] == owner:
                found.append(task)
        return Listing(tasks=tuple(found), unreadable=tuple(unreadable))

    def inactive_folders(self) -> tuple[set[ThreadId], dict[TaskId, ThreadId | None]]:
        """Find folders without a live supervisor even when task schemas have changed."""
        threads = {
            ThreadId(p.name): ThreadId(self.worker_id(p.name, "1"))
            for p in self.threads_dir.glob("*/")
            if WORKER_KEY.fullmatch(p.name) and not p.is_symlink() and any(p.iterdir())
        }
        tasks: dict[TaskId, ThreadId | None] = {}
        active: set[ThreadId] = set()
        for folder in self.tasks_dir.glob("*/"):
            if (
                not (TASK_KEY.fullmatch(folder.name) or WORKER_KEY.fullmatch(folder.name))
                or folder.is_symlink()
            ):
                continue
            task_id = TaskId(folder.name)
            if TASK_KEY.fullmatch(task_id) and not self.exists(task_id):
                key = ThreadId(task_id.partition(".")[0])
                if time.time() - folder.stat().st_mtime < CREATION_GRACE_S:
                    active.add(key)
                else:
                    tasks[task_id] = key
                continue
            tasks[task_id] = None
            try:
                record = parse_record((folder / TASK_FILE).read_bytes())
                thread_id = record.get("thread_id")
                if not isinstance(thread_id, str) or not WORKER_ID.fullmatch(thread_id):
                    continue
                key = ThreadId(storage_key(thread_id))
                if threads.get(key) == key:
                    threads[key] = ThreadId(thread_id)
                tasks[task_id] = key
                supervisor = record.get("supervisor")
                if supervisor is not None and not provably_dead(
                    proc_adapter().validate_python(supervisor, extra="ignore")
                ):
                    active.add(key)
            except (OSError, ValueError):
                continue
        for thread in threads.keys() - set(tasks.values()):
            if any(not provably_dead(proc) for proc in self.procs(thread)):
                active.add(thread)
        return {threads[key] for key in threads.keys() - active}, {
            task: threads.get(thread) if thread else None
            for task, thread in tasks.items()
            if thread not in active
        }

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
        self, thread_id: ThreadId, event: Event | Send | SendReserved, task_id: TaskId | None = None
    ) -> None:
        record = {
            "type": type(event).__name__,
            "at": time.time(),
            "task_id": task_id,
        }
        record |= event_adapter().dump_python(event, mode="json")
        path = self.thread_dir(thread_id) / "events.jsonl"
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, OWNER_ONLY)
        with os.fdopen(fd, "a") as file:
            file.write(json.dumps(record) + "\n")

    def task_events(self, task: Task, *, tail_bytes: int | None = None) -> list[dict]:
        events = self.thread_events(task.thread_id, tail_bytes=tail_bytes)
        return [event for event in events if event.get("task_id") == task.id]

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
                event = parse_record(line)
            except ValueError:
                continue
            events.append(event)
        return events

    def record_procs(self, thread_id: ThreadId, procs: Iterable[ProcRef]) -> None:
        """Append processes a session started to procs.jsonl, before anything is sent to them."""
        lines = "".join(proc_adapter().dump_json(proc).decode() + "\n" for proc in procs)
        path = self.thread_dir(thread_id) / "procs.jsonl"
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, OWNER_ONLY)
        with os.fdopen(fd, "a") as file:
            file.write(lines)

    def procs(self, thread_id: ThreadId) -> list[ProcRef]:
        path = self.thread_dir(thread_id) / "procs.jsonl"
        if not path.exists():
            return []
        procs = []
        for line in path.read_bytes().splitlines():
            with contextlib.suppress(ValueError):
                procs.append(proc_adapter().validate_json(line, extra="ignore"))
        return procs

    def record_build(self, thread_id: ThreadId, supervisor: ProcRef, build: str) -> None:
        """Remember which build the thread's supervisor runs."""
        record = {"pid": supervisor.pid, "start_key": supervisor.start_key, "build_id": build}
        write_atomic(self.thread_dir(thread_id) / BUILD_FILE, json.dumps(record))

    def build_of(self, thread_id: ThreadId, supervisor: ProcRef) -> str | None:
        """The build the thread's supervisor recorded, or None when none or another process did."""
        try:
            record = parse_record((self.thread_dir(thread_id) / BUILD_FILE).read_text())
        except (OSError, ValueError):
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

    @contextlib.contextmanager
    def lock_thread_owner(
        self, thread_id: ThreadId, *, reuse: bool = True
    ) -> Generator[Thread, None, None]:
        while True:
            owner = self.thread(thread_id).owner
            key = owner_key(owner)
            held = self.held.get(key) == threading.get_ident()
            with contextlib.nullcontext() if reuse and held else self.lock(owner):
                thread = self.thread(thread_id)
                if owner_key(thread.owner) == key:
                    yield thread
                    return

    def require_lock(self, owner: Owner) -> None:
        if self.held.get(owner_key(owner)) != threading.get_ident():
            raise LockNotHeld(owner_key(owner))

    def request_path(self, owner: Owner, request_id: RequestId) -> Path:
        self.require_lock(owner)
        if not REQUEST.fullmatch(request_id):
            raise NotFound(request_id)
        return self.requests_dir / owner_key(owner) / request_id

    def request_claim(self, owner: Owner, request_id: RequestId) -> TaskId | None:
        path = self.request_path(owner, request_id)
        with contextlib.suppress(FileNotFoundError):
            claimed = TaskId(path.read_text())
            if TASK_ID.fullmatch(claimed) and self.exists(claimed):
                return claimed
        return None

    def claim_request(self, owner: Owner, request_id: RequestId, task_id: TaskId) -> None:
        path = self.request_path(owner, request_id)
        path.parent.mkdir(mode=0o700, exist_ok=True)
        write_atomic(path, task_id)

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
        self.task = task
        self.recent_count = recent
        self.window = window
        self.displayable = displayable if displayable is not None else lambda record: True
        self.path = store.thread_dir(task.thread_id) / "events.jsonl"
        self.offset = 0
        self.pending = b""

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
                found = self._records(complete, start + cut + 1 - len(complete))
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
        end = data.rfind(b"\n") + 1
        self.pending = data[end:]
        return tuple(self._records(data[:end], size - len(data)))

    def _records(self, data: bytes, offset: int) -> list[dict]:
        found = []
        for line in data.split(b"\n"):
            if line and (record := self._record(line)) is not None:
                found.append({**record, "offset": offset})
            offset += len(line) + 1
        return found

    def _record(self, line: bytes) -> dict | None:
        try:
            record = parse_record(line)
        except ValueError:
            return None
        return (
            record if record.get("task_id") == self.task.id and self.displayable(record) else None
        )
