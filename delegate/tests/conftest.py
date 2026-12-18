"""A temporary dg world and a fake orchestrator that runs dg commands as its children."""

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from delegate.model import TERMINAL, Task
from delegate.procs import stop
from delegate.store import Store, is_running
from delegate.types import ProcRef, TaskId

FAKE = "delegate.harnesses.fake"
SHELL = Path(__file__).with_name("shell.py")
SETTLE_S = 15.0
DETACH = (
    "import os, sys\n"
    "pid = os.fork()\n"
    "if pid == 0:\n"
    "    os.setsid()\n"
    "    os.execv(sys.argv[2], sys.argv[2:])\n"
    "open(sys.argv[1], 'w').write(str(pid))\n"
)


def detached(argv: list[str], pid_file: Path) -> list[str]:
    """argv as an orphan in its own session, so no process above this one is in its lineage."""
    return [sys.executable, "-c", DETACH, str(pid_file), *argv]


@dataclass(frozen=True, kw_only=True, slots=True)
class Ran:
    code: int
    stdout: str
    stderr: str

    @property
    def json(self) -> dict:
        [record] = self.records
        return record

    @property
    def records(self) -> list[dict]:
        return [json.loads(line) for line in self.stdout.split("\n") if line]

    @property
    def error(self) -> dict:
        assert self.code in (2, 5), self
        return json.loads(self.stderr)

    @property
    def payload(self) -> dict:
        return json.loads(Path(self.json["path"]).read_bytes())


@dataclass(kw_only=True)
class World:
    """One state folder, config, runtime folder and environment for dg and its supervisors."""

    root: Path
    runtime: Path
    env: dict[str, str]
    orchestrators: list["Orchestrator"] = field(default_factory=list)
    shells: list["Shell"] = field(default_factory=list)

    @property
    def store(self) -> Store:
        return Store(Path(self.env["DG_STATE_DIR"]))

    def configure(self, limits: str = "") -> None:
        sessions = self.root / "sessions"
        folder = Path(self.env["DG_CONFIG_DIR"])
        folder.mkdir(exist_ok=True)
        (folder / "config.toml").write_text(
            "[limits]\n"
            'max_permissions = "full-access"\n'
            'unknown_parent_permissions = "full-access"\n'
            f"{limits}\n"
            "[targets.fake]\n"
            'harness = "fake"\n'
            'model = "scripted"\n'
            f'options = {{ sessions = "{sessions}" }}\n'
            "[targets.rigid]\n"
            'harness = "fake"\n'
            'model = "scripted"\n'
            f'options = {{ sessions = "{sessions}", steer = "no" }}\n'
        )

    def orchestrator(self, *flags: str, env: dict[str, str] | None = None) -> "Orchestrator":
        found = Orchestrator(self, flags, env or {})
        self.orchestrators.append(found)
        return found

    def shell(self) -> "Shell":
        """The user's own shell: no agent among its parents."""
        found = Shell(self, [sys.executable, str(SHELL)], {})
        self.shells.append(found)
        return found

    def task(self, task_id: str) -> Task:
        return self.store.task(TaskId(task_id))

    def recorded(self) -> list[ProcRef]:
        """Every process the store knows: each thread's workers and each task's supervisor."""
        store = self.store
        procs = [proc for path in store.threads_dir.iterdir() for proc in store.procs(path.name)]
        procs += [task.supervisor for task in store.tasks().tasks if task.supervisor]
        return procs

    def running(self) -> list[ProcRef]:
        """Recorded processes still alive, except this test process acting as a supervisor."""
        return [proc for proc in self.recorded() if proc.pid != os.getpid() and is_running(proc)]

    def settled(self, task_id: str, timeout_s: float = SETTLE_S) -> Task:
        deadline = time.monotonic() + timeout_s
        while (task := self.task(task_id)).status not in TERMINAL:
            assert time.monotonic() < deadline, task
            time.sleep(0.02)
        return task

    def until(self, check: "Callable[[], object]", timeout_s: float = SETTLE_S) -> None:
        deadline = time.monotonic() + timeout_s
        while not check():
            assert time.monotonic() < deadline, check
            time.sleep(0.01)

    def thread_file(self, task_id: str, name: str) -> str:
        path = self.store.thread_dir(self.task(task_id).thread_id) / name
        return path.read_text() if path.exists() else ""

    def logged(self, task_id: str, text: str) -> bool:
        return text in self.thread_file(task_id, "supervisor.log")

    def started(self, task_id: str) -> None:
        """Wait until the worker reported its turn started, so a steer reaches a running turn."""
        self.until(lambda: '"TurnStarted"' in self.thread_file(task_id, "events.jsonl"))

    def gate(self, task_id: str) -> None:
        """Open the worker's @gate."""
        self.until(lambda: self.store.procs(self.task(task_id).thread_id))
        os.kill(self.store.procs(self.task(task_id).thread_id)[0].pid, signal.SIGUSR1)

    def all_gone(self, timeout_s: float = SETTLE_S) -> bool:
        deadline = time.monotonic() + timeout_s
        while self.running():
            if time.monotonic() > deadline:
                return False
            time.sleep(0.05)
        return True


class Shell:
    """A process outside this test's process tree that runs each command it is sent as its child."""

    def __init__(self, world: World, argv: list[str], env: dict[str, str]) -> None:
        import psutil

        self.world = world
        pid_file = world.root / f"{uuid.uuid4().hex}.pid"
        self.process = subprocess.Popen(
            detached(argv, pid_file),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env={**world.env, **env},
        )
        self.process.wait()
        self.proc = psutil.Process(int(pid_file.read_text()))

    def request(self, payload: dict) -> dict:
        assert self.process.stdin is not None and self.process.stdout is not None
        self.process.stdin.write(json.dumps(payload) + "\n")
        self.process.stdin.flush()
        return json.loads(self.process.stdout.readline())

    def dg(self, *args: str, input: str | None = None, json_output: bool = True) -> Ran:
        argv = [sys.executable, "-m", "delegate", *args, *(["--json"] if json_output else [])]
        answer = self.request({"argv": argv, "input": input})
        return Ran(code=answer["code"], stdout=answer["stdout"], stderr=answer["stderr"])

    def kill(self) -> None:
        import psutil

        with contextlib.suppress(psutil.NoSuchProcess):
            self.proc.kill()
        self.world.until(self.gone)
        for stream in (self.process.stdin, self.process.stdout):
            if stream is not None:
                stream.close()

    def gone(self) -> bool:
        """Exited, or a zombie its adoptive parent has not reaped yet."""
        import psutil

        try:
            return not self.proc.is_running() or self.proc.status() == psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return True


class Orchestrator(Shell):
    """A fake orchestrator process; dg runs as its child, as from an agent's shell tool."""

    def __init__(self, world: World, flags: tuple[str, ...], env: dict[str, str]) -> None:
        self.inbox_path = world.root / f"inbox-{len(world.orchestrators)}.jsonl"
        argv = [sys.executable, "-m", FAKE, "orchestrator", "--inbox", str(self.inbox_path)]
        super().__init__(world, [*argv, *flags], env)

    def background(self, *args: str, input: str | None = None) -> int:
        argv = [sys.executable, "-m", "delegate", *args, "--json"]
        return self.request({"argv": argv, "input": input, "background": True})["pid"]

    def inbox(self) -> list[dict]:
        if not self.inbox_path.exists():
            return []
        return [json.loads(line) for line in self.inbox_path.read_text().splitlines()]

    def wait_inbox(self, count: int, timeout_s: float = SETTLE_S) -> list[dict]:
        deadline = time.monotonic() + timeout_s
        while len(found := self.inbox()) < count:
            assert time.monotonic() < deadline, found
            time.sleep(0.02)
        return found

    def delegate(self, brief: str, *flags: str, target: str = "fake") -> str:
        ran = self.dg("start", target, "--title", "t", *flags, input=brief)
        assert ran.code == 0, ran
        return ran.json["task_id"]


def exited(proc: ProcRef) -> bool:
    """Gone, or a zombie left for a parent that no longer runs an event loop to reap it."""
    import psutil

    try:
        zombie = psutil.Process(proc.pid).status() == psutil.STATUS_ZOMBIE
    except psutil.Error:
        zombie = False
    return zombie or not is_running(proc)


PLATFORMS = {"linux": "linux", "macos": "darwin"}


def other_platform(item: pytest.Item, platform: str = sys.platform) -> str | None:
    """The marker naming a platform other than this one, if the test carries one."""
    for marker, name in PLATFORMS.items():
        if item.get_closest_marker(marker) and not platform.startswith(name):
            return marker
    return None


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if (marker := other_platform(item)) is not None:
            item.add_marker(pytest.mark.skip(reason=f"needs {marker}"))


@pytest.fixture
def world(tmp_path: Path) -> Iterator[World]:
    runtime = Path(tempfile.mkdtemp(dir="/tmp", prefix="dgt-"))
    env = {
        "PATH": os.environ["PATH"],
        "HOME": os.environ["HOME"],
        "TMPDIR": str(tmp_path),
        "DG_STATE_DIR": str(tmp_path / "state"),
        "DG_CONFIG_DIR": str(tmp_path / "config"),
        "DG_RUNTIME_DIR": str(runtime),
        "DG_FAKE": "1",
    }
    found = World(root=tmp_path, runtime=runtime, env=env)
    found.configure()
    try:
        yield found
    finally:
        for shell in [*found.orchestrators, *found.shells]:
            shell.kill()
        if Path(env["DG_STATE_DIR"]).exists() and not found.all_gone():
            stop(found.running())
        shutil.rmtree(runtime, ignore_errors=True)


async def drive_turns(world: World, task_id: str, count: int) -> str:
    """Run count follow-up turns on the task's thread straight over its socket; the last id."""
    from delegate.control import SendRequest, WaitRequest, call, socket_path

    thread_id = world.task(task_id).thread_id
    path = socket_path(world.store.root, thread_id, world.env)
    current = task_id
    for _ in range(count):
        sent = await call(path, SendRequest(task_id=TaskId(current), text="next", delivery="queue"))
        assert sent.sent is not None, sent
        current = sent.sent.task_id
        settled = await call(path, WaitRequest(task_id=TaskId(current)))
        assert settled.task is not None and settled.task.status == "completed", settled
    return current


def rss(proc: ProcRef) -> int:
    import psutil

    return psutil.Process(proc.pid).memory_info().rss
