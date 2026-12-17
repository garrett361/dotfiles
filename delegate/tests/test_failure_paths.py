import asyncio
import os
import signal
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import Orchestrator, World, exited

from delegate import supervisor as supervisor_module
from delegate.config import load_config
from delegate.control import SendRequest, call, socket_path
from delegate.delegate import delegate
from delegate.harnesses.fake import FakeHarness
from delegate.machine import Input
from delegate.model import Owner, Task
from delegate.routes.native import NativeRoute
from delegate.store import Store, is_running, proc_ref
from delegate.supervisor import Deps, supervise
from delegate.targets import DelegateRequest
from delegate.tasks import Services
from delegate.types import ProcRef, ThreadId, TurnStarted

RESET_AT = 1797400000.0


def scripted(world: World, brief: str) -> str:
    """Delegate brief under a fresh fake orchestrator and return the task id."""
    return world.orchestrator().delegate(brief)


def ended_cleanly(world: World, task_id: str, status: str) -> Task:
    task = world.settled(task_id)
    assert task.status == status
    assert world.all_gone()
    return task


def test_a_worker_reporting_a_failed_turn_fails_the_task(world: World) -> None:
    task_id = scripted(world, "@say broken\n@fail")
    task = world.settled(task_id)
    assert (task.status, task.result, task.failure) == ("failed", "broken", None)
    world.orchestrators[0].kill()
    assert world.all_gone()


def test_a_worker_that_exits_fails_the_task_as_crashed(world: World) -> None:
    task = ended_cleanly(world, scripted(world, "@crash 3"), "failed")
    assert task.failure == "crashed"


def test_a_usage_limit_fails_the_task_with_its_reset_time(world: World) -> None:
    task = ended_cleanly(world, scripted(world, f"@limit {RESET_AT}"), "failed")
    assert (task.failure, task.reset_at) == ("usage_limit", RESET_AT)


def test_the_owner_exiting_interrupts_the_task_and_stops_every_process(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@child\n@say child=ready\n@gate")
    world.started(task_id)
    world.until(lambda: "child=" in world.thread_file(task_id, "events.jsonl"))
    orchestrator.kill()
    ended_cleanly(world, task_id, "interrupted")


def kill_hung_supervisor(world: World) -> tuple[Orchestrator, str, ProcRef]:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@hang")
    thread_id = world.task(task_id).thread_id
    deadline = time.monotonic() + 10
    while not world.store.procs(thread_id):
        assert time.monotonic() < deadline
        time.sleep(0.02)
    world.started(task_id)
    supervisor = world.task(task_id).supervisor
    assert supervisor is not None
    os.kill(supervisor.pid, signal.SIGKILL)
    worker = world.store.procs(thread_id)[0]
    deadline = time.monotonic() + 10
    while is_running(supervisor):
        assert time.monotonic() < deadline
        time.sleep(0.02)
    return orchestrator, task_id, worker


def assert_found_lost_and_worker_stopped(
    world: World, orchestrator: Orchestrator, task_id: str, worker: ProcRef
) -> None:
    ran = orchestrator.dg("status", task_id)
    assert ran.code == 1
    lost = ran.json["task"]
    assert (lost["status"], lost["failure"]) == ("failed", "supervisor_lost")
    assert not is_running(worker)
    orchestrator.kill()
    assert world.all_gone()


@pytest.mark.linux
def test_a_killed_supervisor_takes_its_worker_with_it_on_linux(world: World) -> None:
    orchestrator, task_id, worker = kill_hung_supervisor(world)
    world.until(lambda: not is_running(worker))
    assert_found_lost_and_worker_stopped(world, orchestrator, task_id, worker)


@pytest.mark.macos
def test_a_killed_supervisor_leaves_its_hung_worker_for_the_next_command_on_macos(
    world: World,
) -> None:
    orchestrator, task_id, worker = kill_hung_supervisor(world)
    assert is_running(worker)
    assert_found_lost_and_worker_stopped(world, orchestrator, task_id, worker)


def test_a_cancel_drains_the_interrupted_turn_before_the_next_prompt(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@say first\n@gate")
    deadline = time.monotonic() + 10
    while world.task(task_id).status != "running":
        assert time.monotonic() < deadline
        time.sleep(0.02)
    world.until(lambda: "first" in world.thread_file(task_id, "events.jsonl"))
    ran = orchestrator.dg("send", task_id, input="@say second")
    assert orchestrator.dg("cancel", task_id).code == 0
    task = world.settled(ran.json["task_id"])
    assert (task.status, task.result) == ("completed", "second")
    events = (world.store.thread_dir(task.thread_id) / "events.jsonl").read_text()
    assert events.count('"outcome": "interrupted"') == 1
    orchestrator.kill()
    assert world.all_gone()


def in_process(world: World, brief: str, clock: Callable[[], float]) -> tuple[Store, Deps, Task]:
    """A thread delegated by this test process, for a supervisor run in this event loop."""
    environ = world.env
    config = load_config(environ=environ)
    store = world.store
    harnesses = {FakeHarness.name: FakeHarness()}
    routes = {NativeRoute.name: NativeRoute()}
    owner = Owner(proc=proc_ref(), harness=FakeHarness.name, parent_thread=None)
    request = DelegateRequest(brief=brief, title="t", cwd=world.root, target="fake")
    task = asyncio.run(
        delegate(
            request,
            owner=owner,
            services=Services(
                config=config,
                store=store,
                harnesses=harnesses,
                routes=routes,
                spawn=lambda _: True,
                environ=os.environ,
            ),
        )
    )
    assert isinstance(task, Task)
    deps = Deps(
        store=store,
        config=config,
        harnesses=harnesses,
        routes=routes,
        environ=environ,
        clock=clock,
        tick_s=0.01,
    )
    return store, deps, task


async def until(check: Callable[[], bool], timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not check():
        assert time.monotonic() < deadline
        await asyncio.sleep(0.01)


async def idle_out(running: "asyncio.Task[Task]", now: list[float]) -> None:
    """Advance the injected clock until the supervisor closes its idle session and exits."""
    deadline = time.monotonic() + 10
    while not running.done():
        assert time.monotonic() < deadline
        now[0] += 61
        await asyncio.sleep(0.03)


def test_an_idle_thread_closes_and_a_later_send_resumes_its_session(world: World) -> None:
    world.configure("idle_close_s = 60")
    now = [1000.0]
    store, deps, first = in_process(world, "@say one", lambda: now[0])
    thread_id = ThreadId(first.thread_id)

    async def scenario() -> tuple[Task, Task]:
        async with asyncio.TaskGroup() as group:
            running = group.create_task(supervise(thread_id, deps))
            await until(lambda: store.task(first.id).status == "completed")
            for _ in range(5):
                now[0] += 10
                await asyncio.sleep(0.03)
            assert not running.done()
            await idle_out(running, now)
        closed = running.result()
        assert all(exited(proc) for proc in store.procs(thread_id))
        async with asyncio.TaskGroup() as group:
            resumed = group.create_task(supervise(thread_id, deps))
            path = socket_path(store.root, thread_id, deps.environ)
            await until(path.exists)
            sent = await call(
                path, SendRequest(task_id=first.id, text="no directives", delivery="queue")
            )
            assert sent.sent is not None and sent.sent.outcome == "started"
            follow_up = sent.sent.task_id
            await until(lambda: store.task(follow_up).status == "completed")
            await idle_out(resumed, now)
        assert resumed.result().id == follow_up
        return closed, store.task(follow_up)

    closed, follow_up = asyncio.run(scenario())
    assert (closed.status, closed.result) == ("completed", "one")
    assert follow_up.result == "turns=2"
    assert store.thread(thread_id).native_id is not None
    assert all(exited(proc) for proc in store.procs(thread_id))


def test_a_supervisor_exception_fails_the_task_and_stops_its_worker(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, deps, task = in_process(world, "@sleep 60", time.time)
    real_step = supervisor_module.step

    def breaking_step(state: object, item: Input, caps: object) -> object:
        if isinstance(item, TurnStarted):
            raise RuntimeError(item.turn_id)
        return real_step(state, item, caps)

    monkeypatch.setattr(supervisor_module, "step", breaking_step)
    with pytest.raises(ExceptionGroup):
        asyncio.run(supervise(ThreadId(task.thread_id), deps))
    final = store.task(task.id)
    assert (final.status, final.failure) == ("failed", "supervisor_lost")
    procs = store.procs(ThreadId(task.thread_id))
    assert procs and all(exited(proc) for proc in procs)
    log = (store.thread_dir(ThreadId(task.thread_id)) / "supervisor.log").read_text()
    assert "error type=RuntimeError" in log


def test_a_supervisor_that_never_reports_ready_leaves_the_task_failed(world: World) -> None:
    config = load_config(environ=world.env)
    owner = Owner(proc=proc_ref(), harness=FakeHarness.name, parent_thread=None)
    task = asyncio.run(
        delegate(
            DelegateRequest(brief="@say hi", title="t", cwd=Path(world.root), target="fake"),
            owner=owner,
            services=Services(
                config=config,
                store=world.store,
                harnesses={FakeHarness.name: FakeHarness()},
                routes={NativeRoute.name: NativeRoute()},
                spawn=lambda _: False,
                environ=os.environ,
            ),
        )
    )
    assert isinstance(task, Task)
    assert (task.status, task.failure) == ("failed", "supervisor_lost")
    assert world.task(task.id) == replace(task)


def test_a_workers_own_children_stop_with_its_session(world: World) -> None:
    import psutil

    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@child")
    result = world.settled(task_id).result
    assert result is not None and result.startswith("child=")
    child = psutil.Process(int(result.removeprefix("child=")))
    assert child.is_running()
    orchestrator.kill()
    assert world.all_gone()
    deadline = time.monotonic() + 10
    try:
        while child.is_running() and child.status() != psutil.STATUS_ZOMBIE:
            assert time.monotonic() < deadline, "the worker's child outlived its session"
            time.sleep(0.05)
    finally:
        if child.is_running():
            child.kill()


def test_a_rejected_steer_creates_no_task_or_send_event(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@nosteer\n@gate\n@say first")
    world.started(task_id)
    ran = orchestrator.dg("send", task_id, "--delivery", "steer", input="@say second")
    assert ran.json["error"]["kind"] == "steer_rejected"
    assert [task.id for task in world.store.tasks().tasks] == [task_id]
    assert not any(e["type"] == "Send" for e in world.store.task_events(world.task(task_id)))
    world.gate(task_id)
    task = world.settled(task_id)
    assert (task.status, task.result, task.usage.turns) == ("completed", "first", 1)


def turn_started(store: Store, thread_id: str) -> bool:
    path = store.thread_dir(ThreadId(thread_id)) / "events.jsonl"
    return path.exists() and '"TurnStarted"' in path.read_text()


@pytest.mark.slow
def test_a_hung_worker_cannot_block_a_cancel(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    from delegate.control import CancelRequest, CloseRequest

    monkeypatch.setattr(supervisor_module, "EFFECT_TIMEOUT_S", 0.5, raising=False)
    store, deps, task = in_process(world, "@hang", time.time)
    thread_id = ThreadId(task.thread_id)

    async def scenario() -> Task:
        async with asyncio.TaskGroup() as group:
            running = group.create_task(supervise(thread_id, deps))
            path = socket_path(store.root, thread_id, deps.environ)
            await until(lambda: turn_started(store, thread_id))
            await call(path, SendRequest(task_id=task.id, text="x" * 400_000, delivery="steer"))
            await call(path, CancelRequest(task_id=task.id))
            await call(path, CloseRequest())
        return running.result()

    final = asyncio.run(asyncio.wait_for(scenario(), 20))
    assert final.status in ("failed", "cancelled")
    assert all(exited(proc) for proc in store.procs(thread_id))


@pytest.mark.slow
def test_a_steer_is_acknowledged_during_an_event_burst(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@burst 5000\n@sleep 8\n@say done")
    thread_id = world.task(task_id).thread_id
    deadline = time.monotonic() + 10
    while not turn_started(world.store, thread_id):
        assert time.monotonic() < deadline
        time.sleep(0.01)
    start = time.monotonic()
    ran = orchestrator.dg("send", task_id, "--delivery", "steer", input="also this")
    assert (ran.json["outcome"], time.monotonic() - start < 5) == ("steered", True)


def test_a_new_delegation_stops_the_hung_worker_of_a_dead_supervisor(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@hang")
    thread_id = world.task(task_id).thread_id
    deadline = time.monotonic() + 10
    while not world.store.procs(thread_id):
        assert time.monotonic() < deadline
        time.sleep(0.02)
    world.started(task_id)
    supervisor = world.task(task_id).supervisor
    assert supervisor is not None
    os.kill(supervisor.pid, signal.SIGKILL)
    while is_running(supervisor):
        assert time.monotonic() < deadline
        time.sleep(0.02)
    worker = world.store.procs(thread_id)[0]
    orchestrator.delegate("@say next")
    assert world.task(task_id).failure == "supervisor_lost"
    assert not is_running(worker)


@pytest.mark.slow
def test_a_send_after_a_supervisor_died_settles_the_old_task_as_lost(world: World) -> None:
    orchestrator = world.orchestrator()
    old = orchestrator.delegate("@sleep 30")
    thread_id = world.task(old).thread_id
    deadline = time.monotonic() + 10
    while not world.store.procs(thread_id):
        assert time.monotonic() < deadline
        time.sleep(0.02)
    supervisor = world.task(old).supervisor
    assert supervisor is not None
    os.kill(supervisor.pid, signal.SIGKILL)
    while is_running(supervisor):
        assert time.monotonic() < deadline
        time.sleep(0.02)
    ran = orchestrator.dg("send", old, input="@say resumed")
    assert ran.json["outcome"] == "started", ran
    assert (world.task(old).status, world.task(old).failure) == ("failed", "supervisor_lost")
    assert world.settled(ran.json["task_id"]).result == "resumed"


def test_a_follow_up_never_writes_over_another_threads_task(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.store import Store as StoreClass

    store, deps, first = in_process(world, "@say one", time.time)
    _, _, other = in_process(world, "@say other", time.time)
    before = (store.task_dir(other.id) / "task.json").read_text()
    monkeypatch.setattr(StoreClass, "unused_task_id", lambda self: other.id)
    thread_id = ThreadId(first.thread_id)

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            running = group.create_task(supervise(thread_id, deps))
            await until(lambda: store.task(first.id).status == "completed")
            path = socket_path(store.root, thread_id, deps.environ)
            await call(path, SendRequest(task_id=first.id, text="@say again", delivery="queue"))
            await until(running.done)

    asyncio.run(asyncio.wait_for(scenario(), 20))
    assert (store.task_dir(other.id) / "task.json").read_text() == before


@pytest.mark.parametrize("save_fails", [True, False])
def test_open_records_procs_even_when_native_id_save_fails(
    world: World, monkeypatch: pytest.MonkeyPatch, save_fails: bool
) -> None:
    import io
    from collections.abc import Iterable

    from delegate.model import Thread

    store, deps, task = in_process(world, "@gate", time.time)
    original_save = store.save
    original_record = store.record_procs

    def save(record: Task | Thread) -> None:
        if save_fails and isinstance(record, Thread) and record.native_id is not None:
            raise OSError("save")
        original_save(record)

    def record(thread_id: ThreadId, procs: Iterable[ProcRef]) -> None:
        if not save_fails:
            assert store.thread(thread_id).native_id is not None
        original_record(thread_id, procs)

    monkeypatch.setattr(store, "save", save)
    monkeypatch.setattr(store, "record_procs", record)

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            shell = supervisor_module.Shell(
                store.thread(task.thread_id), deps, group, io.StringIO()
            )
            try:
                if save_fails:
                    with pytest.raises(OSError):
                        await shell.open(task.id)
                else:
                    await shell.open(task.id)
                assert store.procs(task.thread_id)
            finally:
                await shell.close()

    asyncio.run(scenario())
    assert all(exited(proc) for proc in store.procs(task.thread_id))


def test_close_leaves_a_shared_daemon_and_its_sessions_alone(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contextlib
    import io
    import subprocess
    from contextlib import AsyncExitStack
    from types import SimpleNamespace

    import psutil
    from conftest import exited

    from delegate.harnesses.prime_agent import PrimeAgentHarness

    daemon_script = tmp_path / "daemon.py"
    daemon_script.write_text(
        "import subprocess, sys, time\n"
        "from pathlib import Path\n"
        "\n"
        "def child():\n"
        "    return subprocess.Popen(\n"
        "        [sys.executable, '-c', 'import time; time.sleep(600)'],\n"
        "        start_new_session=True,\n"
        "        stdin=subprocess.DEVNULL,\n"
        "        stdout=subprocess.DEVNULL,\n"
        "        stderr=subprocess.DEVNULL,\n"
        "    )\n"
        "\n"
        "own = subprocess.Popen(\n"
        "    [sys.executable, sys.argv[-2], sys.argv[-1]],\n"
        "    start_new_session=True,\n"
        "    stdin=subprocess.DEVNULL,\n"
        "    stdout=subprocess.DEVNULL,\n"
        "    stderr=subprocess.DEVNULL,\n"
        ")\n"
        "independent = child()\n"
        "Path(sys.argv[-3]).write_text(f'{own.pid} {independent.pid}')\n"
        "time.sleep(600)\n"
    )
    worker_script = tmp_path / "worker.py"
    worker_script.write_text(
        "import subprocess, sys, time\n"
        "from pathlib import Path\n"
        "\n"
        "child = subprocess.Popen(\n"
        "    [sys.executable, '-c', 'import time; time.sleep(600)'],\n"
        "    start_new_session=True,\n"
        "    stdin=subprocess.DEVNULL,\n"
        "    stdout=subprocess.DEVNULL,\n"
        "    stderr=subprocess.DEVNULL,\n"
        ")\n"
        "Path(sys.argv[1]).write_text(str(child.pid))\n"
        "time.sleep(600)\n"
    )
    client_script = tmp_path / "client.py"
    client_script.write_text(
        "import subprocess, sys, time\n"
        "from pathlib import Path\n"
        "\n"
        "daemon = subprocess.Popen(\n"
        "    [sys.argv[7], sys.argv[1], '--mode', 'daemon', '--daemon-socket', sys.argv[2],"
        " sys.argv[4], sys.argv[5], sys.argv[6]],\n"
        "    start_new_session=True,\n"
        "    stdin=subprocess.DEVNULL,\n"
        "    stdout=subprocess.DEVNULL,\n"
        "    stderr=subprocess.DEVNULL,\n"
        ")\n"
        "ordinary = subprocess.Popen(\n"
        "    [sys.executable, '-c', 'import time; time.sleep(600)'],\n"
        "    start_new_session=True,\n"
        "    stdin=subprocess.DEVNULL,\n"
        "    stdout=subprocess.DEVNULL,\n"
        "    stderr=subprocess.DEVNULL,\n"
        ")\n"
        "Path(sys.argv[3]).write_text(f'{daemon.pid} {ordinary.pid}')\n"
        "time.sleep(600)\n"
    )
    launcher = tmp_path / "prime-agent"
    launcher.symlink_to(sys.executable)
    pids = tmp_path / "pids"
    workers = tmp_path / "workers"
    own_child = tmp_path / "own-child"
    process = subprocess.Popen(
        [
            sys.executable,
            str(client_script),
            str(daemon_script),
            str(tmp_path / "d.sock"),
            str(pids),
            str(workers),
            str(worker_script),
            str(own_child),
            str(launcher),
        ],
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    store, deps, task = in_process(world, "@gate", time.time)
    deps = replace(deps, harnesses={**deps.harnesses, PrimeAgentHarness.name: PrimeAgentHarness()})
    spawned = [process.pid]
    try:
        world.until(
            lambda: (
                pids.exists()
                and workers.exists()
                and own_child.exists()
                and pids.read_text().strip()
                and workers.read_text().strip()
                and own_child.read_text().strip()
            )
        )
        daemon_pid, ordinary_pid = map(int, pids.read_text().split())
        own_pid, independent_pid = map(int, workers.read_text().split())
        child_pid = int(own_child.read_text())
        spawned += [daemon_pid, own_pid, independent_pid, ordinary_pid, child_pid]
        session = SimpleNamespace(pids=(process.pid, own_pid), native_id=None, plan_state=())
        store.record_procs(task.thread_id, [proc_ref(process.pid), proc_ref(own_pid)])

        class ClientPid:
            def getpid(self) -> int:
                return process.pid

            def __getattr__(self, name: str) -> object:
                return getattr(os, name)

        monkeypatch.setattr(supervisor_module, "os", ClientPid())

        async def scenario() -> None:
            async with asyncio.TaskGroup() as group:
                shell = supervisor_module.Shell(
                    store.thread(task.thread_id), deps, group, io.StringIO(), own_process=True
                )
                shell.live = supervisor_module.Live(
                    session=session,
                    stack=AsyncExitStack(),
                    pump=group.create_task(asyncio.sleep(3600)),
                )
                await shell.close()

        asyncio.run(scenario())

        def gone(pid: int) -> bool:
            try:
                return exited(proc_ref(pid))
            except ProcessLookupError:
                return True

        recorded = {proc.pid for proc in store.procs(task.thread_id)}
        assert not gone(daemon_pid)
        assert not gone(independent_pid)
        assert gone(child_pid)
        assert gone(ordinary_pid)
        assert not {daemon_pid, independent_pid} & recorded
        assert {process.pid, own_pid, child_pid, ordinary_pid} <= recorded
    finally:
        with contextlib.suppress(psutil.Error):
            spawned += [proc.pid for proc in psutil.Process(process.pid).children(recursive=True)]
        for pid in spawned:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pid, signal.SIGKILL)
        process.wait(timeout=5)


def test_owner_exit_notification_waits_for_process_death(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    from unittest.mock import AsyncMock

    async def scenario() -> None:
        store, deps, task = prepared
        async with asyncio.TaskGroup() as group:
            shell = supervisor_module.Shell(
                store.thread(task.thread_id), deps, group, io.StringIO()
            )
            probes = iter((True, False))
            observed = []

            def running(proc: object) -> bool:
                value = next(probes)
                observed.append(value)
                return value

            monkeypatch.setattr(supervisor_module, "gone", AsyncMock())
            monkeypatch.setattr(supervisor_module, "is_running", running)
            await shell.watch_owner()
            assert isinstance(shell.inputs.get_nowait(), supervisor_module.OwnerGone)
            assert observed and observed[-1] is False

    prepared = in_process(world, "@say done", lambda: 1.0)
    asyncio.run(scenario())


@pytest.mark.slow
@pytest.mark.parametrize(
    "orphan",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.linux,
        ),
    ],
)
def test_owner_exit_stops_detached_descendants(world: World, orphan: bool) -> None:
    import shlex

    import psutil

    script = world.root / "detached_child.py"
    pid_file = world.root / "detached.pid"
    script.write_text(
        "import subprocess, sys, time\n"
        "from pathlib import Path\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
        "start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, "
        "stderr=subprocess.DEVNULL)\n"
        "Path(sys.argv[1]).write_text(str(child.pid))\n"
        "if sys.argv[2] == 'stay': time.sleep(60)\n"
    )
    owner = world.orchestrator()
    command = shlex.join([sys.executable, str(script), str(pid_file), "exit" if orphan else "stay"])
    task_id = owner.delegate(f"@shell {command}\n@gate")
    world.until(lambda: pid_file.exists() and pid_file.read_text())
    child = proc_ref(int(pid_file.read_text()))
    try:
        if orphan:
            supervisor = world.task(task_id).supervisor
            assert supervisor is not None
            world.until(lambda: psutil.Process(child.pid).ppid() == supervisor.pid, timeout_s=5)
        owner.kill()
        world.until(lambda: not is_running(child), timeout_s=5)
        ended_cleanly(world, task_id, "interrupted")
        if orphan:
            world.until(lambda: not psutil.pid_exists(child.pid), timeout_s=5)
    finally:
        if is_running(child):
            os.kill(child.pid, signal.SIGKILL)


def unresumable(monkeypatch: pytest.MonkeyPatch, deps: Deps) -> None:
    """The fake worker as prime-agent is in a group: each follow-up reopens, and resume fails."""
    worker = deps.harnesses[FakeHarness.name].worker
    capabilities = worker.capabilities
    monkeypatch.setattr(
        worker, "capabilities", lambda version: replace(capabilities(version), can_resume=False)
    )
    monkeypatch.setattr(worker, "scratch_roots_at_open", True)


def test_a_follow_up_its_session_cannot_take_is_refused_before_it_starts(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.configure("idle_close_s = 60")
    now = [1000.0]
    store, deps, first = in_process(world, "@say one", lambda: now[0])
    unresumable(monkeypatch, deps)
    thread_id = ThreadId(first.thread_id)

    async def scenario() -> object:
        async with asyncio.TaskGroup() as group:
            running = group.create_task(supervise(thread_id, deps))
            await until(lambda: store.task(first.id).status == "completed")
            path = socket_path(store.root, thread_id, deps.environ)
            reply = await call(
                path, SendRequest(task_id=first.id, text="@say two", delivery="queue")
            )
            await idle_out(running, now)
        return reply

    reply = asyncio.run(scenario())
    assert reply.sent is None, reply
    assert reply.refusal is not None and reply.refusal.kind == "unresumable"
    assert reply.refusal.fields == {"thread_id": thread_id, "task_id": first.id}
    assert [task.id for task in store.tasks().tasks if task.thread_id == thread_id] == [first.id]
    assert (store.task(first.id).status, store.task(first.id).result) == ("completed", "one")


def test_a_session_that_fails_to_reopen_reports_the_harness_error(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contextlib
    from collections.abc import AsyncIterator

    from delegate.harnesses.base import Session, SessionSpec
    from delegate.types import HarnessError

    world.configure("idle_close_s = 60")
    now = [1000.0]
    store, deps, first = in_process(world, "@say one", lambda: now[0])
    worker = deps.harnesses[FakeHarness.name].worker
    monkeypatch.setattr(worker, "scratch_roots_at_open", True)
    original = worker.open

    @contextlib.asynccontextmanager
    async def opened(spec: SessionSpec) -> AsyncIterator[Session]:
        if spec.resume is not None:
            raise HarnessError("protocol", "session not found: it was stopped")
        async with original(spec) as session:
            yield session

    monkeypatch.setattr(worker, "open", opened)
    thread_id = ThreadId(first.thread_id)

    async def scenario() -> Task:
        async with asyncio.TaskGroup() as group:
            running = group.create_task(supervise(thread_id, deps))
            await until(lambda: store.task(first.id).status == "completed")
            path = socket_path(store.root, thread_id, deps.environ)
            reply = await call(
                path, SendRequest(task_id=first.id, text="@say two", delivery="queue")
            )
            assert reply.sent is not None, reply
            await until(lambda: store.task(reply.sent.task_id).status == "failed")
            await idle_out(running, now)
        return store.task(reply.sent.task_id)

    failed = asyncio.run(scenario())
    assert (failed.failure, failed.result) == ("protocol", "session not found: it was stopped")


@pytest.mark.slow
@pytest.mark.linux
def test_a_long_lived_supervisor_reaps_adopted_orphans(world: World) -> None:
    import contextlib

    import psutil

    world.configure("idle_close_s = 30")
    owner = world.orchestrator()
    task_id = owner.delegate("@shell for i in $(seq 20); do setsid sleep 0.2 & done")
    world.settled(task_id)
    supervisor = world.task(task_id).supervisor
    assert supervisor is not None
    process = psutil.Process(supervisor.pid)

    def zombies() -> int:
        count = 0
        for child in process.children():
            with contextlib.suppress(psutil.NoSuchProcess):
                count += child.status() == psutil.STATUS_ZOMBIE
        return count

    world.until(lambda: zombies() == 0, timeout_s=10)
    assert process.is_running() and process.status() != psutil.STATUS_ZOMBIE


@pytest.mark.linux
def test_adopted_zombies_are_reaped_and_workers_and_helpers_left() -> None:
    import subprocess

    import psutil

    from delegate import procs

    adopted, worker = (subprocess.Popen(["true"], start_new_session=True) for _ in range(2))
    helper = subprocess.Popen(["true"])
    spawned = (adopted, worker, helper)
    try:
        deadline = time.monotonic() + 5
        while any(psutil.Process(p.pid).status() != psutil.STATUS_ZOMBIE for p in spawned):
            assert time.monotonic() < deadline
            time.sleep(0.01)
        others = [child.pid for child in psutil.Process().children()]
        procs.reap_adopted([pid for pid in others if pid not in (adopted.pid, helper.pid)])
        assert (
            not psutil.pid_exists(adopted.pid) or psutil.Process(adopted.pid).ppid() != os.getpid()
        )
        assert [psutil.Process(p.pid).status() for p in (worker, helper)] == [
            psutil.STATUS_ZOMBIE,
            psutil.STATUS_ZOMBIE,
        ]
    finally:
        for process in spawned:
            process.wait()


@pytest.mark.parametrize("expire", [False, True])
def test_interrupt_timeout_reopens_before_the_next_prompt(
    world: World, monkeypatch: pytest.MonkeyPatch, expire: bool
) -> None:
    from delegate.control import CancelRequest, CloseRequest
    from delegate.harnesses.fake import FakeSession

    async def ignored(session: FakeSession) -> None:
        pass

    monkeypatch.setattr(FakeSession, "interrupt", ignored)
    monkeypatch.setattr(supervisor_module, "EFFECT_TIMEOUT_S", 1.0)
    now = [time.time()]
    store, deps, first = in_process(world, "@gate", lambda: now[0])
    if expire:
        store.save(replace(first, timeout_s=60))

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            group.create_task(supervise(first.thread_id, deps))
            path = socket_path(store.root, first.thread_id, deps.environ)
            await until(lambda: turn_started(store, first.thread_id))
            queued = await call(
                path, SendRequest(task_id=first.id, delivery="queue", text="@say recovered")
            )
            assert queued.sent is not None and queued.sent.outcome == "queued"
            if expire:
                now[0] += 61
            else:
                await call(path, CancelRequest(task_id=first.id))
            await until(lambda: store.task(queued.sent.task_id).status == "completed")
            assert store.task(queued.sent.task_id).result == "recovered"
            assert store.task(first.id).status == "cancelled"
            assert store.task(first.id).failure == ("deadline" if expire else None)
            await call(path, CloseRequest())

    asyncio.run(asyncio.wait_for(scenario(), 20))
