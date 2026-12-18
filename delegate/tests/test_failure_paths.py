import asyncio
import io
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import IO

import pytest
from conftest import Orchestrator, World, exited
from support import idle_out, in_process, until
from test_store import created, owner

from delegate import supervisor as supervisor_module
from delegate import tasks
from delegate.config import RouteConfig, load_config
from delegate.control import (
    CloseRequest,
    ReownRequest,
    Response,
    SendRequest,
    call,
    serve,
    socket_path,
)
from delegate.delegate import delegate
from delegate.harnesses.fake import FakeHarness
from delegate.machine import IdleTick, Input
from delegate.model import Owner, Task, Thread
from delegate.routes.native import NativeRoute
from delegate.routes.pricing import route_prices
from delegate.store import Store, is_running, proc_ref
from delegate.supervisor import Deps, Supervisor, supervise
from delegate.targets import DelegateRequest
from delegate.tasks import Services
from delegate.types import ProcRef, Refusal, ThreadId, TurnStarted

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
    assert (ran.json["status"], ran.payload["failure"]) == ("failed", "supervisor_lost")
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
    world.until(lambda: "first" in world.thread_file(task_id, "events.jsonl"))
    ran = orchestrator.dg("queue", task_id.rpartition(".")[0], input="@say second")
    assert orchestrator.dg("cancel", task_id).code == 0
    task = world.settled(ran.json["task_id"])
    assert (task.status, task.result) == ("completed", "second")
    events = map(json.loads, world.thread_file(task_id, "events.jsonl").splitlines())
    turns = [event for event in events if event["type"] in ("TurnStarted", "TurnEnded")]
    assert [(event["task_id"], event["type"], event.get("outcome")) for event in turns] == [
        (task_id, "TurnStarted", None),
        (task_id, "TurnEnded", "interrupted"),
        (task.id, "TurnStarted", None),
        (task.id, "TurnEnded", "completed"),
    ]
    assert turns[0]["turn_id"] == turns[1]["turn_id"] != turns[2]["turn_id"] == turns[3]["turn_id"]
    orchestrator.kill()
    assert world.all_gone()


def test_an_idle_thread_closes_and_a_later_send_resumes_its_session(world: World) -> None:
    world.configure("idle_close_s = 60")
    now = [1000.0]
    store, deps, first = in_process(world, "@say one", lambda: now[0])
    thread_id = ThreadId(first.thread_id)

    async def scenario() -> tuple[Task, Task]:
        async with asyncio.TaskGroup() as group:
            running = group.create_task(supervise(thread_id, deps))
            await until(lambda: store.task(first.id).status == "completed")
            now[0] += 50
            tick = "1050.000 step input=IdleTick"
            await until(lambda: tick in world.thread_file(first.id, "supervisor.log"))
            lines = world.thread_file(first.id, "supervisor.log").splitlines()
            assert all("effects=Close" not in line for line in lines if tick in line)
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
    spawned = []
    task = asyncio.run(
        delegate(
            DelegateRequest(brief="@say hi", title="t", cwd=Path(world.root), target="fake"),
            owner=owner,
            services=Services(
                config=config,
                store=world.store,
                harnesses={FakeHarness.name: FakeHarness()},
                routes={NativeRoute.name: NativeRoute()},
                spawn=lambda thread: spawned.append(thread) or False,
                environ=world.env,
            ),
        )
    )
    assert isinstance(task, Task)
    assert spawned == [task.thread_id]
    assert (task.status, task.failure) == ("failed", "supervisor_lost")
    assert world.task(task.id) == task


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
    ran = orchestrator.dg("steer", task_id.rpartition(".")[0], input="@say second")
    assert ran.error["kind"] == "steer_rejected"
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
    from delegate.control import CancelRequest
    from delegate.harnesses.fake import FakeSteering

    monkeypatch.setattr(supervisor_module, "EFFECT_TIMEOUT_S", 0.5)

    entered = asyncio.Event()
    steer = FakeSteering.steer_turn

    async def steering(self: FakeSteering, turn_id: str, text: str) -> None:
        entered.set()
        await steer(self, turn_id, text)

    monkeypatch.setattr(FakeSteering, "steer_turn", steering)
    store, deps, task = in_process(world, "@hang", time.time)
    thread_id = ThreadId(task.thread_id)

    async def scenario() -> Task:
        async with asyncio.TaskGroup() as group:
            running = group.create_task(supervise(thread_id, deps))
            path = socket_path(store.root, thread_id, deps.environ)
            await until(lambda: turn_started(store, thread_id))
            request = SendRequest(task_id=task.id, text="x" * 400_000, delivery="steer")
            sending = group.create_task(call(path, request))
            await entered.wait()
            assert not sending.done()
            reply = await call(path, CancelRequest(task_id=task.id))
            assert reply.task == store.task(task.id)
            assert reply.task.status in ("failed", "cancelled")
            await call(path, CloseRequest())
        return running.result()

    final = asyncio.run(asyncio.wait_for(scenario(), 20))
    assert final.status in ("failed", "cancelled")
    assert all(exited(proc) for proc in store.procs(thread_id))


@pytest.mark.slow
def test_a_steer_is_acknowledged_during_an_event_burst(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@burst 5000\n@gate\n@say done")
    world.until(lambda: '"type": "Message"' in world.thread_file(task_id, "events.jsonl"))
    start = time.monotonic()
    ran = orchestrator.dg("steer", task_id.rpartition(".")[0], input="also this")
    assert ran.json["outcome"] == "steered"
    assert time.monotonic() - start < 5
    world.gate(task_id)
    assert world.settled(task_id).result == "done steered=also this"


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
    old = orchestrator.delegate("@gate")
    world.started(old)
    supervisor = world.task(old).supervisor
    assert supervisor is not None
    os.kill(supervisor.pid, signal.SIGKILL)
    world.until(lambda: not is_running(supervisor))
    ran = orchestrator.dg("queue", old.rpartition(".")[0], input="@say resumed")
    assert ran.json["outcome"] == "started", ran
    assert (world.task(old).status, world.task(old).failure) == ("failed", "supervisor_lost")
    assert world.settled(ran.json["task_id"]).result == "resumed"


def test_a_follow_up_never_writes_over_another_threads_task(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate import supervisor as supervisor_module

    store, deps, first = in_process(world, "@say one", time.time)
    _, _, other = in_process(world, "@say other", time.time)
    before = (store.task_dir(other.id) / "task.json").read_text()
    from unittest.mock import Mock

    collision = Mock(return_value=other.id)
    monkeypatch.setattr(supervisor_module, "TaskId", collision)
    thread_id = ThreadId(first.thread_id)

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            running = group.create_task(supervise(thread_id, deps))
            await until(lambda: store.task(first.id).status == "completed")
            path = socket_path(store.root, thread_id, deps.environ)
            await call(path, SendRequest(task_id=first.id, text="@say again", delivery="queue"))
            await until(running.done)

    asyncio.run(asyncio.wait_for(scenario(), 20))
    collision.assert_called()
    assert (store.task_dir(other.id) / "task.json").read_text() == before


@pytest.mark.parametrize("save_fails", [True, False])
def test_open_records_procs_even_when_native_id_save_fails(
    world: World, monkeypatch: pytest.MonkeyPatch, save_fails: bool
) -> None:
    import io
    from collections.abc import Iterable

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
            shell = supervisor_module.Supervisor(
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
                shell = supervisor_module.Supervisor(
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
            shell = supervisor_module.Supervisor(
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
    assert store.thread(thread_id).native_id
    store.save(replace(store.task(first.id), supervisor=replace(proc_ref(), start_key="old")))
    services = Services(
        store=store,
        config=deps.config,
        harnesses=deps.harnesses,
        routes=deps.routes,
        environ=deps.environ,
        spawn=lambda _: pytest.fail("unexpected spawn"),
    )
    refused = asyncio.run(tasks.send(first.id, "again", "queue", owner=None, services=services))
    assert refused.kind == "thread_ended"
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
    import psutil

    world.configure("idle_close_s = 30")
    owner = world.orchestrator()
    task_id = owner.delegate(
        "@shell for i in $(seq 20); do setsid sleep 60 >/dev/null 2>&1 & echo $!; done"
    )
    task = world.settled(task_id)
    assert task.supervisor is not None and task.result is not None
    children = [psutil.Process(int(pid)) for pid in task.result.splitlines()]
    assert len(children) == 20
    world.until(lambda: all(child.ppid() == task.supervisor.pid for child in children))
    for child in children:
        child.terminate()
    world.until(lambda: not any(child.is_running() for child in children))
    assert is_running(task.supervisor)


@pytest.mark.linux
def test_adopted_zombies_are_reaped_and_workers_and_helpers_left() -> None:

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
    from delegate.control import CancelRequest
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
            original = store.procs(first.thread_id)[0]
            queued = await call(
                path, SendRequest(task_id=first.id, delivery="queue", text="@say recovered")
            )
            assert queued.sent is not None and queued.sent.outcome == "queued"
            if expire:
                now[0] += 61
            else:
                await call(path, CancelRequest(task_id=first.id))
            await until(lambda: store.task(queued.sent.task_id).status == "completed")
            assert exited(original)
            assert is_running(store.procs(first.thread_id)[-1])
            assert store.task(queued.sent.task_id).result == "recovered"
            assert store.task(first.id).status == "cancelled"
            assert store.task(first.id).failure == ("deadline" if expire else None)
            await call(path, CloseRequest())

    asyncio.run(asyncio.wait_for(scenario(), 20))


@pytest.mark.parametrize(("idle", "interval"), [(3600, 12), (0, 0.05)])
def test_running_heartbeat_does_not_load_historical_tasks(
    world: World, monkeypatch: pytest.MonkeyPatch, idle: int, interval: float
) -> None:
    from unittest.mock import AsyncMock

    if not idle:
        world.configure("idle_close_s = 0")
    store, deps, task = in_process(world, "unused", lambda: 1.0)
    assert store.thread(task.thread_id).limits.idle_close_s == idle
    store.save(replace(task, status="running"))

    def scan(*args: object) -> None:
        pytest.fail("historical tasks materialized during running heartbeat")

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            shell = Supervisor(store.thread(task.thread_id), deps, group, io.StringIO())
            shell.follow(task.id)
            monkeypatch.setattr(Store, "tasks", scan)
            monkeypatch.setattr(Store, "active_tasks", scan)
            shell.deps = replace(deps, tick_s=None)
            sleep = AsyncMock(side_effect=[None, asyncio.CancelledError])
            monkeypatch.setattr(asyncio, "sleep", sleep)
            group.create_task(shell.tick())
            event = await asyncio.wait_for(shell.inputs.get(), 1)
            assert isinstance(event, IdleTick)
            assert sleep.await_args_list[0].args == (interval,)

    asyncio.run(scenario())


def test_late_usage_is_owned_by_its_task() -> None:
    from dataclasses import replace

    from test_live_usage import report as usage_report
    from test_machine import CAPS, FOLLOW_UP, TURN

    from delegate.machine import SendCmd, step, usage_event
    from delegate.types import TurnEnded, TurnStarted, UsageUpdated

    report = usage_report(100)
    state, _ = step(TURN, UsageUpdated(turn_id="t1", usage=report), CAPS)
    state, _ = step(state, TurnStarted(turn_id="t2"), CAPS)
    state, _ = step(state, TurnEnded(turn_id="t2", outcome="completed", usage=None), CAPS)
    first = state
    state, _ = step(
        state,
        SendCmd(
            call="send",
            task_id=state.task.id,
            text="next",
            delivery="queue",
            now=3,
            new_task_id=FOLLOW_UP.id,
        ),
        CAPS,
    )
    state, _ = step(state, TurnStarted(turn_id="t3"), CAPS)
    before = state.task.usage
    late = TurnEnded(turn_id="t1", outcome="completed", usage=replace(report, input_tokens=90))
    state, _ = usage_event(state, late, CAPS)
    assert state.task.usage == before
    first, _ = usage_event(first, late, CAPS)
    assert first.task.usage.input_tokens == 90


def test_activity_does_not_write_every_event() -> None:
    from dataclasses import replace

    from test_machine import CAPS, TURN

    from delegate.machine import Record, step
    from delegate.types import Message

    state = replace(TURN, task=replace(TURN.task, stall_at=1.0, last_event_at=0.0))
    writes = []
    for now in range(2, 100):
        state, effects = step(
            state,
            Message(turn_id="t1", text="progress"),
            replace(CAPS, now=float(now), stall_s=600),
        )
        writes.extend(effect.task.last_event_at for effect in effects if isinstance(effect, Record))
    assert state.task.last_event_at == 99
    assert writes == [2]


@pytest.mark.parametrize("ending", ["deadline", "cancel", "crash"])
def test_unfinished_usage_is_incomplete_until_final(ending: str) -> None:
    from dataclasses import replace

    from test_live_usage import report
    from test_machine import CAPS, TURN

    from delegate.machine import CancelCmd, Deadline, step
    from delegate.types import HarnessFailed, TurnEnded, UsageUpdated

    usage = replace(report(100), status="complete")
    state, _ = step(TURN, UsageUpdated(turn_id="t1", usage=usage), CAPS)
    event = {
        "deadline": Deadline(),
        "cancel": CancelCmd(call="cancel", task_id=state.task.id),
        "crash": HarnessFailed(kind="crashed"),
    }[ending]
    state, _ = step(state, event, CAPS)
    assert state.task.usage.turns == 0
    assert state.task.usage.incomplete_turns == 1
    assert state.task.usage.cost_usd == 1
    state, _ = step(state, TurnEnded(turn_id="t1", outcome="completed", usage=usage), CAPS)
    assert state.task.usage.turns == 1
    assert state.task.usage.incomplete_turns == 0
    assert state.task.usage.input_tokens == 100
    assert state.task.usage.cost_usd == 1


def test_upstream_failures_are_cached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fetch(*args: object, **kwargs: object) -> io.BytesIO:
        calls.append(1)
        raise OSError("offline")

    monkeypatch.setattr("urllib.request.urlopen", fetch)
    config = RouteConfig(
        name="priced", kind="direct", upstream="https://example.com", prices="upstream"
    )
    assert route_prices(config, {}, tmp_path) == {}
    assert route_prices(config, {}, tmp_path) == {}
    assert len(calls) == 1


def test_mtok_upstream_prices_and_translator_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.routes.gemini_translator import GeminiTranslatorRoute
    from delegate.routes.pricing import upstream_prices
    from delegate.usage import Price

    payload = {
        "data": [
            {
                "id": "provider/model-a",
                "pricing": {
                    "input_usd_per_mtok": 3,
                    "output_usd_per_mtok": 15,
                    "cache_read_usd_per_mtok": None,
                    "cache_write_usd_per_mtok": None,
                },
            }
        ]
    }
    assert upstream_prices(payload) == {"provider/model-a": Price(input=3.0, output=15.0)}
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda *a, **k: io.BytesIO(json.dumps(payload).encode())
    )
    path = tmp_path / "config.toml"
    path.write_text(
        "[routes.tr]\n"
        'kind = "proxy"\n'
        'upstream = "https://example.com"\n'
        'prices = "upstream"\n'
        'models = { "model-a" = "provider/model-a" }\n'
    )
    prices = GeminiTranslatorRoute(load_config(path).routes["tr"], tmp_path).prices()
    assert prices["model-a"] == Price(input=3.0, output=15.0)
    assert prices["provider/model-a"] == Price(input=3.0, output=15.0)


def test_price_fetch_does_not_block_shell_input(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from delegate.machine import initial_state

    store, deps, task = in_process(world, "@say done", lambda: 1)
    started = threading.Event()
    release = threading.Event()

    def prices(self: Supervisor) -> dict:
        started.set()
        assert release.wait(10)
        return {}

    monkeypatch.setattr(Supervisor, "model_prices", prices)

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            shell = Supervisor(store.thread(task.thread_id), deps, group, io.StringIO())
            group.create_task(shell.run(initial_state(task)))
            try:
                assert await asyncio.to_thread(started.wait, 5)
                await asyncio.wait_for(shell.handle(CloseRequest(), None), 5)
                assert not release.is_set()
            finally:
                release.set()

    asyncio.run(scenario())


@pytest.mark.parametrize("corrupt", [False, True])
def test_usage_skips_unreadable_threads(
    world: World, corrupt: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from delegate.cli import build_parser, context, ls_command, usage_command
    from delegate.output import Context, Outcome
    from delegate.usage import UsageTotals

    store, _, good = in_process(world, "done", lambda: 1.0)
    thread = store.thread(good.thread_id)
    owner = replace(thread.owner, session="session")
    store.save(replace(thread, owner=owner))
    store.save(replace(good, status="completed", usage=UsageTotals(input_tokens=100)))
    broken = replace(
        good, id=store.new_task_id(worker := store.new_thread_id("fake")), thread_id=worker
    )
    store.save(replace(thread, id=broken.thread_id, owner=owner))
    store.save(replace(broken, status="completed", usage=UsageTotals(input_tokens=200)))
    path = store.thread_dir(broken.thread_id) / "thread.json"
    if corrupt:
        path.write_text("{")
    else:
        path.unlink()
    monkeypatch.setattr("delegate.cli.agent_owner", lambda _: owner)
    ctx = context(world.env)
    assert isinstance(ctx, Context)
    for command in (("usage", "--session"), ("usage",), ("ls",)):
        args = build_parser().parse_args(command)
        result = (usage_command if command[0] == "usage" else ls_command)(args, ctx)
        assert isinstance(result, Outcome)
        if command[0] == "usage":
            assert (
                broken.id in json.loads(Path(result.records[0]["path"]).read_bytes())["unreadable"]
            )
            assert result.records[0]["input_tokens"] == 100
        else:
            assert broken.id not in [row["task_id"] for row in result.records]


def test_active_event_history_reads_only_tail(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:

    store, _, task = in_process(world, "@say done", lambda: 1)
    path = store.thread_dir(task.thread_id) / "events.jsonl"
    entry = {
        "type": "Message",
        "task_id": task.id,
        "text": "progress",
        "at": 1,
    }
    path.write_text("".join(json.dumps(dict(entry, text=str(i))) + "\n" for i in range(10000)))
    original = Path.open
    sizes = []

    def tracked(self: Path, *args: object, **kwargs: object) -> IO:
        stream = original(self, *args, **kwargs)
        if self == path:
            read = stream.read

            def bounded(size: int = -1) -> bytes:
                sizes.append(size)
                return read(size)

            stream.read = bounded
        return stream

    monkeypatch.setattr(Path, "open", tracked)
    events = store.task_events(task, tail_bytes=65536)
    assert events[-1]["text"] == "9999"
    assert all(size > 0 for size in sizes) and 0 < sum(sizes) <= 65536
    assert len(events) < 1000


@pytest.mark.parametrize("value", ["0.0005", "0", "inf"])
@pytest.mark.parametrize("section", ["limits", "targets.worker"])
def test_stall_interval_accepts_every_positive_finite_value(
    tmp_path: Path, value: str, section: str
) -> None:
    from delegate.config import check_config

    path = tmp_path / "config.toml"
    target = 'harness = "fake"\nmodel = "scripted"\n' if section != "limits" else ""
    path.write_text(f"[{section}]\nstall_s = {value}\n{target}")
    config, issues = check_config(path, environ={})
    if value == "0.0005":
        assert config is not None
        assert not issues
    else:
        assert any(
            issue.where == f"{section}.stall_s" and value in issue.detail for issue in issues
        )


@pytest.mark.parametrize("limit", [1, 10])
def test_batch_limits_are_evaluated_once(
    world: World, monkeypatch: pytest.MonkeyPatch, limit: int
) -> None:
    import asyncio
    from dataclasses import replace
    from unittest.mock import Mock

    from delegate import delegate as operations
    from delegate.types import Refusal

    store, deps, task = in_process(world, "@say done", lambda: 1)
    owner = store.thread(task.thread_id).owner
    services = Services(
        store=store,
        config=replace(deps.config, limits=replace(deps.config.limits, max_running=limit)),
        harnesses=deps.harnesses,
        routes=deps.routes,
        spawn=lambda _: False,
        environ=world.env,
    )
    counter = Mock(wraps=operations.over_budget)
    monkeypatch.setattr(operations, "over_budget", counter)
    requests = [DelegateRequest(brief="work", title="work", cwd=world.root, target="fake")] * 3
    result = asyncio.run(operations.delegate_many(requests, owner=owner, services=services))
    assert counter.call_count == 1
    if limit == 1:
        assert isinstance(result, Refusal) and result.kind == "running_limit"
    else:
        assert isinstance(result, tuple) and len(result) == 3


def test_drain_persists_final_usage(world: World) -> None:
    import asyncio
    from dataclasses import replace

    from test_live_usage import report
    from test_machine import CAPS

    from delegate.machine import Deadline, ThreadState, step
    from delegate.supervisor import Supervisor
    from delegate.types import TurnEnded, UsageUpdated

    store, deps, task = in_process(world, "@say done", lambda: 1)
    state = ThreadState(phase="running", task=replace(task, status="running"), turn_id="t1")
    usage = replace(report(100), status="complete")
    state, _ = step(state, UsageUpdated(turn_id="t1", usage=usage), CAPS)
    state, _ = step(state, Deadline(), CAPS)
    store.save(state.task)

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            shell = Supervisor(store.thread(task.thread_id), deps, group, io.StringIO())
            shell.inputs.put_nowait(TurnEnded(turn_id="t1", outcome="completed", usage=usage))
            await shell.drain(state)
        assert store.task(task.id).usage.turns == 1
        assert store.task(task.id).usage.incomplete_turns == 0

    asyncio.run(scenario())


def test_shell_routes_late_usage_to_the_finished_task(world: World) -> None:
    import asyncio
    from dataclasses import replace

    from test_live_usage import report
    from test_machine import CAPS

    from delegate.machine import CloseCmd, SendCmd, ThreadState, step
    from delegate.supervisor import Supervisor
    from delegate.types import TurnEnded, TurnStarted, UsageUpdated

    store, deps, task = in_process(world, "@say done", lambda: 1)
    state = ThreadState(phase="running", task=replace(task, status="running"), turn_id="t1")
    state, _ = step(state, UsageUpdated(turn_id="t1", usage=report(100)), CAPS)
    state, _ = step(state, TurnStarted(turn_id="t2"), CAPS)
    state, _ = step(state, TurnEnded(turn_id="t2", outcome="completed", usage=None), CAPS)
    store.save(state.task)
    store.append_event(task.thread_id, TurnStarted(turn_id="t1"), task.id)
    next_id = store.new_task_id(task.thread_id, 2)
    state, _ = step(
        state,
        SendCmd(
            call="send",
            task_id=state.task.id,
            text="next",
            delivery="queue",
            now=3,
            new_task_id=next_id,
        ),
        CAPS,
    )
    state, _ = step(state, TurnStarted(turn_id="t3"), CAPS)
    store.save(state.task)

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            shell = Supervisor(store.thread(task.thread_id), deps, group, io.StringIO())
            await shell.pricing
            shell.inputs.put_nowait(TurnEnded(turn_id="t1", outcome="completed", usage=report(90)))
            shell.inputs.put_nowait(CloseCmd(call="close"))
            await shell.run(state)
        assert store.task(task.id).usage.input_tokens == 90
        assert store.task(next_id).usage.input_tokens == 0
        assert store.task(next_id).usage.cost_usd == 0

    asyncio.run(scenario())


@pytest.mark.parametrize("delivery", ["queue", "steer"])
@pytest.mark.parametrize("reserve", [True, False])
def test_failed_send_log_does_not_repeat_work(
    world: World, monkeypatch: pytest.MonkeyPatch, delivery: str, reserve: bool
) -> None:
    from delegate.types import Event, Send, SendReserved, TaskId

    store, deps, task = in_process(world, "@gate", time.time)
    append = Store.append_event

    def fail_send(
        self: Store,
        thread_id: ThreadId,
        event: Event | Send | SendReserved,
        task_id: TaskId | None = None,
    ) -> None:
        if isinstance(event, SendReserved if reserve else Send):
            raise OSError
        append(self, thread_id, event, task_id)

    monkeypatch.setattr(Store, "append_event", fail_send)
    request = SendRequest(task_id=task.id, text="again", delivery=delivery, receipt=("key", "hash"))

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            group.create_task(supervise(task.thread_id, deps))
            await until(lambda: world.logged(task.id, "input=TurnStarted"))
            path = socket_path(store.root, task.thread_id, deps.environ)
            first = await call(path, request, 2)
            retry = await call(path, request, 2)
            if reserve:
                assert first.refusal == retry.refusal and first.refusal is not None
                assert len(store.tasks().tasks) == 1
                world.gate(task.id)
                await until(lambda: store.task(task.id).status == "completed")
                assert store.task(task.id).result == "turns=1"
            elif delivery == "queue":
                assert first.sent == retry.sent and first.sent.outcome == "queued"
                assert len(store.tasks().tasks) == 2
            else:
                assert first.refusal == retry.refusal and first.refusal.kind == "queue_unknown"
                world.gate(task.id)
                await until(lambda: store.task(task.id).status == "completed")
                assert store.task(task.id).result == "turns=1 steered=again"
            await call(path, CloseRequest())

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["placeholder", "settled", "missing", "self", "remote"])
def test_close_requires_a_published_local_supervisor(
    world: World, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    store = world.store
    ref = proc_ref()
    if kind in ("placeholder", "settled"):
        ref = replace(ref, pid=99999999)
    elif kind == "remote":
        ref = replace(ref, host="elsewhere")
    task = created(store, None if kind == "missing" else ref)
    if kind == "settled":
        task = replace(task, status="completed", result="done")
        store.save(task)
    if kind in ("self", "remote"):
        store.record_build(task.thread_id, ref, "build")
    monkeypatch.setattr(tasks, "stop", lambda _: pytest.fail("unexpected stop"))
    monkeypatch.setattr(tasks, "call", lambda *_: pytest.fail("unexpected RPC"))
    result = asyncio.run(tasks.close_thread(store, task.id))
    assert result.kind == ("remote_host" if kind == "remote" else "close_incomplete")
    if kind != "remote":
        assert result.fields == {"task_id": task.id, "reason": "supervisor_unpublished"}
    assert store.task(task.id) == task


@pytest.mark.parametrize(
    ("operation", "reply"),
    [
        *(("close", case) for case in ("silent", "replaced", "survivor", "late", "superseded")),
        *(
            ("adopt", case)
            for case in ("silent", "replaced", "survivor", "refused", "mode", "committed")
        ),
    ],
)
def test_verified_retirement(
    world: World, monkeypatch: pytest.MonkeyPatch, operation: str, reply: str
) -> None:
    store = world.store
    monkeypatch.setenv("DG_RUNTIME_DIR", str(world.runtime))
    monkeypatch.setattr(tasks, "CLOSE_TIMEOUT_S", 0.3)
    monkeypatch.setattr(tasks, "TEARDOWN_TIMEOUT_S", 0.1)
    children = [subprocess.Popen(["sleep", "30"], start_new_session=True) for _ in range(2)]
    supervisor, worker = (proc_ref(child.pid) for child in children)
    task = created(store, supervisor)
    thread = store.thread(task.thread_id)
    store.record_build(thread.id, supervisor, "old")
    save = store.save
    calls = []

    async def handle(request: object, peer: object) -> Response:
        calls.append(request)
        if reply in ("replaced", "superseded"):
            store.save(replace(task, supervisor=worker))
            store.record_build(thread.id, worker, "new")
        if reply == "superseded":
            return Response(task=replace(task, supervisor=replace(worker, start_key="other")))
        if reply == "committed":
            save(replace(request.thread, native_id="latest"))
            raise asyncio.CancelledError
        if reply in ("silent", "replaced"):
            await asyncio.Event().wait()
        if isinstance(request, ReownRequest):
            return Response(refusal=Refusal(kind="thread_ended", fields={"thread_id": thread.id}))
        return Response(task=task)

    def checked_save(record: Thread | Task) -> None:
        if isinstance(record, Thread):
            assert not is_running(supervisor) and not is_running(worker)
        save(record)

    def late(procs: list[ProcRef], timeout: float) -> list[ProcRef]:
        store.record_procs(thread.id, [worker])
        return procs

    async def scenario() -> object:
        async with serve(socket_path(store.root, thread.id), handle), asyncio.timeout(2):
            if operation == "close":
                return await tasks.close_thread(store, task.id)
            limits = (
                replace(thread.limits, max_permissions="approval-required")
                if reply == "mode"
                else thread.limits
            )
            return await asyncio.to_thread(tasks.adopt_locked, store, thread, owner(51123), limits)

    try:
        monkeypatch.setattr(store, "save", checked_save)
        if reply == "late":
            monkeypatch.setattr(tasks, "wait_gone", late)
        else:
            store.record_procs(thread.id, [worker])
        if reply == "survivor":
            monkeypatch.setattr(tasks, "stop", list)
        result = asyncio.run(scenario())
        assert len(calls) == (0 if reply == "mode" else 1)
        if reply in ("replaced", "survivor", "superseded"):
            reason = "process_survived" if reply == "survivor" else "teardown_unverified"
            assert result.kind == "close_incomplete" and result.fields["reason"] == reason
            assert store.thread(thread.id) == thread and is_running(worker)
            if reply != "survivor":
                assert store.task(task.id) == replace(task, supervisor=worker)
        elif operation == "close":
            assert result.id == task.id and not is_running(supervisor) and not is_running(worker)
        else:
            assert result == store.thread(thread.id) and result.owner == owner(51123)
            if reply == "committed":
                assert result.native_id == "latest" and is_running(supervisor)
    finally:
        for child in children:
            child.kill()
            child.wait()


def test_close_waits_for_open_prompt_and_interrupt(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.machine import Effect, Interrupt, Open, Prompt, ThreadState

    store, deps, task = in_process(world, "@gate", time.time)
    entered = asyncio.Queue()
    release = asyncio.Event()
    carry = Supervisor.carry_out

    async def delayed(shell: Supervisor, effect: Effect, state: ThreadState, item: Input) -> None:
        if isinstance(effect, Open | Prompt | Interrupt):
            entered.put_nowait((type(effect), shell))
            await release.wait()
            release.clear()
        await carry(shell, effect, state, item)

    monkeypatch.setattr(Supervisor, "carry_out", delayed)

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            group.create_task(supervise(task.thread_id, deps))
            opening, shell = await entered.get()
            assert opening is Open
            path = socket_path(store.root, task.thread_id, world.env)
            closing = group.create_task(call(path, CloseRequest()))
            await until(lambda: bool(shell.calls))
            for expected in (Prompt, Interrupt):
                release.set()
                assert await entered.get() == (expected, shell)
                assert not closing.done()
            release.set()
            reply = await closing
            assert reply.task.status == "cancelled" and reply.task == store.task(task.id)

    asyncio.run(asyncio.wait_for(scenario(), 10))


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_nonfinite_results_fail_validation(number: str) -> None:
    value, problem = supervisor_module.check_output({}, '{"x":' + number + "}")
    assert value is None and problem


def test_unencodable_payload_keeps_delivery_pending(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.configure("idle_close_s = 1")
    _, deps, task = in_process(world, "@say done", time.time)

    def fail(self: Store, task: Task) -> str:
        raise ValueError

    monkeypatch.setattr(Store, "result_path", fail)
    final = asyncio.run(supervise(task.thread_id, deps))
    assert (final.status, final.delivery, final.result) == ("completed", "pending", "done")
