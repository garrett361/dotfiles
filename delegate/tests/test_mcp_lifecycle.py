import asyncio
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from conftest import World
from test_store import created

from delegate import tasks as operations
from delegate.config import load_config
from delegate.control import socket_path
from delegate.delegate import delegate, start_supervisor
from delegate.harnesses.fake import FakeHarness
from delegate.model import Owner, Task, Thread
from delegate.routes.native import NativeRoute
from delegate.store import Corrupt, NotFound, Store, is_running, proc_ref
from delegate.targets import DelegateRequest
from delegate.tasks import Services, end_thread, teardown
from delegate.types import ThreadId


def test_acknowledged_cancel_stops_a_worker_whose_close_hangs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Store(tmp_path / "state")
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
    )
    try:
        worker = proc_ref(child.pid)
        task = created(store, supervisor=worker)
        monkeypatch.setattr(Store, "procs", lambda self, thread_id: [worker])
        acknowledged = AsyncMock()
        monkeypatch.setattr(operations, "call", acknowledged)
        monkeypatch.setattr(operations, "TEARDOWN_TIMEOUT_S", 0.02)
        asyncio.run(end_thread(store, task.thread_id))
        acknowledged.assert_awaited_once()
        child.wait(timeout=1)
        assert not is_running(worker)
    finally:
        child.kill()
        child.wait()


def test_teardown_never_stops_the_current_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Store(tmp_path / "state")
    task = created(store, supervisor=proc_ref())
    monkeypatch.setattr(operations, "call", AsyncMock(side_effect=TimeoutError))
    stopped = Mock()
    monkeypatch.setattr(operations, "stop", stopped)
    asyncio.run(end_thread(store, task.thread_id))
    assert all(proc.pid != os.getpid() for args in stopped.call_args_list for proc in args.args[0])


def test_teardown_passes_the_runtime_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Store(tmp_path / "state")
    task = created(store, supervisor=replace(proc_ref(), pid=os.getppid()))
    environ = {"DG_RUNTIME_DIR": str(tmp_path / "run")}
    called = AsyncMock()
    monkeypatch.setattr(operations, "call", called)
    monkeypatch.setattr(operations, "is_running", lambda proc: True)
    monkeypatch.setattr(operations, "stop", Mock())
    monkeypatch.setattr(operations, "TEARDOWN_TIMEOUT_S", 0.01)
    asyncio.run(end_thread(store, task.thread_id, environ=environ))
    assert called.call_args.args[0] == socket_path(store.root, task.thread_id, environ)


def test_failed_spawn_clears_the_callers_supervisor_stamp(tmp_path: Path) -> None:
    store = Store(tmp_path / "state")
    owner = Owner(proc=proc_ref(), harness="fake", parent_thread=None)
    result = asyncio.run(
        delegate(
            DelegateRequest(
                brief="work", title="t", cwd=tmp_path, harness="fake", model="scripted"
            ),
            owner=owner,
            services=Services(
                config=load_config(environ={"XDG_CONFIG_HOME": str(tmp_path)}),
                store=store,
                harnesses={"fake": FakeHarness()},
                routes={"native": NativeRoute()},
                spawn=lambda _: False,
                environ=os.environ,
            ),
        )
    )
    assert isinstance(result, Task)
    assert result.failure == "supervisor_lost"
    assert result.supervisor is None


@pytest.mark.parametrize("error", [NotFound, Corrupt])
def test_teardown_continues_past_unreadable_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    store = Store(tmp_path / "state")
    first = created(store)
    second = created(store)
    owner = store.thread(first.thread_id).owner
    original = Store.thread

    def read(self: Store, thread_id: ThreadId) -> Thread:
        if thread_id == first.thread_id:
            raise error(thread_id)
        return original(self, thread_id)

    monkeypatch.setattr(Store, "thread", read)
    ended = AsyncMock()
    monkeypatch.setattr(operations, "end_thread", ended)
    asyncio.run(teardown(store, owner))
    assert [args.args[1] for args in ended.call_args_list] == [second.thread_id]


def test_ready_supervisors_are_reaped_while_the_caller_stays_alive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    processes = []
    popen = subprocess.Popen

    def start(argv: list[str], **kwargs: object) -> subprocess.Popen:
        script = "import os, sys; os.write(int(sys.argv[1]), b'ready')"
        process = popen([sys.executable, "-c", script, argv[-1]], **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(subprocess, "Popen", start)
    try:
        assert start_supervisor(ThreadId("abcd"), environ={})
        deadline = time.monotonic() + 1
        while processes[0].returncode is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert processes[0].returncode == 0
    finally:
        for process in processes:
            process.wait()


@pytest.mark.slow
def test_launch_deadline_cancels_the_task(world: World) -> None:
    from test_mcp import call, connected

    async def scenario() -> None:
        async with connected(world) as client:
            start = await call(client, "delegate", brief="@gate", targets=["fake"], deadline="0.5s")
            result = await call(client, "wait", task_ids=[start["task_id"]])
            [task] = result["tasks"]
            assert (task["status"], task["failure"]) == ("cancelled", "deadline")

    asyncio.run(scenario())
