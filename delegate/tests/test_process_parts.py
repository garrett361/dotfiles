import asyncio
import errno
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest
from conftest import World

from delegate.config import Target
from delegate.control import Response, SendRequest, WaitRequest, call, serve, socket_path
from delegate.env import worker_env
from delegate.harnesses.fake import FakeWorker
from delegate.machine import Sent
from delegate.model import Owner, Thread
from delegate.owner import gone, supervised_thread
from delegate.routes.base import RouteEnv
from delegate.store import proc_ref
from delegate.types import TaskId, ThreadId

ORCHESTRATOR_ENV = {
    "PATH": "/usr/bin",
    "HOME": "/home/you",
    "LANG": "C.UTF-8",
    "DG_STATE_DIR": "/state",
    "DG_FAKE_API_KEY": "WORKER_VALUE",
    "OTHER_API_KEY": "ORCHESTRATOR_VALUE",
    "SESSION_TOKEN": "ORCHESTRATOR_VALUE",
    "DG_THREAD_ID": "beef",
}


def thread(depth: int = 2, max_depth: int = 3) -> Thread:
    return Thread(
        id=ThreadId("b7e2"),
        target=Target(name="fake", harness="fake", model="scripted"),
        cwd=Path("/work"),
        owner=Owner(proc=proc_ref(), harness="fake", parent_thread=None),
        runtime_mode="auto",
        interaction_mode="default",
        depth=depth,
        max_depth=max_depth,
        created=0.0,
    )


def test_the_worker_env_is_an_allowlist_plus_credentials_route_and_lineage() -> None:
    route = RouteEnv(env={"EXAMPLE_BASE_URL": "http://localhost:8080"})
    env = worker_env(FakeWorker(), route, thread(), TaskId("a41c"), ORCHESTRATOR_ENV)
    assert env == {
        "PATH": "/usr/bin",
        "HOME": "/home/you",
        "LANG": "C.UTF-8",
        "DG_STATE_DIR": "/state",
        "DG_FAKE_API_KEY": "WORKER_VALUE",
        "EXAMPLE_BASE_URL": "http://localhost:8080",
        "DG_TARGET": "fake",
        "DG_HARNESS": "fake",
        "DG_MODEL": "scripted",
        "DG_THREAD_ID": "b7e2",
        "DG_TASK_ID": "a41c",
        "DG_DEPTH": "2",
        "DG_MAX_DEPTH": "3",
    }


CONFIG_VARIABLES = ("EXAMPLE_MODEL", "EXAMPLE_API_KEY", "EXAMPLE_UNSET")
CONFIGURED_ENV = ORCHESTRATOR_ENV | {"EXAMPLE_MODEL": "m", "EXAMPLE_API_KEY": "WORKER_KEY"}


def test_a_worker_that_may_delegate_gets_the_variables_its_config_references() -> None:
    env = worker_env(
        FakeWorker(),
        RouteEnv(),
        thread(depth=1, max_depth=2),
        TaskId("a41c"),
        CONFIGURED_ENV,
        config_variables=CONFIG_VARIABLES,
    )
    assert env["EXAMPLE_MODEL"] == "m"
    assert env["EXAMPLE_API_KEY"] == "WORKER_KEY"
    assert "EXAMPLE_UNSET" not in env
    assert "OTHER_API_KEY" not in env


def test_a_worker_at_its_depth_limit_gets_none_of_the_config_variables() -> None:
    env = worker_env(
        FakeWorker(),
        RouteEnv(),
        thread(depth=2, max_depth=2),
        TaskId("a41c"),
        CONFIGURED_ENV,
        config_variables=CONFIG_VARIABLES,
    )
    assert "EXAMPLE_MODEL" not in env
    assert "EXAMPLE_API_KEY" not in env


def test_a_route_key_never_shows_in_a_repr() -> None:
    route = RouteEnv(api_key="HIDDEN_VALUE", env={"KEY": "HIDDEN_VALUE"})
    assert "HIDDEN_VALUE" not in repr(route)


def test_the_probe_env_has_the_allowlist_and_route_without_lineage() -> None:
    from delegate.env import probe_env

    route = RouteEnv(env={"EXAMPLE_BASE_URL": "http://localhost:8080"})
    env = probe_env(FakeWorker(), route, ORCHESTRATOR_ENV)
    assert env == {
        "PATH": "/usr/bin",
        "HOME": "/home/you",
        "LANG": "C.UTF-8",
        "DG_STATE_DIR": "/state",
        "DG_FAKE_API_KEY": "WORKER_VALUE",
        "EXAMPLE_BASE_URL": "http://localhost:8080",
    }
    assert "OTHER_API_KEY" not in env
    assert "DG_THREAD_ID" not in env


SUPERVISORS = {
    "supervisor": (
        ["/venv/python", "-m", "delegate", "supervise", "b7e2", "--ready-fd", "5"],
        "b7e2",
    ),
    "other command": (["/venv/python", "-m", "delegate", "status", "b7e2"], None),
    "too short": (["python", "-m", "delegate", "supervise"], None),
}


@pytest.mark.parametrize(("argv", "found"), SUPERVISORS.values(), ids=SUPERVISORS.keys())
def test_a_supervisor_is_known_by_its_argv(argv: list[str], found: str | None) -> None:
    assert supervised_thread(argv) == found


def test_the_control_socket_is_owner_only_and_names_its_peer(tmp_path: Path) -> None:
    runtime = Path(f"/tmp/dgt-{os.getpid()}")
    path = socket_path(tmp_path, ThreadId("b7e2"), {"DG_RUNTIME_DIR": str(runtime)})
    peers: list[int | None] = []

    async def handle(request: object, peer: int | None) -> Response:
        peers.append(peer)
        return Response(sent=Sent(delivery="queue", outcome="queued", task_id=TaskId("a41c")))

    async def scenario() -> Response:
        async with serve(path, handle):
            assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
            return await call(path, SendRequest(task_id="a41c", text="hi", delivery="queue"))

    try:
        answer = asyncio.run(scenario())
    finally:
        runtime.rmdir()
    assert answer.sent == Sent(delivery="queue", outcome="queued", task_id=TaskId("a41c"))
    assert peers == [os.getpid()]
    assert len(str(path)) < 104


def test_a_waiter_that_hangs_up_is_dropped(tmp_path: Path) -> None:
    runtime = Path(f"/tmp/dgt-{os.getpid()}")
    path = socket_path(tmp_path, ThreadId("b7e2"), {"DG_RUNTIME_DIR": str(runtime)})
    cancelled = asyncio.Event()

    async def handle(request: object, peer: int | None) -> Response:
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return Response()

    async def scenario() -> None:
        async with serve(path, handle):
            with pytest.raises(TimeoutError):
                await call(path, WaitRequest(task_id=TaskId("a41c")), timeout_s=0.1)
            await asyncio.wait_for(cancelled.wait(), 5)

    try:
        asyncio.run(scenario())
    finally:
        runtime.rmdir()


def test_an_owner_exit_is_seen_at_once_without_polling() -> None:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.3)"])
    ref = proc_ref(child.pid)

    async def watch() -> float:
        start = time.monotonic()
        await asyncio.wait_for(gone(ref, poll_s=60), 10)
        return time.monotonic() - start

    try:
        waited = asyncio.run(watch())
    finally:
        child.wait()
    assert waited < 5


LEADER = (
    "import subprocess, sys\n"
    "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],"
    " stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
    "print(child.pid, flush=True)\n"
    "sys.stdin.read()\n"
)


def test_stop_ends_the_survivors_of_a_group_whose_leader_died() -> None:
    import psutil

    from delegate.procs import stop

    leader = subprocess.Popen(
        [sys.executable, "-c", LEADER],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    assert leader.stdout is not None and leader.stdin is not None
    child = psutil.Process(int(leader.stdout.readline()))
    recorded = proc_ref(leader.pid)
    leader.stdin.close()
    leader.wait()
    try:
        assert stop([recorded], grace_s=0.05) == []
        deadline = time.monotonic() + 5
        while child.is_running() and child.status() != psutil.STATUS_ZOMBIE:
            assert time.monotonic() < deadline
            time.sleep(0.01)
    finally:
        if child.is_running():
            child.kill()


def test_descendants_skip_a_process_whose_arguments_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import psutil

    from delegate import procs

    leader = subprocess.Popen(
        [sys.executable, "-c", LEADER],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    assert leader.stdin is not None and leader.stdout is not None
    child = psutil.Process(int(leader.stdout.readline()))
    read = procs.cmdline

    def unreadable(process: psutil.Process) -> tuple[str, ...] | None:
        return None if process.pid == child.pid else read(process)

    monkeypatch.setattr(procs, "cmdline", unreadable)
    try:
        assert procs.descendants([leader.pid]) == []
    finally:
        leader.stdin.close()
        leader.wait(timeout=5)
        if child.is_running():
            child.kill()


STUBBORN = (
    "import signal, time\n"
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "print(1, flush=True)\n"
    "time.sleep(60)\n"
)


def test_stop_kills_a_group_that_ignores_sigterm_after_the_grace() -> None:
    from delegate.procs import stop

    stubborn = subprocess.Popen(
        [sys.executable, "-c", STUBBORN], stdout=subprocess.PIPE, start_new_session=True
    )
    assert stubborn.stdout is not None and stubborn.stdout.readline()
    recorded = proc_ref(stubborn.pid)
    try:
        assert stop([recorded], grace_s=0.05) == []
        assert stubborn.wait(timeout=5) == -9
    finally:
        if stubborn.poll() is None:
            stubborn.kill()


def test_unknown_dg_variables_do_not_reach_workers() -> None:
    env = worker_env(
        FakeWorker(),
        RouteEnv(),
        thread(),
        TaskId("a41c"),
        {"DG_UNLISTED": "private", "DG_CONFIG_DIR": "/config", "DG_RUNTIME_DIR": "/runtime"},
    )
    assert "DG_UNLISTED" not in env
    assert env["DG_CONFIG_DIR"] == "/config"
    assert env["DG_RUNTIME_DIR"] == "/runtime"


@pytest.mark.parametrize("error_number", [errno.ENOSYS, errno.EPERM])
def test_pidfd_failure_falls_back_to_polling(
    monkeypatch: pytest.MonkeyPatch, error_number: int
) -> None:
    from types import SimpleNamespace

    from delegate import owner
    from delegate.store import is_running

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.2)"])
    ref = proc_ref(child.pid)

    def unavailable(pid: int) -> int:
        raise OSError(error_number, "unavailable")

    monkeypatch.setattr(owner, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(os, "pidfd_open", unavailable, raising=False)
    try:
        asyncio.run(asyncio.wait_for(gone(ref, poll_s=0.01), 5))
        assert not is_running(ref)
    finally:
        child.wait(timeout=5)


def test_private_stop_spares_other_daemons_and_kills_detached_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psutil

    from delegate import procs
    from delegate.harnesses.prime_agent import owns_daemon

    path = tmp_path / "private.sock"
    daemon = subprocess.Popen(
        [sys.executable, "-c", LEADER.replace("stdin=", "start_new_session=True, stdin=")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    child = None
    try:
        assert daemon.stdout
        child = psutil.Process(int(daemon.stdout.readline()))
        argv = ("/bin/prime-agent", "--mode", "daemon", "--daemon-socket", str(path))
        original = procs.cmdline
        monkeypatch.setattr(
            procs, "cmdline", lambda p: argv if p.pid == daemon.pid else original(p)
        )
        assert not owns_daemon((*argv, "extra"), path)
        assert not owns_daemon(("other", *argv[1:]), path)
        assert procs.stop_private(tmp_path / "other.sock", owns_daemon)
        assert daemon.poll() is None
        assert procs.stop_private(path, owns_daemon)
        assert daemon.wait(timeout=5) == -9
        assert not child.is_running() or child.status() == psutil.STATUS_ZOMBIE
    finally:
        if child and child.is_running():
            child.kill()
        daemon.kill()
        daemon.wait()


def test_private_stop_removes_only_a_stale_socket(world: World) -> None:
    import socket

    from delegate.procs import stop_private

    path = world.runtime / "d.sock"
    with socket.socket(socket.AF_UNIX) as server:
        server.bind(str(path))
        server.listen()
        assert not stop_private(path, lambda *_: False)
        assert path.is_socket()
    assert stop_private(path, lambda *_: False)
    assert not path.exists()


def test_private_daemon_exiting_during_freeze_is_already_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    import psutil

    from delegate import procs

    daemon = Mock()
    daemon.status.return_value = psutil.STATUS_ZOMBIE
    daemon.cmdline.return_value = []
    monkeypatch.setattr(procs, "private_daemons", lambda *_: [daemon])
    assert procs.stop_private(tmp_path / "gone.sock", lambda *_: False)
    daemon.resume.assert_not_called()
