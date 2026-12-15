"""Teardown of recorded process groups, by pid and start time, never by name."""

import os
import signal
import time
from collections.abc import Iterable

from delegate.store import hostname, is_running
from delegate.types import ProcRef

GRACE_S = 2.0
REAP_S = 2.0
POLL_S = 0.02


def signal_group(proc: ProcRef, signum: signal.Signals) -> None:
    try:
        if os.getpgid(proc.pid) == proc.pid:
            os.killpg(proc.pid, signum)
        else:
            os.kill(proc.pid, signum)
    except (ProcessLookupError, PermissionError):
        pass


def alive(proc: ProcRef) -> bool:
    """Running and not a zombie waiting for its parent to reap it."""
    import psutil

    try:
        zombie = psutil.Process(proc.pid).status() == psutil.STATUS_ZOMBIE
    except psutil.Error:
        zombie = False
    return not zombie and is_running(proc)


def wait_gone(procs: list[ProcRef], timeout_s: float) -> list[ProcRef]:
    deadline = time.monotonic() + timeout_s
    remaining = [proc for proc in procs if alive(proc)]
    while remaining and time.monotonic() < deadline:
        time.sleep(POLL_S)
        remaining = [proc for proc in remaining if alive(proc)]
    return remaining


def stop(procs: Iterable[ProcRef], grace_s: float = GRACE_S) -> list[ProcRef]:
    """SIGTERM each live process group recorded on this host, SIGKILL what outlives grace_s."""
    live = [proc for proc in procs if proc.host == hostname() and alive(proc)]
    for proc in live:
        signal_group(proc, signal.SIGTERM)
    stubborn = wait_gone(live, grace_s)
    for proc in stubborn:
        signal_group(proc, signal.SIGKILL)
    return wait_gone(stubborn, REAP_S)
