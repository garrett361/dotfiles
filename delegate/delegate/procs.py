"""Teardown of recorded process groups, by pid, start key and group, never by name."""

import contextlib
import os
import signal
import time
from collections.abc import Iterable

from delegate.store import hostname, start_key
from delegate.types import ProcRef

GRACE_S = 2.0
REAP_S = 2.0
POLL_S = 0.02


def reused(proc: ProcRef) -> bool:
    """Whether proc's pid now belongs to another process."""
    import psutil

    try:
        return start_key(proc.pid) != proc.start_key
    except (FileNotFoundError, ProcessLookupError, psutil.NoSuchProcess):
        return False
    except psutil.AccessDenied:
        return True


def group(proc: ProcRef) -> int:
    return proc.pid if proc.pgid is None else proc.pgid


def signal_group(proc: ProcRef, signum: signal.Signals) -> None:
    """Signal proc's whole group, or only proc when that group is this process's own."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        if group(proc) == os.getpgrp():
            os.kill(proc.pid, signum)
        else:
            os.killpg(group(proc), signum)


def live_member(pgid: int) -> bool:
    """Whether the group has a member that is not a zombie."""
    import psutil

    try:
        os.killpg(pgid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    for process in psutil.process_iter(["pid", "status"]):
        try:
            if process.info["status"] != psutil.STATUS_ZOMBIE and os.getpgid(process.pid) == pgid:
                return True
        except (ProcessLookupError, PermissionError, psutil.Error):
            continue
    return False


def wait_gone(procs: list[ProcRef], timeout_s: float) -> list[ProcRef]:
    deadline = time.monotonic() + timeout_s
    remaining = [proc for proc in procs if live_member(group(proc))]
    while remaining and time.monotonic() < deadline:
        time.sleep(POLL_S)
        remaining = [proc for proc in remaining if live_member(group(proc))]
    return remaining


def stop(procs: Iterable[ProcRef], grace_s: float = GRACE_S) -> list[ProcRef]:
    """SIGTERM each recorded group on this host, SIGKILL what outlives grace_s; skip reused pids."""
    live = [
        proc
        for proc in procs
        if proc.host == hostname() and not reused(proc) and live_member(group(proc))
    ]
    for proc in live:
        signal_group(proc, signal.SIGTERM)
    stubborn = wait_gone(live, grace_s)
    for proc in stubborn:
        signal_group(proc, signal.SIGKILL)
    return wait_gone(stubborn, REAP_S)
