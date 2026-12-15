"""Teardown of recorded process groups, by pid, start key and group, never by name."""

import contextlib
import ctypes
import os
import signal
import sys
import time
from collections.abc import Iterable
from pathlib import Path

from delegate.store import hostname, proc_ref, start_key
from delegate.types import ProcRef

GRACE_S = 2.0
REAP_S = 2.0
POLL_S = 0.02


PR_SET_CHILD_SUBREAPER = 36


def enable_subreaper() -> None:
    if sys.platform == "linux":
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(PR_SET_CHILD_SUBREAPER, ctypes.c_ulong(1), 0, 0, 0) != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))


def descendants(roots: Iterable[int]) -> list[ProcRef]:
    import psutil

    found: dict[int, ProcRef] = {}
    for root in roots:
        try:
            children = psutil.Process(root).children(recursive=True)
        except psutil.Error:
            continue
        for child in children:
            try:
                found[child.pid] = proc_ref(child.pid)
            except (psutil.Error, ProcessLookupError, FileNotFoundError):
                continue
    return list(found.values())


def reap(procs: Iterable[ProcRef]) -> None:
    for proc in procs:
        if proc.host == hostname() and not reused(proc):
            with contextlib.suppress(ChildProcessError):
                os.waitpid(proc.pid, os.WNOHANG)


def reap_adopted(workers: Iterable[int]) -> None:
    """Reap zombie children a Linux subreaper adopted, leaving workers and its own group alone."""
    import psutil

    if sys.platform != "linux":
        return
    skipped = set(workers)
    own_group = os.getpgrp()
    for child in psutil.Process().children():
        try:
            if (
                child.pid in skipped
                or child.status() != psutil.STATUS_ZOMBIE
                or zombie_group(child.pid) == own_group
            ):
                continue
        except (psutil.Error, OSError, ValueError, IndexError):
            continue
        with contextlib.suppress(ChildProcessError):
            os.waitpid(child.pid, os.WNOHANG)


def zombie_group(pid: int) -> int:
    """A Linux process's group from /proc, which still answers for a zombie."""
    text = Path(f"/proc/{pid}/stat").read_text()
    return int(text[text.rindex(")") + 2 :].split()[2])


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
