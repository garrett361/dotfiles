"""Find the orchestrator process and watch it."""

import asyncio
import contextlib
import os
import select
import subprocess
import sys
from collections.abc import Callable, Generator, Mapping, Sequence
from typing import TYPE_CHECKING

from delegate.harnesses.base import Harnesses, ProcInfo
from delegate.model import Owner, Thread
from delegate.store import NotFound, Store, hostname, is_running, proc_ref
from delegate.types import InteractionMode, ProcRef, Refusal, RuntimeMode, ThreadId

if TYPE_CHECKING:
    import psutil

SUPERVISE = ("-m", "delegate", "supervise")
POLL_S = 2.0
NOT_FOUND = Refusal(kind="owner_not_found", fields={})


def info(process: "psutil.Process") -> ProcInfo | None:
    import psutil

    try:
        with process.oneshot():
            argv = tuple(process.cmdline())
            started = process.create_time()
    except psutil.Error:
        return None
    try:
        exe = process.exe()
    except psutil.Error:
        exe = ""
    return ProcInfo(pid=process.pid, started=started, argv=argv, exe=exe)


def parent_modes(
    owner: Owner, parent: Thread | None, harnesses: Harnesses
) -> tuple[RuntimeMode | None, InteractionMode]:
    """The orchestrator's live modes, or the parent thread's inside a worker."""
    if parent is not None:
        return parent.runtime_mode, parent.interaction_mode
    harness = harnesses.get(owner.harness or "")
    if harness is None:
        return None, "default"
    import psutil

    try:
        proc = info(psutil.Process(owner.proc.pid))
    except psutil.Error:
        proc = None
    if proc is None:
        return None, "default"
    runtime, interaction = harness.orchestrator.modes(proc, owner.session)
    return runtime, interaction or "default"


def ancestors(pid: int | None = None) -> list[ProcInfo]:
    """The process's parents, nearest first; empty where a sandbox hides them."""
    import psutil

    try:
        parents = psutil.Process(pid).parents()
    except (psutil.Error, OSError):
        return []
    return [found for parent in parents if (found := info(parent)) is not None]


def supervised_thread(argv: Sequence[str]) -> ThreadId | None:
    """The thread a dg supervisor process runs, read from its argv."""
    width = len(SUPERVISE)
    for index in range(len(argv) - width):
        if tuple(argv[index : index + width]) == SUPERVISE:
            return ThreadId(argv[index + width])
    return None


def orchestrator_of(proc: ProcInfo, harnesses: Harnesses) -> str | None:
    return next(
        (name for name, harness in harnesses.items() if harness.orchestrator.is_me(proc)), None
    )


def lineage(store: Store) -> dict[int, list[tuple[ThreadId, ProcRef]]]:
    """Every worker and supervisor process dg recorded, by pid, with its thread."""
    found: dict[int, list[tuple[ThreadId, ProcRef]]] = {}
    for task in store.tasks().tasks:
        if task.supervisor is not None:
            found.setdefault(task.supervisor.pid, []).append((task.thread_id, task.supervisor))
    for folder in store.threads_dir.glob("*"):
        with contextlib.suppress(NotFound):
            for proc in store.procs(ThreadId(folder.name)):
                found.setdefault(proc.pid, []).append((ThreadId(folder.name), proc))
    return found


def adopted_by(store: Store, thread_id: ThreadId, pid: int) -> bool:
    """Whether a recorded thread's supervisor holds pid as an orphan it adopted, not a worker."""
    try:
        store.thread(thread_id)
        workers = store.procs(thread_id)
    except NotFound:
        return False
    return not any(proc.pid == pid and is_running(proc) for proc in workers)


def genuine(chain: Sequence[ProcInfo], store: Store) -> list[ProcInfo]:
    """The ancestry below any supervisor that only adopted the process under it for teardown."""
    below = os.getpid()
    for index, proc in enumerate(chain):
        thread_id = supervised_thread(proc.argv)
        if thread_id is not None and adopted_by(store, thread_id, below):
            return list(chain[:index])
        below = proc.pid
    return list(chain)


def find_owner(
    harnesses: Harnesses, store: Store, environ: Mapping[str, str] | None = None
) -> Owner | Refusal:
    """Who this command acts for: the nearest recorded worker's thread, else an orchestrator."""
    env = os.environ if environ is None else environ
    chain = genuine(ancestors(), store)
    records = lineage(store)
    for proc in chain:
        for thread_id, recorded in records.get(proc.pid, []):
            if is_running(recorded):
                thread = store.thread(thread_id)
                session = thread.native_id
                return Owner(
                    proc=recorded,
                    harness=thread.target.harness,
                    parent_thread=thread.id,
                    session=session,
                )
    supervised = next((found for proc in chain if (found := supervised_thread(proc.argv))), None)
    if supervised is not None:
        return Refusal(kind="lineage_mismatch", fields={"thread_id": supervised})
    for proc in chain:
        name = orchestrator_of(proc, harnesses)
        if name is not None:
            variable = harnesses[name].orchestrator.session_env
            session = env.get(variable) if variable else None
            return Owner(proc=proc_ref(proc.pid), harness=name, parent_thread=None, session=session)
    return NOT_FOUND


def server_owner(
    harnesses: Harnesses, store: Store, environ: Mapping[str, str] | None = None
) -> Owner | Refusal:
    """Use the same detected orchestrator or worker owner as delegation."""
    return find_owner(harnesses, store, environ)


def is_agent(proc: ProcInfo, harnesses: Harnesses) -> bool:
    return supervised_thread(proc.argv) is not None or orchestrator_of(proc, harnesses) is not None


def has_terminal(pid: int) -> bool:
    """Whether pid has a controlling terminal, asked fresh: psutil caches its terminal map."""
    found = subprocess.run(
        ["ps", "-o", "tty=", "-p", str(pid)], capture_output=True, text=True, check=False
    )
    terminal = found.stdout.strip()
    return found.returncode == 0 and terminal not in ("", "?", "??")


def may_decide(pid: int, harnesses: Harnesses) -> bool:
    """Whether a process may decide approvals: it has a terminal and no agent above it."""
    import psutil

    try:
        own = info(psutil.Process(pid))
    except psutil.Error:
        return False
    if own is None or not has_terminal(pid):
        return False
    return not any(is_agent(proc, harnesses) for proc in [own, *ancestors(pid)])


@contextlib.contextmanager
def exit_watch(pid: int, on_exit: Callable[[], None]) -> Generator[bool, None, None]:
    """Call on_exit when pid exits, from the event loop; yields False where the OS cannot say."""
    loop = asyncio.get_running_loop()
    if sys.platform == "linux":
        try:
            fd = os.pidfd_open(pid)
        except ProcessLookupError:
            on_exit()
            yield True
            return
        except OSError:
            yield False
            return
        loop.add_reader(fd, on_exit)
        try:
            yield True
        finally:
            loop.remove_reader(fd)
            os.close(fd)
        return
    if sys.platform != "darwin":
        yield False
        return
    queue = select.kqueue()
    try:
        flags = select.KQ_EV_ADD | select.KQ_EV_ONESHOT
        event = select.kevent(pid, select.KQ_FILTER_PROC, flags, select.KQ_NOTE_EXIT)
        try:
            queue.control([event], 0, 0)
        except ProcessLookupError:
            on_exit()
            yield True
            return
        loop.add_reader(queue.fileno(), on_exit)
        try:
            yield True
        finally:
            loop.remove_reader(queue.fileno())
    finally:
        queue.close()


async def gone(proc: ProcRef, poll_s: float = POLL_S) -> None:
    """Return once proc has exited; a process on another host is never seen to exit."""
    if proc.host != hostname():
        await asyncio.Event().wait()
    exited = asyncio.Event()
    with exit_watch(proc.pid, exited.set) as watching:
        if not is_running(proc):
            return
        if watching:
            await exited.wait()
            return
        running = True
        while running:
            await asyncio.sleep(poll_s)
            running = is_running(proc)
