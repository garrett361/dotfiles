import asyncio
import os
import time
from collections.abc import Callable

from conftest import World

from delegate.config import load_config
from delegate.delegate import delegate
from delegate.harnesses.fake import FakeHarness
from delegate.model import Owner, Task
from delegate.routes.native import NativeRoute
from delegate.store import Store, proc_ref
from delegate.supervisor import Deps
from delegate.targets import DelegateRequest
from delegate.tasks import Services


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
