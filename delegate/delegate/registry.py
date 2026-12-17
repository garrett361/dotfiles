"""Composition root: builds harnesses, routes, store and spawner; only cli.py imports it."""

import os
import shutil
import tempfile
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from functools import partial
from importlib import import_module
from pathlib import Path

from delegate.config import NATIVE_ROUTE, ROUTE_KINDS, Config
from delegate.control import private_socket
from delegate.delegate import start_supervisor
from delegate.env import probe_env
from delegate.harnesses.base import Harness
from delegate.procs import stop_private
from delegate.routes.base import Route, RouteEnv
from delegate.store import Corrupt, NotFound, Store, is_running, state_dir
from delegate.supervisor import Deps
from delegate.tasks import Spawner
from delegate.types import ThreadId

FAKE_ENV = "DG_FAKE"


def harnesses(environ: Mapping[str, str]) -> dict[str, Harness]:
    """Every harness; under DG_FAKE, the scripted one beside only the real ones it names."""
    if environ.get(FAKE_ENV) == "1":
        from delegate.harnesses.fake import FakeHarness

        return {FakeHarness.name: FakeHarness()}

    from delegate.harnesses.agy import AgyHarness
    from delegate.harnesses.claude import ClaudeHarness
    from delegate.harnesses.codex import CodexHarness
    from delegate.harnesses.prime_agent import PrimeAgentHarness, PrimeAgentWorker

    prime = PrimeAgentHarness()
    prime.worker = PrimeAgentWorker(probe=prime_probe)
    claude = ClaudeHarness(state_dir(environ))
    real: dict[str, Harness] = {
        claude.name: claude,
        CodexHarness.name: CodexHarness(),
        AgyHarness.name: AgyHarness(),
        prime.name: prime,
    }
    fake = environ.get(FAKE_ENV)
    if not fake:
        return real
    from delegate.harnesses.fake import FakeHarness

    named = fake.split(",")
    beside = {name: harness for name, harness in real.items() if name in named}
    return {FakeHarness.name: FakeHarness(), **beside}


def routes(config: Config, environ: Mapping[str, str]) -> dict[str, Route]:
    """The native route and one per configured route of a kind this build knows."""
    from delegate.routes.native import NativeRoute

    found: dict[str, Route] = {NATIVE_ROUTE: NativeRoute()}
    for name, entry in config.routes.items():
        module, constructor = ROUTE_KINDS[entry.kind]
        factory = getattr(import_module(module), constructor)
        found[name] = factory(entry, state=state_dir(environ), environ=environ)
        found[name].active_threads = partial(route_threads, store(environ), name)
    return found


def route_threads(records: Store, route: str) -> tuple[str, ...]:
    return tuple(
        sorted(
            {
                task.thread_id
                for task in records.tasks().tasks
                if task.supervisor is not None
                and is_running(task.supervisor)
                and records.thread(task.thread_id).target.route == route
            }
        )
    )


def store(environ: Mapping[str, str]) -> Store:
    from delegate.harnesses.prime_agent import NAME, owns_daemon

    records = Store(state_dir(environ), initialize=False)

    def cleanup(thread_id: ThreadId) -> bool:
        try:
            if records.thread(thread_id).target.harness != NAME:
                return True
        except (NotFound, Corrupt):
            return True
        return stop_private(private_socket(records.root, thread_id, environ), owns_daemon)

    records.stop_daemon = cleanup
    return records


@contextmanager
def prime_probe(route: RouteEnv) -> Generator[tuple[Path, dict[str, str]]]:
    from delegate.harnesses.prime_agent import PrimeAgentHarness, owns_daemon

    folder = Path(tempfile.mkdtemp(dir="/tmp", prefix="dgpa-"))
    path = folder / "d.sock"
    try:
        yield path, probe_env(PrimeAgentHarness.worker, route, os.environ)
    finally:
        if stop_private(path, owns_daemon):
            shutil.rmtree(folder, ignore_errors=True)


def spawner(environ: Mapping[str, str]) -> Spawner:
    return partial(start_supervisor, environ=environ)


def deps(environ: Mapping[str, str], config: Config) -> Deps:
    return Deps(
        store=store(environ),
        config=config,
        harnesses=harnesses(environ),
        routes=routes(config, environ),
        environ=environ,
    )
