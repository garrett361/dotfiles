"""Composition root: builds harnesses, routes, store and spawner; only cli.py imports it."""

from collections.abc import Mapping
from functools import partial

from delegate.config import NATIVE_ROUTE, Config
from delegate.delegate import Spawner, start_supervisor
from delegate.harnesses.base import Harness
from delegate.routes.base import Route
from delegate.store import Store, state_dir
from delegate.supervisor import Deps

FAKE_ENV = "DG_FAKE"


def harnesses(environ: Mapping[str, str]) -> dict[str, Harness]:
    """Every harness this build can drive, or the scripted one alone when DG_FAKE is set."""
    if environ.get(FAKE_ENV):
        from delegate.harnesses.fake import FakeHarness

        return {FakeHarness.name: FakeHarness()}
    from delegate.harnesses.claude import ClaudeHarness
    from delegate.harnesses.codex import CodexHarness

    claude = ClaudeHarness(state_dir(environ))
    return {claude.name: claude, CodexHarness.name: CodexHarness()}


def routes(config: Config) -> dict[str, Route]:
    from delegate.routes.native import NativeRoute

    return {NATIVE_ROUTE: NativeRoute()}


def store(environ: Mapping[str, str]) -> Store:
    return Store(state_dir(environ))


def spawner(environ: Mapping[str, str]) -> Spawner:
    return partial(start_supervisor, environ=environ)


def deps(environ: Mapping[str, str], config: Config) -> Deps:
    return Deps(
        store=store(environ),
        config=config,
        harnesses=harnesses(environ),
        routes=routes(config),
        environ=environ,
    )
