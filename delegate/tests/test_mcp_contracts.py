import argparse
import asyncio
import contextlib
import signal
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from delegate import cli, mcp_server
from delegate import delegate as operations
from delegate import owner as ownership
from delegate.cli import Context
from delegate.config import load_config
from delegate.delegate import Services
from delegate.harnesses.fake import FakeHarness
from delegate.mcp_server import Tools, seconds
from delegate.model import Owner
from delegate.routes.native import NativeRoute
from delegate.store import Store, proc_ref


@pytest.fixture
def services(tmp_path: Path) -> Services:
    return Services(
        config=load_config(environ={}),
        store=Store(tmp_path / "state"),
        harnesses={"fake": FakeHarness()},
        routes={"native": NativeRoute()},
        spawn=lambda _: False,
        environ={},
    )


def test_mcp_refuses_to_start_without_an_owner(
    services: Services, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ownership, "ancestors", lambda: [])
    served = AsyncMock()
    monkeypatch.setattr(mcp_server, "serve", served)
    ctx = Context(
        config=services.config, store=services.store, harnesses=services.harnesses, environ={}
    )
    result = cli.mcp_command(argparse.Namespace(), ctx)
    assert result == ownership.NOT_FOUND
    served.assert_not_awaited()


def test_mcp_preserves_a_detected_owner_above_a_wrapper(
    services: Services, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner = Owner(proc=proc_ref(), harness="fake", parent_thread=None, session="ancestor")
    monkeypatch.setattr(ownership, "find_owner", lambda *args: owner)
    assert ownership.server_owner(services.harnesses, services.store, {}) == owner


@pytest.mark.parametrize("mode", [None, "inherit", "plan", "default"])
def test_explicit_interaction_mode_reaches_the_resolver(
    services: Services, monkeypatch: pytest.MonkeyPatch, mode: str | None
) -> None:
    owner = Owner(proc=proc_ref(), harness="fake", parent_thread=None)
    tools = Tools(services, owner)
    monkeypatch.setattr(Tools, "caller", lambda self, ctx: owner)
    monkeypatch.setattr(operations, "parent_modes", lambda *args: ("auto", "plan"))
    original = operations.resolve_interaction_mode
    resolver = Mock(wraps=original)
    monkeypatch.setattr(operations, "resolve_interaction_mode", resolver)
    kwargs = {} if mode is None else {"interactionMode": mode}
    if mode == "default":
        with pytest.raises(ToolError, match="mode_refused"):
            asyncio.run(
                tools.delegate_task(Mock(), task="work", harness="fake", model="scripted", **kwargs)
            )
    else:
        asyncio.run(
            tools.delegate_task(Mock(), task="work", harness="fake", model="scripted", **kwargs)
        )
    assert resolver.call_args.args == ("plan", None if mode in (None, "inherit") else mode)


def test_zero_timeout_uses_the_minimum_wait() -> None:
    assert seconds(0) == 0.001
    assert seconds(None) == 30


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGHUP])
def test_shutdown_signals_run_cleanup_once(
    services: Services, monkeypatch: pytest.MonkeyPatch, signum: signal.Signals
) -> None:
    owner = Owner(proc=proc_ref(), harness="fake", parent_thread=None)
    handlers = {}
    cleaned = []

    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(
            loop, "add_signal_handler", lambda sig, callback: handlers.update({sig: callback})
        )
        monkeypatch.setattr(loop, "remove_signal_handler", lambda sig: handlers.pop(sig, None))

        async def stdio() -> None:
            handlers[signum]()
            await asyncio.sleep(0)

        async def cleanup(*args: object) -> None:
            handlers[signum]()
            await asyncio.sleep(0)
            cleaned.append(args)

        monkeypatch.setattr(mcp_server, "build", lambda *args: Mock(run_stdio_async=stdio))
        monkeypatch.setattr(mcp_server, "teardown", cleanup)
        with contextlib.suppress(asyncio.CancelledError):
            await mcp_server.serve(services, owner)

    asyncio.run(scenario())
    assert cleaned == [(services.store, owner, services.environ)]
    assert handlers == {}
