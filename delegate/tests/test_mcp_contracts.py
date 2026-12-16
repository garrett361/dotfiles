import argparse
import asyncio
import contextlib
import signal
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from delegate import cli, mcp_server
from delegate import owner as ownership
from delegate.cli import Context
from delegate.config import load_config
from delegate.delegate import Services
from delegate.harnesses.fake import FakeHarness
from delegate.mcp_server import Tools
from delegate.model import Owner
from delegate.routes.native import NativeRoute
from delegate.store import Store, proc_ref


@pytest.fixture
def services(tmp_path: Path) -> Services:
    return Services(
        config=load_config(environ={"XDG_CONFIG_HOME": str(tmp_path)}),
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


def test_launch_records_permissions_plan_and_deadline(
    services: Services, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner = Owner(proc=proc_ref(), harness="fake", parent_thread=None)
    monkeypatch.setattr(Tools, "caller", lambda self, ctx: owner)
    result = asyncio.run(
        Tools(services, owner).delegate_task(
            Mock(),
            task="work",
            harness="fake",
            model="scripted",
            permissions="approval-required",
            plan=True,
            deadlineMs=1500,
        )
    )
    task = services.store.task(result["taskId"])
    thread = services.store.thread(task.thread_id)
    assert (thread.runtime_mode, thread.interaction_mode, task.timeout_s) == (
        "approval-required",
        "plan",
        1.5,
    )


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
