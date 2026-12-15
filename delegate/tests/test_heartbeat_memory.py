import asyncio
import io
from dataclasses import replace

import pytest
from conftest import World
from test_failure_paths import in_process

from delegate.machine import IdleTick
from delegate.store import Store
from delegate.supervisor import Shell


def test_running_heartbeat_does_not_load_historical_tasks(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, deps, task = in_process(world, "unused", lambda: 1.0)
    store.save(replace(task, status="running"))

    def scan(*args: object) -> None:
        pytest.fail("historical tasks materialized during running heartbeat")

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            shell = Shell(store.thread(task.thread_id), deps, group, io.StringIO())
            shell.follow(task.id)
            monkeypatch.setattr(Store, "tasks", scan)
            ticking = group.create_task(shell.tick())
            event = await asyncio.wait_for(shell.inputs.get(), 1)
            assert isinstance(event, IdleTick)
            ticking.cancel()

    asyncio.run(scenario())
