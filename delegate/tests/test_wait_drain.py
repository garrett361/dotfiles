import asyncio
from dataclasses import replace

import pytest
from conftest import World
from test_failure_paths import in_process

from delegate.delegate import WaitResult, wait
from delegate.model import Task


def test_wait_drains_results_despite_different_socket_latencies(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, _, first = in_process(world, "done", lambda: 1.0)
    first = replace(first, status="completed", delivery="pending")
    second = replace(first, id=store.new_task_id())
    store.save(first)
    store.save(second)

    async def ready(store: object, task_id: str, caller: str | None = None) -> Task:
        if task_id == second.id:
            await asyncio.sleep(0.02)
        return first if task_id == first.id else second

    monkeypatch.setattr("delegate.delegate.wait_one", ready)
    result = asyncio.run(wait(store, (first.id, second.id), any_=True, timeout_s=1, caller="owner"))
    assert isinstance(result, WaitResult)
    assert {task.id for task in result.tasks} == {first.id, second.id}
