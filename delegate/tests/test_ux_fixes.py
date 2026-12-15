import asyncio
import importlib

import pytest
from conftest import World


def test_queued_wait_attaches_once(world: World) -> None:
    owner = world.orchestrator()
    first = owner.delegate("@gate\n@say first")
    world.started(first)
    queued = owner.dg("send", first, "--mode", "queue", input="@say second").json["task_id"]
    waiting = owner.background("wait", queued, "--timeout", "0.6")
    world.until(lambda: any(row.get("background") == waiting for row in owner.inbox()))
    assert world.thread_file(first, "supervisor.log").count("input=WaitCmd") <= 1
    world.gate(first)
    assert world.settled(queued).result == "second"


def test_wait_surfaces_socket_refusal(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    from delegate.control import Response
    from delegate.types import Refusal

    operations = importlib.import_module("delegate.delegate")
    owner = world.orchestrator()
    task_id = owner.delegate("@gate")
    refusal = Refusal(kind="task_settled", fields={"task_id": task_id})

    async def refused(*args: object, **kwargs: object) -> Response:
        return Response(refusal=refusal)

    monkeypatch.setattr(operations, "ask", refused)

    async def scenario() -> object:
        return await asyncio.wait_for(operations.wait_one(world.store, task_id), 0.3)

    assert asyncio.run(scenario()) == refusal


def test_cancel_queued_leaves_predecessor_running(world: World) -> None:
    owner = world.orchestrator()
    first = owner.delegate("@gate\n@say first")
    world.started(first)
    queued = owner.dg("send", first, "--mode", "queue", input="@say second").json["task_id"]
    assert owner.dg("cancel", queued).code == 0
    assert world.task(queued).status == "cancelled"
    assert world.task(first).status == "running"
    world.gate(first)
    assert world.settled(first).result == "first"


def test_outstanding_is_only_the_callers_direct_tasks(world: World) -> None:
    from dataclasses import replace

    from delegate.delegate import outstanding

    root = world.orchestrator()
    worker = world.orchestrator()
    first = root.delegate("@gate")
    sibling = root.delegate("@gate")
    child = worker.delegate("@gate")
    store = world.store
    child_thread = store.thread(world.task(child).thread_id)
    worker_owner = replace(child_thread.owner, parent_thread=world.task(first).thread_id)
    store.save(replace(child_thread, owner=worker_owner))
    root_owner = store.thread(world.task(first).thread_id).owner
    assert set(outstanding(store, worker_owner)) == {child}
    assert set(outstanding(store, root_owner)) == {first, sibling}
