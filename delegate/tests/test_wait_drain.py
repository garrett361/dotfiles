import asyncio
from dataclasses import replace

import pytest
from conftest import World
from support import in_process

from delegate.model import Task
from delegate.waiting import WaitResult, wait


def test_wait_drains_results_despite_different_socket_latencies(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, _, first = in_process(world, "done", lambda: 1.0)
    first = replace(first, status="completed", delivery="pending")
    second = replace(first, id=store.new_task_id(first.thread_id, 2))
    store.save(first)
    store.save(second)

    async def ready(
        store: object,
        task_id: str,
        caller: str | None = None,
        *,
        upgrade: object = None,
        fields: tuple[str, ...] = (),
    ) -> Task:
        if task_id == second.id:
            await asyncio.sleep(0.02)
        return first if task_id == first.id else second

    monkeypatch.setattr("delegate.waiting.wait_one", ready)
    result = asyncio.run(wait(store, (first.id, second.id), any_=True, timeout_s=1, caller="owner"))
    assert isinstance(result, WaitResult)
    assert {task.id for task in result.tasks} == {first.id, second.id}


def test_wait_drains_terminal_task_already_marked_read_by_supervisor(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, _, first = in_process(world, "done", lambda: 1.0)
    first = replace(first, status="completed", delivery="pending", result="first")
    second = replace(first, id=store.new_task_id(first.thread_id, 2), result="second")
    store.save(first)
    store.save(second)

    async def ready(
        store_arg: object,
        task_id: str,
        caller: str | None = None,
        *,
        upgrade: object = None,
        fields: tuple[str, ...] = (),
    ) -> Task:
        if task_id == second.id:
            claimed = replace(second, delivery="read")
            store.save(claimed)
            await asyncio.sleep(0.02)
            return claimed
        claimed = replace(first, delivery="read")
        store.save(claimed)
        return claimed

    monkeypatch.setattr("delegate.waiting.wait_one", ready)
    result = asyncio.run(wait(store, (first.id, second.id), any_=True, timeout_s=1, caller="owner"))
    assert isinstance(result, WaitResult)
    assert {task.id: task.result for task in result.tasks} == {
        first.id: "first",
        second.id: "second",
    }


@pytest.mark.slow
def test_explicit_ids_default_to_draining_ready_events(world: World) -> None:
    owner = world.orchestrator()
    ready = owner.delegate("@say ready")
    world.settled(ready)
    running = owner.delegate("@gate")
    result = owner.dg("wait", ready, running, "--timeout", "0.2")
    assert [task["task_id"] for task in result.records] == [ready]


def test_wait_drains_ready_results_even_when_a_refusal_arrives(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.types import Question, Refusal, RequestId

    store, _, first = in_process(world, "done", lambda: 1.0)
    refused = replace(first, status="completed", delivery="pending")
    ready = replace(
        first,
        id=store.new_task_id(first.thread_id, 2),
        status="waiting",
        pending=(Question(turn_id="t", request_id=RequestId("q"), text="choose", choices=()),),
    )
    store.save(refused)
    store.save(ready)
    drained: list[str] = []

    async def outcome(
        store: object,
        task_id: str,
        caller: str | None = None,
        *,
        upgrade: object = None,
        fields: tuple[str, ...] = (),
    ) -> Task | Refusal:
        if task_id == refused.id:
            return Refusal(kind="bad_arguments", fields={"detail": "refused"})
        await asyncio.sleep(0.02)
        drained.append(task_id)
        return ready

    monkeypatch.setattr("delegate.waiting.wait_one", outcome)
    result = asyncio.run(
        wait(store, (refused.id, ready.id), any_=True, timeout_s=1, caller="owner")
    )
    assert isinstance(result, WaitResult)
    assert result.tasks == (ready,)
    assert [error.kind for error in result.refusals] == ["bad_arguments"]
    assert drained == [ready.id]


def test_drain_does_not_wait_again_for_a_seen_question(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.types import Question, RequestId

    store, _, first = in_process(world, "done", lambda: 1.0)
    first = replace(first, status="completed", delivery="pending")
    second = replace(
        first,
        id=store.new_task_id(first.thread_id, 2),
        status="waiting",
        pending=(Question(turn_id="t", request_id=RequestId("q"), text="choose", choices=()),),
        seen_requests=(("owner", "t:q"),),
    )
    store.save(first)
    store.save(second)

    async def ready(
        store: object,
        task_id: str,
        caller: str | None = None,
        *,
        upgrade: object = None,
        fields: tuple[str, ...] = (),
    ) -> Task:
        if task_id == second.id:
            await asyncio.Event().wait()
        return first

    monkeypatch.setattr("delegate.waiting.wait_one", ready)

    async def scenario() -> None:
        result = await asyncio.wait_for(
            wait(store, (first.id, second.id), any_=True, timeout_s=None, caller="owner"), 10
        )
        assert isinstance(result, WaitResult)
        assert [task.id for task in result.tasks] == [first.id]

    asyncio.run(scenario())
