import asyncio

import pytest
from conftest import World

from delegate import tasks
from delegate.control import Response, serve, socket_path
from delegate.store import is_running
from delegate.types import Refusal


@pytest.mark.slow
@pytest.mark.parametrize("stop", ["idle", "idle_then_close", "stale"])
def test_send_resumes_a_stopped_session(world: World, stop: str) -> None:
    from test_upgrade import stale_supervisor

    if stop != "stale":
        world.configure("idle_close_s = 0")
    owner = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    first = owner.delegate("@say one")
    settled = world.settled(first)
    if stop == "stale":
        assert is_running(stale_supervisor(world, first))
    else:
        assert world.all_gone(timeout_s=3)
    if stop != "idle":
        assert owner.dg("close", first.rpartition(".")[0]).code == 0
        assert world.all_gone() and world.task(first) == settled
        assert world.thread_file(first, "supervisor.log").count(" ready pid=") == 1
    sent = owner.dg("queue", first.rpartition(".")[0], input="again").json
    assert sent["outcome"] == "started"
    assert world.settled(sent["task_id"]).result == "turns=2"
    if stop == "stale":
        assert owner.dg("close", first.rpartition(".")[0]).json == {
            "worker_id": settled.thread_id,
            "outcome": "closed",
        }
        assert world.all_gone()
        assert world.thread_file(first, "supervisor.log").count(" ready pid=") == 2


@pytest.mark.slow
def test_a_send_racing_an_idle_close_resumes_the_session(world: World) -> None:
    world.configure("idle_close_s = 0")
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@say one")
    thread_id = world.settled(task_id).thread_id
    assert world.all_gone()
    done = asyncio.Event()

    async def ending(request: object, peer: object) -> Response:
        done.set()
        return Response(refusal=Refusal(kind="thread_ended", fields={"thread_id": thread_id}))

    async def scenario() -> str:
        path = socket_path(world.store.root, thread_id, world.env)
        async with asyncio.TaskGroup() as group, serve(path, ending):
            sent = group.create_task(
                asyncio.to_thread(
                    orchestrator.dg, "queue", task_id.rpartition(".")[0], input="again"
                )
            )
            await asyncio.wait_for(done.wait(), 10)
        assert sent.result().json["outcome"] == "started"
        return sent.result().json["task_id"]

    assert world.settled(asyncio.run(scenario())).result == "turns=2"


@pytest.mark.slow
def test_queued_sends_keep_separate_results(world: World) -> None:
    orchestrator = world.orchestrator()
    first = orchestrator.delegate("@gate\n@say first")
    world.started(first)
    queued = orchestrator.dg("queue", first.rpartition(".")[0], input="@say second")
    second = queued.json["task_id"]
    assert second != first
    assert world.task(second).status == "starting"
    world.gate(first)
    assert world.settled(first).result == "first"
    assert world.settled(second).result == "second"


@pytest.mark.slow
def test_send_after_close_acknowledgement_survives(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DG_RUNTIME_DIR", str(world.runtime))
    owner = world.orchestrator()
    first = owner.delegate("@gate")
    world.started(first)
    call = tasks.call

    async def close(*args: object) -> object:
        nonlocal second
        reply = await call(*args)
        second = owner.dg("queue", first.rpartition(".")[0], input="@gate").json["task_id"]
        world.until(lambda: world.task(second).status == "running")
        return reply

    second = ""
    monkeypatch.setattr(tasks, "call", close)
    assert asyncio.run(tasks.close_thread(world.store, first)).status == "cancelled"
    assert is_running(world.task(second).supervisor)
    assert is_running(world.store.procs(world.task(second).thread_id)[-1])
