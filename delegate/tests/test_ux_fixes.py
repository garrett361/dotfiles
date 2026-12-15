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


def test_two_waits_claim_a_pending_result_only_once(world: World) -> None:
    from dataclasses import replace

    from delegate.delegate import wait_one

    owner = world.orchestrator()
    task_id = owner.delegate("@say unique")
    world.settled(task_id)
    owner.kill()
    assert world.all_gone()
    store = world.store
    store.save(replace(world.task(task_id), delivery="pending"))

    async def scenario() -> list:
        return await asyncio.gather(wait_one(store, task_id), wait_one(store, task_id))

    results = asyncio.run(scenario())
    assert sum(task.result == "unique" for task in results) == 1


def test_close_with_a_queue_cannot_resume(world: World) -> None:
    owner = world.orchestrator()
    first = owner.delegate("@gate")
    world.started(first)
    queued = owner.dg("send", first, "--mode", "queue", input="@say second").json["task_id"]
    assert owner.dg("close", first).code == 0
    result = owner.dg("send", queued, input="@say reopened")
    assert result.json["error"]["kind"] == "thread_ended"


def test_queued_prompt_survives_supervisor_restart(world: World) -> None:
    import os
    import signal

    owner = world.orchestrator()
    first = owner.delegate("@gate")
    world.started(first)
    queued = owner.dg("send", first, "--mode", "queue", input="@say queued").json["task_id"]
    task = world.task(queued)
    assert world.store.prompt(task.id).endswith("@say queued")
    assert task.supervisor is not None
    os.kill(task.supervisor.pid, signal.SIGKILL)
    world.until(lambda: not importlib.import_module("delegate.store").is_running(task.supervisor))
    sent = owner.dg("send", first, "--mode", "queue", input="@say later")
    assert sent.code == 0, sent
    assert world.settled(queued).result == "queued"


@pytest.mark.parametrize("directive", ["@ask ready?", "@approve deploy"])
def test_implicit_wait_reports_requests_once(world: World, directive: str) -> None:
    owner = world.orchestrator()
    task_id = owner.delegate(directive)
    world.until(lambda: world.task(task_id).status == "waiting")
    assert owner.dg("wait", "--timeout", "0.2").code == 3
    repeated = owner.dg("wait", "--all", "--timeout", "0.2")
    assert repeated.code == 4, repeated


def test_wait_timeout_detaches_from_machine(world: World) -> None:
    owner = world.orchestrator()
    task_id = owner.delegate("@gate")
    assert owner.dg("wait", task_id, "--timeout", "0.2").code == 4
    world.until(lambda: world.logged(task_id, "input=WaitGone"), timeout_s=1)


def test_disconnected_peer_is_unreachable(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    import errno

    from delegate import control

    def disconnected(sock: object) -> tuple[int | None, int | None]:
        raise OSError(errno.ENOTCONN, "disconnected")

    async def scenario() -> None:
        from pathlib import Path

        path = Path(world.env["DG_RUNTIME_DIR"]) / "peer.sock"
        server = await asyncio.start_unix_server(lambda reader, writer: writer.close(), path)
        async with server:
            monkeypatch.setattr(control, "peer", disconnected)
            with pytest.raises(control.Unreachable):
                await control.call(path, control.CloseRequest())

    asyncio.run(scenario())
