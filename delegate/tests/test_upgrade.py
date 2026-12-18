import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest
from conftest import World

from delegate.control import (
    Response,
    SendRequest,
    build_id,
)
from delegate.delegate import start_supervisor
from delegate.model import Task
from delegate.store import Store, is_running
from delegate.tasks import Upgrader, ask
from delegate.types import ProcRef, Refusal, TaskId
from delegate.waiting import wait_one

OLD_BUILD = "0" * 12


def world_upgrader(world: World) -> Upgrader:
    """The lazy upgrader tests use: the world's spawner, resolved once a thread turns stale."""
    spawn = partial(start_supervisor, environ=world.env)
    return lambda: spawn


def stale_supervisor(world: World, task_id: str) -> ProcRef:
    """Mark the task's live supervisor as coming from another build, in its sidecar."""
    task = world.task(task_id)
    old = task.supervisor
    assert old is not None
    world.store.record_build(task.thread_id, old, OLD_BUILD)
    return old


def test_the_sidecar_names_the_only_supervisor_whose_build_it_records(world: World) -> None:
    owner = world.orchestrator()
    task_id = owner.delegate("@say done")
    settled = world.settled(task_id)
    supervisor = settled.supervisor
    assert supervisor is not None
    assert world.store.build_of(settled.thread_id, supervisor) == build_id()
    assert (
        world.store.build_of(settled.thread_id, replace(supervisor, pid=supervisor.pid + 1)) is None
    )
    assert world.store.build_of(settled.thread_id, replace(supervisor, start_key="other")) is None
    sidecar = world.store.thread_dir(settled.thread_id) / "build.json"
    sidecar.unlink()
    assert world.store.build_of(settled.thread_id, supervisor) is None
    sent = owner.dg("queue", task_id.rpartition(".")[0], input="again")
    followup = world.settled(sent.json["task_id"])
    assert (followup.supervisor, followup.result) == (supervisor, "turns=2")
    sidecar.write_text("not json")
    assert world.store.build_of(settled.thread_id, supervisor) is None
    sidecar.write_text(
        json.dumps(
            {"pid": supervisor.pid, "start_key": supervisor.start_key, "build_id": OLD_BUILD}
        )
    )
    assert world.store.build_of(settled.thread_id, supervisor) == OLD_BUILD


def test_build_id_tracks_source_and_template_files(tmp_path: Path) -> None:
    package = tmp_path / "delegate"
    (package / "prompts").mkdir(parents=True)
    (package / "control.py").write_text("CONTROL_VERSION = 2\n")
    (package / "prompts" / "result.md").write_text("done\n")
    first = build_id(package)
    assert build_id(package) == first
    (package / "prompts" / "result.md").write_text("settled\n")
    templates = build_id(package)
    assert templates != first
    (package / "control.py").write_text("CONTROL_VERSION = 3\n")
    assert build_id(package) != templates


def test_build_id_ignores_bytecode_and_stray_files(tmp_path: Path) -> None:
    package = tmp_path / "delegate"
    package.mkdir()
    (package / "types.py").write_text("PROC = 1\n")
    first = build_id(package)
    (package / "__pycache__").mkdir()
    (package / "__pycache__" / "types.cpython-311.pyc").write_text("bytecode")
    (package / ".DS_Store").write_text("finder junk")
    assert build_id(package) == first


def test_a_new_supervisor_records_its_build_id(world: World) -> None:
    owner = world.orchestrator()
    task_id = owner.delegate("@say done")
    settled = world.settled(task_id)
    supervisor = settled.supervisor
    assert supervisor is not None
    assert world.store.build_of(settled.thread_id, supervisor) == build_id()


def test_an_idle_thread_moves_to_the_installed_build(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DG_RUNTIME_DIR", str(world.runtime))
    owner = world.orchestrator()
    task_id = owner.delegate("@say done")
    world.settled(task_id)
    old = stale_supervisor(world, task_id)

    async def scenario() -> Response:
        return await ask(
            world.store,
            world.task(task_id),
            SendRequest(task_id=TaskId(task_id), text="@say again", delivery="queue"),
            upgrade=world_upgrader(world),
        )

    reply = asyncio.run(scenario())
    assert isinstance(reply, Response) and reply.sent is not None
    followup = world.task(reply.sent.task_id)
    assert followup.supervisor is not None
    assert followup.supervisor.pid != old.pid
    assert world.store.build_of(followup.thread_id, followup.supervisor) == build_id()
    assert not is_running(old)
    world.settled(reply.sent.task_id)


def test_two_callers_upgrading_one_thread_start_one_supervisor(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DG_RUNTIME_DIR", str(world.runtime))
    owner = world.orchestrator()
    task_id = owner.delegate("@say done")
    world.settled(task_id)
    stale_supervisor(world, task_id)
    before = world.thread_file(task_id, "supervisor.log").count(" ready pid=")

    def send() -> Response:
        spawn = partial(start_supervisor, environ=world.env)

        async def one() -> Response:
            reply = await ask(
                Store(world.store.root),
                world.task(task_id),
                SendRequest(task_id=TaskId(task_id), text="@say again", delivery="queue"),
                resume=spawn,
                upgrade=lambda: spawn,
            )
            assert isinstance(reply, Response) and reply.sent is not None
            return reply

        return asyncio.run(one())

    with ThreadPoolExecutor(max_workers=2) as pool:
        replies = list(pool.map(lambda _: send(), range(2)))
    after = world.thread_file(task_id, "supervisor.log").count(" ready pid=")
    assert after - before == 1
    replacements = {world.task(reply.sent.task_id).supervisor for reply in replies}
    assert len(replacements) == 1
    found = next(iter(replacements))
    assert world.store.build_of(world.task(task_id).thread_id, found) == build_id()
    for reply in replies:
        world.settled(reply.sent.task_id)


def test_wait_uses_an_old_supervisor_that_speaks_the_same_protocol(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DG_RUNTIME_DIR", str(world.runtime))
    owner = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    task_id = owner.delegate("@say done")
    settled = world.settled(task_id)
    old = stale_supervisor(world, task_id)
    thread = world.store.thread(settled.thread_id)
    world.store.save(replace(thread, native_id=None))

    ran = owner.dg("wait", task_id)

    assert ran.code == 0, ran
    assert Path(ran.json["path"]).read_text() == "done"
    assert is_running(old)
    assert world.task(task_id).delivery == "read"


def test_an_idle_thread_that_cannot_resume_is_refused(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DG_RUNTIME_DIR", str(world.runtime))
    owner = world.orchestrator()
    task_id = owner.delegate("@say done")
    settled = world.settled(task_id)
    stale_supervisor(world, task_id)
    thread = world.store.thread(settled.thread_id)
    world.store.save(replace(thread, native_id=None))

    async def scenario() -> tuple[object, object]:
        sent = await ask(
            world.store,
            settled,
            SendRequest(task_id=TaskId(task_id), text="again", delivery="queue"),
        )
        waited = await wait_one(world.store, TaskId(task_id))
        return sent, waited

    sent, waited = asyncio.run(scenario())
    assert isinstance(sent, Refusal) and sent.kind == "unresumable"
    assert isinstance(waited, Task) and waited.result == "done"


def test_a_running_task_keeps_its_stale_supervisor(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DG_RUNTIME_DIR", str(world.runtime))
    owner = world.orchestrator()
    task_id = owner.delegate("@gate")
    world.started(task_id)
    task = world.task(task_id)
    old = stale_supervisor(world, task_id)

    async def scenario() -> Response:
        return await ask(
            world.store,
            task,
            SendRequest(task_id=TaskId(task_id), text="@say done", delivery="queue"),
            upgrade=world_upgrader(world),
        )

    reply = asyncio.run(scenario())
    assert isinstance(reply, Response) and reply.sent is not None
    queued = world.task(reply.sent.task_id)
    assert queued.supervisor is not None
    assert queued.supervisor.pid == old.pid
    assert is_running(old)
    world.gate(task_id)
    world.settled(reply.sent.task_id)


def test_a_running_task_on_a_thread_that_cannot_resume_keeps_working(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DG_RUNTIME_DIR", str(world.runtime))
    owner = world.orchestrator()
    task_id = owner.delegate("@gate")
    world.started(task_id)
    task = world.task(task_id)
    stale_supervisor(world, task_id)
    thread = world.store.thread(task.thread_id)
    world.store.save(replace(thread, native_id=None))

    async def scenario() -> Response:
        return await ask(
            world.store,
            task,
            SendRequest(task_id=TaskId(task_id), text="@say done", delivery="queue"),
            upgrade=lambda: None,
        )

    reply = asyncio.run(scenario())
    assert isinstance(reply, Response) and reply.sent is not None
    world.gate(task_id)
    world.settled(reply.sent.task_id)


@pytest.mark.parametrize(
    "action", ["upgrade", "loss", "startup", "close", "recovered", "unpublished"]
)
def test_owner_change_before_lock_acquisition(
    world: World, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    from support import in_process

    from delegate import tasks
    from delegate.store import proc_ref
    from delegate.supervisor import Supervisor, shell_up

    store, deps, task = in_process(world, "one", lambda: 1.0)
    thread = store.thread(task.thread_id)
    old = replace(proc_ref(), pid=2147483646)
    new = replace(
        thread, owner=replace(thread.owner, proc=old), limits=replace(thread.limits, idle_close_s=0)
    )
    task = replace(task, supervisor=old, status="completed" if action == "upgrade" else "starting")
    store.save(task)
    lock = store.lock

    def transfer(owner: object) -> object:
        if owner == thread.owner:
            store.save(new)
            if action == "recovered":
                store.save(replace(task, supervisor=proc_ref()))
                store.record_build(thread.id, proc_ref(), build_id())
            elif action != "unpublished":
                store.record_build(thread.id, old, OLD_BUILD)
        return lock(owner)

    def stop(procs: object) -> list[ProcRef]:
        assert action not in ("recovered", "unpublished")
        store.require_lock(new.owner)
        return []

    monkeypatch.setattr(store, "lock", transfer)
    monkeypatch.setattr(tasks, "stop", stop)
    if action == "upgrade":
        spawned = []

        def spawn(thread_id: str) -> bool:
            assert not store.held
            spawned.append(thread_id)
            return True

        tasks.upgrade_supervisor(store, thread.id, spawn, build_id())
        with store.lock(new.owner):
            tasks.upgrade_supervisor(store, thread.id, spawn, build_id())
        assert spawned == [thread.id]
    elif action == "recovered":
        assert tasks.settle_lost(store, task) == replace(task, supervisor=proc_ref())
    elif action in ("loss", "unpublished"):
        assert tasks.settle_lost(store, task).failure == "supervisor_lost"
    elif action == "close":
        assert asyncio.run(tasks.close_thread(store, task.id)).failure == "supervisor_lost"
        with store.lock(new.owner):
            assert asyncio.run(tasks.close_thread(store, task.id)) == store.task(task.id)
    else:

        async def run(shell: Supervisor, state: object) -> object:
            assert shell.thread == new
            return state

        monkeypatch.setattr(Supervisor, "run", run)

        asyncio.run(shell_up(thread.id, deps, lambda: None))
