import asyncio
import json
import os
import signal
import subprocess
import sys
from collections.abc import Callable, Iterator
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
    socket_path,
    stale,
)
from delegate.delegate import (
    Spawner,
    Upgrader,
    ask,
    cancel,
    close_thread,
    outstanding,
    start_supervisor,
    upgrade_supervisor,
    wait_one,
)
from delegate.model import Task
from delegate.store import Store, is_running, proc_ref
from delegate.types import ProcRef, Question, Refusal, RequestId, TaskId

OLD_BUILD = "0" * 12
STOP_S = 5.0
OldSupervisor = Callable[[World, str], subprocess.Popen]
OLD_SUPERVISOR = """import os, socket, sys
path = sys.argv[1]
try:
    os.unlink(path)
except OSError:
    pass
server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
server.bind(path)
server.listen(16)
while True:
    conn, _ = server.accept()
    with conn:
        conn.recv(1 << 20)
        conn.sendall(b'{"task": null}\\n')
"""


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


@pytest.fixture
def old_protocol_supervisor(world: World) -> Iterator[OldSupervisor]:
    """Replace the thread's supervisor with a server that answers like an older build."""
    servers: list[subprocess.Popen] = []

    def start(world: World, task_id: str) -> subprocess.Popen:
        task = world.task(task_id)
        old = task.supervisor
        assert old is not None
        os.kill(old.pid, signal.SIGTERM)
        world.until(lambda: not is_running(old))
        path = socket_path(world.store.root, task.thread_id, world.env)
        server = subprocess.Popen(
            [sys.executable, "-c", OLD_SUPERVISOR, str(path)], start_new_session=True
        )
        servers.append(server)
        world.until(lambda: path.exists())
        world.store.save(replace(task, supervisor=proc_ref(server.pid)))
        return server

    yield start

    for server in servers:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=STOP_S)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=STOP_S)


def test_stale_on_protocol_build_or_unknown() -> None:
    assert not stale(same_protocol=True, recorded="e3b0c44298fc", own="e3b0c44298fc")
    assert stale(same_protocol=True, recorded="e3b0c44298fc", own="af2b86b93e27")
    assert stale(same_protocol=True, recorded=None, own="af2b86b93e27")
    assert stale(same_protocol=False, recorded="af2b86b93e27", own="af2b86b93e27")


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
    sidecar.write_text("not json")
    assert world.store.build_of(settled.thread_id, supervisor) is None
    sidecar.write_text(
        json.dumps(
            {
                "pid": supervisor.pid,
                "start_key": supervisor.start_key,
                "build_id": OLD_BUILD,
                "schema_version": 99,
            }
        )
    )
    assert world.store.build_of(settled.thread_id, supervisor) is None
    sidecar.write_text(
        json.dumps(
            {"pid": supervisor.pid, "start_key": supervisor.start_key, "build_id": OLD_BUILD}
        )
    )
    assert world.store.build_of(settled.thread_id, supervisor) == OLD_BUILD


def test_records_carry_no_build_field_for_older_readers(world: World) -> None:
    owner = world.orchestrator()
    task_id = owner.delegate("@say done")
    settled = world.settled(task_id)
    task_folder = world.store.task_dir(settled.id)
    thread_folder = world.store.thread_dir(settled.thread_id)
    assert "build_id" not in (task_folder / "task.json").read_text()
    assert "build_id" not in (thread_folder / "thread.json").read_text()
    assert "build_id" not in (thread_folder / "procs.jsonl").read_text()
    assert "build_id" in (thread_folder / "build.json").read_text()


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
    settled = world.settled(task_id)
    assert settled.thread_phase == "closed"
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


def test_wait_polls_an_old_protocol_task_and_collects_after_settle(
    world: World, old_protocol_supervisor: OldSupervisor, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DG_RUNTIME_DIR", str(world.runtime))
    owner = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    task_id = owner.delegate("@say done")
    world.settled(task_id)
    server = old_protocol_supervisor(world, task_id)
    world.store.save(replace(world.task(task_id), status="running", result=None))

    async def scenario() -> Task:
        waited = asyncio.create_task(
            wait_one(world.store, TaskId(task_id), upgrade=world_upgrader(world))
        )
        await asyncio.sleep(0.3)
        assert not waited.done()
        world.store.save(
            replace(world.task(task_id), status="completed", result="done", delivery="pending")
        )
        return await waited

    result = asyncio.run(scenario())
    assert result.status == "completed"
    assert result.result == "done"
    world.until(lambda: server.poll() is not None)
    latest = world.store.latest(world.task(task_id).thread_id)
    assert latest.supervisor is not None
    assert world.store.build_of(latest.thread_id, latest.supervisor) == build_id()
    assert latest.supervisor.pid != server.pid


def test_wait_returns_a_waiting_task_from_the_record(
    world: World, old_protocol_supervisor: OldSupervisor, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DG_RUNTIME_DIR", str(world.runtime))
    owner = world.orchestrator()
    task_id = owner.delegate("@say done")
    world.settled(task_id)
    old_protocol_supervisor(world, task_id)
    question = Question(
        request_id=RequestId("r1"), turn_id="t1", text="pick one", choices=("yes", "no")
    )
    world.store.save(
        replace(world.task(task_id), status="waiting", pending=(question,), result=None)
    )

    async def scenario() -> Task:
        return await wait_one(world.store, TaskId(task_id))

    result = asyncio.run(scenario())
    assert result.status == "waiting"
    assert [item.text for item in result.pending] == ["pick one"]


@pytest.mark.parametrize("operation", [cancel, close_thread])
def test_busy_old_protocol_supervisor_is_left_running(
    operation: Callable,
    world: World,
    old_protocol_supervisor: OldSupervisor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DG_RUNTIME_DIR", str(world.runtime))
    owner = world.orchestrator()
    task_id = owner.delegate("@say done")
    world.settled(task_id)
    server = old_protocol_supervisor(world, task_id)
    world.store.save(replace(world.task(task_id), status="running", result=None))

    async def scenario() -> object:
        return await operation(world.store, task_id)

    result = asyncio.run(scenario())
    assert isinstance(result, Refusal) and result.kind == "control_version"
    assert server.poll() is None
    assert world.task(task_id).status == "running"


def test_answer_on_an_old_protocol_task_is_refused_with_the_new_wording(
    world: World, old_protocol_supervisor: OldSupervisor
) -> None:
    owner = world.orchestrator()
    task_id = owner.delegate("@ask pick one | yes | no")
    world.until(lambda: world.task(task_id).status == "waiting")
    old_protocol_supervisor(world, task_id)
    ran = owner.dg("answer", task_id, "--option", "yes")
    assert ran.code != 0
    assert ran.json["error"]["kind"] == "control_version"
    assert "different control protocol" in ran.json["error"]["message"]


def test_wait_collects_a_settled_task_from_an_unresumable_old_protocol_thread(
    world: World, old_protocol_supervisor: OldSupervisor, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DG_RUNTIME_DIR", str(world.runtime))
    owner = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    task_id = owner.delegate("@say done")
    settled = world.settled(task_id)
    server = old_protocol_supervisor(world, task_id)
    thread = world.store.thread(settled.thread_id)
    world.store.save(replace(thread, native_id=None))

    first = owner.dg("wait", task_id)

    assert first.code == 0, first
    assert first.json["tasks"][0]["result"] == "done"
    world.until(lambda: server.poll() is not None)
    assert world.task(task_id).delivery == "read"

    second = owner.dg("wait", task_id)
    assert second.code == 0, second
    assert second.json["tasks"][0]["result"] is None

    drained = owner.dg("wait")
    assert drained.code == 0, drained
    assert drained.json["tasks"] == []


def test_wait_consumes_a_settled_result_behind_a_running_followup_once(
    world: World, old_protocol_supervisor: OldSupervisor, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DG_RUNTIME_DIR", str(world.runtime))
    owner = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    task_id = owner.delegate("@say done")
    settled = world.settled(task_id)
    assert settled.result == "done"
    assert settled.delivery == "pending"

    sent = owner.dg("send", task_id, input="@gate")
    assert sent.code == 0, sent
    follow = sent.json["task_id"]
    world.started(follow)
    server = old_protocol_supervisor(world, follow)
    thread = world.store.thread(settled.thread_id)
    world.store.save(replace(thread, native_id=None))

    first = owner.dg("wait", task_id)

    assert first.code == 0, first
    assert first.json["tasks"][0]["result"] == "done"
    assert world.task(task_id).delivery == "read"

    second = owner.dg("wait", task_id)

    assert second.code == 0, second
    assert second.json["tasks"][0]["result"] is None
    assert world.task(follow).status == "running"
    assert server.poll() is None
    thread_owner = world.store.thread(settled.thread_id).owner
    assert task_id not in outstanding(world.store, thread_owner)
    assert follow in outstanding(world.store, thread_owner)


def test_racing_waits_consume_a_settled_result_once(
    world: World, old_protocol_supervisor: OldSupervisor, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_upgrade_process import finished

    monkeypatch.setenv("DG_RUNTIME_DIR", str(world.runtime))
    owner = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    task_id = owner.delegate("@say done")
    settled = world.settled(task_id)
    sent = owner.dg("send", task_id, input="@gate")
    follow = sent.json["task_id"]
    world.started(follow)
    old_protocol_supervisor(world, follow)
    world.store.save(replace(world.store.thread(settled.thread_id), native_id=None))

    answers = [
        finished(owner, pid)
        for pid in (owner.background("wait", task_id), owner.background("wait", task_id))
    ]

    results = [answer.json["tasks"][0]["result"] for answer in answers]
    assert sorted(result is None for result in results) == [False, True]
    assert world.task(task_id).delivery == "read"
    assert world.task(follow).status == "running"


def test_a_replacement_supervisor_never_redelivers_a_consumed_result(
    world: World, old_protocol_supervisor: OldSupervisor, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DG_RUNTIME_DIR", str(world.runtime))
    owner = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    task_id = owner.delegate("@say done")
    world.settled(task_id)
    sent = owner.dg("send", task_id, input="@gate")
    follow = sent.json["task_id"]
    world.started(follow)
    server = old_protocol_supervisor(world, follow)

    first = owner.dg("wait", task_id)
    assert first.code == 0, first
    assert first.json["tasks"][0]["result"] == "done"
    second = owner.dg("wait", task_id)
    assert second.code == 0, second
    assert second.json["tasks"][0]["result"] is None

    cancelled = owner.dg("cancel", follow)

    assert cancelled.json["error"]["kind"] == "control_version"
    server.terminate()
    server.wait(timeout=STOP_S)
    assert world.task(task_id).delivery == "read"

    third = owner.dg("wait", task_id)

    assert third.code == 0, third
    assert third.json["tasks"][0]["result"] is None
    assert world.task(task_id).delivery == "read"
    drained = owner.dg("wait")
    assert [task["id"] for task in drained.json["tasks"]] == [follow]
    assert owner.dg("wait").json["tasks"] == []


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
    assert ran.json["tasks"][0]["result"] == "done"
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


def test_wait_collects_a_settled_task_on_an_ended_thread(
    world: World, old_protocol_supervisor: OldSupervisor, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DG_RUNTIME_DIR", str(world.runtime))
    owner = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    task_id = owner.delegate("@say done")
    world.settled(task_id)
    old_protocol_supervisor(world, task_id)
    world.store.save(replace(world.task(task_id), thread_phase="ended"))

    async def scenario() -> Task:
        waited = await asyncio.wait_for(wait_one(world.store, TaskId(task_id)), 10.0)
        assert isinstance(waited, Task)
        return waited

    result = asyncio.run(scenario())
    assert result.status == "completed"
    assert result.result == "done"


def test_wait_replaces_a_supervisor_that_answers_another_protocol(
    world: World, old_protocol_supervisor: OldSupervisor, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DG_RUNTIME_DIR", str(world.runtime))
    owner = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    task_id = owner.delegate("@say done")
    world.settled(task_id)
    server = old_protocol_supervisor(world, task_id)
    task = world.task(task_id)
    assert task.supervisor is not None
    world.store.record_build(task.thread_id, task.supervisor, build_id())

    async def scenario() -> Task:
        return await asyncio.wait_for(
            wait_one(world.store, TaskId(task_id), upgrade=world_upgrader(world)), 10.0
        )

    result = asyncio.run(scenario())
    assert result.status == "completed"
    assert result.result == "done"
    world.until(lambda: server.poll() is not None)
    latest = world.store.latest(world.task(task_id).thread_id)
    assert latest.supervisor is not None
    assert world.store.build_of(latest.thread_id, latest.supervisor) == build_id()
    assert latest.supervisor.pid != server.pid


def same_build_refuser(
    world: World, task_id: str, old_protocol_supervisor: OldSupervisor
) -> tuple[subprocess.Popen, ProcRef]:
    """A stale supervisor whose sidecar claims the current build, so only contact exposes it."""
    server = old_protocol_supervisor(world, task_id)
    refuser = world.task(task_id).supervisor
    assert refuser is not None
    world.store.record_build(world.task(task_id).thread_id, refuser, build_id())
    return server, refuser


def lagging_upgrader(world: World, task_id: str, refuser: ProcRef) -> Upgrader:
    """An upgrader that first replays a racing winner's replacement, then resolves the spawner."""
    thread_id = world.task(task_id).thread_id
    spawn = partial(start_supervisor, environ=world.env)

    def resolve() -> Spawner | None:
        upgrade_supervisor(world.store, thread_id, spawn, build_id(), observed=refuser)
        return spawn

    return resolve


def test_a_losing_upgrade_racer_retries_the_winners_replacement(
    world: World, old_protocol_supervisor: OldSupervisor, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DG_RUNTIME_DIR", str(world.runtime))
    owner = world.orchestrator()
    task_id = owner.delegate("@say done")
    world.settled(task_id)
    server, refuser = same_build_refuser(world, task_id, old_protocol_supervisor)

    async def scenario() -> Response | Refusal:
        return await ask(
            world.store,
            world.task(task_id),
            SendRequest(task_id=TaskId(task_id), text="@say again", delivery="queue"),
            upgrade=lagging_upgrader(world, task_id, refuser),
        )

    reply = asyncio.run(scenario())
    assert isinstance(reply, Response) and reply.sent is not None, reply
    followup = world.task(reply.sent.task_id)
    assert followup.supervisor is not None
    assert followup.supervisor.pid != refuser.pid
    world.settled(reply.sent.task_id)
    world.until(lambda: server.poll() is not None)


def test_a_losing_wait_racer_collects_through_the_winners_replacement(
    world: World, old_protocol_supervisor: OldSupervisor, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DG_RUNTIME_DIR", str(world.runtime))
    owner = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    task_id = owner.delegate("@say done")
    world.settled(task_id)
    server, refuser = same_build_refuser(world, task_id, old_protocol_supervisor)

    async def scenario() -> Task:
        return await asyncio.wait_for(
            wait_one(
                world.store, TaskId(task_id), upgrade=lagging_upgrader(world, task_id, refuser)
            ),
            10.0,
        )

    result = asyncio.run(scenario())
    assert result.status == "completed"
    assert result.result == "done"
    assert result.delivery == "read"
    world.until(lambda: server.poll() is not None)


def test_an_observed_mismatch_never_retires_a_fresh_replacement(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DG_RUNTIME_DIR", str(world.runtime))
    owner = world.orchestrator()
    task_id = owner.delegate("@say done")
    settled = world.settled(task_id)
    old = stale_supervisor(world, task_id)
    spawn = partial(start_supervisor, environ=world.env)
    assert asyncio.run(
        asyncio.to_thread(upgrade_supervisor, world.store, settled.thread_id, spawn, build_id())
    )
    fresh = world.store.latest(settled.thread_id).supervisor
    assert fresh is not None and fresh.pid != old.pid
    assert (
        asyncio.run(
            asyncio.to_thread(
                upgrade_supervisor, world.store, settled.thread_id, spawn, build_id(), observed=old
            )
        )
        is False
    )
    assert is_running(fresh)
