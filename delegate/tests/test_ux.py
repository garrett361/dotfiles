import asyncio
import importlib
import json
from pathlib import Path

import pytest
from conftest import World
from support import idle_out, in_process, until


@pytest.mark.parametrize(
    ("selection", "indices"),
    [
        ("-1:", [3]),
        ("-3:", [1, 2, 3]),
        (":", [0, 1, 2, 3]),
        ("0", [0]),
        ("::-2", [3, 1]),
        ("4", []),
    ],
)
@pytest.mark.slow
def test_status_message_slice(world: World, selection: str, indices: list[int]) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@say first\n@say second\n@say third")
    world.settled(task_id)
    world.until(lambda: world.task(task_id).delivery == "pushed")
    result = orchestrator.dg("messages", task_id, selection)
    assert result.code == 0, result
    texts = ["first", "second", "third", "third"]
    assert result.stdout == "".join(
        json.dumps({"index": i, "text": texts[i]}, separators=(",", ":")) + "\n" for i in indices
    )
    text = orchestrator.dg("messages", task_id, selection, json_output=False)
    assert text.stdout == "".join(f"{i}\t{texts[i]}\n" for i in indices)
    assert world.task(task_id).delivery == "pushed"


@pytest.mark.slow
def test_followup_messages_start_at_zero(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@say first")
    world.settled(task_id)
    follow = orchestrator.dg("queue", task_id.rpartition(".")[0], input="@say fourth").json[
        "task_id"
    ]
    world.settled(follow)
    assert orchestrator.dg("messages", follow, "0").json == {"index": 0, "text": "fourth"}


def test_status_rejects_invalid_slice(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@say done")
    result = orchestrator.dg("messages", task_id, "::0")
    assert result.error["kind"] == "bad_arguments"


@pytest.mark.slow
def test_wait_without_ids_returns_next_owned_event(world: World) -> None:
    orchestrator = world.orchestrator()
    other = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    assert world.settled(other.delegate("@say unrelated")).delivery == "pending"
    first = orchestrator.delegate("@gate")
    second = orchestrator.delegate("@ask ready?")
    result = orchestrator.dg("wait", "--timeout", "3")
    assert result.code == 3, result
    assert [(row["task_id"], row["status"]) for row in result.records] == [(second, "waiting")]
    assert world.task(first).status == "running"


@pytest.mark.slow
def test_wait_all_returns_early_on_approval(world: World) -> None:
    orchestrator = world.orchestrator()
    first = orchestrator.delegate("@gate")
    second = orchestrator.delegate("@gate\n@approve deploy")
    waiting = orchestrator.background("wait", first, second, "--all", "--timeout", "10")
    world.until(lambda: world.logged(second, "input=WaitCmd"))
    world.gate(second)
    world.until(
        lambda: any(entry.get("background") == waiting for entry in orchestrator.inbox()),
        timeout_s=3,
    )
    (reply,) = (row for row in orchestrator.inbox() if row.get("background") == waiting)
    assert reply["code"] == 3
    assert [
        (row["task_id"], row["kind"]) for row in map(json.loads, reply["stdout"].splitlines())
    ] == [(first, "state"), (second, "approval")]
    assert world.task(first).status == "running"


@pytest.mark.slow
def test_status_shows_recent_activity_while_running(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@say inspecting files\n@gate")
    world.until(lambda: "inspecting files" in world.thread_file(task_id, "events.jsonl"))
    result = orchestrator.dg("status", task_id)
    assert result.payload["activity"]["text"] == "inspecting files"
    assert result.payload["activity"]["at"] >= world.task(task_id).created
    text = orchestrator.dg("status", task_id, json_output=False)
    assert text.stdout.startswith(f"state\t{task_id}\t")

    from delegate.types import ToolCall

    task = world.task(task_id)
    world.store.append_event(
        task.thread_id, ToolCall(turn_id="test", name="read", summary="source.py"), task.id
    )
    assert orchestrator.dg("status", task_id).payload["activity"]["text"] == "read: source.py"


@pytest.mark.slow
@pytest.mark.parametrize("close", [False, True])
def test_send_adopts_only_after_owner_exits(world: World, close: bool) -> None:
    first = world.orchestrator()
    second = world.orchestrator()
    task_id = first.delegate("@say original")
    world.settled(task_id)
    worker = task_id.rpartition(".")[0]
    if close:
        assert first.dg("close", worker).code == 0
    refused = second.dg("queue", worker, input="@say stolen")
    assert refused.error["kind"] == "owner_alive"
    first.kill()
    assert world.all_gone()
    before = world.store.thread(worker)
    refused = second.dg("queue", worker, input="continue")
    assert refused.error["next"] == f"dg status {task_id}"
    assert world.store.thread(before.id) == before and world.all_gone()
    sent = second.dg("queue", worker, "--adopt", input="continue")
    assert sent.code == 0, sent
    assert world.settled(sent.json["task_id"]).result == "turns=2"
    assert world.store.thread(worker).owner.proc.pid == second.proc.pid


@pytest.mark.slow
def test_send_adopts_a_thread_whose_owner_died_with_its_supervisor_alive(world: World) -> None:
    from dataclasses import replace

    first = world.orchestrator()
    task_id = first.delegate("@gate\n@say done")
    world.started(task_id)
    store = world.store
    thread = store.thread(world.task(task_id).thread_id)
    dead = replace(thread.owner.proc, pid=99999999, start_key="gone")
    store.save(replace(thread, owner=replace(thread.owner, proc=dead)))

    second = world.orchestrator()
    refused = second.dg("steer", task_id.rpartition(".")[0], input="also check")
    assert refused.error["kind"] == "no_running_turn"
    assert store.thread(thread.id).owner.proc.pid == dead.pid
    sent = second.dg("queue", task_id.rpartition(".")[0], "--adopt", input="@say also check")
    assert sent.code == 0, sent
    assert (sent.json["outcome"], sent.json["task_id"] != task_id) == ("queued", True)

    world.gate(task_id)
    finished = world.settled(task_id)
    assert finished.status == "completed"
    assert "done" in (finished.result or "")
    assert world.settled(sent.json["task_id"]).result == "also check"
    assert store.thread(thread.id).owner.proc.pid == second.proc.pid


@pytest.mark.slow
@pytest.mark.parametrize("pinned", [False, True])
def test_live_adoption_respects_target_permissions(world: World, pinned: bool) -> None:
    from dataclasses import replace

    if pinned:
        (Path(world.env["DG_CONFIG_DIR"]) / "config.local.toml").write_text(
            '[targets.fake]\npermissions = "full-access"\n'
        )
    task = world.orchestrator().delegate("@say old")
    original = world.settled(task)
    thread = world.store.thread(original.thread_id)
    dead = replace(thread.owner.proc, pid=99999999)
    world.store.save(replace(thread, owner=replace(thread.owner, proc=dead)))
    before = world.store.procs(thread.id)
    owner = world.orchestrator("--mode", "approval-required")
    sent = owner.dg("queue", task.rpartition(".")[0], "--adopt", input="@say new")
    assert world.settled(sent.json["task_id"]).result == "new"
    adopted = world.store.thread(thread.id)
    assert adopted.runtime_mode == ("full-access" if pinned else "approval-required")
    assert (world.store.procs(thread.id) == before) == pinned
    assert (world.task(sent.json["task_id"]).supervisor == original.supervisor) == pinned


def test_send_reads_a_brief_file(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@say first")
    world.settled(task_id)
    brief = world.root / "follow.md"
    brief.write_text("@say from file")
    sent = orchestrator.dg("queue", task_id.rpartition(".")[0], "--brief-file", str(brief))
    assert sent.code == 0, sent
    assert world.settled(sent.json["task_id"]).result == "from file"


@pytest.mark.slow
def test_answer_option_is_case_insensitive(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@ask choose|Yes|No")
    world.until(lambda: world.task(task_id).status == "waiting")
    answer = orchestrator.dg("answer", task_id.rpartition(".")[0], "--option", "yEs")
    assert answer.code == 0, answer
    assert world.settled(task_id).result == "answer=Yes"


def test_capabilities_report_limits_delivery_and_target_permissions(world: World) -> None:
    result = world.orchestrator().dg("capabilities")
    assert result.json["delivery"] == "push"
    assert result.json["max_running"] == 8
    targets = result.payload["targets"]
    assert all(target["can_resume"] for target in targets)
    assert {target["name"]: target["may_request_approval"] for target in targets} == {
        "fake": False,
        "rigid": False,
    }
    assert next(target for target in targets if target["name"] == "fake")["asks_questions"] is True


def test_unknown_route_kind_is_a_config_issue(world: World) -> None:
    from pathlib import Path

    path = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    with path.open("a") as config:
        config.write('\n[routes.invalid]\nkind = "unknown"\n')
    result = world.orchestrator().dg("doctor")
    assert result.code != 0, result
    assert "routes.invalid.kind" in result.error["message"]


@pytest.mark.slow
def test_gc_removes_only_old_settled_inactive_threads(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@say done")
    world.settled(task_id)
    assert orchestrator.dg("gc", "threads", "--older-than", "0s", "--apply").code == 0
    assert world.store.exists(task_id)
    assert orchestrator.dg("close", task_id.rpartition(".")[0]).code == 0
    running = orchestrator.delegate("@gate")
    assert orchestrator.dg("gc", "threads", "--older-than", "14d", "--apply").code == 0
    assert world.store.exists(task_id)
    assert orchestrator.dg("gc", "threads", "--older-than", "0s", "--apply").code == 0
    assert not world.store.exists(task_id)
    assert world.store.exists(running)


@pytest.mark.slow
@pytest.mark.parametrize("age", [0, 1])
def test_gc_skips_a_thread_resumed_after_selection(
    world: World, monkeypatch: pytest.MonkeyPatch, age: int
) -> None:
    from dataclasses import replace

    from delegate.listing import collect
    from delegate.store import is_running

    owner = world.orchestrator()
    first = owner.delegate("@say done")
    task = world.settled(first)
    assert owner.dg("close", task.thread_id).code == 0
    store = world.store
    store.save(replace(task, created=0))
    scan = store.inactive_folders if age == 0 else store.tasks
    workers = []

    def resume() -> object:
        selected = scan()
        monkeypatch.setattr(store, scan.__name__, scan)
        assert owner.dg("queue", task.thread_id, input="@gate").code == 0
        world.until(lambda: any(is_running(proc) for proc in store.procs(task.thread_id)))
        workers.extend(store.procs(task.thread_id))
        return selected

    monkeypatch.setattr(store, scan.__name__, resume)
    assert collect(store, age, apply=True) == []
    assert store.thread(task.thread_id).id == task.thread_id
    assert any(is_running(worker) for worker in workers)


@pytest.mark.parametrize("age", [0, 1])
def test_gc_skips_a_thread_already_collected(
    world: World, monkeypatch: pytest.MonkeyPatch, age: int
) -> None:
    from dataclasses import replace

    from test_store import created

    from delegate.listing import collect

    store = world.store
    task = created(store)
    store.save(replace(task, status="completed"))
    scan = store.inactive_folders if age == 0 else store.tasks
    selected = scan()
    assert collect(store, age, apply=True) == [task.thread_id]
    monkeypatch.setattr(store, scan.__name__, lambda: selected)
    assert collect(store, age, apply=True) == []


@pytest.mark.slow
def test_concurrent_adoptions_share_the_new_owner(world: World) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from delegate.tasks import adopt_locked, supervisor_alive

    first = world.orchestrator()
    second = world.orchestrator()
    task_id = first.delegate("@say original")
    world.settled(task_id)
    other = second.delegate("@say other")
    world.settled(other)
    thread = world.store.thread(world.task(task_id).thread_id)
    owner = world.store.thread(world.task(other).thread_id).owner
    first.kill()
    world.until(lambda: not supervisor_alive(world.store, thread.id))
    store = world.store

    ready = Barrier(2, timeout=5)

    def together(_: int) -> object:
        ready.wait()
        return adopt_locked(store, thread, owner, thread.limits)

    with ThreadPoolExecutor(max_workers=2) as pool:
        adopted = list(pool.map(together, range(2)))
    assert all(result.owner == owner for result in adopted)
    assert store.thread(thread.id).owner == owner


@pytest.mark.slow
@pytest.mark.parametrize("delivery", ["queue", "steer"])
def test_send_replays_once(world: World, delivery: str) -> None:
    import json

    owner = world.orchestrator()
    task_id = owner.delegate("@gate")
    world.started(task_id)
    worker = task_id.rpartition(".")[0]
    args = (delivery, worker, "--request-id", "retry")
    calls = {owner.background(*args, input="again") for _ in range(2)}
    world.until(lambda: sum(row.get("background") in calls for row in owner.inbox()) == 2)
    first, second = [
        json.loads(row["stdout"]) for row in owner.inbox() if row.get("background") in calls
    ]
    assert first["task_id"] == second["task_id"]
    assert first["outcome"] == second["outcome"] == ("queued" if delivery == "queue" else "steered")
    world.gate(task_id)
    finished = world.settled(first["task_id"])
    if delivery == "steer":
        assert finished.result == "turns=1 steered=again"
    assert owner.dg("close", worker).code == 0
    retry = owner.dg(*args, input="again").json
    assert (retry["task_id"], retry["outcome"]) == (first["task_id"], first["outcome"])
    assert owner.dg(*args, input="changed").error["kind"] == "request_conflict"
    events = world.store.thread_events(worker)
    assert [event["text"] for event in events if event["type"] == "Send"] == ["again"]


@pytest.mark.slow
def test_queued_wait_attaches_once(world: World) -> None:
    owner = world.orchestrator()
    first = owner.delegate("@gate\n@say first")
    world.started(first)
    queued = owner.dg("queue", first.rpartition(".")[0], input="@say second").json["task_id"]
    assert first == f"{world.task(first).thread_id}.1"
    assert queued == f"{world.task(first).thread_id}.2"
    assert world.task(queued).status == "starting"
    waiting = owner.background("wait", queued, "--timeout", "0.6")
    world.until(lambda: any(row.get("background") == waiting for row in owner.inbox()))
    (reply,) = (row for row in owner.inbox() if row.get("background") == waiting)
    assert reply["code"] == 4
    assert world.thread_file(first, "supervisor.log").count("input=WaitCmd") == 1
    world.gate(first)
    assert world.settled(first).result == "first"
    assert world.settled(queued).result == "second"


def test_wait_surfaces_socket_refusal(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    from delegate.control import Response
    from delegate.types import Refusal

    operations = importlib.import_module("delegate.waiting")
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
    queued = owner.dg("queue", first.rpartition(".")[0], input="@say second").json["task_id"]
    assert owner.dg("cancel", queued).code == 0
    assert owner.dg("cancel", queued).code == 0
    assert world.task(queued).status == "cancelled"
    assert world.task(first).status == "running"
    world.gate(first)
    assert world.settled(first).result == "first"


@pytest.mark.slow
def test_outstanding_is_only_the_callers_direct_tasks(world: World) -> None:
    from dataclasses import replace

    from delegate.waiting import outstanding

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

    from delegate.waiting import wait_one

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
    assert {task.result for task in results} == {"unique", None}
    assert store.task(task_id).delivery == "read"


@pytest.mark.parametrize("consume", [False, True])
def test_delivery_across_adoption_uses_current_owner(
    world: World, monkeypatch: pytest.MonkeyPatch, consume: bool
) -> None:
    from dataclasses import replace
    from io import StringIO

    from test_store import owner

    from delegate.supervisor import Supervisor
    from delegate.waiting import claim_dead

    store, deps, task = in_process(world, "old", lambda: 1.0)
    task = replace(task, supervisor=None, status="completed", delivery="pending", result="unique")
    store.save(task)
    thread = store.thread(task.thread_id)
    lock, save = store.lock, store.save

    def adopt(previous: object) -> object:
        save(replace(thread, owner=owner(12345)))
        monkeypatch.setattr(store, "lock", lock)
        return lock(previous)

    def checked_save(record: object) -> None:
        store.require_lock(store.thread(task.thread_id).owner)
        save(record)

    monkeypatch.setattr(store, "lock", adopt)
    monkeypatch.setattr(store, "save", checked_save)

    async def consume_task() -> None:
        async with asyncio.TaskGroup() as group:
            await Supervisor(thread, deps, group, StringIO()).consume(task)

    if consume:
        asyncio.run(consume_task())
    else:
        results = [claim_dead(store, task.id), claim_dead(store, task.id)]
        assert {result.result for result in results} == {"unique", None}
    assert store.task(task.id).delivery == "read"


@pytest.mark.slow
@pytest.mark.parametrize("case", ["queued", "cancelled", "killed", "unlinked"])
def test_close_with_a_queue_resumes_without_replaying_it(world: World, case: str) -> None:
    import os
    import signal

    from delegate.control import socket_path
    from delegate.store import is_running

    owner = world.orchestrator()
    first = owner.delegate("@gate")
    world.started(first)
    queued = owner.dg("queue", first.rpartition(".")[0], input="@say second").json["task_id"]
    task = world.task(first)
    if case == "cancelled":
        assert owner.dg("cancel", queued).code == 0
    elif case == "killed":
        os.kill(task.supervisor.pid, signal.SIGKILL)
        world.until(lambda: not is_running(task.supervisor))
    elif case == "unlinked":
        socket_path(world.store.root, task.thread_id, world.env).unlink()
    assert owner.dg("close", task.thread_id).json == {
        "worker_id": task.thread_id,
        "outcome": "closed",
    }
    if case in ("killed", "unlinked"):
        assert world.task(first).failure == world.task(queued).failure == "supervisor_lost"
    else:
        assert world.task(first).status == world.task(queued).status == "cancelled"
    assert world.all_gone()
    assert owner.dg("close", queued.rpartition(".")[0]).code == 0
    result = owner.dg("queue", queued.rpartition(".")[0], input="again")
    assert world.settled(result.json["task_id"]).result == "turns=2"


@pytest.mark.slow
@pytest.mark.parametrize("manual", [False, True])
def test_queued_prompt_survives_supervisor_restart(world: World, manual: bool) -> None:
    import os
    import signal
    from dataclasses import replace

    from delegate.delegate import start_supervisor
    from delegate.store import is_running

    owner = world.orchestrator()
    first = owner.delegate("@gate")
    world.started(first)
    args = ("queue", first.rpartition(".")[0], "--request-id", "retry")
    pid = owner.background(*args, input="@say queued")
    world.until(lambda: any(row.get("background") == pid for row in owner.inbox()))
    (reply,) = (row for row in owner.inbox() if row.get("background") == pid)
    assert reply["code"] == 0
    queued = json.loads(reply["stdout"])["task_id"]
    task = world.task(queued)
    assert task.status == "starting"
    assert world.store.prompt(task.id).endswith("@say queued")
    last = owner.dg("queue", first.rpartition(".")[0], input="@say skipped").json["task_id"]
    assert owner.dg("cancel", last).code == 0
    os.kill(task.supervisor.pid, signal.SIGKILL)
    world.until(lambda: not is_running(task.supervisor))
    if manual:
        assert start_supervisor(task.thread_id, environ=world.env)
        assert world.settled(queued).supervisor == world.task(last).supervisor
    sent = owner.dg("queue", task.thread_id, input="@say later")
    recovered = world.settled(queued)
    assert recovered.result == "queued"
    assert sent.json["task_id"] == f"{task.thread_id}.4"
    later = world.settled(sent.json["task_id"])
    assert (later.result, later.supervisor) == ("later", recovered.supervisor)
    assert world.task(last).status == "cancelled"
    retry = owner.dg(*args, input="@say queued").json
    assert (retry["task_id"], retry["outcome"]) == (queued, "queued")
    if not manual:
        return
    thread = world.store.thread(task.thread_id)
    dead = replace(thread.owner.proc, pid=99999999)
    world.store.save(replace(thread, owner=replace(thread.owner, proc=dead)))
    adopter = world.orchestrator()
    adopted = adopter.dg("queue", last.rpartition(".")[0], "--adopt", input="@say adopted")
    assert world.settled(adopted.json["task_id"]).supervisor == recovered.supervisor
    assert adopter.dg("close", task.thread_id).json == {
        "worker_id": task.thread_id,
        "outcome": "closed",
    }
    assert world.all_gone()


@pytest.mark.parametrize("directive", ["@ask ready?", "@approve deploy"])
@pytest.mark.slow
def test_implicit_wait_reports_requests_once(world: World, directive: str) -> None:
    owner = world.orchestrator()
    task_id = owner.delegate(directive)
    world.until(lambda: world.task(task_id).status == "waiting")
    assert owner.dg("wait", "--timeout", "0.2").code == 3
    repeated = owner.dg("wait", "--all", "--timeout", "0.2")
    assert repeated.code == 3, repeated
    assert [row["kind"] for row in repeated.records] == [
        ("question" if directive.startswith("@ask") else "approval"),
        "timeout",
    ]
    assert owner.dg("wait", "--timeout", "0.2").code == 4


def test_wait_timeout_detaches_from_machine(world: World) -> None:
    owner = world.orchestrator()
    task_id = owner.delegate("@gate")
    assert owner.dg("wait", task_id, "--timeout", "0.2").code == 4
    world.until(lambda: world.logged(task_id, "input=WaitGone"))
    log = world.thread_file(task_id, "supervisor.log")
    assert log.index("input=WaitCmd") < log.index("input=WaitGone")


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


@pytest.mark.parametrize("reason", ["depth_limit", "running_limit", "lineage_mismatch"])
@pytest.mark.slow
def test_adoption_checks_new_tree_before_mutation(world: World, reason: str) -> None:
    from dataclasses import replace

    from delegate.tasks import adopt_locked
    from delegate.types import Refusal

    world.configure("max_running = 1")
    first = world.orchestrator()
    old = first.delegate("@say old")
    world.settled(old)
    first.kill()
    assert world.all_gone()
    second = world.orchestrator()
    active = second.delegate("@gate")
    store = world.store
    thread = store.thread(world.task(old).thread_id)
    owner = store.thread(world.task(active).thread_id).owner
    if reason == "depth_limit":
        owner = replace(owner, parent_thread=world.task(active).thread_id)
    if reason == "lineage_mismatch":
        owner = replace(owner, parent_thread=thread.id)
    result = adopt_locked(store, thread, owner, thread.limits)
    assert isinstance(result, Refusal), result
    assert result.kind == reason
    assert store.thread(thread.id) == thread


def test_worker_env_preserves_record_directory() -> None:
    from test_process_parts import thread

    from delegate.env import worker_env
    from delegate.harnesses.fake import FakeWorker
    from delegate.routes.base import RouteEnv
    from delegate.types import TaskId

    env = worker_env(FakeWorker(), RouteEnv(), thread(), TaskId("a"), {"DG_RECORD_DIR": "/records"})
    assert env["DG_RECORD_DIR"] == "/records"


def test_negative_float_argument_reaches_validation() -> None:
    from delegate.cli import build_parser

    args = build_parser().parse_args(["wait", "--timeout", "-1.5", "abcd"])
    assert args.timeout == -1.5


def test_empty_message_activity_stays_empty(world: World) -> None:
    from delegate.output import activity
    from delegate.types import Message

    owner = world.orchestrator()
    task_id = owner.delegate("@gate")
    world.started(task_id)
    task = world.task(task_id)
    world.store.append_event(task.thread_id, Message(turn_id="one", text=""), task.id)
    result = activity(world.store.task_events(task))
    assert result is not None
    assert result["text"] == ""


def test_idle_parent_remains_open_while_child_runs(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from delegate.machine import new_task
    from delegate.supervisor import supervise

    world.configure("idle_close_s = 60")
    now = [1000.0]
    store, deps, first = in_process(world, "@say parent", lambda: now[0])
    parent = store.thread(first.thread_id)
    child_thread = replace(
        parent, id=store.new_thread_id("fake"), owner=replace(parent.owner, parent_thread=parent.id)
    )
    child = new_task(
        task_id=store.new_task_id(child_thread.id),
        thread_id=child_thread.id,
        title="child",
        created=1001,
    )
    store.create(child_thread, child, "@gate", "@gate", None)
    scanned = asyncio.Event()
    active = store.active_tasks

    def scan() -> object:
        scanned.set()
        return active()

    monkeypatch.setattr(store, "active_tasks", scan)

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            running = group.create_task(supervise(parent.id, deps))
            await until(lambda: store.task(first.id).status == "completed")
            for _ in range(2):
                now[0] += 1000
                scanned.clear()
                await asyncio.wait_for(scanned.wait(), 5)
                assert not running.done()
            log = world.thread_file(first.id, "supervisor.log")
            assert "2000.000 step input=IdleTick" not in log
            assert "3000.000 step input=IdleTick" not in log
            store.save(replace(child, status="cancelled"))
            await idle_out(running, now)

    asyncio.run(scenario())


def test_approval_capability_uses_resolved_target_mode() -> None:
    from delegate.config import Limits, Target
    from delegate.harnesses.agy import AgyHarness
    from delegate.harnesses.codex import CodexHarness
    from delegate.harnesses.prime_agent import PrimeAgentHarness
    from delegate.targets import may_request_approval

    harnesses = {h.name: h for h in (AgyHarness(), CodexHarness(), PrimeAgentHarness())}
    targets = [
        Target(name="ask", harness=AgyHarness.name, model="example"),
        Target(
            name="client", harness=CodexHarness.name, model="example", permissions="full-access"
        ),
        Target(
            name="none", harness=PrimeAgentHarness.name, model="example", permissions="full-access"
        ),
    ]
    limits = Limits(max_permissions="full-access")
    assert [may_request_approval(target, harnesses, limits=limits) for target in targets] == [
        True,
        False,
        False,
    ]


def test_late_events_keep_the_original_task_after_restart(world: World) -> None:
    import io
    from dataclasses import replace

    from delegate.machine import IdleTick, initial_state
    from delegate.supervisor import Supervisor
    from delegate.types import Message, TurnStarted

    store, deps, first = in_process(world, "@say first", lambda: 1.0)
    thread = store.thread(first.thread_id)
    store.append_event(thread.id, TurnStarted(turn_id="old"), first.id)
    newer = replace(
        first, id=store.new_task_id(first.thread_id, 2), status="completed", created=2.0
    )
    store.save(newer)

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            shell = Supervisor(thread, deps, group, io.StringIO())
            shell.backlog.extend(
                (Message(turn_id="old", text="late"), IdleTick(now=1 + thread.limits.idle_close_s))
            )
            await shell.run(replace(initial_state(newer), idle_since=1.0))

    asyncio.run(scenario())
    assert not any(event.get("text") == "late" for event in store.task_events(newer))
    assert any(event.get("text") == "late" for event in store.task_events(first))


@pytest.mark.slow
@pytest.mark.parametrize("nested_child", [False, True])
def test_adoption_inherits_parent_limits(world: World, nested_child: bool) -> None:
    from dataclasses import replace

    from delegate.model import Thread
    from delegate.tasks import adopt_locked

    world.configure("max_depth = 3")
    first = world.orchestrator()
    if nested_child:
        import json

        from test_lineage import nested, output

        root = first.delegate(f"@shell {nested()}", "--max-depth", "3")
        old = json.loads(output(world, root))["task_id"]
        world.settled(old)
        assert first.dg("close", old.rpartition(".")[0]).code == 0
    else:
        old = first.delegate("@say old")
        world.settled(old)
    first.kill()
    assert world.all_gone()
    second = world.orchestrator()
    parent_id = second.delegate("@gate")
    store = world.store
    parent = store.thread(world.task(parent_id).thread_id)
    parent = replace(
        parent,
        limits=replace(parent.limits, max_cost_usd=0.1),
        runtime_mode="approval-required",
    )
    store.save(parent)
    thread = store.thread(world.task(old).thread_id)
    owner = replace(parent.owner, parent_thread=parent.id)
    adopted = adopt_locked(store, thread, owner, thread.limits)
    assert isinstance(adopted, Thread)
    assert adopted.limits == parent.limits
    assert adopted.depth == parent.depth + 1
    assert adopted.max_depth == parent.max_depth
    assert adopted.runtime_mode == "approval-required"
    sent = second.dg("queue", old.rpartition(".")[0], input="again")
    assert world.settled(sent.json["task_id"]).result == "turns=2"


@pytest.mark.parametrize("reason", ["thread_ended", "permissions_unsupported"])
def test_unsupported_adoption_refuses_without_writes(
    world: World, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    from dataclasses import replace

    from delegate.harnesses.fake import FakeWorker
    from delegate.tasks import Services, send
    from delegate.types import NativeSessionId, Refusal

    store, deps, task = in_process(world, "@say old", lambda: 1.0)
    thread = store.thread(task.thread_id)
    adopter = thread.owner
    old = replace(
        thread,
        owner=replace(adopter, proc=replace(adopter.proc, pid=99999999)),
        native_id=NativeSessionId("old"),
    )
    store.save(old)
    caps = FakeWorker().capabilities("")
    restricted = replace(
        caps,
        can_resume=reason != "thread_ended",
        modes=() if reason == "permissions_unsupported" else caps.modes,
    )
    monkeypatch.setattr(FakeWorker, "capabilities", lambda self, version: restricted)
    services = Services(
        config=deps.config,
        store=store,
        harnesses=deps.harnesses,
        routes=deps.routes,
        spawn=lambda _: False,
        environ=world.env,
    )
    result = asyncio.run(
        send(task.id, "resume", "queue", adopt=True, owner=adopter, services=services)
    )
    assert isinstance(result, Refusal)
    assert result.kind == reason
    assert store.thread(thread.id) == old
    assert store.task(task.id) == task


@pytest.mark.slow
def test_concurrent_adoptions_cannot_exceed_running_limit(world: World) -> None:
    import json

    world.configure("max_running = 1")
    first = world.orchestrator()
    old = []
    for _ in range(2):
        task_id = first.delegate("@say old")
        world.settled(task_id)
        old.append(task_id)
    first.kill()
    assert world.all_gone()
    second = world.orchestrator()
    calls = {
        second.background("queue", task_id.rpartition(".")[0], "--adopt", input="@gate")
        for task_id in old
    }
    world.until(lambda: sum(row.get("background") in calls for row in second.inbox()) == 2)
    results = [
        json.loads(row["stdout"] or row["stderr"])
        for row in second.inbox()
        if row.get("background") in calls
    ]
    assert sum(result.get("outcome") == "started" for result in results) == 1, results
    assert sum(result.get("kind") == "running_limit" for result in results) == 1, results


def test_dg_status_of_a_failed_task_has_no_result_pointer_to_itself(world: World) -> None:
    owner = world.orchestrator()
    task_id = owner.delegate("@crash")
    failed = world.settled(task_id)
    assert (failed.status, failed.result) == ("failed", None)
    shown = owner.dg("status", task_id, json_output=False).stdout
    assert f"{task_id}) " in shown or task_id in shown
    assert "Use dg status" not in shown


def test_a_missing_group_and_an_unstructured_group_say_what_is_wrong(world: World) -> None:
    owner = world.orchestrator()
    missing = owner.dg("group", "notes")
    error = missing.error
    assert (missing.code, error["kind"]) == (2, "group_unknown")
    assert "notes" in error["message"] and error["next"] == "dg ls"
    task = owner.dg("start", "fake", "--group", "notes", input="@say done").json["task_id"]
    world.settled(task)
    bare = owner.dg("group", "notes", "--fields", "verdict,findings")
    assert bare.payload == {"verdict": None, "findings": None}


def test_the_guide_names_the_brief_locations(world: World) -> None:
    from delegate.prompts.render import render_guide

    guide = render_guide()
    assert "orchestrator_scratch" in guide
    assert "dg stores each brief with its task." in guide

    owner = world.orchestrator()
    scratch = Path(owner.dg("capabilities").payload["orchestrator_scratch"]) / "brief"
    scratch.write_text("stored")
    assert scratch.read_text() == "stored"
    task_id = owner.delegate("@say stored brief")
    assert (world.store.task_dir(task_id) / "brief.md").read_text().strip() == "@say stored brief"


def test_status_returns_final_payload_without_earlier_report_notice(world: World) -> None:
    owner = world.orchestrator()
    task_id = owner.delegate("@say " + "report " * 60 + "\n@shell true\n@say ok")
    world.settled(task_id)
    shown = owner.dg("status", task_id)
    assert Path(shown.json["path"]).read_text() == "ok"


@pytest.mark.slow
def test_wait_and_status_explain_a_task_that_settled_without_a_final_message(
    world: World,
) -> None:
    from delegate.types import ToolCall

    owner = world.orchestrator()
    task_id = owner.delegate("@quiet")
    done = world.settled(task_id)
    assert (done.status, done.result) == ("completed", None)
    world.store.append_event(
        done.thread_id, ToolCall(turn_id="t1", name="search", summary="scanning"), task_id
    )
    for args in [("wait", task_id), ("status", task_id)]:
        shown = owner.dg(*args)
        assert Path(shown.json["path"]).read_bytes() == b""
