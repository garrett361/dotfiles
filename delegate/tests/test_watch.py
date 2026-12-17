import json
import os
import re
import select
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import World
from test_store import created, fresh_task, thread

from delegate.delegate import watch_item
from delegate.store import EventTail, Store, hostname, is_running, proc_ref
from delegate.types import (
    Approval,
    Event,
    HarnessFailed,
    Message,
    Note,
    ProcRef,
    Question,
    RequestId,
    Send,
    TaskId,
    ToolCall,
    TurnEnded,
    TurnStarted,
    Usage,
    UsageUpdated,
)

ROOT = Path(__file__).resolve().parents[1]


def finished(world: World, *, status: str = "completed") -> TaskId:
    task = created(world.store)
    failure = None if status == "completed" else "protocol"
    world.store.save(replace(task, status=status, finished_at=time.time(), failure=failure))
    return task.id


def record(world: World, task_id: TaskId, event: Event | Send) -> None:
    task = world.store.task(task_id)
    world.store.append_event(task.thread_id, event, task.id)


def dead_ref() -> ProcRef:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        return proc_ref(child.pid)
    finally:
        child.kill()
        child.wait()


def state_snapshot(world: World) -> dict[str, bytes]:
    root = Path(world.env["DG_STATE_DIR"])
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def override_prompts(world: World, **templates: str) -> None:
    root = world.root / "prompts"
    folder = root / "base"
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in templates.items():
        (folder / f"{name}.md").write_text(text)
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(f'prompts_dir = "{root}"\n' + config.read_text())


def install_tmux_stub(world: World) -> Path:
    folder = world.root / "bin"
    folder.mkdir(exist_ok=True)
    recorded = world.root / "tmux-args"
    script = folder / "tmux"
    script.write_text(f"#!/bin/sh\nprintf '%s\\n' \"$@\" > {shlex.quote(str(recorded))}\n")
    script.chmod(0o700)
    world.env["PATH"] = f"{folder}{os.pathsep}{world.env['PATH']}"
    return recorded


def usage_update(turn: str = "t1") -> UsageUpdated:
    return UsageUpdated(
        turn_id=turn,
        usage=Usage(
            harness="fake",
            model="scripted",
            billing="unknown",
            status="complete",
            input_tokens=1,
            cache_read_tokens=0,
            cache_write_tokens=0,
            output_tokens=1,
            reasoning_tokens=None,
            reported_cost_usd=None,
        ),
    )


def shown(record: dict) -> bool:
    return watch_item(record) is not None


def read_line(proc: subprocess.Popen[bytes], timeout: float = 10.0) -> str:
    assert proc.stdout is not None
    ready, _, _ = select.select([proc.stdout], [], [], timeout)
    assert ready, "watch printed no line"
    line = proc.stdout.readline()
    assert line, "watch exited"
    return line.decode()


def read_stderr_line(proc: subprocess.Popen[bytes], timeout: float = 10.0) -> str:
    assert proc.stderr is not None
    ready, _, _ = select.select([proc.stderr], [], [], timeout)
    assert ready, "watch printed no hint"
    line = proc.stderr.readline()
    assert line, "watch exited"
    return line.decode()


def pane_child_command(argv: list[str]) -> list[str]:
    module = next(
        index
        for index in range(len(argv) - 1)
        if argv[index] == "-m" and argv[index + 1] == "delegate"
    )
    return argv[module - 1 :]


def watching(world: World, task_id: TaskId) -> subprocess.Popen[bytes]:
    env = dict(world.env)
    env.pop("TMUX", None)
    env.pop("TMUX_PANE", None)
    return subprocess.Popen(
        [sys.executable, "-m", "delegate", "watch", task_id],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )


def test_watch_shows_recent_events_and_the_final_status(world: World) -> None:
    task_id = finished(world, status="failed")
    record(world, task_id, TurnStarted(turn_id="t1"))
    record(world, task_id, ToolCall(turn_id="t1", name="rg", summary="flush src/"))
    record(
        world,
        task_id,
        Message(turn_id="t1", text="the lock is released\nbefore the flush " + "x" * 300),
    )
    record(
        world,
        task_id,
        Question(
            request_id=RequestId("q"),
            turn_id="t1",
            text="which branch?",
            choices=("main",),
        ),
    )
    record(
        world,
        task_id,
        Approval(
            request_id=RequestId("p"),
            turn_id="t1",
            action="shell",
            detail="rm -r build",
        ),
    )
    record(
        world,
        task_id,
        Approval(
            request_id=RequestId("p2"),
            turn_id="t1",
            action="apply patch",
            detail="d" * 300,
        ),
    )
    record(world, task_id, HarnessFailed(kind="crashed"))
    record(world, task_id, TurnEnded(turn_id="t1", outcome="failed", usage=None))
    ran = world.shell().dg("watch", task_id, json_output=False)
    assert ran.code == 0, ran
    lines = ran.stdout.splitlines()
    assert lines[0] == f"dg watch {task_id} (astra in codex)"
    assert re.fullmatch(r"\d\d:\d\d:\d\d turn started", lines[1])
    assert any(re.fullmatch(r"\d\d:\d\d:\d\d tool  rg flush src/", line) for line in lines)
    assert "says  the lock is released before the flush" in ran.stdout
    assert "asks  which branch?" in ran.stdout
    assert "approval shell rm -r build" in ran.stdout
    assert "approval apply patch " + "d" * 100 in ran.stdout
    assert "d" * 200 not in ran.stdout
    assert "failed crashed" in ran.stdout
    assert "turn ended failed" in ran.stdout
    assert "x" * 200 not in ran.stdout
    assert lines[-2] == "final: failed"
    assert lines[-1] == f"next: dg status {task_id}"
    assert all(re.fullmatch(r"\d\d:\d\d:\d\d .*", line) for line in lines[1:-2])


def test_watch_json_prints_one_object_per_line(world: World) -> None:
    task_id = finished(world)
    record(world, task_id, TurnStarted(turn_id="t1"))
    record(world, task_id, Message(turn_id="t1", text="hello"))
    ran = world.shell().dg("watch", task_id)
    assert ran.code == 0, ran
    assert ran.stderr == ""
    rows = [json.loads(line) for line in ran.stdout.splitlines()]
    assert rows[0] == {
        "type": "header",
        "task_id": task_id,
        "target": "astra",
        "harness": "codex",
    }
    assert rows[1]["type"] == "event"
    assert (rows[1]["kind"], rows[1]["name"], rows[1]["text"]) == ("turn_started", "", "")
    assert (rows[2]["kind"], rows[2]["text"]) == ("message", "hello")
    assert rows[-1]["type"] == "final"
    assert rows[-1]["ok"] is True
    assert rows[-1]["status"] == "completed"
    assert rows[-1]["next"] == f"dg status {task_id}"
    assert len(rows) == 4


def test_watch_refuses_an_unknown_id_before_touching_tmux(world: World) -> None:
    recorded = install_tmux_stub(world)
    world.env["TMUX"] = "/tmp/tmux,1,0"
    ran = world.shell().dg("watch", "ffff", "--pane")
    assert (ran.code, ran.json["error"]["kind"]) == (5, "unknown_task")
    assert ran.json["error"]["next"] == "dg ls --all"
    assert not recorded.exists()


def test_watch_pane_outside_tmux_refuses_with_another_terminal_next(world: World) -> None:
    recorded = install_tmux_stub(world)
    world.env.pop("TMUX", None)
    task_id = finished(world)
    ran = world.shell().dg("watch", task_id, "--pane")
    assert (ran.code, ran.json["error"]["kind"]) == (5, "pane_unavailable")
    assert ran.json["error"]["next"] == f"dg watch {task_id}"
    assert "another terminal" in ran.json["error"]["message"]
    assert not recorded.exists()


def test_watch_pane_splits_beside_and_preserves_options(world: World) -> None:
    recorded = install_tmux_stub(world)
    world.env["TMUX"] = "/tmp/tmux,1,0"
    world.env["TMUX_PANE"] = "%3"
    task_id = finished(world)
    config = world.env["DG_CONFIG_DIR"]
    ran = world.shell().dg("--config-dir", config, "watch", task_id, "--pane")
    assert ran.code == 0, ran
    assert ran.json == {"ok": True, "task_id": task_id, "pane": True}
    argv = recorded.read_text().splitlines()
    assert argv[:2] == ["split-window", "-h"]
    assert argv[argv.index("-t") + 1] == "%3"
    assert "--pane" not in argv
    assert "--json" in argv
    assert config in argv
    assert argv[argv.index("watch") + 1] == task_id


def test_watch_pane_forwards_the_resolved_config_dir(world: World) -> None:
    recorded = install_tmux_stub(world)
    world.env["TMUX"] = "/tmp/tmux,1,0"
    task_id = finished(world)
    config = Path(world.env["DG_CONFIG_DIR"]).resolve()
    ran = world.shell().dg("watch", task_id, "--pane")
    assert ran.code == 0, ran
    argv = recorded.read_text().splitlines()
    assert f"DG_CONFIG_DIR={config}" in argv


@pytest.mark.parametrize("json_output", [True, False])
@pytest.mark.parametrize("dismiss", ["enter", "ctrl_c"])
def test_watch_pane_holds_the_final_status_until_dismissed(
    world: World, json_output: bool, dismiss: str
) -> None:
    recorded = install_tmux_stub(world)
    world.env["TMUX"] = "/tmp/tmux,1,0"
    world.env["TMUX_PANE"] = "%3"
    task_id = finished(world)
    record(world, task_id, TurnStarted(turn_id="t1"))
    ran = world.shell().dg("watch", task_id, "--pane", json_output=json_output)
    assert ran.code == 0, ran
    command = pane_child_command(recorded.read_text().splitlines())
    env = dict(world.env)
    env.pop("TMUX", None)
    env.pop("TMUX_PANE", None)
    child = subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )
    try:
        if json_output:
            while True:
                final = json.loads(read_line(child))
                if final["type"] == "final":
                    break
            assert (final["status"], final["next"]) == ("completed", f"dg status {task_id}")
            assert read_stderr_line(child) == "press Enter to dismiss this pane\n"
        else:
            while not (line := read_line(child)).startswith("final: "):
                assert not line.startswith("Traceback")
            assert line.strip() == "final: completed"
            assert read_line(child).strip() == f"next: dg status {task_id}"
            assert read_line(child) == "press Enter to dismiss this pane\n"
        assert child.poll() is None
        if dismiss == "enter":
            assert child.stdin is not None
            child.stdin.write(b"\n")
            child.stdin.flush()
        else:
            child.send_signal(signal.SIGINT)
        assert child.wait(timeout=10) == 0
        out = child.stdout.read().decode() if child.stdout is not None else ""
        err = child.stderr.read().decode() if child.stderr is not None else ""
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
    assert out == ""
    assert err == ""
    assert "--pane-child" in command


def test_watch_shows_only_the_named_task_in_a_shared_thread(world: World) -> None:
    parent = thread(world.store)
    first = replace(
        fresh_task(world.store.new_task_id(), parent.id), status="completed", finished_at=2.5
    )
    second = replace(
        fresh_task(world.store.new_task_id(), parent.id),
        status="completed",
        created=3.0,
        finished_at=3.5,
    )
    world.store.create(parent, first, "first", "first")
    world.store.create(parent, second, "second", "second")
    world.store.append_event(parent.id, Message(turn_id="one", text="first report"), first.id)
    world.store.append_event(parent.id, Message(turn_id="two", text="second report"), second.id)
    ran = world.shell().dg("watch", first.id, json_output=False)
    assert "first report" in ran.stdout
    assert "second report" not in ran.stdout
    assert f"final: completed\nnext: dg status {first.id}" in ran.stdout


def test_watch_exits_quietly_on_ctrl_c(world: World) -> None:
    task = replace(created(world.store), status="running")
    world.store.save(task)
    world.store.append_event(task.thread_id, TurnStarted(turn_id="t1"), task.id)
    proc = watching(world, task.id)
    try:
        assert read_line(proc) == f"dg watch {task.id} (astra in codex)\n"
        proc.send_signal(signal.SIGINT)
        assert proc.wait(timeout=10) == 0
        out = proc.stdout.read().decode() if proc.stdout is not None else ""
        err = proc.stderr.read().decode() if proc.stderr is not None else ""
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert err == ""
    assert "final:" not in out


@pytest.mark.slow
def test_watch_follows_appended_events_until_the_task_settles(world: World) -> None:
    owner = world.orchestrator()
    task_id = owner.delegate("@gate")
    world.started(task_id)
    proc = watching(world, TaskId(task_id))
    try:
        assert read_line(proc) == f"dg watch {task_id} (fake in fake)\n"
        assert re.fullmatch(r"\d\d:\d\d:\d\d turn started", read_line(proc).rstrip())
        task = world.task(task_id)
        world.store.append_event(
            task.thread_id, ToolCall(turn_id="t1", name="rg", summary="flush src/"), task.id
        )
        assert re.fullmatch(r"\d\d:\d\d:\d\d tool  rg flush src/", read_line(proc).rstrip())
        world.gate(task_id)
        while not (line := read_line(proc)).startswith("final: "):
            assert not line.startswith("Traceback")
        assert line.strip() == "final: completed"
        assert read_line(proc).strip() == f"next: dg status {task_id}"
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    settled = world.task(task_id)
    assert settled.status == "completed"
    assert settled.delivery != "read"
    assert not (world.store.task_dir(TaskId(task_id)) / "read-receipt").exists()


@pytest.mark.slow
def test_watch_reports_steers_and_follow_ups_for_their_task(world: World) -> None:
    owner = world.orchestrator()
    first = owner.delegate("@gate\n@say first")
    world.started(first)
    steered = owner.dg("send", first, "--mode", "steer", input="also check shutdown")
    assert (steered.code, steered.json["delivery"]) == (0, "steered")
    world.until(
        lambda: any(
            event.get("type") == "Send" for event in world.store.task_events(world.task(first))
        )
    )
    [send] = [
        event for event in world.store.task_events(world.task(first)) if event.get("type") == "Send"
    ]
    assert send["text"].endswith("also check shutdown")
    assert (send["delivery"], send["task_id"]) == ("steered", first)
    world.gate(first)
    assert world.settled(first).status == "completed"
    first_view = owner.dg("watch", first, json_output=False).stdout
    [steer_line] = [line for line in first_view.splitlines() if " steer " in line]
    assert re.fullmatch(r"\d\d:\d\d:\d\d steer also check shutdown", steer_line)
    second = owner.dg("send", first, input="@say second").json["task_id"]
    world.settled(second)
    [follow] = [
        event
        for event in world.store.task_events(world.task(second))
        if event.get("type") == "Send"
    ]
    assert follow["text"].endswith("@say second")
    assert (follow["delivery"], follow["task_id"]) == ("started", second)
    second_view = owner.dg("watch", second, json_output=False).stdout
    [follow_line] = [line for line in second_view.splitlines() if " follow-up " in line]
    assert re.fullmatch(r"\d\d:\d\d:\d\d follow-up @say second", follow_line)
    assert "also check shutdown" not in second_view
    assert all(
        event.get("text") != "@say second" for event in world.store.task_events(world.task(first))
    )


def test_a_rejected_steer_records_its_queued_follow_up(world: World) -> None:
    import asyncio
    import io

    from test_failure_paths import in_process

    from delegate.machine import AnswerCaller, EffectFailed, SendCmd, Sent, Steer, initial_state
    from delegate.supervisor import Shell
    from delegate.types import CallId

    store, deps, task = in_process(world, "unused", lambda: 1.0)
    queued = replace(task, id=TaskId("abcd"))
    command = SendCmd(
        call=None, text="also check shutdown", mode="steer", now=2.0, new_task_id=queued.id
    )
    failed = EffectFailed(effect=Steer(send=command), kind="steer_rejected")

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            shell = Shell(store.thread(task.thread_id), deps, group, io.StringIO())
            await shell.carry_out(
                AnswerCaller(call=CallId("1"), answer=Sent(delivery="queued", task_id=queued.id)),
                initial_state(queued),
                failed,
            )

    asyncio.run(scenario())
    [send] = [event for event in store.thread_events(task.thread_id) if event.get("type") == "Send"]
    assert (send["text"], send["delivery"], send["task_id"]) == (
        "also check shutdown",
        "queued",
        queued.id,
    )


def test_recent_keeps_the_tasks_events_when_a_later_task_fills_the_window(world: World) -> None:
    parent = thread(world.store)
    first = replace(
        fresh_task(world.store.new_task_id(), parent.id), status="completed", finished_at=2.5
    )
    second = replace(
        fresh_task(world.store.new_task_id(), parent.id),
        status="completed",
        created=3.0,
        finished_at=3.5,
    )
    world.store.create(parent, first, "first", "first")
    world.store.create(parent, second, "second", "second")
    world.store.append_event(parent.id, Message(turn_id="one", text="first report"), first.id)
    for index in range(40):
        world.store.append_event(
            parent.id, Message(turn_id="two", text=f"later {index} " + "x" * 4000), second.id
        )
    tail = EventTail(world.store, first, displayable=shown)
    assert [event["text"] for event in tail.recent()] == ["first report"]


def test_recent_finds_a_record_longer_than_the_window(world: World) -> None:
    task = created(world.store)
    world.store.append_event(
        task.thread_id, Message(turn_id="t1", text="head " + "x" * 70000), task.id
    )
    tail = EventTail(world.store, task, displayable=shown)
    [found] = tail.recent()
    assert found["text"].startswith("head ")


def test_recent_skips_usage_updates_when_counting_the_tail(world: World) -> None:
    task = created(world.store)
    for index in range(20):
        world.store.append_event(
            task.thread_id, Message(turn_id="t1", text=f"report {index}"), task.id
        )
    for _ in range(40):
        world.store.append_event(task.thread_id, usage_update(), task.id)
    tail = EventTail(world.store, task, displayable=shown)
    assert [event["text"] for event in tail.recent()] == [f"report {index}" for index in range(20)]


def test_appended_keeps_a_partial_final_line_for_the_next_read(world: World) -> None:
    task = created(world.store)
    path = world.store.thread_dir(task.thread_id) / "events.jsonl"
    tail = EventTail(world.store, task, displayable=shown)
    assert tail.recent() == ()
    line = json.dumps(
        {
            "type": "Message",
            "at": 2.5,
            "task_id": task.id,
            "turn_id": "t1",
            "text": "late",
            "schema_version": 1,
        }
    )
    path.write_bytes(line.encode())
    assert tail.appended() == ()
    assert (tail.offset, tail.pending) == (len(line), line.encode())
    path.write_bytes((line + "\n").encode())
    [found] = tail.appended()
    assert found["text"] == "late"
    assert tail.appended() == ()


def test_current_records_do_not_scan_every_task(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = created(world.store)
    world.store.append_event(task.thread_id, Message(turn_id="t1", text="report"), task.id)

    def scan(*args: object) -> None:
        pytest.fail("every task was scanned for a current record")

    monkeypatch.setattr(Store, "tasks", scan)
    tail = EventTail(world.store, task, displayable=shown)
    assert [event["text"] for event in tail.recent()] == ["report"]


def test_recent_bounds_legacy_records_to_their_task(world: World) -> None:
    parent = thread(world.store)
    first = replace(
        fresh_task(world.store.new_task_id(), parent.id), status="completed", finished_at=2.5
    )
    second = replace(
        fresh_task(world.store.new_task_id(), parent.id),
        status="completed",
        created=3.0,
        finished_at=3.5,
    )
    world.store.create(parent, first, "first", "first")
    world.store.create(parent, second, "second", "second")
    rows = [
        {"type": "Message", "at": 2.5, "turn_id": "one", "text": "first legacy"},
        {"type": "Message", "at": 3.5, "turn_id": "two", "text": "second legacy"},
    ]
    path = world.store.thread_dir(parent.id) / "events.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    tail = EventTail(world.store, first, displayable=shown)
    assert [event["text"] for event in tail.recent()] == ["first legacy"]


def test_watch_json_uses_the_same_bounded_lines_as_text(world: World) -> None:
    task_id = finished(world)
    record(world, task_id, ToolCall(turn_id="t1", name="run\nshell", summary="a " + "y" * 300))
    record(world, task_id, Message(turn_id="t1", text="first\nsecond " + "x" * 300))
    shell = world.shell()
    plain = shell.dg("watch", task_id, json_output=False)
    structured = shell.dg("watch", task_id)
    assert plain.code == structured.code == 0
    events = [
        json.loads(line)
        for line in structured.stdout.splitlines()
        if json.loads(line)["type"] == "event"
    ]
    tool, message = events
    assert tool["name"] == "run shell"
    assert "\n" not in tool["text"] and len(tool["text"]) <= 160
    assert "\n" not in message["text"] and len(message["text"]) <= 160
    assert f"tool  run shell {tool['text']}" in plain.stdout
    assert f"says  {message['text']}" in plain.stdout


def test_watch_pane_passes_the_state_dir_and_absolute_config(world: World) -> None:
    recorded = install_tmux_stub(world)
    world.env["TMUX"] = "/tmp/tmux,1,0"
    task_id = finished(world)
    other = world.root / "config-other"
    other.mkdir()
    (other / "config.toml").write_text(
        (Path(world.env["DG_CONFIG_DIR"]) / "config.toml").read_text()
    )
    relative = os.path.relpath(other, Path.cwd())
    ran = world.shell().dg("--config-dir", relative, "watch", task_id, "--pane")
    assert ran.code == 0, ran
    argv = recorded.read_text().splitlines()
    assert "-e" in argv
    assert f"DG_STATE_DIR={Path(world.env['DG_STATE_DIR']).resolve()}" in argv
    assert argv[argv.index("--config-dir") + 1] == str(other.resolve())
    assert f"DG_CONFIG_DIR={other.resolve()}" in argv


def test_watch_reads_its_fallbacks_and_truncation_from_prompts(world: World) -> None:
    override_prompts(world, watch_ellipsis="~", watch_unknown="unreported")
    task_id = finished(world)
    record(world, task_id, Message(turn_id="t1", text="long " + "x" * 300))
    path = world.store.thread_dir(world.task(task_id).thread_id) / "events.jsonl"
    with path.open("a") as file:
        for kind in ("TurnEnded", "HarnessFailed"):
            file.write(
                json.dumps(
                    {"type": kind, "at": time.time(), "task_id": task_id, "schema_version": 1}
                )
                + "\n"
            )
    ran = world.shell().dg("watch", task_id, json_output=False)
    assert ran.code == 0, ran
    [says] = [line for line in ran.stdout.splitlines() if " says " in line]
    assert says.endswith("~")
    assert "..." not in says
    assert "turn ended unreported" in ran.stdout
    assert "failed unreported" in ran.stdout
    assert "unknown" not in ran.stdout


def test_watch_strips_a_sender_note_from_a_previous_owner(world: World) -> None:
    note = '[dg: the agent in codex session "019b" sent this message, not the user.]'
    task_id = finished(world)
    record(world, task_id, Send(text=f"{note}\n\nalso check shutdown", delivery="steered"))
    record(
        world,
        task_id,
        Send(
            text='[dg: the agent in codex session "019b" quoted this line]\n\nkeep this',
            delivery="started",
        ),
    )
    ran = world.shell().dg("watch", task_id, json_output=False)
    assert ran.code == 0, ran
    assert "steer also check shutdown" in ran.stdout
    assert note not in ran.stdout
    assert "quoted this line] keep this" in ran.stdout


def test_a_starting_task_without_a_recorded_supervisor_is_not_lost(world: World) -> None:
    from delegate.delegate import watch_lost

    task = created(world.store)
    assert task.status == "starting" and task.supervisor is None
    assert not watch_lost(world.store, task)


def test_a_foreign_supervisor_is_not_lost(world: World) -> None:
    from delegate.delegate import watch_lost

    supervisor = replace(dead_ref(), host=hostname() + "-elsewhere")
    task = replace(created(world.store, supervisor=supervisor), status="running")
    world.store.save(task)
    assert not watch_lost(world.store, task)


def test_a_dead_supervisor_is_lost(world: World) -> None:
    from delegate.delegate import watch_lost

    task = replace(created(world.store, supervisor=dead_ref()), status="running")
    world.store.save(task)
    assert watch_lost(world.store, task)


def test_a_live_latest_supervisor_keeps_an_older_task_from_being_lost(world: World) -> None:
    from delegate.delegate import watch_lost

    task = replace(created(world.store, supervisor=dead_ref()), status="running")
    world.store.save(task)
    later = replace(
        fresh_task(world.store.new_task_id(), task.thread_id),
        supervisor=proc_ref(),
        created=task.created + 1,
    )
    world.store.save(later)
    assert not watch_lost(world.store, task)


@pytest.mark.slow
def test_watch_reports_a_lost_task_without_writing_its_state(world: World) -> None:
    owner = world.orchestrator()
    task_id = owner.delegate("@gate")
    world.started(task_id)
    supervisor = world.task(task_id).supervisor
    assert supervisor is not None
    os.kill(supervisor.pid, signal.SIGKILL)
    world.until(lambda: not is_running(supervisor))
    before = state_snapshot(world)
    proc = watching(world, TaskId(task_id))
    try:
        assert read_line(proc) == f"dg watch {task_id} (fake in fake)\n"
        while not (line := read_line(proc, timeout=5.0)).startswith("final: "):
            assert not line.startswith("Traceback")
        assert line.strip() == "final: lost"
        assert read_line(proc).strip() == f"next: dg status {task_id}"
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert state_snapshot(world) == before
    assert not (world.store.task_dir(TaskId(task_id)) / "read-receipt").exists()


def test_watch_shows_note_events_in_text_and_json(world: World) -> None:
    task_id = finished(world)
    record(world, task_id, Note(text="step 2 of 4"))
    human = world.shell().dg("watch", task_id, json_output=False)
    assert re.search(r"\d\d:\d\d:\d\d note step 2 of 4", human.stdout)
    rows = [json.loads(line) for line in world.shell().dg("watch", task_id).stdout.splitlines()]
    assert (rows[1]["kind"], rows[1]["text"]) == ("note", "step 2 of 4")
