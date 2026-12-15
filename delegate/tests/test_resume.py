import subprocess
import sys
import time

import pytest
from conftest import World

from delegate.control import socket_path
from delegate.store import is_running

ENDING = """
import asyncio, sys
from pathlib import Path
from delegate.control import Response, serve
from delegate.types import Refusal

async def main():
    done = asyncio.Event()
    async def handle(request, peer):
        done.set()
        return Response(refusal=Refusal(kind="thread_ended", fields={"thread_id": sys.argv[2]}))
    async with serve(Path(sys.argv[1]), handle):
        print("ready", flush=True)
        await done.wait()

asyncio.run(main())
"""


def idle_closed(world: World, task_id: str) -> None:
    """Wait for the task to settle and its supervisor to close the idle session and exit."""
    world.settled(task_id)
    deadline = time.monotonic() + 15
    while (supervisor := world.task(task_id).supervisor) and is_running(supervisor):
        assert time.monotonic() < deadline
        time.sleep(0.05)


@pytest.mark.slow
def test_a_send_after_an_idle_close_resumes_the_session(world: World) -> None:
    world.configure("idle_close_s = 0")
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@say one")
    idle_closed(world, task_id)
    ran = orchestrator.dg("send", task_id, input="no directives")
    assert ran.json["delivery"] == "started", ran
    follow_up = world.settled(ran.json["task_id"])
    assert follow_up.result == "turns=2"


@pytest.mark.slow
def test_a_send_racing_an_idle_close_resumes_the_session(world: World) -> None:
    world.configure("idle_close_s = 0")
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@say one")
    idle_closed(world, task_id)
    thread_id = world.task(task_id).thread_id
    path = socket_path(world.store.root, thread_id, world.env)
    ending = subprocess.Popen(
        [sys.executable, "-c", ENDING, str(path), thread_id],
        stdout=subprocess.PIPE,
        text=True,
        env=world.env,
    )
    try:
        assert ending.stdout is not None and ending.stdout.readline().strip() == "ready"
        ran = orchestrator.dg("send", task_id, input="no directives")
    finally:
        ending.wait(timeout=10)
    assert ran.code == 0, ran
    assert ran.json["delivery"] == "started"
    assert world.settled(ran.json["task_id"]).result == "turns=2"


def test_idle_default_is_short() -> None:
    from delegate.config import Limits

    assert Limits().idle_close_s == 120


def test_idle_close_reaps_workers(world: World) -> None:
    world.configure("idle_close_s = 0")
    task_id = world.orchestrator().delegate("@say done")
    idle_closed(world, task_id)
    assert world.all_gone(timeout_s=3)


@pytest.mark.slow
def test_close_ends_running_and_settled_threads(world: World) -> None:
    orchestrator = world.orchestrator()
    for brief in ("@say done", "@gate"):
        task_id = orchestrator.delegate(brief)
        world.started(task_id)
        closed = orchestrator.dg("close", task_id)
        assert closed.code == 0, closed
        assert world.all_gone(timeout_s=3)
        sent = orchestrator.dg("send", task_id, input="again")
        assert sent.json["error"]["kind"] == "thread_ended", sent


@pytest.mark.slow
def test_queued_sends_keep_separate_results(world: World) -> None:
    orchestrator = world.orchestrator()
    first = orchestrator.delegate("@gate\n@say first")
    world.started(first)
    queued = orchestrator.dg("send", first, "--mode", "queue", input="@say second")
    second = queued.json["task_id"]
    assert second != first
    assert world.task(second).status == "starting"
    world.gate(first)
    assert world.settled(first).result == "first"
    assert world.settled(second).result == "second"
