import subprocess
import sys
import time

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
        await asyncio.sleep(0.2)

asyncio.run(main())
"""


def idle_closed(world: World, task_id: str) -> None:
    """Wait for the task to settle and its supervisor to close the idle session and exit."""
    world.settled(task_id)
    deadline = time.monotonic() + 15
    while (supervisor := world.task(task_id).supervisor) and is_running(supervisor):
        assert time.monotonic() < deadline
        time.sleep(0.05)


def test_a_send_after_an_idle_close_resumes_the_session(world: World) -> None:
    world.configure("idle_close_s = 1")
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@say one")
    idle_closed(world, task_id)
    ran = orchestrator.dg("send", task_id, input="no directives")
    assert ran.json["delivery"] == "started", ran
    follow_up = world.settled(ran.json["task_id"])
    assert follow_up.result == "turns=2"


def test_a_send_racing_an_idle_close_resumes_the_session(world: World) -> None:
    world.configure("idle_close_s = 1")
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
