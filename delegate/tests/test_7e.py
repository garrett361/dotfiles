import os
import signal

from conftest import World

from delegate.store import is_running


def test_restart_recovers_every_queued_task_in_order(world: World) -> None:
    owner = world.orchestrator()
    first = owner.delegate("@gate")
    world.started(first)
    queued = [
        owner.dg("send", first, "--mode", "queue", input=f"@say queued-{i}").json["task_id"]
        for i in range(3)
    ]
    supervisor = world.task(first).supervisor
    assert supervisor is not None
    os.kill(supervisor.pid, signal.SIGKILL)
    world.until(lambda: not is_running(supervisor))
    later = owner.dg("send", first, "--mode", "queue", input="@say later")
    assert later.code == 0, later
    world.settled(later.json["task_id"])
    assert [world.task(task).result for task in queued] == [f"queued-{i}" for i in range(3)]
    times = [world.task(task).finished_at for task in queued]
    assert all(value is not None for value in times)
    assert times == sorted(times)


def test_top_level_help_starts_with_workflow_guide() -> None:
    from delegate.cli import build_parser

    help_text = build_parser().format_help()
    assert help_text.index("Before your first delegation") < help_text.index("usage:")
    assert "dg send ID" in help_text


def test_mcp_capabilities_returns_the_same_workflow_guide(world: World) -> None:
    import asyncio

    from test_mcp import call, connected

    from delegate.cli import build_parser

    async def scenario() -> dict:
        async with connected(world) as client:
            return await call(client, "capabilities")

    result = asyncio.run(scenario())
    assert result["guide"] in build_parser().format_help()
    assert "dg send ID" in result["guide"]
