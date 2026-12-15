import asyncio
import re

import pytest
from conftest import World, drive_turns, rss

GROWTH_BOUND = 1024 * 1024


def soak(world: World, turns: int) -> tuple[int, int]:
    """Supervisor memory growth over a block of turns after warming the allocator."""
    world.env["PYTHONTRACEMALLOC"] = "1"
    orchestrator = world.orchestrator()
    first = orchestrator.delegate("@say first")
    world.settled(first)
    supervisor = world.task(first).supervisor
    assert supervisor is not None
    warmed = asyncio.run(drive_turns(world, first, 2000))
    last = asyncio.run(drive_turns(world, warmed, turns))
    middle = rss(supervisor)
    log = world.store.thread_dir(world.task(first).thread_id) / "supervisor.log"
    live_middle = int(re.findall(r"python_live_bytes=(\d+)", log.read_text())[-1])
    asyncio.run(drive_turns(world, last, turns))
    live_end = int(re.findall(r"python_live_bytes=(\d+)", log.read_text())[-1])
    print(
        f"soak python_live_baseline={live_middle} python_live_final={live_end} "
        f"growth={live_end - live_middle}"
    )
    assert live_end - live_middle < 64 * 1024
    return middle, rss(supervisor)


@pytest.mark.slow
def test_supervisor_memory_stays_flat_over_a_short_soak(world: World) -> None:
    middle, end = soak(world, 100)
    assert end - middle < GROWTH_BOUND


@pytest.mark.perf
def test_supervisor_memory_stays_flat_over_a_long_soak(world: World) -> None:
    middle, end = soak(world, 500)
    print(
        f"soak rss_baseline={middle} rss_final={end} growth={end - middle} "
        f"bytes_per_turn={(end - middle) / 500}"
    )
    assert end - middle < GROWTH_BOUND


def test_soak_records_live_python_allocations(world: World) -> None:
    world.env["PYTHONTRACEMALLOC"] = "1"
    owner = world.orchestrator()
    task = owner.delegate("@say done")
    world.settled(task)
    log = world.store.thread_dir(world.task(task).thread_id) / "supervisor.log"
    assert "python_live_bytes=" in log.read_text()
