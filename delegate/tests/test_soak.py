import asyncio

import pytest
from conftest import World, drive_turns, rss

GROWTH_BOUND = 1024 * 1024


def soak(world: World, turns: int) -> tuple[int, int]:
    """Supervisor memory growth over a block of turns after warming the allocator."""
    orchestrator = world.orchestrator()
    first = orchestrator.delegate("@say first")
    world.settled(first)
    supervisor = world.task(first).supervisor
    assert supervisor is not None
    warmed = asyncio.run(drive_turns(world, first, 500))
    last = asyncio.run(drive_turns(world, warmed, turns))
    middle = rss(supervisor)
    asyncio.run(drive_turns(world, last, turns))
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
