import json
import time
from collections import Counter

import pytest
from conftest import Orchestrator, World


def parallel(orchestrator: Orchestrator, briefs: list[str], *flags: str) -> list[dict]:
    """Run one dg start per brief at once under one owner; their envelopes in any order."""
    pids = {
        orchestrator.background("start", "fake", "--title", "p", *flags, input=brief)
        for brief in briefs
    }
    deadline = time.monotonic() + 60
    while len(finished := background_results(orchestrator, pids)) < len(pids):
        assert time.monotonic() < deadline
        time.sleep(0.02)
    return [json.loads(entry["stdout"] or entry["stderr"]) for entry in finished]


def background_results(orchestrator: Orchestrator, pids: set[int]) -> list[dict]:
    return [entry for entry in orchestrator.inbox() if entry.get("background") in pids]


def kinds(envelopes: list[dict]) -> Counter[str]:
    return Counter(found.get("kind", "ok") for found in envelopes)


@pytest.mark.slow
def test_parallel_delegations_respect_max_running(world: World) -> None:
    world.configure("max_running = 3")
    orchestrator = world.orchestrator()
    envelopes = parallel(orchestrator, ["@gate"] * 6)
    assert kinds(envelopes) == Counter({"ok": 3, "running_limit": 3})


@pytest.mark.slow
def test_parallel_delegations_respect_the_spend_limit(world: World) -> None:
    world.configure("max_cost_usd = 1.0")
    orchestrator = world.orchestrator()
    spender = orchestrator.delegate("@usage 2000000 0")
    assert world.settled(spender).usage.cost_usd == 2.0
    envelopes = parallel(orchestrator, ["@say late"] * 4)
    assert kinds(envelopes) == Counter({"budget_exceeded": 4})


@pytest.mark.slow
def test_parallel_delegations_never_collide_on_ids(world: World) -> None:
    world.configure("max_running = 32")
    orchestrator = world.orchestrator()
    envelopes = parallel(orchestrator, [f"@say {i}" for i in range(12)])
    assert kinds(envelopes) == Counter({"ok": 12})
    assert len({found["task_id"] for found in envelopes}) == 12
    assert len({found["task_id"].rpartition(".")[0] for found in envelopes}) == 12
    assert {world.settled(found["task_id"]).result for found in envelopes} == {
        str(i) for i in range(12)
    }


@pytest.mark.slow
def test_a_repeated_request_id_yields_one_task(world: World) -> None:
    orchestrator = world.orchestrator()
    envelopes = parallel(orchestrator, ["@say once"] * 5, "--request-id", "build-7")
    assert kinds(envelopes) == Counter({"ok": 5})
    assert len({found["task_id"] for found in envelopes}) == 1
    assert len(world.store.tasks().tasks) == 1
    assert len(list(world.store.threads_dir.iterdir())) == 1


@pytest.mark.slow
def test_group_launch_returns_both_ids_before_either_finishes(world: World) -> None:
    owner = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    launched = owner.dg("start", "fake", "fake", "--group", "pair", input="@gate")
    first, second = [row["task_id"] for row in launched.records]
    assert first != second
    assert owner.dg("wait", "--group", "pair", "--timeout", "0.01s").code == 4
    for task_id in (first, second):
        world.started(task_id)
        world.gate(task_id)
        waited = owner.dg("wait", "--group", "pair")
        assert [row["task_id"] for row in waited.records] == [task_id]
    assert owner.dg("wait", "--group", "pair", "--all").code == 0
