import json
import time
from pathlib import Path

import psutil
from conftest import World

CANARY = "dg-canary-7f3a9c2e51b04d6f"
OTHER = "dg-canary-other-0c8e47d2b9a1"


def argvs(world: World) -> list[str]:
    """Every argument of every live recorded process and its descendants."""
    found = []
    for proc in world.running():
        process = psutil.Process(proc.pid)
        for each in [process, *process.children(recursive=True)]:
            try:
                found += each.cmdline()
            except psutil.Error:
                continue
    return found


def files(*roots: Path) -> list[Path]:
    return [path for root in roots for path in root.rglob("*") if path.is_file()]


def test_a_canary_key_reaches_only_the_worker_that_needs_it_and_is_never_written(
    world: World,
) -> None:
    orchestrator = world.orchestrator(env={"DG_FAKE_API_KEY": CANARY, "OTHER_TOKEN": OTHER})
    needs = orchestrator.delegate("@env DG_FAKE_API_KEY\n@sleep 1")
    other = orchestrator.delegate("@env OTHER_TOKEN")
    deadline = time.monotonic() + 10
    while world.task(needs).status != "running":
        assert time.monotonic() < deadline
        time.sleep(0.02)
    seen = argvs(world)
    assert seen and not any(CANARY in arg or OTHER in arg for arg in seen)
    assert world.settled(needs).result == "DG_FAKE_API_KEY=set"
    assert world.settled(other).result == "OTHER_TOKEN=unset"
    outputs = [
        orchestrator.dg(*command)
        for command in (("status", needs), ("ls",), ("wait", other), ("status", "ffff"))
    ]
    assert outputs[-1].json["ok"] is False
    texts = [ran.stdout + ran.stderr for ran in outputs]
    texts += [
        path.read_bytes().decode(errors="replace") for path in files(world.root, world.runtime)
    ]
    assert any("supervisor.log" in str(path) for path in files(world.root))
    assert not [text for text in texts if CANARY in text or OTHER in text]
    assert json.dumps(world.env).count(CANARY) == 0
