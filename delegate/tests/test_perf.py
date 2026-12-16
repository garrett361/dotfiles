import asyncio
import json
import statistics
import subprocess
import sys
import time

import psutil
import pytest
from conftest import World, drive_turns, rss

REPEATS = 20
IDLE_S = 60
EVENTS = 10_000
SUPERVISORS = 8
MB = 1024 * 1024

pytestmark = pytest.mark.perf


def report(name: str, **values: object) -> None:
    print(f"perf {name} " + " ".join(f"{key}={value}" for key, value in values.items()))


def quantiles(samples: list[float]) -> dict[str, str]:
    cuts = statistics.quantiles(samples, n=10)
    return {
        "p20_ms": f"{cuts[1] * 1000:.0f}",
        "median_ms": f"{statistics.median(samples) * 1000:.0f}",
        "p80_ms": f"{cuts[7] * 1000:.0f}",
    }


def timed(argv: list[str], env: dict[str, str]) -> float:
    start = time.perf_counter()
    subprocess.run(argv, env=env, capture_output=True, check=True)
    return time.perf_counter() - start


def test_command_latency(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@say done")
    world.settled(task_id)
    dg = [sys.executable, "-m", "delegate"]
    for name, args in (("help", ["--help"]), ("status", ["status", task_id]), ("ls", ["ls"])):
        timed([*dg, *args], world.env)
        samples = [timed([*dg, *args], world.env) for _ in range(REPEATS)]
        report(f"latency_{name}", runs=REPEATS, **quantiles(samples))


def test_import_time_of_help(world: World) -> None:
    run = subprocess.run(
        [sys.executable, "-X", "importtime", "-m", "delegate", "--help"],
        env=world.env,
        capture_output=True,
        text=True,
        check=True,
    )
    rows = [line.split("|") for line in run.stderr.splitlines() if line.startswith("import time:")]
    cumulative = [(int(row[1]), row[2].strip()) for row in rows[1:]]
    top = sorted(cumulative, reverse=True)[:5]
    report("importtime_help", top=";".join(f"{name}:{us}us" for us, name in top))
    assert not {name for _, name in cumulative} & {
        "pydantic",
        "psutil",
        "jsonschema",
        "mcp",
        "asyncio",
    }


def test_supervisor_memory_idle_and_after_a_thousand_turns(world: World) -> None:
    orchestrator = world.orchestrator()
    first = orchestrator.delegate("@say first")
    world.settled(first)
    supervisor = world.task(first).supervisor
    assert supervisor is not None
    idle = rss(supervisor)
    asyncio.run(drive_turns(world, first, 1000))
    after = rss(supervisor)
    report("supervisor_rss", idle_mb=f"{idle / MB:.1f}", after_1000_turns_mb=f"{after / MB:.1f}")
    assert after - idle < 8 * MB


def test_supervisor_cpu_while_idle(world: World) -> None:
    orchestrator = world.orchestrator()
    first = orchestrator.delegate("@say first")
    world.settled(first)
    supervisor = world.task(first).supervisor
    assert supervisor is not None
    process = psutil.Process(supervisor.pid)
    before = process.cpu_times()
    time.sleep(IDLE_S)
    after = process.cpu_times()
    used = after.user + after.system - before.user - before.system
    report("supervisor_idle_cpu", seconds=IDLE_S, cpu_s=f"{used:.3f}")
    assert used < 0.5


def test_event_throughput(world: World) -> None:
    orchestrator = world.orchestrator()
    start = time.perf_counter()
    task_id = orchestrator.delegate(f"@burst {EVENTS}")
    world.settled(task_id, timeout_s=120)
    elapsed = time.perf_counter() - start
    report(
        "events",
        count=EVENTS,
        seconds=f"{elapsed:.2f}",
        per_s=f"{EVENTS / elapsed:.0f}",
        per_event_us=f"{elapsed / EVENTS * 1e6:.0f}",
    )


def test_memory_of_concurrent_supervisors(world: World) -> None:
    orchestrator = world.orchestrator()
    task_ids = [orchestrator.delegate("@sleep 30") for _ in range(SUPERVISORS)]
    deadline = time.monotonic() + 20
    while any(world.task(task_id).status != "running" for task_id in task_ids):
        assert time.monotonic() < deadline
        time.sleep(0.05)
    supervisors = [world.task(task_id).supervisor for task_id in task_ids]
    total = sum(rss(proc) for proc in supervisors if proc is not None)
    workers = sum(
        rss(proc)
        for path in world.store.threads_dir.iterdir()
        for proc in world.store.procs(path.name)
    )
    report(
        "concurrent_supervisors",
        count=SUPERVISORS,
        supervisors_mb=f"{total / MB:.1f}",
        per_supervisor_mb=f"{total / SUPERVISORS / MB:.1f}",
        fake_workers_mb=f"{workers / MB:.1f}",
    )


def test_delegate_returns_within_one_second_at_p80(world: World) -> None:
    orchestrator = world.orchestrator()
    samples = []
    for _ in range(REPEATS):
        started = time.perf_counter()
        task_id = orchestrator.delegate("@gate")
        samples.append(time.perf_counter() - started)
        assert orchestrator.dg("close", task_id).code == 0
    report("delegate", **quantiles(samples))
    assert statistics.quantiles(samples, n=10)[7] < 1.0


def test_ls_with_many_running_tasks_and_long_logs(world: World) -> None:
    from dataclasses import replace

    from test_store import created

    from delegate.store import proc_ref
    from delegate.types import Note, ToolCall

    store = world.store
    ids = []
    for index in range(8):
        task = created(store, supervisor=proc_ref())
        store.save(replace(task, status="running", last_event_at=time.time()))
        store.append_event(task.thread_id, Note(text=f"note {index}"), task.id)
        for _ in range(3000):
            store.append_event(
                task.thread_id, ToolCall(turn_id="t1", name="Read", summary="x" * 100), task.id
            )
        ids.append(task.id)
    sizes = [
        (store.thread_dir(store.task(task_id).thread_id) / "events.jsonl").stat().st_size
        for task_id in ids
    ]
    start = time.perf_counter()
    ran = subprocess.run(
        [sys.executable, "-m", "delegate", "ls", "--all", "--json"],
        env=world.env,
        capture_output=True,
        text=True,
        check=True,
    )
    elapsed = time.perf_counter() - start
    rows = {row["task_id"]: row for row in json.loads(ran.stdout)["tasks"]}
    assert all(rows[task_id]["note"] == f"note {index}" for index, task_id in enumerate(ids))
    report(
        "ls_notes",
        tasks=len(ids),
        log_kb=sum(sizes) // 1024,
        wall_ms=f"{elapsed * 1000:.0f}",
    )
