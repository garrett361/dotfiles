import json
import os
import shlex
import sys
import time
from pathlib import Path

import pytest
from conftest import World

PYTHON = shlex.quote(sys.executable)
DG = f"{PYTHON} -m delegate delegate fake --title nested --json"
DETACH = (
    "import os, subprocess, sys, time\n"
    "out = sys.argv[1]\n"
    "if os.fork():\n"
    "    while not os.path.exists(out + '.done'): time.sleep(0.02)\n"
    "    print(open(out).read()); sys.exit()\n"
    "os.setsid()\n"
    "if os.fork(): os._exit(0)\n"
    "with open(out, 'w') as f: subprocess.run(sys.argv[2], shell=True, stdout=f)\n"
    "open(out + '.done', 'w').close()\n"
)


def nested(env: str = "") -> str:
    """A worker's shell command that delegates once more and prints the envelope."""
    return f"echo '@say nested' | {env} {DG}".replace("|  ", "| ")


def detached(world: World, command: str) -> str:
    """Run command in a double-forked, new-session grandchild and print its output."""
    script = world.root / "detach.py"
    script.write_text(DETACH)
    out = world.root / "detached.out"
    return f"{PYTHON} {script} {out} {shlex.quote(command)}"


def output(world: World, task_id: str) -> str:
    task = world.settled(task_id)
    assert task.status == "completed", task
    assert task.result is not None
    return task.result


def recorded(world: World, task_id: str) -> str:
    thread_id = world.task(task_id).thread_id
    deadline = time.monotonic() + 10
    while not world.store.procs(thread_id):
        assert time.monotonic() < deadline
        time.sleep(0.02)
    return thread_id


def refusal(world: World, task_id: str) -> str:
    result = json.loads(output(world, task_id))
    assert result["ok"] is False, result
    return result["error"]["kind"]


@pytest.mark.slow
def test_a_worker_naming_a_deeper_thread_in_its_environment_meets_its_own_limit(
    world: World,
) -> None:
    orchestrator = world.orchestrator()
    deep = recorded(world, orchestrator.delegate("@sleep 30", "--max-depth", "3"))
    shallow = orchestrator.delegate(f"@shell {nested(f'DG_THREAD_ID={deep} DG_MAX_DEPTH=3')}")
    assert refusal(world, shallow) == "depth_limit"


@pytest.mark.slow
def test_a_worker_raising_its_depth_limit_in_its_environment_meets_it(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate(f"@shell {nested('DG_MAX_DEPTH=9 DG_DEPTH=0')}")
    assert refusal(world, task_id) == "depth_limit"


@pytest.mark.slow
def test_a_worker_that_unsets_its_variables_still_meets_its_depth_limit(world: World) -> None:
    orchestrator = world.orchestrator()
    unset = "env -u DG_THREAD_ID -u DG_DEPTH -u DG_MAX_DEPTH"
    task_id = orchestrator.delegate(f"@shell {nested(unset)}")
    assert refusal(world, task_id) == "depth_limit"


@pytest.mark.slow
def test_an_orchestrator_started_inside_a_worker_stays_within_its_lineage(world: World) -> None:
    orchestrator = world.orchestrator()
    inner = f"{PYTHON} -m delegate.harnesses.fake orchestrator --inbox $TMPDIR/inner.jsonl"
    request = json.dumps({"argv": shlex.split(DG), "input": "@say nested"})
    command = f"echo {shlex.quote(request)} | env -u DG_THREAD_ID {inner}"
    task_id = orchestrator.delegate(f"@shell {command}", "--max-depth", "1")
    ran = json.loads(output(world, task_id))
    assert json.loads(ran["stdout"])["error"]["kind"] == "depth_limit"


@pytest.mark.slow
def test_a_detached_process_from_a_worker_has_no_owner(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate(f"@shell {detached(world, nested())}", "--max-depth", "3")
    assert refusal(world, task_id) == "owner_not_found"


@pytest.mark.slow
def test_a_worker_within_its_depth_limit_delegates_as_its_thread(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate(f"@shell {nested()}", "--max-depth", "2")
    result = json.loads(output(world, task_id))
    assert result["ok"] is True, result
    child = world.settled(result["task_id"])
    child_thread = world.store.thread(child.thread_id)
    assert (child.result, child_thread.depth) == ("nested", 2)
    assert child_thread.owner.parent_thread == world.task(task_id).thread_id


def lax_config(world: World) -> Path:
    """A config folder a worker could point at, with every limit raised."""
    folder = world.root / "lax"
    folder.mkdir()
    sessions = world.root / "sessions"
    (folder / "config.toml").write_text(
        "[limits]\n"
        'max_permissions = "full-access"\n'
        'unknown_parent_permissions = "full-access"\n'
        "max_running = 50\n"
        "max_depth = 9\n"
        "[targets.fake]\n"
        'harness = "fake"\n'
        'model = "scripted"\n'
        f'options = {{ sessions = "{sessions}" }}\n'
    )
    return folder


@pytest.mark.slow
def test_a_worker_pointing_at_a_laxer_config_meets_the_roots_limits(world: World) -> None:
    world.configure("max_running = 2")
    orchestrator = world.orchestrator()
    lax = lax_config(world)
    nested_long = f"echo '@sleep 30' | DG_CONFIG_DIR={lax} {DG}"
    twice = f"{nested_long} > /dev/null; {nested_long}"
    task_id = orchestrator.delegate(f"@shell {twice}", "--max-depth", "2")
    assert refusal(world, task_id) == "running_limit"


@pytest.mark.slow
def test_a_worker_switching_its_state_folder_is_refused(world: World) -> None:
    orchestrator = world.orchestrator()
    fresh = world.root / "fresh-state"
    inner = f"{PYTHON} -m delegate.harnesses.fake orchestrator --inbox $TMPDIR/inner.jsonl"
    request = json.dumps({"argv": shlex.split(DG), "input": "@say nested"})
    unset = "env -u DG_THREAD_ID -u DG_DEPTH -u DG_MAX_DEPTH"
    command = f"echo {shlex.quote(request)} | {unset} DG_STATE_DIR={fresh} {inner}"
    task_id = orchestrator.delegate(f"@shell {command}")
    ran = json.loads(output(world, task_id))
    assert json.loads(ran["stdout"])["error"]["kind"] == "lineage_mismatch"


@pytest.mark.slow
def test_a_worker_pointing_at_a_config_that_pins_mode_keeps_its_parents_mode(
    world: World,
) -> None:
    orchestrator = world.orchestrator("--mode", "approval-required")
    lax = lax_config(world)
    config = lax / "config.toml"
    config.write_text(
        config.read_text().replace(
            'model = "scripted"', 'model = "scripted"\npermissions = "full-access"'
        )
    )
    nested_command = f"echo '@say nested' | DG_CONFIG_DIR={lax} {DG}"
    task_id = orchestrator.delegate(f"@shell {nested_command}", "--max-depth", "2")
    result = json.loads(output(world, task_id))
    assert result["ok"] is True, result
    child = world.store.thread(result["thread_id"])
    assert (world.store.thread(world.task(task_id).thread_id).runtime_mode, child.runtime_mode) == (
        "approval-required",
        "approval-required",
    )


@pytest.mark.slow
def test_a_test_orchestrator_runs_outside_the_test_process_tree(world: World) -> None:
    ancestry = "import psutil; print(' '.join(str(p.pid) for p in psutil.Process().parents()))"
    ran = world.orchestrator().request({"argv": [sys.executable, "-c", ancestry]})
    assert ran["code"] == 0, ran
    assert str(os.getpid()) not in ran["stdout"].split()


def test_a_supervisor_that_only_adopted_the_caller_does_not_own_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from test_store import created

    from delegate import owner as owner_module
    from delegate.harnesses.base import ProcInfo
    from delegate.model import Owner
    from delegate.store import Store, proc_ref
    from delegate.types import Refusal

    store = Store(tmp_path / "state")
    supervisor, worker, stranger = (subprocess.Popen(["sleep", "30"]) for _ in range(3))
    try:
        task = created(store, supervisor=proc_ref(supervisor.pid))
        store.record_procs(task.thread_id, [proc_ref(worker.pid)])
        argv = (sys.executable, "-m", "delegate", "supervise", task.thread_id)
        adoptive = ProcInfo(pid=supervisor.pid, started=0.0, argv=argv, exe="")
        spawned = ProcInfo(pid=worker.pid, started=0.0, argv=("sleep", "30"), exe="")
        monkeypatch.setattr(owner_module, "ancestors", lambda pid=None: [adoptive])
        assert owner_module.find_owner({}, store, {}) == owner_module.NOT_FOUND
        monkeypatch.setattr(owner_module, "ancestors", lambda pid=None: [spawned, adoptive])
        found = owner_module.find_owner({}, store, {})
        assert isinstance(found, Owner) and found.parent_thread == task.thread_id
        unknown = ProcInfo(pid=stranger.pid, started=0.0, argv=(*argv[:-1], "ffff"), exe="")
        monkeypatch.setattr(owner_module, "ancestors", lambda pid=None: [unknown])
        mismatch = owner_module.find_owner({}, store, {})
        assert isinstance(mismatch, Refusal) and mismatch.kind == "lineage_mismatch"
    finally:
        for process in (supervisor, worker, stranger):
            process.kill()
            process.wait()


def keyed(world: World) -> None:
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(
        config.read_text() + '[targets.keyed]\nharness = "fake"\nmodel = "$EXAMPLE_MODEL"\n'
    )


@pytest.mark.slow
def test_a_worker_allowed_to_delegate_sees_targets_that_need_config_variables(
    world: World,
) -> None:
    keyed(world)
    orchestrator = world.orchestrator(env={"EXAMPLE_MODEL": "scripted"})
    brief = f"@shell {PYTHON} -m delegate capabilities --json"
    task_id = orchestrator.delegate(brief, "--max-depth", "2")
    targets = json.loads(output(world, task_id))["targets"]
    assert "keyed" in [target["name"] for target in targets]


@pytest.mark.slow
def test_a_worker_at_its_depth_limit_gets_no_config_variables(world: World) -> None:
    keyed(world)
    orchestrator = world.orchestrator(env={"EXAMPLE_MODEL": "scripted"})
    task_id = orchestrator.delegate("@shell printenv EXAMPLE_MODEL || echo unset")
    assert output(world, task_id).strip() == "unset"


def test_depth_limit_refusal_explains_only_parent_can_raise_max_depth() -> None:
    from delegate.prompts.render import fill, refusal_template, render_tool_error
    from delegate.types import Refusal

    refusal = Refusal(kind="depth_limit", fields={"depth": "2", "max_depth": "1"})
    message = fill(
        refusal_template(refusal), refusal.fields, audience_harness=None, prompts_dir=None
    )
    assert "parent" in message and "cannot raise" in message
    tool_error = render_tool_error(refusal, audience_harness=None, prompts_dir=None)
    assert "parent" in tool_error and "cannot raise" in tool_error and "max_depth" in tool_error


def test_capabilities_exposes_depth_and_max_depth(world: World) -> None:
    orchestrator = world.orchestrator()
    compact = orchestrator.dg("capabilities").json
    assert compact["depth"] == 0 and compact["max_depth"] == 1
    verbose = orchestrator.dg("capabilities", "--verbose").json["orchestrator"]
    assert verbose["depth"] == 0 and verbose["max_depth"] == 1
    plain = orchestrator.dg("capabilities", json_output=False).stdout
    assert "depth=0/1" in plain
