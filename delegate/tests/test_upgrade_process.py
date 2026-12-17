import io
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from dataclasses import dataclass, replace
from pathlib import Path

import psutil
import pytest
from conftest import Orchestrator, Ran, World

import delegate
from delegate.control import CONTROL_VERSION, SendRequest, build_id, encode
from delegate.owner import lineage
from delegate.store import is_running
from delegate.types import ProcRef

PACKAGE = Path(delegate.__file__).resolve().parent
PROJECT = PACKAGE.parent
LAUNCH = """
import os
import runpy
import sys

project = sys.argv[1]
cwd = sys.argv[2]
args = sys.argv[3:]
os.chdir(cwd)
sys.path.insert(0, project)
os.environ["PYTHONPATH"] = project
sys.argv = ["delegate", *args]
runpy.run_module("delegate", run_name="__main__", alter_sys=True)
"""
PARSE_REQUEST = """
import json
import sys

sys.path.insert(0, sys.argv[1])
from delegate.control import request_adapter

record = json.loads(sys.argv[2])
record.pop("protocol_version", None)
request_adapter().validate_python(record)
"""
REFUSED = (
    "                import os as _TestOs\n"
    '                _TestPath = _TestOs.environ.get("DG_TEST_REFUSED")\n'
    "                if _TestPath:\n"
    '                    with open(_TestPath, "a") as _TestFile:\n'
    '                        _TestFile.write("refused\\n")\n'
)
MARKER = """
import sys as _TestSystem
with open({path!r}, "a") as _TestMarker:
    _TestMarker.write(" ".join(_TestSystem.argv) + "\\n")
"""
SETTLE_S = 20.0
STOP_S = 20.0
GIT_TIMEOUT_S = 30.0


@dataclass(frozen=True, kw_only=True, slots=True)
class Build:
    project: Path
    marker: Path


class Builds:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.work = root / "work"
        self.work.mkdir(parents=True)

    def copy(
        self,
        name: str,
        *,
        protocol: int | None = None,
        can_resume: bool | None = None,
    ) -> Build:
        project = self.root / name
        package = project / "delegate"
        shutil.copytree(PACKAGE, package, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        marker = project / "imported"
        init = package / "__init__.py"
        init.write_text(init.read_text() + MARKER.format(path=str(marker)))
        control = package / "control.py"
        text = control.read_text()
        if protocol is not None:
            text, changes = re.subn(
                r"^CONTROL_VERSION = \d+$",
                f"CONTROL_VERSION = {protocol}",
                text,
                flags=re.MULTILINE,
            )
            assert changes == 1, text
        refused = "                writer.write(encode(version_refusal()))"
        assert text.count(refused) == 1
        text = text.replace(refused, REFUSED + "\n" + refused)
        text = f"{text.rstrip()}\n\nTEST_BUILD_MARKER = {name!r}\n"
        control.write_text(text)
        if can_resume is not None:
            fake = package / "harnesses" / "fake.py"
            source = fake.read_text()
            assert source.count("can_resume=True,") == 1
            fake.write_text(source.replace("can_resume=True,", f"can_resume={can_resume},"))
        return Build(project=project, marker=marker)


PREVIOUS_COMMIT = "4d1a1186c1fd5b447d28bd2ea83bbf09c3a9b52d"
PREVIOUS_ENV = "DG_TEST_PREVIOUS_PROJECT"
UNAVAILABLE = (
    "the previous build is unavailable: this checkout has no git history for "
    f"{PREVIOUS_COMMIT}. Export a copy and point {PREVIOUS_ENV} at the extracted project "
    "folder, the one containing delegate/__init__.py, for example:\n"
    "  previous=$(mktemp -d)\n"
    f'  git archive {PREVIOUS_COMMIT} delegate/delegate | tar -x -C "$previous"\n'
    f'  export {PREVIOUS_ENV}="$previous/delegate"\n'
    "snapshot gates export the previous build this way before the slow suite"
)


def previous_project(root: Path) -> Path:
    """The previous build's project, resolved absolute: DG_TEST_PREVIOUS_PROJECT or git."""
    found = os.environ.get(PREVIOUS_ENV)
    if found is not None:
        project = Path(found).expanduser().resolve()
        if not (project / "delegate" / "__init__.py").is_file():
            pytest.fail(f"{PREVIOUS_ENV} has no delegate/__init__.py: {project}", pytrace=False)
        return previous_build(project)
    try:
        top = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=PROJECT,
            capture_output=True,
            check=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
        ).stdout.strip()
        archived = subprocess.run(
            ["git", "archive", PREVIOUS_COMMIT, "delegate/delegate"],
            cwd=top,
            capture_output=True,
            check=True,
            timeout=GIT_TIMEOUT_S,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        pytest.fail(UNAVAILABLE, pytrace=False)
    folder = root / "previous"
    with tarfile.open(fileobj=io.BytesIO(archived.stdout)) as archive:
        archive.extractall(folder, filter="data")
    return previous_build(folder / "delegate")


def previous_build(project: Path) -> Path:
    """project, refused when it is the installed build rather than the previous one."""
    if build_id(project / "delegate") == build_id():
        pytest.fail(f"the previous build at {project} is the installed build", pytrace=False)
    return project


def argv(project: Path, work: Path, *args: str) -> list[str]:
    return [sys.executable, "-c", LAUNCH, str(project), str(work), *args, "--json"]


def run(
    orchestrator: Orchestrator,
    build: Build | Path,
    work: Path,
    *args: str,
    input: str | None = None,
) -> Ran:
    project = build.project if isinstance(build, Build) else build
    if isinstance(build, Path) and build != PROJECT:
        config = work / "previous-config"
        if not config.exists():
            config.mkdir()
            source = Path(orchestrator.world.env["DG_CONFIG_DIR"]) / "config.toml"
            (config / "config.toml").write_text(
                source.read_text()
                .replace("max_permissions", "max_mode")
                .replace("unknown_parent_permissions", "default_runtime_mode")
            )
        args = ("--config-dir", str(config), *args)
    answer = orchestrator.request({"argv": argv(project, work, *args), "input": input})
    return Ran(code=answer["code"], stdout=answer["stdout"], stderr=answer["stderr"])


def background(
    orchestrator: Orchestrator,
    build: Build | Path,
    work: Path,
    *args: str,
    input: str | None = None,
) -> int:
    project = build.project if isinstance(build, Build) else build
    answer = orchestrator.request(
        {"argv": argv(project, work, *args), "input": input, "background": True}
    )
    return int(answer["pid"])


def finished(orchestrator: Orchestrator, pid: int, timeout_s: float = SETTLE_S) -> Ran:
    deadline = time.monotonic() + timeout_s
    while True:
        for row in orchestrator.inbox():
            if row.get("background") == pid:
                return Ran(code=row["code"], stdout=row["stdout"], stderr=row.get("stderr", ""))
        assert time.monotonic() < deadline, pid
        time.sleep(0.02)


def supervisor(world: World, task_id: str) -> ProcRef:
    found = world.task(task_id).supervisor
    assert found is not None
    return found


def upgraded(world: World, task_id: str, old: ProcRef, timeout_s: float = SETTLE_S) -> ProcRef:
    deadline = time.monotonic() + timeout_s
    while True:
        found = world.task(task_id).supervisor
        if found is not None and found.pid != old.pid:
            return found
        assert time.monotonic() < deadline, (old, found)
        time.sleep(0.02)


def refusal(ran: Ran) -> dict:
    assert ran.code == 5, ran
    envelope = ran.json
    assert envelope["ok"] is False, envelope
    found = envelope["error"]
    assert isinstance(found, dict)
    return found


def supervised(build: Build) -> bool:
    if not build.marker.exists():
        return False
    return any("supervise" in line for line in build.marker.read_text().splitlines())


def starts_new_task(error: dict) -> bool:
    return "delegate" in str(error["next"]).lower()


@pytest.mark.slow
def test_idle_resumable_thread_upgrades_under_a_new_protocol(world: World) -> None:
    builds = Builds(world.root / "builds")
    old = builds.copy("old-protocol", protocol=CONTROL_VERSION + 1)
    owner = world.orchestrator()
    first = run(owner, old, builds.work, "delegate", "fake", "--title", "idle", input="@say first")
    assert first.code == 0, first
    task_id = first.json["task_id"]
    assert world.settled(task_id).result == "first"
    previous = supervisor(world, task_id)
    assert supervised(old)

    sent = run(owner, PROJECT, builds.work, "send", task_id, input="@say second")

    assert sent.code == 0, sent
    follow_up = sent.json["task_id"]
    settled = world.settled(follow_up)
    assert settled.status == "completed"
    assert settled.result == "second"
    assert settled.thread_id == world.task(task_id).thread_id
    current = upgraded(world, follow_up, previous)
    assert current.pid != previous.pid
    world.until(lambda: not is_running(previous), timeout_s=STOP_S)


@pytest.mark.slow
def test_idle_thread_that_cannot_resume_is_refused_with_a_new_task(world: World) -> None:
    builds = Builds(world.root / "builds")
    old = builds.copy("old-protocol", protocol=CONTROL_VERSION + 1)
    current = builds.copy("current-no-resume", can_resume=False)
    owner = world.orchestrator()
    first = run(owner, old, builds.work, "delegate", "fake", "--title", "idle", input="@say first")
    assert first.code == 0, first
    task_id = first.json["task_id"]
    assert world.settled(task_id).result == "first"
    previous = supervisor(world, task_id)
    count = len(world.store.tasks().tasks)

    refused = run(owner, current, builds.work, "send", task_id, input="@say second")

    error = refusal(refused)
    message = str(error["message"]).lower()
    assert "build" in message
    assert "resume" in message
    assert starts_new_task(error)
    assert len(world.store.tasks().tasks) == count
    assert world.task(task_id).status == "completed"
    assert is_running(previous)
    assert current.marker.exists()


@pytest.mark.slow
def test_running_task_under_a_new_protocol_waits_then_upgrades(world: World) -> None:
    builds = Builds(world.root / "builds")
    old = builds.copy("old-protocol", protocol=CONTROL_VERSION + 1)
    refused = world.root / "refused"
    owner = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1", "DG_TEST_REFUSED": str(refused)})
    first = run(
        owner, old, builds.work, "delegate", "fake", "--title", "run", input="@gate\n@say done"
    )
    assert first.code == 0, first
    task_id = first.json["task_id"]
    world.started(task_id)
    previous = supervisor(world, task_id)

    waiting = background(owner, PROJECT, builds.work, "wait", task_id)
    world.until(lambda: refused.exists())
    assert is_running(previous)
    assert world.task(task_id).supervisor is not None
    assert world.task(task_id).supervisor.pid == previous.pid
    world.gate(task_id)
    ran = finished(owner, waiting)

    assert ran.code == 0, ran
    task = ran.json["tasks"][0]
    assert task["status"] == "completed"
    assert task["result"] == "done"
    current = upgraded(world, task_id, previous)
    assert current.pid != previous.pid
    world.until(lambda: not is_running(previous), timeout_s=STOP_S)


@pytest.mark.parametrize(
    ("brief", "action"),
    [
        ("@ask need", "answer"),
        ("@approve deploy", "approve"),
        ("@approve deploy", "deny"),
        ("@gate", "steer"),
    ],
)
@pytest.mark.slow
def test_control_requests_on_a_running_new_protocol_are_refused(
    world: World, brief: str, action: str
) -> None:
    builds = Builds(world.root / "builds")
    old = builds.copy("old-protocol", protocol=CONTROL_VERSION + 1)
    owner = world.orchestrator()
    first = run(owner, old, builds.work, "delegate", "fake", "--title", action, input=brief)
    assert first.code == 0, first
    task_id = first.json["task_id"]
    world.started(task_id)
    if action != "steer":
        world.until(lambda: world.task(task_id).pending)
    previous = supervisor(world, task_id)

    if action == "answer":
        ran = run(owner, PROJECT, builds.work, "answer", task_id, input="fine")
    elif action in ("approve", "deny"):
        ran = run(owner, PROJECT, builds.work, action, task_id)
    else:
        ran = run(owner, PROJECT, builds.work, "send", task_id, "--delivery", "steer", input="hint")

    error = refusal(ran)
    assert error["kind"] == "control_version", error
    assert "wait" in error["next"], error
    assert is_running(previous)
    assert world.task(task_id).status in ("running", "waiting")


@pytest.mark.parametrize("action", ["cancel", "close"])
@pytest.mark.slow
def test_cancel_and_close_refuse_a_busy_mismatched_supervisor(world: World, action: str) -> None:
    builds = Builds(world.root / "builds")
    old = previous_project(world.root)
    owner = world.orchestrator()
    first = run(owner, old, builds.work, "delegate", "fake", "--title", action, input="@gate")
    assert first.code == 0, first
    task_id = first.json["task_id"]
    world.started(task_id)
    previous = supervisor(world, task_id)

    ran = run(owner, PROJECT, builds.work, action, task_id)

    error = refusal(ran)
    assert error["kind"] == "control_version" and "wait" in error["next"]
    assert world.task(task_id).status == "running"
    assert is_running(previous)
    world.gate(task_id)
    assert world.settled(task_id).status == "completed"


@pytest.mark.slow
def test_idle_thread_upgrades_when_only_the_build_differs(world: World) -> None:
    builds = Builds(world.root / "builds")
    old = builds.copy("old-build")
    owner = world.orchestrator()
    first = run(owner, old, builds.work, "delegate", "fake", "--title", "idle", input="@say first")
    assert first.code == 0, first
    task_id = first.json["task_id"]
    assert world.settled(task_id).result == "first"
    previous = supervisor(world, task_id)
    assert supervised(old)

    sent = run(owner, PROJECT, builds.work, "send", task_id, input="@say second")

    assert sent.code == 0, sent
    follow_up = sent.json["task_id"]
    assert world.settled(follow_up).result == "second"
    current = upgraded(world, follow_up, previous)
    assert current.pid != previous.pid
    world.until(lambda: not is_running(previous), timeout_s=STOP_S)


@pytest.mark.slow
def test_running_thread_stays_on_the_old_build_when_only_it_differs(world: World) -> None:
    builds = Builds(world.root / "builds")
    old = builds.copy("old-build")
    owner = world.orchestrator()
    first = run(
        owner,
        old,
        builds.work,
        "delegate",
        "fake",
        "--title",
        "run",
        input="@ask need\n@gate\n@say done",
    )
    assert first.code == 0, first
    task_id = first.json["task_id"]
    world.started(task_id)
    world.until(lambda: world.task(task_id).pending)
    previous = supervisor(world, task_id)

    answered = run(owner, PROJECT, builds.work, "answer", task_id, input="fine")
    assert answered.code == 0, answered
    steered = run(owner, PROJECT, builds.work, "send", task_id, "--delivery", "steer", input="hint")
    assert steered.code == 0, steered
    world.gate(task_id)
    settled = world.settled(task_id)

    assert settled.status == "completed"
    assert "done" in (settled.result or "")
    assert "hint" in (settled.result or "")
    assert world.task(task_id).supervisor is not None
    assert world.task(task_id).supervisor.pid == previous.pid
    assert is_running(previous)


def test_previous_project_fails_closed_without_the_previous_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(PREVIOUS_ENV, raising=False)
    gitless = tmp_path / "gitless"
    gitless.mkdir()
    monkeypatch.setattr(sys.modules[__name__], "PROJECT", gitless)
    with pytest.raises(pytest.fail.Exception, match="DG_TEST_PREVIOUS_PROJECT"):
        previous_project(tmp_path)


def test_previous_project_uses_an_exported_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exported = Builds(tmp_path).copy("exported")
    monkeypatch.setenv(PREVIOUS_ENV, str(exported.project))
    assert previous_project(tmp_path / "unused") == exported.project


def test_previous_project_resolves_a_relative_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exported = Builds(tmp_path).copy("exported")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(PREVIOUS_ENV, "exported")
    assert previous_project(tmp_path / "unused") == exported.project.resolve()


def test_previous_project_refuses_the_installed_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(PREVIOUS_ENV, str(PROJECT))
    with pytest.raises(pytest.fail.Exception, match="installed build"):
        previous_project(tmp_path)


def test_previous_project_refuses_a_folder_without_the_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(PREVIOUS_ENV, str(tmp_path))
    with pytest.raises(pytest.fail.Exception, match=r"delegate/__init__.py"):
        previous_project(tmp_path)


@pytest.mark.slow
def test_a_v4_send_is_not_a_valid_previous_request(world: World) -> None:
    previous = previous_project(world.root)
    line = encode(SendRequest(task_id="a41c", text="hello", delivery="queue")).decode()
    parsed = subprocess.run(
        [sys.executable, "-c", PARSE_REQUEST, str(previous), line],
        cwd=world.root,
        capture_output=True,
        text=True,
        timeout=GIT_TIMEOUT_S,
    )
    assert parsed.returncode != 0 and "ValidationError" in parsed.stderr


@pytest.mark.slow
def test_a_previous_cli_reads_records_the_new_build_wrote(world: World) -> None:
    builds = Builds(world.root / "builds")
    previous = previous_project(world.root)
    owner = world.orchestrator()
    fresh = run(
        owner, PROJECT, builds.work, "delegate", "fake", "--title", "new", input="@say fresh"
    )
    assert fresh.code == 0, fresh
    task_id = fresh.json["task_id"]
    assert world.settled(task_id).result == "fresh"

    listed = run(owner, previous, builds.work, "ls", "--all")
    assert listed.code == 0, listed
    assert task_id in {row["task_id"] for row in listed.json["tasks"]}
    assert not listed.json["unreadable"]

    shown = run(owner, previous, builds.work, "status", task_id)
    assert shown.code == 0, shown
    assert shown.json["task"]["status"] == "completed"

    mine = run(
        owner, previous, builds.work, "delegate", "fake", "--title", "old", input="@say mine"
    )
    assert mine.code == 0, mine
    assert world.settled(mine.json["task_id"]).result == "mine"


@pytest.mark.slow
def test_a_previous_supervisor_finishes_beside_new_records(world: World) -> None:
    builds = Builds(world.root / "builds")
    previous = previous_project(world.root)
    owner = world.orchestrator()
    first = run(
        owner, previous, builds.work, "delegate", "fake", "--title", "old", input="@gate\n@say done"
    )
    assert first.code == 0, first
    old_id = first.json["task_id"]
    world.started(old_id)
    running = supervisor(world, old_id)

    fresh = run(
        owner, PROJECT, builds.work, "delegate", "fake", "--title", "new", input="@say fresh"
    )
    assert fresh.code == 0, fresh
    assert world.settled(fresh.json["task_id"]).result == "fresh"

    world.gate(old_id)
    delivered = owner.wait_inbox(2)
    assert any("done" in row["text"] for row in delivered)
    waited = run(owner, previous, builds.work, "wait", old_id)
    assert waited.code == 0, waited
    assert waited.json["tasks"][0]["status"] == "completed"
    assert "error type=" not in world.thread_file(old_id, "supervisor.log")
    assert is_running(running)


@pytest.mark.slow
def test_a_previous_supervisor_reduces_a_new_record(world: World) -> None:
    builds = Builds(world.root / "builds")
    previous = previous_project(world.root)
    owner = world.orchestrator()
    source = run(
        owner,
        previous,
        builds.work,
        "delegate",
        "fake",
        "--title",
        "old",
        input="@gate\n@say done",
    )
    assert source.code == 0, source
    source_id = source.json["task_id"]
    world.started(source_id)
    running = supervisor(world, source_id)

    after = run(
        owner,
        PROJECT,
        builds.work,
        "delegate",
        "fake",
        "--title",
        "new",
        "--after",
        source_id,
        input="@say built",
    )
    assert after.code == 0, after
    reducer_id = after.json["task_id"]

    world.gate(source_id)
    assert world.settled(source_id).status == "completed"
    assert "type=Corrupt" not in world.thread_file(source_id, "supervisor.log")
    assert is_running(running)
    reduced = world.settled(reducer_id)
    assert reduced.status == "completed"
    assert reduced.result == "built"


@pytest.mark.slow
def test_a_previous_supervisor_starts_on_new_records_and_both_builds_read_them(
    world: World,
) -> None:
    builds = Builds(world.root / "builds")
    previous = previous_project(world.root)
    owner = world.orchestrator()
    first = run(
        owner, PROJECT, builds.work, "delegate", "fake", "--title", "new", input="@say first"
    )
    assert first.code == 0, first
    first_id = first.json["task_id"]
    settled = world.settled(first_id)
    assert settled.status == "completed"
    assert settled.result == "first"
    thread_id = settled.thread_id
    current = supervisor(world, first_id)
    assert world.store.build_of(thread_id, current) == build_id()
    recorded = len(world.store.procs(thread_id))

    os.kill(current.pid, signal.SIGTERM)
    world.until(lambda: not is_running(current), timeout_s=STOP_S)
    world.until(
        lambda: not any(is_running(proc) for proc in world.store.procs(thread_id)),
        timeout_s=STOP_S,
    )

    sent = run(owner, previous, builds.work, "send", first_id, input="@gate\n@say previous")
    assert sent.code == 0, sent
    follow = sent.json["task_id"]
    assert world.task(follow).thread_id == thread_id
    resumed = upgraded(world, follow, current)
    assert resumed.pid != current.pid
    assert psutil.Process(resumed.pid).environ().get("PYTHONPATH") == str(previous)
    world.until(lambda: any(is_running(proc) for proc in world.store.procs(thread_id)))

    created = run(
        owner,
        PROJECT,
        builds.work,
        "delegate",
        "fake",
        "--title",
        "reduced",
        "--after",
        follow,
        input="@say built",
    )
    assert created.code == 0, created
    gated = next(proc for proc in world.store.procs(thread_id) if is_running(proc))
    os.kill(gated.pid, signal.SIGUSR1)

    finished = world.settled(follow)
    assert finished.status == "completed"
    assert finished.result == "previous"
    built = world.settled(created.json["task_id"])
    assert built.status == "completed"
    assert built.result == "built"
    assert "type=Corrupt" not in world.thread_file(first_id, "supervisor.log")
    assert len(world.store.procs(thread_id)) > recorded
    assert all("previous" not in row["text"] for row in owner.inbox())
    assert (thread_id, resumed) in lineage(world.store)[resumed.pid]


@pytest.mark.slow
def test_wait_retires_a_previous_supervisor_that_cannot_resume(world: World) -> None:
    builds = Builds(world.root / "builds")
    previous = previous_project(world.root)
    owner = world.orchestrator()
    first = run(
        owner, previous, builds.work, "delegate", "fake", "--title", "old", input="@say done"
    )
    assert first.code == 0, first
    task_id = first.json["task_id"]
    assert world.settled(task_id).result == "done"
    thread = world.store.thread(world.task(task_id).thread_id)
    world.store.save(replace(thread, native_id=None))
    running = supervisor(world, task_id)

    waited = run(owner, PROJECT, builds.work, "wait", task_id)

    assert waited.code == 0, waited
    assert waited.json["tasks"][0]["status"] == "completed"
    assert "done" in owner.wait_inbox(1)[0]["text"]
    world.until(lambda: not is_running(running), timeout_s=STOP_S)
    drained = run(owner, PROJECT, builds.work, "wait")
    assert drained.code == 0, drained
    assert drained.json["tasks"] == []


@pytest.mark.slow
def test_a_previous_client_gets_a_clean_refusal_from_a_new_supervisor(world: World) -> None:
    builds = Builds(world.root / "builds")
    previous = previous_project(world.root)
    owner = world.orchestrator()
    fresh = run(
        owner, PROJECT, builds.work, "delegate", "fake", "--title", "new", input="@ask need"
    )
    assert fresh.code == 0, fresh
    task_id = fresh.json["task_id"]
    world.until(lambda: world.task(task_id).pending)

    answered = run(owner, previous, builds.work, "answer", task_id, input="yes")
    error = refusal(answered)
    assert error["kind"] == "control_version", error
    assert "Traceback" not in answered.stderr

    assert world.task(task_id).pending


@pytest.mark.slow
def test_previous_result_is_claimed_once_and_follow_up_reuses_upgrade(world: World) -> None:
    builds = Builds(world.root / "builds")
    old = previous_project(world.root)
    owner = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    first = run(owner, old, builds.work, "delegate", "fake", "--title", "idle", input="@say first")
    task_id = first.json["task_id"]
    assert world.settled(task_id).result == "first"
    previous = supervisor(world, task_id)

    waited = run(owner, PROJECT, builds.work, "wait", task_id)
    result = waited.json["tasks"][0]["result"]
    pushed = [row for row in owner.inbox() if "first" in row["text"]]
    assert (result, len(pushed)) in (("first", 0), (None, 1))
    current = upgraded(world, task_id, previous)
    assert run(owner, PROJECT, builds.work, "wait").json["tasks"] == []
    sent = run(owner, PROJECT, builds.work, "send", task_id, input="@say next")
    follow = world.settled(sent.json["task_id"])
    assert follow.result == "next"
    assert follow.thread_id == world.task(task_id).thread_id
    assert follow.supervisor == current


@pytest.mark.slow
def test_a_previous_cli_reads_a_log_with_note_events(world: World) -> None:
    builds = Builds(world.root / "builds")
    previous = previous_project(world.root)
    owner = world.orchestrator()
    note_output = world.root / "note-output.json"
    command = shlex.join(
        [
            "env",
            f"PYTHONPATH={PROJECT}",
            sys.executable,
            "-m",
            "delegate",
            "note",
            "old build note",
            "--json",
        ]
    )
    command += f" > {shlex.quote(str(note_output))} 2>&1"
    fresh = run(
        owner,
        PROJECT,
        builds.work,
        "delegate",
        "fake",
        "--title",
        "new",
        input=f"@shell {command}\n@say fresh",
    )
    assert fresh.code == 0, fresh
    task_id = fresh.json["task_id"]
    assert world.settled(task_id).result == "fresh"
    assert json.loads(note_output.read_text())["ok"] is True
    assert '"type": "Note"' in world.thread_file(task_id, "events.jsonl")

    shown = run(owner, previous, builds.work, "status", task_id)
    assert shown.code == 0, shown
    assert shown.json["task"]["status"] == "completed"
    assert "old build note" not in json.dumps(shown.json)

    listed = run(owner, previous, builds.work, "ls", "--all")
    assert listed.code == 0, listed
    assert task_id in {row["task_id"] for row in listed.json["tasks"]}
    assert not listed.json["unreadable"]
