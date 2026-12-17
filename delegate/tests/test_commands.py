import asyncio
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import World
from support import in_process
from test_codex_replay import SCENARIOS, spec

from delegate.cli import BadArguments, build_parser
from delegate.config import Target
from delegate.harnesses.agy import AgyWorker
from delegate.harnesses.codex import thread_config
from delegate.harnesses.prime_agent import PrimeAgentWorker
from delegate.prompts.keys import PromptKey, next_template, template_fields
from delegate.prompts.render import fill
from delegate.store import is_running
from delegate.types import ERROR_FIELDS

QUESTION = "@ask which branch? | main | dev"
OBJECT_SCHEMA = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}


def waiting(world: World, task_id: str) -> None:
    deadline = time.monotonic() + 10
    while world.task(task_id).status != "waiting":
        assert time.monotonic() < deadline
        time.sleep(0.02)


@pytest.mark.slow
def test_a_question_shows_its_text_and_choices_in_text_mode(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate(QUESTION)
    waiting(world, task_id)
    for command in (("status", task_id), ("wait", task_id)):
        ran = orchestrator.dg(*command, json_output=False)
        assert "which branch?" in ran.stdout and "main, dev" in ran.stdout, ran
        assert f"next: dg answer {task_id} --request r1" in ran.stdout
    [pushed] = [entry["text"] for entry in orchestrator.wait_inbox(1)]
    assert "which branch?" in pushed and "main, dev" in pushed


@pytest.mark.slow
def test_cancel_acts_on_the_named_task_not_the_threads_newer_one(world: World) -> None:
    orchestrator = world.orchestrator()
    old = orchestrator.delegate("@say first")
    world.settled(old)
    newer = orchestrator.dg("send", old, input="@sleep 30").json["task_id"]
    refused = orchestrator.dg("send", old, "--delivery", "steer", input="wrong task")
    assert refused.json["error"]["kind"] == "no_running_turn"
    assert refused.json["error"]["next"] == f"dg send {old}"
    ran = orchestrator.dg("cancel", old)
    assert (ran.code, ran.json["task"]["id"], ran.json["task"]["status"]) == (0, old, "completed")
    assert world.task(newer).status == "running"


def test_an_answer_must_be_one_of_the_questions_choices(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate(QUESTION)
    waiting(world, task_id)
    ran = orchestrator.dg("answer", task_id, "--option", "feature")
    assert (ran.code, ran.json["error"]["kind"]) == (2, "invalid_choice")
    assert world.task(task_id).status == "waiting"


def test_answering_a_task_with_nothing_open_is_refused_plainly(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@say done")
    world.settled(task_id)
    ran = orchestrator.dg("answer", task_id, "--option", "x")
    assert ran.json["error"]["kind"] == "no_request"
    assert "  " not in ran.json["error"]["message"]


def test_a_target_on_an_unknown_harness_is_reported_everywhere(world: World) -> None:
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(config.read_text() + '[targets.ghost]\nharness = "bogus"\nmodel = "m"\n')
    orchestrator = world.orchestrator()
    checked = orchestrator.dg("config", "check")
    assert ("unknown_harness", "targets.ghost") in {
        (issue["kind"], issue["where"]) for issue in checked.json["issues"]
    }
    capabilities = orchestrator.dg("capabilities")
    assert "bogus" in capabilities.json["unavailable"]["targets.ghost"]
    refused = orchestrator.dg("delegate", "ghost", input="@say hi")
    assert refused.json["error"]["kind"] == "config_invalid"
    assert "bogus" in refused.json["error"]["message"]


def schema_file(world: World) -> Path:
    path = world.root / "schema.json"
    path.write_text(json.dumps(OBJECT_SCHEMA))
    return path


def test_a_result_matching_its_schema_comes_back_as_data(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate('@json {"x": 3}', "--output-schema", str(schema_file(world)))
    task = world.settled(task_id)
    assert (task.status, task.result_json) == ("completed", {"x": 3})


def test_a_result_that_fails_its_schema_shows_the_output_and_the_problem(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate(
        '@json {"x": "three"}', "--output-schema", str(schema_file(world))
    )
    task = world.settled(task_id)
    assert (task.status, task.failure) == ("failed", "output_invalid")
    ran = orchestrator.dg("status", task_id, json_output=False)
    assert (
        "Last output:\n{\"x\": \"three\"}\nWhat did not fit:\n'three' is not of type 'integer'"
        in ran.stdout
    )
    assert f"next: dg send {task_id}" in ran.stdout


def test_a_malformed_schema_is_bad_arguments_naming_the_file(world: World) -> None:
    bad = world.root / "bad-schema.json"
    bad.write_text("{not json")
    ran = world.orchestrator().dg("delegate", "fake", "--output-schema", str(bad), input="@say x")
    assert (ran.code, ran.json["error"]["kind"]) == (2, "bad_arguments")
    assert str(bad) in ran.json["error"]["message"]


def test_a_follow_up_can_require_a_structured_result(world: World) -> None:
    orchestrator = world.orchestrator()
    first = orchestrator.delegate("@say first")
    world.settled(first)
    followed = orchestrator.dg(
        "send", first, "--output-schema", str(schema_file(world)), input='@json {"x": 3}'
    )
    assert followed.code == 0, followed
    assert (followed.json["delivery"], followed.json["outcome"]) == ("queue", "started")
    second = followed.json["task_id"]
    assert world.settled(second).result_json == {"x": 3}
    waited = orchestrator.dg("wait", second, "--fields", "x")
    assert waited.json["tasks"][0]["fields"] is None
    assert orchestrator.dg("status", second, "--fields", "x").json["task"]["fields"] == {"x": 3}


def test_a_follow_up_without_a_schema_does_not_inherit_one(world: World) -> None:
    orchestrator = world.orchestrator()
    first = orchestrator.delegate('@json {"x": 3}', "--output-schema", str(schema_file(world)))
    world.settled(first)
    followed = orchestrator.dg("send", first, input='@json {"x": "three"}')
    assert followed.code == 0, followed
    second = world.settled(followed.json["task_id"])
    assert (second.status, second.result, second.result_json) == (
        "completed",
        '{"x": "three"}',
        None,
    )


def test_a_queued_schema_is_isolated_from_the_running_task(world: World) -> None:
    orchestrator = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    task_id = orchestrator.delegate("@nosteer\n@gate\n@say first")
    world.started(task_id)
    sent = orchestrator.dg(
        "send",
        task_id,
        "--output-schema",
        str(schema_file(world)),
        input='@json {"x": 3}',
    )
    assert sent.code == 0, sent
    assert sent.json["outcome"] == "queued"
    world.gate(task_id)
    first = world.settled(task_id)
    assert (first.status, first.result, first.result_json) == ("completed", "first", None)
    second = world.settled(sent.json["task_id"])
    assert (second.status, second.result_json) == ("completed", {"x": 3})
    waited = orchestrator.dg("wait", second.id, "--fields", "x")
    assert waited.json["tasks"][0]["fields"] == {"x": 3}


def test_steer_refuses_a_schema_before_reading_it(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@nosteer\n@gate\n@say first")
    world.started(task_id)
    sent = orchestrator.dg(
        "send",
        task_id,
        "--delivery",
        "steer",
        "--output-schema",
        "missing",
    )
    assert sent.code == 2
    assert "queue" in sent.json["error"]["message"]
    assert len(world.store.tasks().tasks) == 1
    world.gate(task_id)
    assert world.settled(task_id).result == "first"


def test_a_malformed_schema_on_send_is_refused_before_anything_starts(world: World) -> None:
    orchestrator = world.orchestrator()
    first = orchestrator.delegate("@say first")
    world.settled(first)
    bad = world.root / "bad-schema.json"
    bad.write_text("{not json")
    before = world.store.tasks().tasks
    ran = orchestrator.dg("send", first, "--output-schema", str(bad), input="@say again")
    assert (ran.code, ran.json["error"]["kind"]) == (2, "bad_arguments")
    assert str(bad) in ran.json["error"]["message"]
    assert world.store.tasks().tasks == before


def test_a_missing_brief_file_is_bad_arguments(world: World) -> None:
    absent = world.root / "absent.md"
    ran = world.orchestrator().dg("delegate", "fake", "--brief-file", str(absent))
    assert (ran.code, ran.json["error"]["kind"]) == (2, "bad_arguments")
    assert str(absent) in ran.json["error"]["message"]


def test_capabilities_text_names_the_config_folder_and_its_readme(world: World) -> None:
    folder = Path(world.env["DG_CONFIG_DIR"])
    (folder / "README.md").write_text("Use fake for everything.\n")
    ran = world.orchestrator().dg("capabilities", "--verbose", json_output=False)
    assert f"config: {folder}" in ran.stdout
    assert f"readme: {folder / 'README.md'}" in ran.stdout
    assert "{" not in ran.stdout


@pytest.mark.slow
def test_pinned_permissions_predict_launch(world: World) -> None:
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(
        config.read_text()
        + '[targets.pinned]\nharness = "fake"\nmodel = "scripted"\npermissions = "full-access"\n'
    )
    orchestrator = world.orchestrator("--mode", "approval-required")
    caps = orchestrator.dg("capabilities", "--verbose").json["targets"]
    pinned = next(target for target in caps if target["name"] == "pinned")
    policy = pinned["permissions"]
    assert policy["bound_by"] == "pinned"
    assert policy["effective"] == policy["ceiling"] == "full-access"
    task_id = orchestrator.delegate("@say hi", target="pinned")
    assert world.store.thread(world.settled(task_id).thread_id).runtime_mode == policy["effective"]


def test_a_failed_config_check_does_not_point_at_itself(world: World) -> None:
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text("[limits]\nmax_running = 'many'\n")
    ran = world.orchestrator().dg("config", "check")
    assert ran.json["error"]["next"] != "dg config check"


def parses(command: str) -> None:
    argv = shlex.split(command)
    while argv and "=" in argv[0]:
        argv = argv[1:]
    assert argv[0] == "dg", command
    try:
        build_parser().parse_args(argv[1:])
    except BadArguments as error:
        pytest.fail(f"{command}: {error.detail}")
    except SystemExit as exit_info:
        assert exit_info.code == 0, command


NEXT_KEYS = [key for key in PromptKey if key.name.startswith("NEXT_")]


SAMPLES = {"command": "send", "timeout_s": "10"}


def sample(names: frozenset[str]) -> dict[str, str]:
    return {name: SAMPLES.get(name, "a41c") for name in names}


@pytest.mark.parametrize("kind", sorted(ERROR_FIELDS))
def test_every_error_next_command_parses(kind: str) -> None:
    fields = sample(ERROR_FIELDS[kind])
    parses(fill(next_template(kind), fields, audience_harness=None, prompts_dir=None))


@pytest.mark.parametrize("key", NEXT_KEYS, ids=[key.value for key in NEXT_KEYS])
def test_every_next_command_parses(key: PromptKey) -> None:
    fields = sample(template_fields()[key])
    command = fill(key, fields, audience_harness=None, prompts_dir=None)
    parses(command)
    if key == PromptKey.NEXT_EARLIER:
        from delegate.listing import messages

        events = [{"type": "Message", "text": text} for text in "abcd"]
        assert messages(events, command.split("=")[-1]) == ("b", "c", "d")


DELEGATE_AND_DIE = """
import asyncio, os, sys
from pathlib import Path
from delegate.config import load_config
from delegate.delegate import delegate
from delegate.targets import DelegateRequest
from delegate.tasks import Services
from delegate.harnesses.fake import FakeHarness
from delegate.model import Owner
from delegate.routes.native import NativeRoute
from delegate.store import Store, proc_ref, state_dir

owner = Owner(proc=proc_ref(), harness="fake", parent_thread=None)
task = asyncio.run(delegate(
    DelegateRequest(brief="@say hi", title="t", cwd=Path.cwd(), target="fake"),
    owner=owner, services=Services(config=load_config(), store=Store(state_dir()),
    harnesses={"fake": FakeHarness()}, routes={"native": NativeRoute()},
    spawn=lambda _: True, environ=os.environ),
))
print(task.id)
"""


def test_a_task_whose_delegator_died_before_its_supervisor_started_is_lost(
    world: World,
) -> None:
    ran = subprocess.run(
        [sys.executable, "-c", DELEGATE_AND_DIE],
        env=world.env,
        capture_output=True,
        text=True,
        check=True,
        cwd=world.root,
    )
    task_id = ran.stdout.strip()
    assert world.task(task_id).status == "starting"
    status = world.orchestrator().dg("status", task_id)
    assert (status.json["task"]["status"], status.json["task"]["failure"]) == (
        "failed",
        "supervisor_lost",
    )


SERVER = """
import asyncio, os, sys
from pathlib import Path
from delegate.control import Response, serve

async def main():
    async def handle(request, peer):
        return Response()
    async with serve(Path(sys.argv[1]), handle):
        print("ready", flush=True)
        await asyncio.sleep(30)

asyncio.run(main())
"""


def test_a_client_refuses_a_socket_served_by_another_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate import control
    from delegate.control import SendRequest, Unreachable, call, socket_path
    from delegate.types import TaskId, ThreadId

    runtime = Path(f"/tmp/dgt-{os.getpid()}-uid")
    path = socket_path(tmp_path, ThreadId("b7e2"), {"DG_RUNTIME_DIR": str(runtime)})
    server = subprocess.Popen(
        [sys.executable, "-c", SERVER, str(path)], stdout=subprocess.PIPE, text=True
    )
    try:
        assert server.stdout is not None and server.stdout.readline().strip() == "ready"
        assert (
            asyncio.run(
                call(path, SendRequest(task_id=TaskId("a41c"), text="hi", delivery="queue"))
            ).sent
            is None
        )
        monkeypatch.setattr(control, "peer", lambda sock: (server.pid, os.getuid() + 1))
        with pytest.raises(Unreachable):
            asyncio.run(
                call(path, SendRequest(task_id=TaskId("a41c"), text="hi", delivery="queue"))
            )
    finally:
        server.kill()
        server.wait()
        path.unlink(missing_ok=True)
        runtime.rmdir()


def test_cancel_with_a_live_supervisor_that_does_not_answer_is_refused(
    world: World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from dataclasses import replace

    from delegate import tasks as operations
    from delegate.cli import main
    from delegate.store import proc_ref

    subprocess.run(
        [sys.executable, "-c", DELEGATE_AND_DIE],
        env=world.env,
        capture_output=True,
        check=True,
        cwd=world.root,
    )
    [task] = world.store.tasks().tasks
    silent = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        world.store.save(replace(task, supervisor=proc_ref(silent.pid)))
        for name, value in world.env.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setattr(operations, "CONNECT_TRIES", 3)
        code = main(["cancel", task.id, "--json"])
        envelope = json.loads(capsys.readouterr().out)
    finally:
        silent.kill()
        silent.wait()
    assert (code, envelope["ok"], envelope["error"]["kind"]) == (5, False, "supervisor_lost")


@pytest.mark.slow
def test_a_second_sigterm_does_not_interrupt_teardown(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@hang")
    thread_id = world.task(task_id).thread_id
    deadline = time.monotonic() + 10
    while not world.store.procs(thread_id):
        assert time.monotonic() < deadline
        time.sleep(0.02)
    supervisor = world.task(task_id).supervisor
    assert supervisor is not None
    worker = world.store.procs(thread_id)[0]
    os.kill(supervisor.pid, signal.SIGTERM)
    time.sleep(0.2)
    if is_running(supervisor):
        os.kill(supervisor.pid, signal.SIGTERM)
    while is_running(supervisor):
        assert time.monotonic() < deadline + 10
        time.sleep(0.02)
    assert not is_running(worker)
    assert world.task(task_id).status == "failed"


@pytest.mark.slow
def test_usage_sums_each_harness_and_model_and_flags_unpriced_turns(world: World) -> None:
    sessions = world.root / "sessions"
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(
        config.read_text()
        + '[targets.other]\nharness = "fake"\nmodel = "unlisted"\n'
        + f'options = {{ sessions = "{sessions}" }}\n'
    )
    orchestrator = world.orchestrator()
    priced = [
        orchestrator.delegate("@usage 2000000 1000000"),
        orchestrator.delegate("@usage 1000000 0 0 subscription"),
    ]
    unpriced = orchestrator.delegate("@usage 500 500", target="other")
    for task_id in (*priced, unpriced):
        world.settled(task_id)
    ran = orchestrator.dg("usage")
    buckets = {(b["harness"], b["model"]): b for b in ran.json["buckets"]}
    scripted, unlisted = buckets[("fake", "scripted")], buckets[("fake", "unlisted")]
    assert (scripted["tasks"], scripted["turns"], scripted["input_tokens"]) == (2, 2, 3_000_000)
    assert (scripted["cost_usd"], scripted["notional_usd"]) == (3.0, 1.0)
    assert (unlisted["unpriced_turns"], unlisted["cost_usd"]) == (1, 0.0)
    total = ran.json["total"]
    assert (total["tasks"], total["turns"], total["cost_usd"]) == (3, 3, 3.0)
    assert total["output_tokens"] == 1_000_500
    text = orchestrator.dg("usage", json_output=False).stdout
    assert "fake/scripted" in text and "1 unpriced" in text and "notional" in text
    listing = orchestrator.dg("ls", json_output=False).stdout
    assert listing.splitlines()[-1].startswith("total")


def test_delegate_help_documents_only_the_task_deadline() -> None:
    from delegate.prompts.render import render_help

    text = render_help("delegate", audience_harness=None, prompts_dir=None)
    assert "bounds that wait" not in text
    assert "--deadline" in text and "--timeout" not in text


def test_models_names_the_harnesses_that_have_no_list(world: World) -> None:
    world.env["DG_FAKE"] = "claude"
    shell = world.shell()
    listed = shell.dg("models")
    assert listed.json["models"]
    assert listed.json["unlisted"] == ["claude"]
    only = shell.dg("models", "--harness", "claude", json_output=False)
    assert "claude: no model list is available" in only.stdout
    assert "dg passes --model through" in only.stdout
    assert shell.dg("models", "--harness", "fake").json["unlisted"] == []


def test_scratch_is_a_workspace_root(tmp_path: Path) -> None:
    scratch = tmp_path / "group" / "task"
    scratch.mkdir(parents=True)
    session = replace(
        spec(SCENARIOS["start"], tmp_path / "work", {"DG_SCRATCH": str(scratch)}),
        scratch_group=scratch.parent,
    )
    roots = thread_config(session).get("sandbox_workspace_write.writable_roots", [])
    assert str(scratch) in roots
    assert str(scratch.parent) in roots


def test_agy_adds_scratch_workspace(tmp_path: Path) -> None:
    scratch = tmp_path / "group" / "task"
    scratch.mkdir(parents=True)
    session = replace(
        spec(SCENARIOS["start"], tmp_path / "work", {"DG_SCRATCH": str(scratch)}),
        scratch_group=scratch.parent,
    )
    argv = AgyWorker().argv(session)
    assert [argv[i + 1] for i, arg in enumerate(argv) if arg == "--add-dir"] == [
        str(scratch),
        str(scratch.parent),
    ]


def test_group_scratch_folder(world: World, monkeypatch: pytest.MonkeyPatch) -> None:

    from delegate.cli import build_parser, context, ls_command
    from delegate.output import Context, Outcome
    from delegate.store import owner_key

    store, _, task = in_process(world, "unused", lambda: 1.0)
    owner = store.thread(task.thread_id).owner
    with store.lock(owner):
        store.join_group(owner, "batch", task.id)
    expected = store.root / "groups" / owner_key(owner) / "batch" / task.id
    assert store.scratch(task.id).resolve() == expected
    assert expected.is_dir()
    monkeypatch.setattr("delegate.cli.agent_owner", lambda _: owner)
    ctx = context(world.env)
    assert isinstance(ctx, Context)
    listed = ls_command(build_parser().parse_args(["ls", "--group", "batch"]), ctx)
    assert isinstance(listed, Outcome)
    assert listed.envelope["folder"] == str(expected.parent)


def test_collected_group_task_removes_its_scratch(tmp_path: Path) -> None:
    from dataclasses import replace

    from test_store import created

    from delegate.listing import collect
    from delegate.store import Store

    store = Store(tmp_path)
    task = created(store)
    owner = store.thread(task.thread_id).owner
    with store.lock(owner):
        store.join_group(owner, "batch", task.id)
    folder = store.scratch(task.id)
    (folder / "artifact").write_text("done")
    store.save(replace(task, status="completed"))
    assert collect(store, 0) == [task.thread_id]
    assert not folder.exists()


@pytest.mark.slow
def test_group_follow_up_writes_to_its_own_scratch(world: World) -> None:
    owner = world.orchestrator()
    first = owner.delegate("@say first", "--group", "batch")
    world.settled(first)
    sent = owner.dg("send", first, input='@shell printf done > "$DG_SCRATCH/follow-up"\n@say done')
    second = sent.json["task_id"]
    world.settled(second)
    assert (world.store.scratch(second) / "follow-up").read_text() == "done"
    assert not (world.store.scratch(first) / "follow-up").exists()


def test_scratch_gc_does_not_follow_external_symlinks(tmp_path: Path) -> None:
    from dataclasses import replace

    from test_store import created

    from delegate.listing import clear_scratch
    from delegate.store import Store

    store = Store(tmp_path / "state")
    task = created(store)
    store.save(replace(task, status="completed"))
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep").write_text("keep")
    scratch = store.task_dir(task.id) / "scratch"
    scratch.rmdir()
    scratch.symlink_to(outside, target_is_directory=True)
    clear_scratch(store)
    assert (outside / "keep").read_text() == "keep"


def test_ungrouped_scratch_does_not_grant_task_record_access(tmp_path: Path) -> None:
    scratch = tmp_path / "tasks" / "abcd" / "scratch"
    scratch.mkdir(parents=True)
    session = spec(SCENARIOS["start"], tmp_path / "work", {"DG_SCRATCH": str(scratch)})
    roots = thread_config(session)["sandbox_workspace_write.writable_roots"]
    assert tuple(roots) == (str(scratch),)


@pytest.mark.slow
def test_startup_sandbox_roots_refresh_on_follow_up(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import contextlib
    import io
    from collections.abc import AsyncIterator

    from delegate.harnesses.base import Session, SessionSpec, writable_roots
    from delegate.machine import IdleTick, Prompt, initial_state
    from delegate.supervisor import Shell

    store, deps, task = in_process(world, "unused", lambda: 1.0)
    worker = deps.harnesses["fake"].worker
    original = worker.open
    roots = []

    @contextlib.asynccontextmanager
    async def opened(session_spec: SessionSpec) -> AsyncIterator[Session]:
        roots.append(writable_roots(session_spec))
        async with original(session_spec) as session:
            yield session

    monkeypatch.setattr(worker, "open", opened)
    monkeypatch.setattr(worker, "scratch_roots_at_open", True)
    following = replace(task, id=store.unused_task_id())
    store.follow_up(following, "next")

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            shell = Shell(store.thread(task.thread_id), deps, group, io.StringIO())
            try:
                await shell.open(task.id)
                await shell.carry_out(
                    Prompt(text="@say done"), initial_state(following), IdleTick(now=2)
                )
            finally:
                await shell.close()

    asyncio.run(scenario())
    assert roots == [(str(store.scratch(task.id)),), (str(store.scratch(following.id)),)]


@pytest.mark.slow
def test_scratch_lifecycle(world: World) -> None:
    owner = world.orchestrator()
    done = owner.delegate("@say done")
    world.settled(done)
    active = owner.delegate("@gate")
    scratch = world.store.task_dir(done) / "scratch"
    assert scratch.is_dir()
    (scratch / "note").write_text("done")
    running_scratch = world.store.task_dir(active) / "scratch"
    (running_scratch / "note").write_text("running")
    assert owner.dg("gc", "--scratch").code == 0
    assert not (scratch / "note").exists()
    assert (running_scratch / "note").read_text() == "running"
    assert world.task(done).result == "done"


def test_worker_receives_scratch(world: World) -> None:
    import asyncio
    import io

    from delegate.supervisor import Shell

    store, deps, task = in_process(world, "@say done", lambda: 1.0)

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            shell = Shell(store.thread(task.thread_id), deps, group, io.StringIO())
            await shell.open(task.id)
            assert shell.live is not None
            await shell.close()

    asyncio.run(scenario())
    assert (store.task_dir(task.id) / "scratch").is_dir()


@pytest.mark.slow
def test_groups_select_only_their_members(world: World) -> None:
    owner = world.orchestrator()
    first = owner.dg("delegate", "fake", "--group", "batch", input="@gate")
    assert first.code == 0, first
    second = owner.dg("delegate", "fake", "--group", "batch", input="@gate")
    assert second.code == 0, second
    unrelated = owner.delegate("@gate")
    ids = {first.json["task_id"], second.json["task_id"]}
    listed = owner.dg("ls", "--group", "batch")
    assert {row["task_id"] for row in listed.json["tasks"]} == ids
    assert owner.dg("usage", "--group", "batch").json["total"]["tasks"] == 2
    owner.dg("cancel", "--group", "batch")
    assert all(world.task(task_id).status == "cancelled" for task_id in ids)
    assert world.task(unrelated).status == "running"
    waited = owner.dg("wait", "--group", "batch", "--all", "--timeout", "1")
    assert {task["id"] for task in waited.json["tasks"]} == ids
    owner.dg("close", "--group", "batch")
    for task_id in ids:
        assert owner.dg("send", task_id, input="again").json["error"]["kind"] == "thread_ended"


def test_invalid_group_creates_no_tasks(world: World) -> None:
    owner = world.orchestrator()
    result = owner.dg("delegate", "fake", "--group", " ", input="@say no")
    assert result.code != 0
    assert world.store.tasks().tasks == ()


def test_multi_target_validates_all_then_starts_group(world: World) -> None:
    owner = world.orchestrator()
    refused = owner.dg("delegate", "fake", "missing", input="@say no")
    assert refused.code != 0
    assert world.store.tasks().tasks == ()
    assert list(world.store.tasks_dir.iterdir()) == []
    result = owner.dg("delegate", "fake", "rigid", "--title", "fanout", input="@say yes")
    assert result.code == 0, result
    assert len(result.json["task_ids"]) == 2
    assert result.json["group"] == "fanout"
    rows = owner.dg("ls", "--group", "fanout").json["tasks"]
    assert {row["target"] for row in rows} == {"fake", "rigid"}


@pytest.mark.slow
def test_repeatable_brief_files_are_joined_in_order(world: World) -> None:
    owner = world.orchestrator()
    first, second = world.root / "first.md", world.root / "second.md"
    first.write_text("@say first")
    second.write_text("@say second")
    result = owner.dg("delegate", "fake", "--brief-file", str(first), "--brief-file", str(second))
    assert result.code == 0, result
    task_id = result.json["task_id"]
    world.settled(task_id)
    assert world.store.prompt(task_id).endswith("@say first\n\n@say second")
    follow = owner.dg("send", task_id, "--brief-file", str(second), "--brief-file", str(first))
    assert follow.code == 0, follow
    assert world.settled(follow.json["task_id"]).result == "first"
    bad = owner.dg(
        "delegate", "fake", "--brief-file", str(first), "--brief-file", str(world.root / "missing")
    )
    assert bad.code != 0
    assert len(world.store.tasks().tasks) == 2


def test_wait_fields_without_a_structured_result_prints_only_the_pointer(world: World) -> None:
    owner = world.orchestrator()
    task_id = owner.delegate("@say plain")
    world.settled(task_id)
    waited = owner.dg("wait", task_id, "--fields", "score", json_output=False)
    assert waited.code == 0, waited
    assert "score=" not in waited.stdout
    assert f"dg status {task_id}" in waited.stdout
    enveloped = owner.dg("wait", task_id, "--fields", "score")
    assert enveloped.json["tasks"][0]["fields"] is None


@pytest.mark.slow
def test_reducer_waits_for_settled_inputs_and_writes_manifest(world: World) -> None:
    import json

    owner = world.orchestrator()
    first = owner.delegate("@gate\n@say first")
    second = owner.delegate("@gate")
    started = owner.dg(
        "delegate",
        "fake",
        "--after",
        f"{first},{second}",
        input='@shell test -f "$DG_SCRATCH/inputs/manifest.json" '
        '&& printf ready > "$DG_SCRATCH/checked"\n@say reduced',
    )
    assert started.code == 0, started
    reducer = started.json["task_id"]
    assert world.task(reducer).status == "starting"
    assert not world.store.procs(world.task(reducer).thread_id)
    row = next(
        row for row in owner.dg("ls", "--verbose").json["tasks"] if row["task_id"] == reducer
    )
    assert row["waiting_inputs"] == [first, second]
    shown = owner.dg("status", reducer, json_output=False).stdout
    assert f"waiting for inputs: {first}, {second}" in shown
    follow = owner.dg("send", reducer, input="@say followup")
    assert follow.code == 0, follow
    assert world.task(reducer).status == "starting"
    assert not world.store.procs(world.task(reducer).thread_id)
    pending = owner.background("wait", reducer, "--timeout", "5")
    world.gate(first)
    owner.dg("cancel", second)
    world.until(lambda: any(row.get("background") == pending for row in owner.inbox()))
    assert world.task(reducer).result == "reduced"
    details = owner.dg("status", reducer)
    assert details.json["task"]["unsuccessful_inputs"] == [second]
    assert f"unsuccessful inputs: {second}" in owner.dg("status", reducer, json_output=False).stdout
    assert world.settled(follow.json["task_id"]).result == "followup"
    assert (world.store.scratch(reducer) / "checked").read_text() == "ready"
    folder = world.store.scratch(reducer) / "inputs"
    assert (folder / f"{first}.md").read_text() == "first"
    manifest = json.loads((folder / "manifest.json").read_text())
    assert {row["task"]: row["status"] for row in manifest} == {
        first: "completed",
        second: "cancelled",
    }
    assert all({"task", "target", "title", "status", "failure"} <= row.keys() for row in manifest)


def test_unknown_reducer_input_creates_nothing(world: World) -> None:
    owner = world.orchestrator()
    result = owner.dg("delegate", "fake", "--after", "abcd", input="@say no")
    assert result.code != 0
    assert world.store.tasks().tasks == ()
    assert list(world.store.tasks_dir.iterdir()) == []


@pytest.mark.slow
def test_group_digest_selects_structured_fields(world: World) -> None:
    owner = world.orchestrator()
    schema = world.root / "schema.json"
    schema.write_text(
        '{"type":"object","properties":{"score":{"type":"integer"}},"required":["score"]}'
    )
    result = owner.dg(
        "delegate",
        "fake",
        "--group",
        "digest",
        "--output-schema",
        str(schema),
        input='@say {"score": 3}',
    )
    task_id = result.json["task_id"]
    world.settled(task_id)
    digest = owner.dg("ls", "--group", "digest", "--fields", "score", json_output=False)
    assert digest.code == 0, digest
    group_owner = world.store.thread(world.task(task_id).thread_id).owner
    assert digest.stdout.splitlines()[0] == str(world.store.group_folder(group_owner, "digest"))
    assert len(digest.stdout.strip().splitlines()) == 2
    assert "score=3" in digest.stdout
    assert "completed" in digest.stdout
    plain = owner.dg("ls", "--group", "digest", json_output=False)
    assert '{"score": 3}' in plain.stdout


@pytest.mark.slow
def test_pending_lists_only_tasks_that_need_this_caller(world: World) -> None:
    from dataclasses import replace

    owner = world.orchestrator()
    done = owner.delegate("@say done")
    world.settled(done)
    owner.dg("close", done)
    active = owner.delegate("@gate")
    question = owner.delegate("@ask ready?")
    world.until(lambda: world.task(question).status == "waiting")
    other = world.orchestrator().delegate("@gate")
    rows = owner.dg("ls", "--pending")
    assert rows.code == 0, rows
    assert {row["task_id"] for row in rows.json["tasks"]} == {active, question}
    world.store.save(replace(world.task(done), delivery="pending"))
    rows = owner.dg("ls", "--pending").json["tasks"]
    assert {row["task_id"] for row in rows} == {done, active, question}
    assert other not in {row["task_id"] for row in rows}


@pytest.mark.slow
def test_task_deadline_cancels_running_and_dependent_work(world: World) -> None:
    owner = world.orchestrator()
    started = owner.dg("delegate", "fake", "--deadline", "1s", input="@gate")
    assert started.code == 0, started
    task_id = started.json["task_id"]
    assert world.settled(task_id).status == "cancelled"
    world.until(lambda: any(task_id in row.get("text", "") for row in owner.inbox()))
    assert len([row for row in owner.inbox() if task_id in row.get("text", "")]) == 1
    assert task_id in {row["task_id"] for row in owner.dg("ls", "--pending").json["tasks"]}
    dependency = owner.delegate("@gate")
    reducer = owner.dg(
        "delegate", "fake", "--after", dependency, "--deadline", "1s", input="@say late"
    )
    assert reducer.code == 0, reducer
    assert world.settled(reducer.json["task_id"]).status == "cancelled"
    assert world.task(dependency).status == "running"


def test_invalid_deadline_is_refused_before_creation(
    world: World, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.cli import main
    from delegate.model import Owner
    from delegate.store import proc_ref

    owner = Owner(proc=proc_ref(), harness="fake", parent_thread=None)
    monkeypatch.setattr("delegate.cli.find_owner", lambda _: owner)
    for name, value in world.env.items():
        monkeypatch.setenv(name, value)
    import io
    import sys

    for duration in ("-1", "0", "nan", "inf", "bad"):
        monkeypatch.setattr(sys, "stdin", io.StringIO("@say no"))
        assert main(["delegate", "fake", "--deadline", duration, "--json"]) == 2
        capsys.readouterr()
    assert world.store.tasks().tasks == ()
    assert list(world.store.tasks_dir.iterdir()) == []


def test_result_headers_include_tokens_cost_and_wall_time(world: World) -> None:
    owner = world.orchestrator()
    task_id = owner.delegate("@say measured")
    world.settled(task_id)
    world.until(lambda: bool(owner.inbox()))
    pushed = next(row["text"] for row in owner.inbox() if "text" in row)
    assert "tokens" not in pushed
    assert "wall=" not in pushed
    waited = owner.dg("wait", task_id, json_output=False)
    assert "tokens" not in waited.stdout
    verbose = owner.dg("status", task_id, "--verbose", json_output=False)
    assert "tokens" in verbose.stdout and "wall=" in verbose.stdout
    assert world.task(task_id).finished_at >= world.task(task_id).created


@pytest.mark.slow
def test_followup_worker_uses_its_current_task_scratch(world: World) -> None:
    owner = world.orchestrator()
    first = owner.delegate('@shell printf first > "$DG_SCRATCH/note"')
    world.settled(first)
    second = owner.dg("send", first, input='@shell printf second > "$DG_SCRATCH/note"').json[
        "task_id"
    ]
    world.settled(second)
    assert (world.store.scratch(first) / "note").read_text() == "first"
    assert (world.store.scratch(second) / "note").read_text() == "second"


@pytest.mark.slow
def test_reducer_survives_idle_close_while_inputs_run(world: World) -> None:
    import time

    world.configure("idle_close_s = 0")
    owner = world.orchestrator()
    source = owner.delegate("@gate\n@say source")
    reducer = owner.dg("delegate", "fake", "--after", source, input="@say reduced").json["task_id"]
    time.sleep(0.3)
    assert world.task(reducer).status == "starting"
    world.gate(source)
    assert world.settled(reducer).result == "reduced"


@pytest.mark.parametrize("case", ["group", "cwd", "depth", "request", "after"])
def test_invalid_batch_group_and_options_create_nothing(world: World, case: str) -> None:
    owner = world.orchestrator()
    invalid = {
        "group": ("fake", "rigid", "--group", ""),
        "cwd": ("fake", "--cwd", str(world.root / "missing")),
        "depth": ("fake", "--max-depth", "0"),
        "request": ("fake", "--request-id", "../invalid"),
        "after": ("fake", "--after", ""),
    }
    result = owner.dg("delegate", *invalid[case], input="@say no")
    assert result.code != 0, result
    assert world.store.tasks().tasks == ()
    assert list(world.store.tasks_dir.iterdir()) == []


def test_json_digest_preserves_requested_values(world: World) -> None:
    owner = world.orchestrator()
    schema = world.root / "output.json"
    schema.write_text('{"type":"object"}')
    task_id = owner.dg(
        "delegate",
        "fake",
        "--group",
        "values",
        "--output-schema",
        str(schema),
        input='@json {"score": 7, "status": "reviewed"}',
    ).json["task_id"]
    world.settled(task_id)
    result = owner.dg("ls", "--group", "values", "--fields", "score,status")
    [row] = result.json["tasks"]
    assert row["status"] == "completed"
    assert row["fields"] == {"score": 7, "status": "reviewed"}


def test_relative_state_directory_exports_usable_scratch(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import time

    from delegate.supervisor import supervise

    monkeypatch.chdir(world.root)
    world.env["DG_STATE_DIR"] = "state"
    world.configure("idle_close_s = 0")
    store, deps, task = in_process(world, '@shell printf usable > "$DG_SCRATCH/note"', time.time)
    asyncio.run(supervise(task.thread_id, deps))
    assert (store.scratch(task.id) / "note").read_text() == "usable"


def test_multi_target_refuses_the_whole_batch_over_max_running(world: World) -> None:
    world.configure("max_running = 1")
    owner = world.orchestrator()
    result = owner.dg("delegate", "fake", "rigid", input="@gate")
    assert result.code != 0
    assert world.store.tasks().tasks == ()
    assert list(world.store.tasks_dir.iterdir()) == []
    assert list(world.store.threads_dir.iterdir()) == []


def test_gc_scratch_refuses_older_than(world: World) -> None:
    owner = world.orchestrator()
    task_id = owner.delegate("@say done")
    world.settled(task_id)
    note = world.store.scratch(task_id) / "note"
    note.write_text("keep")
    result = owner.dg("gc", "--scratch", "--older-than", "7d")
    assert result.code != 0
    assert result.json["error"]["kind"] == "bad_arguments"
    assert note.read_text() == "keep"


@pytest.mark.slow
def test_gc_prunes_group_members_and_empty_groups(world: World) -> None:
    from delegate.store import is_running

    owner = world.orchestrator()
    empty = owner.delegate("@say done", "--group", "empty")
    removed = owner.delegate("@say done", "--group", "mixed")
    active = owner.delegate("@gate", "--group", "mixed")
    for task_id in (empty, removed):
        world.settled(task_id)
        owner.dg("close", task_id)
        world.until(lambda task_id=task_id: not is_running(world.task(task_id).supervisor))
    group_owner = world.store.thread(world.task(active).thread_id).owner
    path = world.store.group_path(group_owner, "empty")
    assert path.exists()
    assert owner.dg("gc", "--older-than", "0s").code == 0
    assert not path.exists()
    assert world.store.group(group_owner, "mixed").members == (active,)
    assert world.task(active).status == "running"


def test_gc_refuses_an_explicitly_empty_age(world: World) -> None:
    result = world.orchestrator().dg("gc", "--older-than", "")
    assert result.code != 0
    assert result.json["error"]["kind"] == "bad_arguments"


@pytest.mark.slow
def test_wait_fields_prints_the_selected_fields_instead_of_the_result(world: World) -> None:
    owner = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    schema = world.root / "schema.json"
    schema.write_text('{"type":"object"}')
    brief = '@json {"score": 7, "report": "LONG_REPORT_TEXT"}'
    texts, jsons = (
        owner.dg(
            "delegate", "fake", "--title", "t", "--output-schema", str(schema), input=brief
        ).json["task_id"]
        for _ in range(2)
    )
    waited = owner.dg("wait", texts, "--fields", "score,missing", json_output=False)
    assert waited.code == 0, waited
    assert "score=7 missing=null" in waited.stdout
    assert f"dg status {texts}" in waited.stdout
    assert "LONG_REPORT_TEXT" not in waited.stdout
    enveloped = owner.dg("wait", jsons, "--fields", "score")
    assert enveloped.json["tasks"][0]["fields"] == {"score": 7}
    assert "LONG_REPORT_TEXT" not in enveloped.stdout
    assert "LONG_REPORT_TEXT" in owner.dg("status", texts, json_output=False).stdout


def test_acp_accepts_environment_options() -> None:
    worker = PrimeAgentWorker("unused")
    target = Target(
        name="example",
        harness="prime-agent",
        model="example",
        options={"provider": "example", "key_env": "EXAMPLE_KEY", "team_env": "EXAMPLE_TEAM"},
    )
    assert all(worker.accepts_option(option) for option in target.options)
    assert not worker.accepts_option("typo")


def test_option_validation_is_shared(world: World) -> None:
    path = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    path.write_text(
        path.read_text()
        + '\n[targets.bad]\nharness = "fake"\nmodel = "scripted"\noptions = { typo = "x" }\n'
    )
    owner = world.orchestrator()
    checked = owner.dg("config", "check")
    assert checked.code == 5
    assert "targets.bad.options.typo" in str(checked.json)
    caps = owner.dg("capabilities")
    assert "targets.bad.options.typo" in str(caps.json)
    refused = owner.dg("delegate", "bad", input="@say unused")
    assert refused.code == 5
    assert str(path) in refused.json["error"]["message"]
    assert "targets.bad.options.typo" in refused.json["error"]["message"]
    assert world.store.tasks().tasks == ()


def test_capabilities_reports_questions(world: World) -> None:
    owner = world.orchestrator()
    assert owner.dg("capabilities", "--verbose").json["targets"][0]["asks_questions"] is True


def test_answer_without_request_points_to_send(world: World) -> None:
    owner = world.orchestrator()
    task = owner.delegate("@say done")
    world.settled(task)
    result = owner.dg("answer", task, "--option", "x")
    assert result.json["error"]["next"] == f"dg send {task}"


@pytest.mark.slow
def test_mcp_capabilities_reports_questions(world: World) -> None:
    import asyncio

    from tests.test_mcp import call, connected

    async def scenario() -> None:
        async with connected(world) as client:
            result = await call(client, "capabilities", fields=["asks_questions"])
            assert result["targets"][0]["asks_questions"] is True

    asyncio.run(scenario())


@pytest.mark.parametrize("feature", ["readme", "notes", "reload"])
@pytest.mark.slow
def test_mcp_reloads_config_and_reports_paths(world: World, feature: str) -> None:
    import asyncio

    from tests.test_mcp import call, connected

    path = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    readme = path.with_name("README.md")
    readme.write_text("Example guidance")

    async def scenario() -> None:
        async with connected(world) as client:
            before = await call(client, "capabilities")
            if feature == "readme":
                assert "config_readme" not in before
                return
            if feature == "notes":
                assert "notes" not in before["orchestrator"]
                return
            path.write_text(
                path.read_text() + '\n[targets.new]\nharness = "fake"\nmodel = "scripted"\n'
            )
            after = await call(client, "capabilities")
            assert "new" in {target["name"] for target in after["targets"]}

    asyncio.run(scenario())


@pytest.mark.parametrize("feature", ["annotations", "models", "usage", "digest", "refusal"])
def test_mcp_read_tools_and_refusal_hints(world: World, feature: str) -> None:
    import asyncio

    from tests.test_mcp import call, connected, text

    async def scenario() -> None:
        async with connected(world) as client:
            if feature == "annotations":
                tools = {tool.name: tool for tool in (await client.list_tools()).tools}
                assert tools["status"].annotations.read_only_hint is True
                return
            if feature == "models":
                assert (await call(client, "models"))["models"]
                return
            if feature == "usage":
                assert (await call(client, "usage"))["total"]["tasks"] == 0
                return
            task = await call(
                client,
                "delegate",
                targets=["fake"],
                brief="@say done",
                group="example",
            )
            await call(client, "wait", task_ids=[task["task_id"]])
            if feature == "digest":
                digest = await call(client, "ls", group="example")
                assert digest["tasks"][0]["task_id"] == task["task_id"]
                assert digest["tasks"][0]["summary"] == "done"
                return
            refused = await client.call_tool("answer", {"task_id": task["task_id"], "option": "x"})
            assert refused.is_error
            assert "send" in text(refused)
            assert "dg " not in text(refused)

    asyncio.run(scenario())


def test_capabilities_waits_for_next_event(world: World) -> None:
    owner = world.orchestrator()
    assert owner.dg("capabilities", "--verbose").json["orchestrator"]["wait_command"] == ""


def test_finished_siblings_share_one_push(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    import io
    import time
    from dataclasses import replace

    from delegate.supervisor import Shell

    store, deps, first = in_process(world, "@say first", time.time)
    _, _, second = in_process(world, "@say second", time.time)
    first = replace(first, status="completed", result="x" * 8000, delivery="pushed")
    second = replace(
        second, status="completed", result="y" * 8000, delivery="pending", supervisor=None
    )
    store.save(first)
    store.save(second)
    for task in (first, second):
        thread = store.thread(task.thread_id)
        store.save(replace(thread, limits=replace(thread.limits, result_budget_bytes=20000)))
    role = deps.harnesses["fake"].orchestrator
    monkeypatch.setattr(role, "batch_completions", True, raising=False)
    sent = []

    async def push(owner: object, text: str) -> None:
        sent.append(text)

    monkeypatch.setattr(role, "push", push)

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            a = Shell(store.thread(first.thread_id), deps, group, io.StringIO())
            b = Shell(store.thread(second.thread_id), deps, group, io.StringIO())
            group.create_task(a.push(first))
            group.create_task(b.push(second))

    asyncio.run(scenario())
    assert len(sent) == 1
    assert first.id in sent[0] and second.id in sent[0]
    assert len(sent[0].encode()) <= 16000
    assert store.task(second.id).delivery == "read"


def test_codex_defers_completion_until_idle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.harnesses.codex import CodexOrchestrator
    from tests.test_codex import owner

    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    folder = tmp_path / "sessions" / "2026" / "01" / "01"
    folder.mkdir(parents=True)
    log = folder / "rollout-example-t-1.jsonl"
    log.write_text('{"type":"event_msg","payload":{"type":"task_started"}}\n')
    role = CodexOrchestrator()
    assert not role.push_ready(owner("t-1"))
    log.write_text(log.read_text() + '{"type":"event_msg","payload":{"type":"task_complete"}}\n')
    assert role.push_ready(owner("t-1"))


@pytest.mark.parametrize("check", ["fields", "pairs", "config", "input", "phase", "host"])
@pytest.mark.slow
def test_small_cli_fixes(world: World, check: str) -> None:
    from delegate.store import hostname

    owner = world.orchestrator()
    if check == "fields":
        task = owner.dg("delegate", "fake", "--group", "g", input="@say done").json["task_id"]
        world.settled(task)
        assert owner.dg("ls", "--group", "g", "--fields", "typo").code == 2
    elif check == "pairs":
        result = owner.dg("delegate", "fake", "rigid", input="@say done")
        assert result.json["tasks"] == [
            {"target": target, "task_id": task, "depth": 1, "max_depth": 1}
            for target, task in zip(("fake", "rigid"), result.json["task_ids"], strict=True)
        ]
    elif check == "config":
        assert owner.dg("config").json["error"]["next"] == "dg config check"
    elif check == "input":
        result = owner.dg("send", "ffff", input="")
        assert "with dg delegate" not in result.json["error"]["message"]
    elif check == "phase":
        task = owner.delegate("@sleep 30")
        world.started(task)
        assert owner.dg("status", task).json["task"].get("thread_phase") != "closed"
    else:
        task = owner.delegate("@say done")
        world.settled(task)
        assert hostname() not in owner.dg("ls", json_output=False).stdout


def test_reducer_prompt_names_inputs(world: World) -> None:
    import asyncio
    import io
    import time
    from dataclasses import replace

    from delegate.machine import DependenciesReady
    from delegate.supervisor import Shell

    store, deps, task = in_process(world, "@say reduce", time.time)
    source = replace(task, status="completed", result="input", delivery="read")
    store.save(source)
    task = replace(task, after=(source.id,))

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            shell = Shell(store.thread(task.thread_id), deps, group, io.StringIO())

            async def dependency(task_id: str) -> object:
                return source

            shell.dependency = dependency
            await shell.begin(task)
            event = await shell.inputs.get()
            assert isinstance(event, DependenciesReady)
            assert str(store.scratch(task.id) / "inputs") in event.text

    asyncio.run(scenario())


def test_prime_usage_is_metered() -> None:
    from delegate.routes.base import RouteEnv

    assert PrimeAgentWorker("unused").billing(RouteEnv()) == "metered"


def test_send_reads_dev_stdin(world: World) -> None:
    owner = world.orchestrator()
    task = owner.delegate("@say first")
    world.settled(task)
    result = owner.dg("send", task, "--brief-file", "/dev/stdin", input="@say followup")
    assert result.code == 0, result
    assert world.settled(result.json["task_id"]).result == "followup"


def test_claude_waits_for_background_shell(tmp_path: Path) -> None:
    import asyncio

    from delegate.types import TurnEnded
    from tests.test_claude import fed, result

    async def scenario() -> None:
        session, _ = fed(tmp_path)
        await session.prompt("run background work", None)
        turn = session.current()
        assert turn is not None
        await session.observe(
            {
                "type": "system",
                "subtype": "task_started",
                "task_id": "job",
                "task_type": "local_bash",
                "is_backgrounded": True,
            }
        )
        await session.observe(result(turn.id))
        events = []
        while not session.queue.empty():
            events.append(session.queue.get_nowait())
        assert not any(isinstance(event, TurnEnded) for event in events)
        await session.observe(
            {
                "type": "system",
                "subtype": "task_notification",
                "task_id": "job",
                "status": "completed",
            }
        )
        event = session.queue.get_nowait()
        assert isinstance(event, TurnEnded) and event.outcome == "completed"

    asyncio.run(scenario())


def test_mcp_notes_points_to_installed_harness_notes(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import time
    from dataclasses import replace

    from delegate.mcp_server import Tools
    from delegate.tasks import Services

    store, deps, task = in_process(world, "@say unused", time.time)
    owner = replace(store.thread(task.thread_id).owner, harness="claude")
    services = Services(
        config=deps.config,
        store=store,
        harnesses=deps.harnesses,
        routes=deps.routes,
        spawn=lambda _: True,
        environ=world.env,
    )
    tools = Tools(services, owner)
    monkeypatch.setattr(tools, "caller", lambda _: owner)
    result = asyncio.run(tools.capabilities(None))
    assert result["orchestrator"]["notes"] == str(
        Path(__file__).resolve().parents[1] / "skills" / "delegate" / "claude" / "NOTES.md"
    )


@pytest.mark.parametrize("live", [False, True])
def test_translator_restart_preserves_clients(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live: bool
) -> None:
    from types import SimpleNamespace

    from delegate.config import RouteConfig
    from delegate.routes import gemini_translator as gt
    from delegate.routes.base import RouteDown

    route = gt.GeminiTranslatorRoute(RouteConfig(name="r", kind="gemini-translator"), tmp_path)
    previous = gt.Record(pid=123, port=32123, fingerprint="old")
    monkeypatch.setattr(route, "record", lambda: previous)
    monkeypatch.setattr(route, "running", lambda: previous)
    monkeypatch.setattr(route, "stop_locked", lambda: True)
    monkeypatch.setattr(route, "active_threads", lambda: ("abcd",) if live else (), raising=False)
    monkeypatch.setattr(
        gt.subprocess, "Popen", lambda *a, **k: SimpleNamespace(pid=456, poll=lambda: None)
    )
    monkeypatch.setattr(gt, "read_health", lambda _: {"pid": 456, "route": "r"})
    monkeypatch.setattr(gt, "free", lambda _: True)
    if live:
        with pytest.raises(RouteDown) as error:
            route.start()
        assert "abcd" in str(error.value)
    else:
        assert route.start().port == previous.port


def test_agy_inactivity_fails_unanswered_steer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from delegate.harnesses.agy import AgyWorker
    from delegate.harnesses.base import Session
    from delegate.types import Event, HarnessFailed, TurnEnded, TurnStarted
    from tests.test_acp_replay import AGY_MODEL, TRANSLATED, launcher, misses, replay, spec_for

    worker = AgyWorker(launcher(tmp_path, "agy", "inactivity"))
    monkeypatch.setattr(worker, "inactivity_timeout_s", 0.05, raising=False)

    async def scenario() -> list:
        async def steer(session: Session, event: Event) -> None:
            if isinstance(event, TurnStarted):
                await session.steering.steer_turn(event.turn_id, "continue")

        return await asyncio.wait_for(
            replay(
                tmp_path, worker, spec_for(tmp_path, "agy", AGY_MODEL, TRANSLATED), "work", steer
            ),
            5,
        )

    events = asyncio.run(scenario())
    assert any(isinstance(event, HarnessFailed) for event in events)
    assert any(isinstance(event, TurnEnded) and event.outcome == "failed" for event in events)
    assert not misses(tmp_path)


def test_agy_network_banner_fails_turn(tmp_path: Path) -> None:
    import asyncio

    from delegate.harnesses.agy import AgyWorker
    from delegate.types import HarnessFailed, TurnEnded
    from tests.test_acp_replay import AGY_MODEL, TRANSLATED, launcher, misses, replay, spec_for

    worker = AgyWorker(launcher(tmp_path, "agy", "network_failure"))
    events = asyncio.run(
        replay(tmp_path, worker, spec_for(tmp_path, "agy", AGY_MODEL, TRANSLATED), "work")
    )
    assert any(isinstance(event, HarnessFailed) for event in events)
    assert isinstance(events[-1], TurnEnded) and events[-1].outcome == "failed"
    assert not misses(tmp_path)


def test_codex_reports_recorded_command_start(tmp_path: Path) -> None:
    import asyncio
    import json
    from types import SimpleNamespace

    from delegate.harnesses.codex import CodexSession
    from delegate.routes.base import RouteEnv
    from delegate.types import NativeSessionId, ToolCall
    from tests.test_codex import session_spec

    fixture = Path(__file__).parent / "fixtures" / "codex" / "steer.json"
    frames = [entry.get("frame", {}) for entry in json.loads(fixture.read_text())["entries"]]
    started = next(
        frame
        for frame in frames
        if frame.get("method") == "item/started"
        and frame.get("params", {}).get("item", {}).get("type") == "commandExecution"
    )
    session = CodexSession(SimpleNamespace(pid=123), session_spec(RouteEnv(), tmp_path))
    session.native_id = NativeSessionId(started["params"]["threadId"])
    asyncio.run(session.dispatch(started))
    assert not session.queue.empty()
    event = session.queue.get_nowait()
    assert isinstance(event, ToolCall)
    assert event.summary == started["params"]["item"]["command"]


def test_agy_steer_final_usage_is_complete(tmp_path: Path) -> None:
    from delegate.harnesses.acp import Turn
    from tests.test_acp_lifecycle import session_for

    session = session_for(tmp_path)
    turn = Turn("turn", None)
    turn.reports = [
        {"stopReason": "end_turn"},
        {"stopReason": "end_turn", "usage": {"inputTokens": 10, "outputTokens": 2}},
    ]
    usage = session.usage(turn)
    assert usage is not None
    assert usage.status == "complete"
    assert (usage.input_tokens, usage.output_tokens) == (10, 2)


@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.slow
def test_reducer_consumes_source_delivery(world: World, closed: bool) -> None:
    owner = world.orchestrator()
    owner.inbox_path.mkdir()
    source = owner.dg("delegate", "fake", input="@say input").json["task_id"]
    world.settled(source)
    world.until(lambda: world.task(source).delivery == "pending")
    if closed:
        owner.dg("close", source)
    reducer = owner.dg("delegate", "fake", "--after", source, input="@say reduced").json["task_id"]
    world.settled(reducer)
    assert world.task(source).delivery == "read"
    assert source not in {row["task_id"] for row in owner.dg("ls", "--pending").json["tasks"]}
    result = owner.dg("wait", "--timeout", "0.1")
    assert {task["id"] for task in result.json["tasks"]} == {reducer}


def test_fanout_keeps_target_pairs(world: World) -> None:
    owner = world.orchestrator()
    result = owner.dg("delegate", "fake", "rigid", input="@say done")
    pairs = [(task["target"], task["task_id"]) for task in result.json["tasks"]]
    assert pairs == list(zip(("fake", "rigid"), result.json["task_ids"], strict=True))


def test_local_task_status_omits_hostname(world: World) -> None:
    from delegate.store import hostname

    owner = world.orchestrator()
    task = owner.delegate("@say done")
    world.settled(task)
    assert hostname() not in owner.dg("status", task).stdout
