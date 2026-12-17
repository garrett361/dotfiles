import asyncio
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from conftest import World

from delegate.cli import BadArguments, build_parser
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
    assert waited.json["tasks"][0]["fields"] == {"x": 3}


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
    orchestrator = world.orchestrator()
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
