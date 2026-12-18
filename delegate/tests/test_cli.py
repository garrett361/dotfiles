import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import World

from delegate.cli import main

QUESTION = "@ask which branch? | main | dev"


def run_main(
    argv: list[str], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> tuple[int, dict]:
    code = main([*argv, "--json"])
    streams = capsys.readouterr()
    return code, json.loads(streams.err if code in (2, 5) else streams.out)


@pytest.fixture
def plain_shell(world: World, monkeypatch: pytest.MonkeyPatch) -> World:
    """This test process as a plain shell: no agent orchestrator among its parents."""
    for name, value in world.env.items():
        monkeypatch.setenv(name, value)
    return world


def test_delegate_without_an_agent_owner_is_refused(world: World) -> None:
    ran = world.shell().dg("start", "fake", input="@say hi")
    code, envelope = ran.code, ran.error
    assert code == 5
    assert envelope["kind"] == "owner_not_found"
    message = envelope["message"]
    assert all(word in message for word in ("sandbox", "Codex", "--brief-file", "heredoc"))
    assert envelope["next"] == "dg capabilities"


def test_read_commands_work_from_a_plain_shell(
    plain_shell: World, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    task_id = plain_shell.orchestrator().delegate("@say listed")
    plain_shell.settled(task_id)
    code, listing = run_main(["ls"], capsys, monkeypatch)
    assert (code, listing["task_id"]) == (0, task_id)
    code, status = run_main(["status", task_id], capsys, monkeypatch)
    assert (code, status["task_id"], Path(status["path"]).read_text()) == (0, task_id, "listed")


def test_an_unknown_task_is_refused_with_its_kind_and_next(
    plain_shell: World, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    code, envelope = run_main(["status", "ffff.1"], capsys, monkeypatch)
    assert code == 5
    assert envelope["kind"] == "unknown_task"
    assert envelope["next"] == "dg ls --all"


def test_bad_arguments_exit_two_on_stderr(
    plain_shell: World, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    code, envelope = run_main(["queue", "a41c", "--delivery", "sideways"], capsys, monkeypatch)
    assert code == 2
    assert envelope["kind"] == "bad_arguments"
    assert envelope["next"] == "dg queue --help"
    code, envelope = run_main(["status", "bad/id"], capsys, monkeypatch)
    assert (code, envelope["subject"], envelope["next"]) == (2, "bad/id", "dg status --help")


def test_text_from_a_terminal_is_refused_rather_than_awaited(
    plain_shell: World, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    task_id = plain_shell.orchestrator().delegate("@say first")
    plain_shell.settled(task_id)
    terminal = io.StringIO("")
    monkeypatch.setattr(terminal, "isatty", lambda: True)
    monkeypatch.setattr(sys, "stdin", terminal)
    code, envelope = run_main(["queue", task_id.rpartition(".")[0]], capsys, monkeypatch)
    assert code == 2
    assert envelope["kind"] == "input_required"


def test_an_invalid_config_is_refused_with_its_issues(
    plain_shell: World, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    config = Path(plain_shell.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text("[limits]\nmax_running = 'many'\n")
    code, envelope = run_main(["ls"], capsys, monkeypatch)
    assert str(config) in envelope["message"]
    assert code == 5
    assert envelope["kind"] == "config_invalid"
    assert envelope["subject"] == "limits.max_running"
    assert envelope["next"] == "dg doctor --help"


EXITS = {
    "completed": ("@say done", 0, "completed"),
    "failed": ("@fail", 1, "failed"),
    "waiting on a question": (QUESTION, 3, "waiting"),
}


@pytest.mark.parametrize(("brief", "code", "status"), EXITS.values(), ids=EXITS.keys())
def test_wait_exits_by_the_task_status(world: World, brief: str, code: int, status: str) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate(brief)
    ran = orchestrator.dg("wait", task_id, "--timeout", "10")
    assert ran.code == code
    assert ran.json["task_id"] == task_id
    assert ran.json["status"] == status
    if status == "waiting":
        worker = task_id.rpartition(".")[0]
        assert ran.payload["answer"] == f"dg answer {worker} --request={ran.json['request_id']}"


@pytest.mark.slow
def test_push_wait_timeout_exits_four_without_pull_advice(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@sleep 30")
    ran = orchestrator.dg("wait", task_id, "--timeout", "0.01s")
    assert ran.code == 4
    assert ran.json == {
        "kind": "timeout",
        "task_id": None,
        "status": None,
        "parent_worker_id": None,
        "request_id": None,
        "path": None,
    }


@pytest.mark.slow
def test_a_question_is_answered_by_option_and_an_approval_only_from_a_terminal(
    world: World,
) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate(f"{QUESTION}\n@approve rm -r build")
    worker = task_id.rpartition(".")[0]
    assert orchestrator.dg("wait", task_id, "--timeout", "10").code == 3
    assert orchestrator.dg("answer", worker, "--option", "dev").json == {
        "task_id": task_id,
        "status": "running",
    }
    world.until(lambda: any(r.request_id == "r2" for r in world.task(task_id).pending))
    assert orchestrator.dg("answer", worker, "--request", "r1", "--option", "dev").code == 0
    refused = orchestrator.dg("answer", worker, "--request", "r2", input="yes")
    assert refused.error["kind"] == "cannot_approve"
    from_agent = orchestrator.dg("approve", worker)
    assert from_agent.error["kind"] == "cannot_approve"
    code, output = in_terminal(world, ["approve", worker, "--json"])
    assert code == 0, output
    assert world.settled(task_id).result == "verdict=allow_once"


def in_terminal(world: World, argv: list[str]) -> tuple[int, str]:
    """Run dg with a controlling terminal, as the user would from their own shell."""
    request = {"argv": [sys.executable, "-m", "delegate", *argv], "terminal": True}
    ran = world.shell().request(request)
    return ran["code"], ran["stdout"]


@pytest.mark.slow
def test_cancel_stops_the_task_and_reports_it(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@sleep 30")
    ran = orchestrator.dg("cancel", task_id)
    assert (ran.code, ran.json["status"]) == (0, "cancelled")
    again = orchestrator.dg("cancel", task_id)
    assert (again.code, again.json["status"]) == (0, "cancelled")
    assert orchestrator.dg("close", task_id.rpartition(".")[0]).code == 0
    assert world.all_gone()


def test_dg_fake_replaces_the_real_harnesses_unless_it_names_them(tmp_path: Path) -> None:
    from delegate import registry

    state = {"DG_STATE_DIR": str(tmp_path)}
    assert set(registry.harnesses(state)) == {"claude", "codex", "agy", "prime-agent"}
    assert set(registry.harnesses({**state, "DG_FAKE": "1"})) == {"fake"}
    assert set(registry.harnesses({**state, "DG_FAKE": "agy,codex"})) == {"fake", "agy", "codex"}


@pytest.mark.slow
def test_a_question_is_answered_from_a_file(world: World, tmp_path: Path) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@ask Which branch?")
    assert orchestrator.dg("wait", task_id, "--timeout", "10").code == 3
    reply = tmp_path / "reply.txt"
    reply.write_text("the dev branch")
    both = orchestrator.dg(
        "answer", task_id.rpartition(".")[0], "--option", "dev", "--brief-file", str(reply)
    )
    assert both.code == 2
    assert orchestrator.dg(
        "answer", task_id.rpartition(".")[0], "--brief-file", str(reply)
    ).json == {"task_id": task_id, "status": "running"}
    assert world.settled(task_id).result == "answer=the dev branch"


def test_mixed_usage_total_keeps_priced_spend(world: World) -> None:
    from dataclasses import replace

    from delegate.usage import UsageTotals

    owner = world.orchestrator()
    for usage in (
        UsageTotals(turns=1, unpriced_turns=1),
        UsageTotals(turns=1, cost_usd=0.005, notional_usd=0.01),
    ):
        task_id = owner.delegate("@say done")
        task = world.settled(task_id)
        world.store.save(replace(task, usage=usage))
    total = owner.dg("usage").json
    assert (total["cost_usd"], total["notional_usd"], total["unpriced_turns"]) == (0.005, 0.01, 1)


def test_fake_process_does_not_load_unselected_harnesses() -> None:
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from delegate.registry import harnesses; "
            'harnesses({"DG_FAKE":"1"}); print("delegate.harnesses.claude" in sys.modules)',
        ],
        env=os.environ,
        capture_output=True,
        text=True,
        check=True,
    )
    assert probe.stdout.strip() == "False"


def test_messages_parser_handles_negative_slices_and_flags() -> None:
    from delegate.cli import build_parser

    parser = build_parser()
    for argv, expected_slice, expected_json in (
        (["messages", "a41c"], ":", False),
        (["messages", "a41c", "-1"], "-1", False),
        (["messages", "a41c", "-3:"], "-3:", False),
        (["messages", "a41c", "-3:-1", "--json"], "-3:-1", True),
        (["messages", "a41c", "--json", "-1"], "-1", True),
        (["messages", "a41c", "--", "-2:"], "-2:", False),
        (["messages", "a41c", "::-1"], "::-1", False),
    ):
        parsed = parser.parse_args(argv)
        assert parsed.task_id == "a41c"
        assert parsed.slice == expected_slice
        assert parsed.json is expected_json


@pytest.mark.parametrize("as_json", [False, True])
@pytest.mark.parametrize("lower", [False, True])
def test_record_streams(world: World, as_json: bool, lower: bool) -> None:
    (Path(world.env["DG_CONFIG_DIR"]) / "config.local.toml").write_text(
        '[targets.fake]\npermissions = "full-access"\n'
    )
    owner = world.orchestrator("--mode", "approval-required")

    def check(*args: str, expected: dict, text: str | None = None) -> None:
        ran = owner.dg(*args, input=text, json_output=as_json)
        assert (ran.code, ran.stderr) == (0, "")
        assert ran.stdout == wire(expected, as_json)

    flags = ("--permissions", "auto") if lower else ()
    start = owner.dg("start", "fake", *flags, input="@gate", json_output=as_json)
    task = "fake.a.1"
    worker = "fake.a"
    status = start.json["status"] if as_json else start.stdout.split("\t")[2]
    assert status in ("starting", "running")
    assert start.stdout == wire(
        {
            "task_id": task,
            "target": "fake",
            "status": status,
            "delivery": "push",
            "depth": 1,
            "max_depth": 1,
            "permissions": "auto" if lower else "full-access",
            "may_request_approval": lower,
        },
        as_json,
    )
    assert start.stderr == ""
    world.started(task)
    check("steer", worker, text="change", expected={"task_id": task, "outcome": "steered"})
    check("queue", worker, text="@gate", expected={"task_id": "fake.a.2", "outcome": "queued"})
    check("cancel", task, expected={"task_id": task, "status": "cancelled"})
    check("close", worker, expected={"worker_id": worker, "outcome": "closed"})


def wire(record: dict, as_json: bool) -> str:
    if as_json:
        return json.dumps(record, separators=(",", ":")) + "\n"
    return (
        "\t".join(
            r"\N" if value is None else str(value) if isinstance(value, str) else json.dumps(value)
            for value in record.values()
        )
        + "\n"
    )


@pytest.mark.parametrize("as_json", [False, True])
def test_report_records(world: World, as_json: bool) -> None:
    shell = world.shell()
    for argv, expected in (
        (
            ("capabilities",),
            {"delivery": None, "max_running": 8, "depth": None, "max_depth": 1, "target_count": 2},
        ),
        (("doctor", "fake"), {"target": "fake", "harness": "fake", "status": "ready"}),
        (
            ("usage",),
            {
                "tasks": 0,
                "turns": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cost_usd": 0.0,
                "notional_usd": 0.0,
                "unpriced_turns": 0,
                "incomplete_turns": 0,
            },
        ),
    ):
        ran = shell.dg(*argv, json_output=as_json)
        assert (ran.code, ran.stderr) == (0, "")
        path = ran.json["path"] if as_json else ran.stdout.rstrip("\n").split("\t")[-1]
        assert ran.stdout == wire({**expected, "path": path}, as_json)
        assert Path(path).name == argv[0] + ".json"
        assert isinstance(json.loads(Path(path).read_bytes()), dict)
    hook = shell.dg("hook", "fake", "event", input="{}", json_output=as_json)
    assert (hook.code, hook.stdout, hook.stderr) == (0, "", "")


@pytest.mark.parametrize("as_json", [False, True])
@pytest.mark.parametrize("decision", ["approve", "deny"])
@pytest.mark.slow
def test_input_receipts(world: World, decision: str, as_json: bool) -> None:
    owner = world.orchestrator()
    task = owner.delegate(f"{QUESTION}\n@approve test")
    worker = task.rpartition(".")[0]
    assert owner.dg("wait", task).code == 3
    expected = wire({"task_id": task, "status": "running"}, as_json)
    answer = owner.dg("answer", worker, "--option", "dev", json_output=as_json)
    assert (answer.code, answer.stdout, answer.stderr) == (0, expected, "")
    world.until(lambda: any(r.request_id == "r2" for r in world.task(task).pending))
    code, output = in_terminal(world, [decision, worker, *(["--json"] if as_json else [])])
    assert (code, output) == (0, expected.replace("\n", "\r\n"))


def test_usage_refusal_encoding(world: World) -> None:
    shell = world.shell()
    for args, as_json in [
        (("--json", "bad"), True),
        (("--json=x",), False),
        (("--", "--json"), False),
    ]:
        result = shell.dg("status", *args, json_output=False)
        assert (result.code, result.stdout) == (2, "")
        if as_json:
            assert list(json.loads(result.stderr)) == ["kind", "subject", "message", "next"]
        else:
            assert result.stderr.split("\t")[0] == "bad_arguments"


def test_gc_reports_only_successful_removals(
    plain_shell: World, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from test_store import created

    store = plain_shell.store
    first, second = (replace(created(store), status="completed") for _ in range(2))
    for task in (first, second):
        store.save(task)
        (store.scratch(task.id) / "data").touch()
    import shutil

    remove = shutil.rmtree

    def selective(path: Path, **kwargs: object) -> None:
        if path == store.scratch(first.id):
            raise PermissionError
        remove(path, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", selective)
    assert main(["gc", "scratch", "--apply", "--json"]) == 5
    output = capsys.readouterr()
    assert json.loads(output.err)["subject"] == first.id
    assert json.loads(output.out) == {"task_id": second.id, "dry_run": False}
    assert (store.scratch(first.id) / "data").exists()
    assert not (store.scratch(second.id) / "data").exists()


def test_fanout_keeps_created_tasks_after_storage_failure(
    plain_shell: World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from test_store import created

    from delegate.store import Store

    store = plain_shell.store
    owner = store.thread(created(store).thread_id).owner
    monkeypatch.setattr("delegate.cli.find_owner", lambda ctx: owner)
    monkeypatch.setattr(sys, "stdin", io.StringIO("@say ok"))
    join = Store.join_group

    def selective(self: Store, owner: object, name: str, task_id: str) -> None:
        if task_id.startswith("rigid."):
            raise PermissionError
        join(self, owner, name, task_id)

    monkeypatch.setattr(Store, "join_group", selective)
    assert main(["start", "fake", "rigid", "--json"]) == 5
    output = capsys.readouterr()
    assert json.loads(output.err)["subject"] == "rigid"
    assert not any(task.id.startswith("rigid.") for task in store.tasks().tasks)
    assert store.task(json.loads(output.out)["task_id"]).title == "@say ok"


@pytest.mark.parametrize("as_json", [False, True])
def test_settled_task_records(world: World, as_json: bool) -> None:
    owner = world.orchestrator()
    task = owner.delegate("@say done", "--group", "test")
    settled = world.settled(task)
    thread = world.store.thread(settled.thread_id)
    path = str(world.store.task_dir(task) / "result.txt")
    observation = {
        "kind": "result",
        "task_id": task,
        "status": "completed",
        "parent_worker_id": None,
        "request_id": None,
        "path": path,
    }
    assert settled.finished_at is not None and settled.finished_at >= settled.created
    group = {
        "task_id": task,
        "status": "completed",
        "elapsed_s": int(settled.finished_at - settled.created),
        "folder": str(world.store.group_folder(thread.owner, "test")),
        "path": path,
    }
    for args, record in (
        (("status", task), observation),
        (("wait", task), observation),
        (("group", "test"), group),
        (("gc", "scratch"), {"task_id": task, "dry_run": True}),
    ):
        ran = owner.dg(*args, json_output=as_json)
        assert (ran.code, ran.stdout, ran.stderr) == (0, wire(record, as_json), "")


@pytest.mark.parametrize("as_json", [False, True])
def test_gc_records(world: World, as_json: bool) -> None:
    from test_store import created

    from delegate.metrics import append

    store = world.store
    task = created(store)
    report = Path(store.report("ls", {}))
    root = store.root / "metrics"
    append(root, "tasks", {}, now=1)
    [metric] = (root / "tasks").glob("*.jsonl")
    shell = world.shell()
    for target, subject in (
        ("metrics", {"path": str(metric)}),
        ("threads", {"worker_id": task.thread_id}),
    ):
        for apply in (False, True):
            flags = ["--apply"] if apply else []
            ran = shell.dg("gc", target, "--older-than", "0s", *flags, json_output=as_json)
            assert (ran.code, ran.stderr) == (0, "")
            assert ran.stdout == wire({**subject, "dry_run": not apply}, as_json)
    assert not metric.exists() and not report.exists() and not store.exists(task.id)
