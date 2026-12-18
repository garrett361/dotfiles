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
    out = capsys.readouterr().out
    return code, json.loads(out)


@pytest.fixture
def plain_shell(world: World, monkeypatch: pytest.MonkeyPatch) -> World:
    """This test process as a plain shell: no agent orchestrator among its parents."""
    for name, value in world.env.items():
        monkeypatch.setenv(name, value)
    return world


def test_delegate_without_an_agent_owner_is_refused(world: World) -> None:
    ran = world.shell().dg("start", "fake", input="@say hi")
    code, envelope = ran.code, ran.json
    assert code == 5
    assert envelope["ok"] is False
    assert envelope["error"]["kind"] == "owner_not_found"
    message = envelope["error"]["message"]
    assert all(word in message for word in ("sandbox", "Codex", "--brief-file", "heredoc"))
    assert envelope["error"]["next"] == "dg capabilities"


def test_read_commands_work_from_a_plain_shell(
    plain_shell: World, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    task_id = plain_shell.orchestrator().delegate("@say listed")
    plain_shell.settled(task_id)
    code, listing = run_main(["ls"], capsys, monkeypatch)
    assert (code, [row["task_id"] for row in listing["tasks"]]) == (0, [task_id])
    code, status = run_main(["status", task_id], capsys, monkeypatch)
    assert (code, status["task"]["id"], status["task"]["result"]) == (0, task_id, "listed")


def test_an_unknown_task_is_refused_with_its_kind_and_next(
    plain_shell: World, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    code, envelope = run_main(["status", "ffff.1"], capsys, monkeypatch)
    assert code == 5
    assert envelope["error"]["kind"] == "unknown_task"
    assert envelope["error"]["next"] == "dg ls --all --verbose"


def test_bad_arguments_exit_two_with_an_envelope(
    plain_shell: World, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    code, envelope = run_main(["queue", "a41c", "--delivery", "sideways"], capsys, monkeypatch)
    assert code == 2
    assert envelope["error"]["kind"] == "bad_arguments"
    assert envelope["error"]["next"] == "dg --help"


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
    assert envelope["error"]["kind"] == "input_required"


def test_an_invalid_config_is_refused_with_its_issues(
    plain_shell: World, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    config = Path(plain_shell.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text("[limits]\nmax_running = 'many'\n")
    code, envelope = run_main(["doctor"], capsys, monkeypatch)
    assert code == 5
    assert envelope["error"]["kind"] == "config_invalid"
    assert [issue["where"] for issue in envelope["issues"]] == ["limits.max_running"]
    assert envelope["error"]["next"] == "dg doctor --help"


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
    assert ran.json["tasks"][0]["id"] == task_id
    assert ran.json["tasks"][0]["status"] == status


@pytest.mark.slow
def test_push_wait_timeout_exits_four_without_pull_advice(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@sleep 30")
    ran = orchestrator.dg("wait", task_id, "--timeout", "0.01s")
    assert ran.code == 4
    assert ran.json["timed_out"] is True
    assert ran.json["next"] == ""


@pytest.mark.slow
def test_a_question_is_answered_by_option_and_an_approval_only_from_a_terminal(
    world: World,
) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate(f"{QUESTION}\n@approve rm -r build")
    worker = task_id.rpartition(".")[0]
    assert orchestrator.dg("wait", task_id, "--timeout", "10").code == 3
    assert orchestrator.dg("answer", worker, "--option", "dev").json["ok"] is True
    world.until(lambda: any(r.request_id == "r2" for r in world.task(task_id).pending))
    assert orchestrator.dg("answer", worker, "--request", "r1", "--option", "dev").code == 0
    refused = orchestrator.dg("answer", worker, "--request", "r2", input="yes")
    assert refused.json["error"]["kind"] == "cannot_approve"
    from_agent = orchestrator.dg("approve", worker)
    assert from_agent.json["error"]["kind"] == "cannot_approve"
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
    assert (ran.code, ran.json["task"]["status"]) == (0, "cancelled")
    again = orchestrator.dg("cancel", task_id)
    assert (again.code, again.json["task"]["status"]) == (0, "cancelled")
    assert orchestrator.dg("close", task_id.rpartition(".")[0]).code == 0
    assert world.all_gone()


def test_dg_fake_replaces_the_real_harnesses_unless_it_names_them(tmp_path: Path) -> None:
    from delegate import registry

    state = {"DG_STATE_DIR": str(tmp_path)}
    assert set(registry.harnesses(state)) == {"claude", "codex", "agy", "prime-agent"}
    assert set(registry.harnesses({**state, "DG_FAKE": "1"})) == {"fake"}
    assert set(registry.harnesses({**state, "DG_FAKE": "agy,codex"})) == {"fake", "agy", "codex"}


def test_negative_message_slice_separated_from_option(
    plain_shell: World, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    task_id = plain_shell.orchestrator().delegate("@say first\n@say second")
    plain_shell.settled(task_id)
    code, envelope = run_main(["messages", task_id, "-3:"], capsys, monkeypatch)
    assert code == 0
    assert envelope["messages"] == ["first", "second", "second"]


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
    assert (
        orchestrator.dg("answer", task_id.rpartition(".")[0], "--brief-file", str(reply)).json["ok"]
        is True
    )
    assert world.settled(task_id).result == "answer=the dev branch"


def test_claude_send_uses_no_id_wait(tmp_path: Path) -> None:
    from delegate.config import Config
    from delegate.harnesses.claude import ClaudeHarness
    from delegate.machine import Sent
    from delegate.model import Owner
    from delegate.output import Context, reply_outcome
    from delegate.owner import proc_ref
    from delegate.store import Store
    from delegate.types import TaskId

    owner = Owner(proc=proc_ref(), harness="claude", session="s", parent_thread=None)
    ctx = Context(
        environ={},
        config=Config(),
        store=Store(tmp_path),
        harnesses={"claude": ClaudeHarness(tmp_path)},
    )
    result = reply_outcome(
        ctx, owner, Sent(delivery="steer", outcome="steered", task_id=TaskId("abcd"))
    )
    assert result.envelope["next"].strip() == "dg wait"


def test_group_help_explains_spilled_results(world: World) -> None:
    result = world.orchestrator().dg("group", "--help", "--verbose", json_output=False)
    assert "Read large results from the file at result_path" in result.stdout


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
    text = owner.dg("usage", json_output=False).stdout
    total = next(line for line in text.splitlines() if line.startswith("total"))
    assert "$0.0050+unpriced real" in total
    assert "$0.0100+unpriced notional" in total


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
