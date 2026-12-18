"""Help budgets and dg output metrics."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import World

from delegate.cli import COMMANDS, main
from delegate.metrics import record_output
from delegate.stats import aggregate_output, read_output


def est_tokens(text: str) -> int:
    return math.ceil(len(text) / 4)


def test_help_budgets(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_dir = tmp_path / "state"
    monkeypatch.setenv("DG_STATE_DIR", str(state_dir))
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    root_help = capsys.readouterr().out
    assert est_tokens(root_help) <= 300
    assert "--help --verbose" in root_help

    with pytest.raises(SystemExit) as exc_v:
        main(["--help", "--verbose"])
    assert exc_v.value.code == 0
    verbose_help = capsys.readouterr().out
    assert len(verbose_help) > len(root_help)

    for cmd in COMMANDS:
        with pytest.raises(SystemExit) as exc_c:
            main([cmd, "--help"])
        assert exc_c.value.code == 0
        cmd_help = capsys.readouterr().out
        assert est_tokens(cmd_help) <= 250, cmd

    rows = list(read_output(state_dir / "metrics"))
    assert len(rows) == 2 + len(COMMANDS)
    assert rows[0]["command"] == "help"
    assert rows[0]["chars"] == len(root_help)


def test_fake_help_ignores_real_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DG_METRICS_DIR", str(tmp_path))
    monkeypatch.setenv("DG_FAKE", "1")
    monkeypatch.delenv("DG_FAKE_SESSION", raising=False)
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "real")
    with pytest.raises(SystemExit):
        main(["--help"])
    assert [row["session"] for row in read_output(tmp_path)] == [None]


def test_output_metrics_aggregation(tmp_path: Path) -> None:
    from delegate.metrics import append

    root = tmp_path / "metrics"
    samples = [
        ("cli", "call", "ls", 400, "claude", "s1", None),
        ("cli", "call", "ls", 201, "claude", "s1", None),
        ("internal", "brief", "brief", 1000, "claude", "s1", "t1"),
        ("cli", "call", "status", 100, "codex", "s2", None),
    ]
    for surface, kind, command, chars, owner, session, task_id in samples:
        record_output(
            root,
            surface=surface,
            kind=kind,
            command=command,
            chars=chars,
            owner=owner,
            session=session,
            task_id=task_id,
        )
    append(
        root,
        "output",
        {
            "at": "2026-04-01T00:00:00Z",
            "surface": "mcp",
            "kind": "discovery",
            "command": "list_tools",
            "owner": "claude",
            "session": "s1",
            "task_id": None,
            "chars": 8000,
            "approx_tokens": 2000,
            "format": "mcp",
        },
    )

    summary = aggregate_output(read_output(root), owner="claude", session="s1")
    assert summary["calls"] == 2
    assert summary["chars"] == 601
    assert summary["approx_tokens"] == 151
    assert summary["briefs"] == {"count": 1, "chars": 1000, "approx_tokens": 250}
    assert summary["discovery"] == {"count": 1, "chars": 8000, "approx_tokens": 2000}
    assert summary["commands"] == [
        {
            "surface": "cli",
            "command": "ls",
            "calls": 2,
            "chars": 601,
            "approx_tokens": 151,
            "mean_chars": 300,
        }
    ]


def test_early_return_metrics_use_configured_dir_and_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.cli import main
    from delegate.stats import read_output

    fresh_state = tmp_path / "fresh-state"
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    metrics_root = tmp_path / "custom-metrics"
    (cfg_dir / "config.toml").write_text(f'metrics_dir = "{metrics_root}"\n', encoding="utf-8")

    monkeypatch.setenv("DG_STATE_DIR", str(fresh_state))
    monkeypatch.setenv("DG_CONFIG_DIR", str(cfg_dir))
    monkeypatch.delenv("DG_METRICS_DIR", raising=False)
    monkeypatch.setenv("DG_FAKE", "1")
    monkeypatch.setenv("DG_FAKE_SESSION", "sess-early")

    with pytest.raises(SystemExit):
        main(["--help"])
    assert main(["start", "--unknown"]) == 2

    rows = list(read_output(metrics_root))
    assert [row["command"] for row in rows] == ["help", "start"]
    assert all(row["session"] == "sess-early" for row in rows)
    assert not (fresh_state / "tasks").exists()
    assert not (fresh_state / "threads").exists()


@pytest.mark.slow
def test_tree_wait_preserves_large_approval_actions(world: World) -> None:
    from test_wait_tree import delegate_line, waiting_child

    owner = world.orchestrator()
    action = "x" * 5000
    direct = owner.delegate(
        f"@shell {delegate_line('@approve ' + action)}\n@gate", "--max-depth", "2"
    )
    child = waiting_child(world, direct)
    waited = owner.dg("wait", direct, "--tree")
    assert len(waited.stdout) <= 2000
    assert waited.json["task_id"] == child.id
    assert waited.payload["action"] == action


@pytest.mark.parametrize("text", ["", "hi", "é" * 20000, "a\r\nb\\N\t"])
def test_immutable_result_views(world: World, text: str) -> None:
    from test_store import created

    store = world.store
    task = replace(created(store), status="completed", result=text)
    store.save(task)
    path = Path(store.result_path(task))
    assert path.read_bytes() == text.encode()
    assert path.stat().st_mode & 0o777 == 0o600
    assert path.name == "result.txt"
    view = Path(store.result_path(task, ["missing"]))
    assert json.loads(view.read_bytes()) == {"missing": None}
    assert view.parent.stat().st_mode & 0o777 == 0o700
    assert store.result_path(task, ["missing"]) == str(view)
    with pytest.raises(FileExistsError):
        store.result_path(replace(task, result="changed"))
    assert path.read_bytes() == text.encode()
