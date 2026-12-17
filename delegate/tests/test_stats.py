import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from conftest import World

from delegate.cli import main
from delegate.metrics import append
from delegate.stats import aggregate, read


def record(wall: int, *, outcome: str = "completed", reasoning: int | None = 2) -> dict:
    return {
        "v": 1,
        "harness": "fake",
        "model": "model",
        "effort": None,
        "target": "worker",
        "outcome": outcome,
        "billing": "metered",
        "wall_s": wall,
        "turns": 1,
        "ended_at": "2026-01-02T00:00:00.000Z",
        "input_tokens": 10,
        "cache_read_tokens": 3,
        "cache_write_tokens": 0,
        "output_tokens": 4,
        "reasoning_tokens": reasoning,
        "reasoning_cost_usd": 0.01 if reasoning is not None else None,
        "cost_usd": 0.02,
        "tool_calls": 1,
    }


def test_aggregates_keep_unknowns_and_separate_subscription_cost() -> None:
    rows = [record(1), record(3, outcome="failed"), record(10, reasoning=None)]
    rows[-1]["billing"] = "subscription"
    (result,) = aggregate(rows, ("harness", "model", "effort"))
    assert result["count"] == 3
    assert result["success_rate"] == 2 / 3
    assert result["median_wall_s"] == 3
    assert result["p90_wall_s"] == 10
    assert result["reasoning_tokens"] == 4
    assert result["reasoning_cost_usd"] == 0.02
    assert result["reasoning_output_share"] == 0.5
    assert result["unknown_tasks"] == {"reasoning_tokens": 1, "reasoning_cost_usd": 1}
    assert result["cost_usd"] == 0.04
    assert result["notional_usd"] == 0.02
    assert result["output_tokens"] == 12


def test_stats_reads_tasks_and_filters_by_end_date(tmp_path: Path) -> None:
    append(tmp_path, "tasks", record(1))
    append(tmp_path, "tasks", record(2) | {"ended_at": "2026-01-01T23:59:59.999Z"})
    append(tmp_path, "turns", record(99))
    rows = list(read(tmp_path, datetime(2026, 1, 2, tzinfo=UTC)))
    assert [row["wall_s"] for row in rows] == [1]
    assert aggregate(rows, ())[0]["reasoning_output_share"] == 0.5


def test_stats_bounds_rows_after_aggregation(world: World) -> None:
    for index in range(7):
        append(world.store.root / "metrics", "tasks", record(1) | {"model": f"m{index}"})
    shell = world.shell()
    compact = shell.dg("stats", "--by", "model").json
    full = shell.dg("stats", "--by", "model", "--verbose").json
    assert compact["rows"] == full["rows"][:5]
    assert (compact["omitted"], full["omitted"], len(full["rows"])) == (2, 0, 7)


@pytest.mark.parametrize(
    "args",
    [
        ["--by", "harness,harness"],
        ["--by", "secret"],
        ["--by", "harness,"],
        ["--since", "2026-02-30"],
        ["--since", "20260102"],
    ],
)
def test_invalid_stats_arguments_fail_before_context(
    args: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def forbidden(*args: object) -> None:
        pytest.fail("runtime setup")

    monkeypatch.setattr("delegate.cli.context", forbidden)
    assert main(["stats", *args, "--json"]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["error"]["kind"] == "bad_arguments"
    assert "accepted=" in result["error"]["message"]


def test_metrics_and_stats_follow_worker_turns(world: World) -> None:
    orchestrator = world.orchestrator()
    first = orchestrator.delegate("@say one")
    world.settled(first)
    sent = orchestrator.dg("send", first, input="@say two")
    assert sent.code == 0
    second = sent.json["task_id"]
    world.settled(second)
    result = world.shell().dg("stats", "--by", "harness")
    assert result.code == 0, result.stderr
    (row,) = result.json["rows"]
    assert row["count"] == 2
    assert row["turns"] == 2
    assert row["success_rate"] == 1
    assert row["harness"] == "fake"
    root = world.store.root / "metrics"
    turns = [
        json.loads(line)
        for path in (root / "turns").glob("*.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert {turn["task_id"] for turn in turns} == {first, second}


def test_newer_metric_version_is_refused_even_outside_date_filter(tmp_path: Path) -> None:
    from delegate.state_version import UnsupportedVersion

    append(tmp_path, "tasks", record(1) | {"v": 2})
    with pytest.raises(UnsupportedVersion, match=r"metrics\.v=2"):
        list(read(tmp_path, datetime(2030, 1, 1, tzinfo=UTC)))


def test_unknown_metric_fields_are_ignored(tmp_path: Path) -> None:
    append(tmp_path, "tasks", record(1) | {"future": {"nested": [1, 2]}})
    assert aggregate(read(tmp_path), ()) == aggregate([record(1)], ())


@pytest.mark.parametrize(
    "change",
    [
        {"v": True},
        {"v": 0},
        {"v": "1"},
        {"wall_s": -1},
        {"wall_s": "bad"},
        {"ended_at": "2026-01-02"},
        {"reasoning_tokens": -1},
        {"harness": []},
    ],
)
def test_malformed_metrics_are_refused(tmp_path: Path, change: dict) -> None:
    append(tmp_path, "tasks", record(1) | change)
    with pytest.raises((ValueError, RuntimeError)):
        list(read(tmp_path))


def test_duplicate_task_metrics_keep_first_complete_row(tmp_path: Path) -> None:
    first = {**record(2), "task_id": "task"}
    retry = {**record(3, reasoning=None), "task_id": "task", "turns": 0, "input_tokens": None}
    append(tmp_path, "tasks", first)
    append(tmp_path, "tasks", retry)
    rows = list(read(tmp_path))
    assert rows == [first]
    (summary,) = aggregate(rows, ())
    assert summary["count"] == 1
    assert summary["input_tokens"] == 10


def test_stats_table_marks_columns_that_leave_tasks_out() -> None:
    from delegate.cli import stats_cell

    rows = [record(1), record(3, reasoning=None)]
    (result,) = aggregate(rows, ())
    assert stats_cell(result, "reasoning_tokens") == "2 (+1 unknown)"
    assert stats_cell(result, "output_tokens") == "8"
    (none_known,) = aggregate([record(1, reasoning=None)], ())
    assert stats_cell(none_known, "reasoning_tokens") == "unknown"


def test_silent_hooks_skipped_and_nonempty_hooks_counted(tmp_path: Path) -> None:
    from delegate.metrics import record_output
    from delegate.stats import aggregate_output, read_output

    root = tmp_path / "metrics"
    record_output(root, surface="cli", kind="call", command="hook", chars=0, owner="claude")
    record_output(root, surface="cli", kind="call", command="hook", chars=200, owner="claude")
    record_output(root, surface="cli", kind="call", command="ls", chars=400, owner="claude")

    summary = aggregate_output(read_output(root), owner="claude")
    assert summary["calls"] == 2
    assert summary["chars"] == 600
    assert [row["command"] for row in summary["commands"]] == ["ls", "hook"]


def test_output_bounded_fields_verbose_labels_and_pushes(tmp_path: Path) -> None:
    from delegate.cli import dg_output_lines
    from delegate.metrics import record_output
    from delegate.stats import aggregate_output, read_output

    root = tmp_path / "metrics"
    record_output(
        root,
        surface="cli",
        kind="call",
        command="status",
        chars=200,
        outcome="ok",
        items=1,
        spilled=1,
        fmt="json",
    )
    record_output(root, surface="cli", kind="call", command="status", chars=100)
    record_output(root, surface="internal", kind="brief", command="brief", chars=400)
    record_output(root, surface="internal", kind="brief", command="correction", chars=200)
    record_output(root, surface="internal", kind="push", command="push", chars=300, items=2)
    record_output(root, surface="mcp", kind="discovery", command="list_tools", chars=800)

    rows = list(read_output(root))
    assert any(r["command"] == "correction" for r in rows)
    assert any(r["kind"] == "push" and r["items"] == 2 for r in rows)
    summary = aggregate_output(rows)
    assert summary["pushes"] == {"count": 1, "chars": 300, "approx_tokens": 75}
    assert summary["briefs"] == {"count": 2, "chars": 600, "approx_tokens": 150}
    cmd = summary["commands"][0]
    assert cmd["mean_chars"] == 150
    assert cmd["spilled_calls"] == 1

    lines = "\n".join(dg_output_lines(summary, verbose=True, scope="session"))
    assert "est_emitted,upper_bound" in lines
    assert "scope=session" in lines
    assert "pushes=~75tok" in lines
    assert "worker_prompts=~150tok" in lines
    assert "discovery(startup_est)=~200tok" in lines
    assert "mean=150 spills=1/1" in lines


def test_metrics_dated_files_legacy_readable_and_manual_prune(tmp_path: Path) -> None:
    import re

    from delegate.metrics import append, prune_metrics
    from delegate.stats import read_output
    from delegate.store import hostname

    root = tmp_path / "metrics"
    host = re.sub(r"[^A-Za-z0-9._-]", "_", hostname())
    now = datetime(2026, 6, 15, 12, 0, tzinfo=UTC).timestamp()
    old = datetime(2026, 6, 1, 12, 0, tzinfo=UTC).timestamp()
    append(
        root,
        "output",
        {
            "at": "2026-06-01T12:00:00.000Z",
            "surface": "cli",
            "kind": "call",
            "command": "ls",
            "chars": 40,
            "approx_tokens": 10,
        },
        now=old,
    )
    append(
        root,
        "output",
        {
            "at": "2026-06-15T12:00:00.000Z",
            "surface": "cli",
            "kind": "call",
            "command": "ls",
            "chars": 40,
            "approx_tokens": 10,
        },
        now=now,
    )
    legacy = root / "output" / f"{host}.jsonl"
    legacy.write_text(
        json.dumps(
            {
                "v": 1,
                "at": "2026-05-01T12:00:00.000Z",
                "surface": "cli",
                "kind": "call",
                "command": "ls",
                "chars": 40,
                "approx_tokens": 10,
            }
        )
        + "\n"
    )
    other_host = root / "output" / "other-host-2026-05-01.jsonl"
    other_host.write_text(legacy.read_text())

    assert len(list(read_output(root))) == 4

    dry = prune_metrics(root, 7 * 86400, apply=False, now=now)
    assert dry == [str(root / "output" / f"{host}-2026-06-01.jsonl")]
    assert (root / "output" / f"{host}-2026-06-01.jsonl").exists()

    applied = prune_metrics(root, 7 * 86400, apply=True, now=now)
    assert applied == dry
    assert not (root / "output" / f"{host}-2026-06-01.jsonl").exists()
    assert (root / "output" / f"{host}-2026-06-15.jsonl").exists()
    assert legacy.exists()
    assert other_host.exists()


def test_export_metrics_omits_private_fields(tmp_path: Path) -> None:
    from delegate.metrics import append, record_output
    from delegate.stats import export_metrics

    root = tmp_path / "metrics"
    append(
        root,
        "tasks",
        {
            "task_id": "secret-task-123",
            "thread_id": "secret-thread-456",
            "group": "secret-group",
            "parent_task_id": None,
            "target": "my-private-target",
            "harness": "claude",
            "harness_version": "1.0",
            "model": "private-model-name",
            "model_reported": None,
            "effort": "high",
            "mode": "auto",
            "started_at": "2026-06-15T10:00:00.000Z",
            "ended_at": "2026-06-15T10:01:00.000Z",
            "wall_s": 60.0,
            "outcome": "completed",
            "failure_kind": None,
            "turns": 2,
            "tool_calls": 3,
            "result_bytes": 100,
            "billing": "api",
            "cost_usd": 0.1,
            "reasoning_cost_usd": None,
            "input_tokens": 100,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
            "output_tokens": 50,
            "reasoning_tokens": 10,
        },
    )
    record_output(
        root,
        surface="cli",
        kind="call",
        command="hook",
        chars=0,
        owner="claude",
        session="secret-session-789",
    )
    record_output(
        root,
        surface="cli",
        kind="call",
        command="status",
        chars=200,
        owner="claude",
        session="secret-session-789",
        task_id="secret-task-123",
        outcome="ok",
        items=1,
        spilled=1,
        fmt="json",
    )

    exported = export_metrics(root)
    blob = json.dumps(exported)
    for forbidden in (
        "secret-task-123",
        "secret-thread-456",
        "secret-group",
        "my-private-target",
        "private-model-name",
        "secret-session-789",
        str(root),
    ):
        assert forbidden not in blob
    assert len(exported["tasks"]) == 1
    assert exported["tasks"][0]["day"] == "2026-06-15"
    assert len(exported["output"]) == 1
    assert exported["output"][0]["command"] == "status"
    assert exported["output"][0]["spilled_calls"] == 1


def test_cli_silent_hook_gc_metrics_and_export(world: World) -> None:
    from delegate.stats import read_output

    owner = world.orchestrator()
    hook = owner.dg("hook", "fake", "PreToolUse", json_output=False)
    assert hook.code == 0
    assert hook.stdout == "" and hook.stderr == ""
    assert not any(row["command"] == "hook" for row in read_output(world.store.root / "metrics"))

    refused_gc = owner.dg("gc", "--metrics")
    assert refused_gc.code != 0
    dry_gc = owner.dg("gc", "--metrics", "--older-than", "7d")
    assert dry_gc.code == 0 and dry_gc.json["dry_run"] is True

    refused_export = owner.dg("stats", "--export", "--by", "harness")
    assert refused_export.code != 0
    exported = owner.dg("stats", "--export", json_output=False)
    assert exported.code == 0
    parsed = json.loads(exported.stdout)
    assert parsed["v"] == 1
    assert "metrics_dir" not in parsed
