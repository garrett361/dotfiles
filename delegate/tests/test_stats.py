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
