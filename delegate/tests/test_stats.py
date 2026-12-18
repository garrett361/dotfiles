import json
from datetime import UTC, datetime
from pathlib import Path

from conftest import World

from delegate.metrics import append


def test_metrics_follow_worker_turns(world: World) -> None:
    orchestrator = world.orchestrator()
    first = orchestrator.delegate("@say one")
    world.settled(first)
    sent = orchestrator.dg("queue", first.rpartition(".")[0], input="@say two")
    assert sent.code == 0
    second = sent.json["task_id"]
    world.settled(second)
    root = world.store.root / "metrics"
    turns = [
        json.loads(line)
        for path in (root / "turns").glob("*.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert {turn["task_id"] for turn in turns} == {first, second}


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
    append(
        root,
        "output",
        {
            "at": "2026-04-01T00:00:00Z",
            "surface": "mcp",
            "kind": "discovery",
            "command": "list_tools",
            "owner": None,
            "session": None,
            "task_id": None,
            "chars": 800,
            "approx_tokens": 200,
        },
    )

    rows = list(read_output(root))
    correction = next(r for r in rows if r["command"] == "correction")
    assert all(correction[key] is None for key in ("outcome", "items", "spilled", "format"))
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


def test_metrics_prune_only_old_local_files(tmp_path: Path) -> None:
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
    other_host = root / "output" / "other-host-2026-05-01.jsonl"
    other_host.write_text((root / "output" / f"{host}-2026-06-01.jsonl").read_text())

    assert len(list(read_output(root))) == 3

    dry = prune_metrics(root, 7 * 86400, apply=False, now=now)
    assert dry == [str(root / "output" / f"{host}-2026-06-01.jsonl")]
    assert (root / "output" / f"{host}-2026-06-01.jsonl").exists()

    applied = prune_metrics(root, 7 * 86400, apply=True, now=now)
    assert applied == dry
    assert not (root / "output" / f"{host}-2026-06-01.jsonl").exists()
    assert (root / "output" / f"{host}-2026-06-15.jsonl").exists()
    assert other_host.exists()


def test_cli_silent_hook_gc_metrics(world: World) -> None:
    from delegate.stats import read_output

    owner = world.orchestrator()
    hook = owner.dg("hook", "fake", "PreToolUse", json_output=False)
    assert hook.code == 0
    assert hook.stdout == "" and hook.stderr == ""
    assert not any(row["command"] == "hook" for row in read_output(world.store.root / "metrics"))

    refused_gc = owner.dg("gc", "metrics")
    assert refused_gc.code != 0
    dry_gc = owner.dg("gc", "metrics", "--older-than", "7d")
    assert dry_gc.code == 0 and dry_gc.json["dry_run"] is True
