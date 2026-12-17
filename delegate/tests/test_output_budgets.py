"""Output budgets, spill files, and dg output metrics."""

from __future__ import annotations

import json
import math
import stat
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import World

from delegate.cli import COMMANDS, main
from delegate.config import Target
from delegate.listing import dead_owners, select_entries, spill_payload, spill_result
from delegate.metrics import record_output
from delegate.model import Owner, ProcRef, Task, Thread
from delegate.prompts.render import SPILL_CHARS, selected_fields
from delegate.stats import aggregate_output, read_output
from delegate.store import Store, hostname, proc_ref
from delegate.types import Question


def est_tokens(text: str) -> int:
    return math.ceil(len(text) / 4)


def make_thread(thread_id: str, *, proc: ProcRef) -> Thread:
    return Thread(
        id=thread_id,
        cwd=Path("/tmp"),
        owner=Owner(harness="claude", session="sess-1", parent_thread=None, proc=proc),
        target=Target(name="alpha", harness="fake", model="fake-1"),
        depth=1,
        max_depth=3,
        runtime_mode="auto",
        interaction_mode="default",
        created=100.0,
    )


def make_task(
    task_id: str,
    *,
    status: str = "completed",
    delivery: str = "read",
    created: float = 100.0,
    finished_at: float | None = 110.0,
    pending: tuple[Question, ...] = (),
    result_json: dict[str, object] | None = None,
) -> Task:
    return Task(
        id=task_id,
        thread_id="th1",
        title=f"task-{task_id}",
        status=status,
        delivery=delivery,
        created=created,
        finished_at=finished_at,
        pending=pending,
        result_json=result_json,
    )


def configure_five_targets(world: World) -> None:
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    extra = "".join(
        f'\n[targets.{name}]\nharness = "fake"\nmodel = "scripted"\n'
        for name in ("alpha", "beta", "gamma")
    )
    config.write_text(config.read_text() + extra)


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


def test_spill_result_and_selected_fields(tmp_path: Path) -> None:
    store = Store(tmp_path)
    body = "x" * SPILL_CHARS
    assert spill_payload(store, "abcd", body, None, None) is None
    big_text = body + "x"
    path_str, preview = spill_payload(store, "abcd", big_text, None, None)
    path = Path(path_str)
    assert path.is_absolute()
    assert path.read_text() == big_text
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert preview.endswith("...") and big_text.startswith(preview[:-3]) and len(preview) <= 250

    p1, _ = spill_result(tmp_path, '{"a":1}', suffix=".json", tag="a")
    p2, _ = spill_result(tmp_path, '{"a":1}', suffix=".json", tag="a,b")
    assert p1 != p2

    long_val = "é" * 500
    task = make_task("t1", result_json={"body": long_val, "count": 42, "ok": True})
    assert selected_fields(task, ["body", "count", "ok"]) == {
        "body": long_val,
        "count": 42,
        "ok": True,
    }


def test_select_entries_rules() -> None:
    live_thread = make_thread("th-live", proc=proc_ref())
    dead_thread = make_thread(
        "th-dead", proc=ProcRef(pid=999999, start_key="dead", host=hostname(), started=100.0)
    )
    child = replace(
        live_thread,
        id="child",
        depth=2,
        owner=replace(live_thread.owner, parent_thread=live_thread.id),
    )
    entries = [
        (make_task("w1", status="waiting", finished_at=None), live_thread),
        (make_task("r1", status="running", finished_at=None), live_thread),
        (
            make_task(
                "q1",
                status="waiting",
                finished_at=None,
                pending=(Question(request_id="req1", turn_id="t1", text="pick?", choices=("a",)),),
            ),
            live_thread,
        ),
        (make_task("lp1", delivery="pending", finished_at=160.0), live_thread),
        (make_task("dp1", delivery="pending", finished_at=150.0), dead_thread),
        (make_task("l1", status="failed", finished_at=None, created=200.0), dead_thread),
        *(
            (make_task(f"h{i}", created=float(i), finished_at=float(i + 1)), child)
            for i in range(94)
        ),
    ]

    dead = dead_owners(entries)
    sel = select_entries(entries, owner_dead=dead)
    assert [t.id for t, _ in sel.shown[:6]] == ["w1", "r1", "q1", "lp1", "l1", "dp1"]
    assert len(sel.shown) == 14
    assert sel.omitted_history == 86
    assert sel.overflow_actionable == 0
    active = [(make_task(f"r{i}", status="running"), live_thread) for i in range(21)]
    sel_active = select_entries(active, owner_dead=dead_owners(active))
    assert list(sel_active.shown) == active[:15]
    assert sel_active.overflow_actionable == 6

    sel_tight = select_entries(entries, owner_dead=dead, limit=2)
    assert [t.id for t, _ in sel_tight.shown] == ["w1", "r1"]
    assert sel_tight.overflow_actionable == 2
    assert sel_tight.omitted_history == 96

    sel_verbose = select_entries(entries, owner_dead=dead, verbose=True)
    assert len(sel_verbose.shown) == len(entries)
    assert sel_verbose.omitted_history == 0
    assert [task.id for task, _ in sel.shown[6:]] == [f"h{i}" for i in range(93, 85, -1)]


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
    assert summary["upper_bound"] is True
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
            "spilled_calls": 0,
            "spilled_known": 0,
        }
    ]


def test_captured_cli_budgets_and_spill(world: World) -> None:
    configure_five_targets(world)
    owner = world.orchestrator()

    for args, budget in (
        (("capabilities",), 180),
        (("doctor",), 100),
        (("usage",), 100),
        (("ls",), 250),
        (("status", "missing-id"), 80),
        (("note", "step"), 80),
    ):
        result = owner.dg(*args, json_output=False)
        assert (result.code != 0) == (args[0] in ("status", "note"))
        size = len(result.stdout) + len(result.stderr)
        assert 0 < size <= budget * 4, args
        row = list(read_output(world.store.root / "metrics"))[-1]
        assert (row["surface"], row["command"], row["chars"]) == ("cli", args[0], size)

    big_payload = "z" * 10_000
    launched = owner.dg("delegate", "fake", "--title", "big", input=f"@say {big_payload}")
    assert launched.code == 0
    task_id = launched.json["task_id"]
    world.settled(task_id)

    st = owner.dg("status", task_id, json_output=False)
    assert st.code == 0 and est_tokens(st.stdout) <= 500
    assert "result_path=" in st.stdout
    st_json = owner.dg("status", task_id).json
    spill_path = Path(st_json["task"]["result_path"])
    assert spill_path.is_absolute() and spill_path.read_text() == big_payload
    assert stat.S_IMODE(spill_path.stat().st_mode) == 0o600


@pytest.mark.parametrize("character", ["é", '"'])
def test_status_budgets_serialized_result(world: World, character: str) -> None:
    body = character * 1500
    owner = world.orchestrator()
    task = owner.delegate(f"@say {body}")
    world.settled(task)
    status = owner.dg("status", task)
    assert len(status.stdout) <= 2000
    assert Path(status.json["task"]["result_path"]).read_text() == body


def test_ls_budget_with_history(world: World) -> None:
    from test_store import created

    store = world.store
    for index in range(40):
        task = created(store)
        store.save(replace(task, status="completed", delivery="read", finished_at=index + 10))
    shell = world.shell()
    listing = shell.dg("ls", json_output=False)
    assert listing.code == 0 and est_tokens(listing.stdout) <= 250
    rows = shell.dg("ls").json
    assert "total" not in rows and rows["omitted"] == 37
    assert len(rows["tasks"]) == 3
    assert all(row["task_id"] in listing.stdout for row in rows["tasks"])
    assert "total" not in listing.stdout.lower().splitlines()[-1]


def test_ls_budget_with_uncollected_fanout(world: World) -> None:
    from test_store import created

    store = world.store
    live_owner = Owner(proc=proc_ref(), harness="fake", session="s1", parent_thread=None)
    for index in range(30):
        task = created(store)
        thread = store.thread(task.thread_id)
        store.save(replace(thread, owner=live_owner))
        store.save(replace(task, status="completed", delivery="pending", finished_at=index + 10))
    shell = world.shell()
    listing = shell.dg("ls", json_output=False)
    assert listing.code == 0 and est_tokens(listing.stdout) <= 250
    assert "+15 actionable (--limit N / --status / --target)" in listing.stdout
    rows = shell.dg("ls").json
    assert len(rows["tasks"]) == 15
    assert rows["overflow_actionable"] == 15
    verbose = shell.dg("ls", "--verbose").json
    assert verbose["count"] == 30 and len(json.dumps(verbose)) <= 1600
    spilled_json = json.loads(Path(verbose["result_path"]).read_text())
    assert len(spilled_json["tasks"]) == 30
    verbose_text = shell.dg("ls", "--verbose", json_output=False)
    assert verbose_text.code == 0 and len(verbose_text.stdout) <= 1600
    text_path = Path(verbose_text.stdout.strip().split(": ", 1)[1])
    assert len(text_path.read_text().splitlines()) == 31


@pytest.mark.parametrize(("workers", "budget"), [(1, 500), (4, 300)])
def test_launch_and_wait_budgets(world: World, workers: int, budget: int) -> None:
    owner = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    group = ("--group", "batch")
    launch = owner.dg(
        "delegate",
        *(["fake"] * workers),
        *group,
        "--title",
        "work",
        input="@say done",
        json_output=False,
    )
    assert launch.code == 0
    ids = [row["task_id"] for row in owner.dg("group", "batch").json["tasks"]]
    assert len(ids) == workers and all(task in launch.stdout for task in ids)
    if workers == 1:
        assert est_tokens(launch.stdout) <= 50
        args = ids
    else:
        ids.append(owner.delegate("@say reduced", *group, "--after", ",".join(ids)))
        args = [*group, "--all"]
    waited = owner.dg("wait", *args, json_output=False)
    assert waited.code == 0 and est_tokens(waited.stdout) <= budget
    assert all(task in waited.stdout for task in ids)
    assert ("done" if workers == 1 else "reduced") in waited.stdout
    briefs = [r for r in read_output(world.store.root / "metrics") if r["kind"] == "brief"]
    assert sorted(row["task_id"] for row in briefs) == sorted(ids)
    assert owner.dg("usage").json["dg_output"]["briefs"]["count"] == len(ids)


def test_status_reads_a_result_over_the_shared_budget(world: World) -> None:
    world.configure("result_budget_bytes = 100")
    owner = world.orchestrator()
    body = "x" * 500
    task = owner.delegate("@say " + body)
    world.settled(task)
    assert body in owner.dg("status", task, json_output=False).stdout


def test_status_projects_before_spilling(world: World) -> None:
    owner = world.orchestrator()
    schema = world.root / "schema.json"
    schema.write_text('{"type":"object"}')
    body = json.dumps({"score": 3, "other": "z" * 3000})
    task = owner.delegate("@json " + body, "--output-schema", str(schema))
    world.settled(task)
    args = ("status", task, "--fields")
    assert owner.dg(*args, "score,").json["error"]["kind"] == "bad_arguments"
    assert owner.dg(*args, "score").json["task"]["fields"] == {"score": 3}
    text = owner.dg(*args, "score", json_output=False).stdout
    assert "score=3" in text and "other" not in text


@pytest.mark.parametrize("large", ["output", "problem"])
def test_rejection_spills(world: World, large: str) -> None:
    from test_commands import schema_file

    owner = world.orchestrator()
    task = owner.delegate("@say invalid", "--output-schema", str(schema_file(world)))
    world.settled(task)
    rejected = {"output": "bad", "problem": "invalid", large: "z" * 5000}
    world.store.reject(task, **rejected)
    for command in ("status", "wait"):
        result = owner.dg(command, task)
        row = result.json["task"] if command == "status" else result.json["tasks"][0]
        path = row["result_path"]
        assert json.loads(Path(path).read_text()) == rejected
        text = owner.dg(command, task, json_output=False).stdout
        assert path in text and row["preview"] in text
        assert "z" * 500 not in text + result.stdout


@pytest.mark.parametrize("command", ["status", "wait"])
def test_verbose_task_metadata(world: World, command: str) -> None:
    owner = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    for flags in ((), ("--verbose",)):
        task = owner.delegate("@say " + "z" * 3000)
        created = world.settled(task).created
        result = owner.dg(command, task, *flags).json
        row = result["task"] if command == "status" else result["tasks"][0]
        assert row.get("created") == (created if flags else None)
        assert Path(row["result_path"]).read_text() == "z" * 3000
        text = owner.dg(command, task, *flags, json_output=False).stdout
        assert (f"created={created}" in text) == bool(flags)


def test_verbose_target_keeps_context(world: World) -> None:
    configure_five_targets(world)
    text = (
        world.orchestrator()
        .dg("capabilities", "--verbose", "--target", "alpha", json_output=False)
        .stdout
    )
    assert "config: " in text and "orchestrator: " in text and "next: " in text
    assert "alpha" in text and "beta" not in text


def test_ls_and_status_expose_permissions_plan_and_pinned_permissions(world: World) -> None:
    owner = world.orchestrator()
    task_id = owner.delegate("@say ok")
    world.settled(task_id)

    row = owner.dg("ls", "--verbose").json["tasks"][0]
    assert (row["permissions"], row["plan"], row["pinned_permissions"]) == (
        "full-access",
        False,
        None,
    )
    assert not ({"runtime_mode", "interaction_mode", "pinned_mode"} & set(row))

    narrowed = owner.dg("ls", "--fields", "permissions,plan,pinned_permissions")
    assert narrowed.code == 0
    assert narrowed.json["tasks"][0] == {
        "permissions": "full-access",
        "plan": False,
        "pinned_permissions": None,
    }
    retired = owner.dg("ls", "--fields", "runtime_mode")
    assert retired.code == 2

    status = owner.dg("status", task_id).json
    assert status["pinned_permissions"] is None
    assert "pinned_mode" not in status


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
    assert main(["delegate", "--unknown"]) == 2
    assert main(["config", "check"]) == 0

    rows = list(read_output(metrics_root))
    assert [row["command"] for row in rows] == ["help", "delegate", "config"]
    assert all(row["session"] == "sess-early" for row in rows)
    assert not (fresh_state / "tasks").exists()
    assert not (fresh_state / "threads").exists()


def test_tree_budget_includes_hidden_usage_and_latest_note(world: World) -> None:
    from test_ls_tree import NOW, add, owner, thread

    from delegate.types import Note

    store = world.store
    by = owner(40009)
    root = thread(store, by, NOW - 500)
    child = thread(store, replace(by, parent_thread=root.id), NOW - 400, depth=2)
    active = add(store, root, NOW - 450, "running")
    store.append_event(root.id, Note(text="working"), active.id)
    for index in range(40):
        add(store, child, NOW - 100 + index, "completed", tokens=(2, 1), delivery="read")
    shell = world.shell()
    text = shell.dg("ls", json_output=False).stdout
    assert "note: working" in text and "totals: 120 tokens, 1 unsettled" in text
    assert "+37 omitted (--limit N / --status / --target)" in text and est_tokens(text) <= 250
    verbose = shell.dg("ls", "--verbose").json
    assert verbose["count"] == 41
    assert len(json.loads(Path(verbose["result_path"]).read_text())["tasks"]) == 41


def test_capabilities_compact_includes_scratch_and_delivery(world: World) -> None:
    push_owner = world.orchestrator()
    push_text = push_owner.dg("capabilities", json_output=False).stdout
    push_json = push_owner.dg("capabilities").json
    assert "delivery=push" in push_text
    assert f"scratch={push_json['orchestrator_scratch']}" in push_text
    assert push_json["delivery"] == "push"
    assert "wait_command" not in push_json
    assert push_json["orchestrator_scratch"]

    pull_owner = world.orchestrator(env={"DG_FAKE_NO_PUSH": "1"})
    pull_text = pull_owner.dg("capabilities", json_output=False).stdout
    pull_json = pull_owner.dg("capabilities").json
    assert "delivery=pull" in pull_text and "wait=dg wait" in pull_text
    assert pull_json["delivery"] == "pull" and pull_json["wait_command"] == "dg wait"
    assert len(pull_text) <= 600


@pytest.mark.slow
def test_tree_wait_spills_large_approval_actions(world: World) -> None:
    from test_wait_tree import delegate_line, waiting_child

    owner = world.orchestrator()
    action = "x" * 5000
    direct = owner.delegate(
        f"@shell {delegate_line('@approve ' + action)}\n@gate", "--max-depth", "2"
    )
    child = waiting_child(world, direct)
    waited = owner.dg("wait", direct, "--tree")
    assert len(waited.stdout) <= 2000
    assert Path(waited.json["notices"][0]["result_path"]).read_text() == action
    assert child.id in waited.json["next"]
    rows = read_output(world.store.root / "metrics")
    assert {
        (row["surface"], row["items"], row["spilled"]) for row in rows if row["command"] == "wait"
    } == {("cli", 1, 1)}
