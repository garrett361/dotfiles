import json
import os
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import World

from delegate.cli import build_parser, context, group_command, ls_command
from delegate.config import Target
from delegate.machine import new_task
from delegate.model import Owner, Task, Thread
from delegate.output import Context, Outcome
from delegate.store import Store, hostname
from delegate.types import ProcRef, Refusal
from delegate.usage import UsageTotals

NOW = 1797361200.0
LS_KEYS = ("task_id", "parent_worker_id", "target", "status", "age_s", "title", "path")
GROUP_KEYS = ("task_id", "status", "elapsed_s", "folder", "path")


@pytest.fixture
def pinned(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(time, "time", lambda: NOW)
    yield


def owner(pid: int) -> Owner:
    return Owner(
        proc=ProcRef(pid=pid, start_key=f"boot:{pid}", host=hostname(), started=NOW - 8000),
        harness="fake",
        parent_thread=None,
    )


def thread(store: Store, by: Owner, created: float, depth: int = 1) -> Thread:
    return Thread(
        id=store.new_thread_id("fake"),
        target=Target(name="fake", harness="fake", model="scripted"),
        cwd=store.root,
        owner=by,
        runtime_mode="auto",
        depth=depth,
        max_depth=3,
        created=created,
    )


def add(
    store: Store,
    record: Thread,
    created: float,
    status: str,
    *,
    title: str = "task",
    finished_at: float | None = None,
    failure: str | None = None,
    result: str | None = None,
) -> Task:
    task = replace(
        new_task(
            task_id=store.new_task_id(record.id, len(store.tasks().tasks) + 1),
            thread_id=record.id,
            title=title,
            created=created,
        ),
        status=status,
        usage=UsageTotals(input_tokens=1, output_tokens=1),
        finished_at=finished_at,
        failure=failure,
        result=result,
    )
    store.create(record, task, "brief", "prompt")
    return task


def listing(
    world: World, monkeypatch: pytest.MonkeyPatch, *args: str, by: Owner | None = None
) -> Outcome:
    monkeypatch.setattr("delegate.cli.agent_owner", lambda _: by)
    ctx = context(world.env)
    assert isinstance(ctx, Context)
    result = ls_command(build_parser().parse_args(["ls", *args]), ctx)
    assert isinstance(result, Outcome)
    return result


def rows(result: Outcome) -> list[dict[str, object]]:
    return [dict(record) for record in result.records]


def test_one_fixed_record_per_task_newest_first_with_its_owner_link(
    world: World, pinned: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = world.store
    by = owner(40001)
    parent = thread(store, by, NOW - 500)
    child = thread(store, replace(by, parent_thread=parent.id), NOW - 400, depth=2)
    first = add(store, parent, NOW - 300, "completed", finished_at=NOW - 200)
    follow = add(store, parent, NOW - 100, "running")
    child_task = add(store, child, NOW - 50, "completed", finished_at=NOW - 20)

    result = listing(world, monkeypatch, by=by)
    found = rows(result)
    assert [record["task_id"] for record in found] == [child_task.id, follow.id, first.id]
    assert [record["parent_worker_id"] for record in found] == [parent.id, None, None]
    assert all(tuple(record) == LS_KEYS for record in found)
    assert result.code == 0


def test_ages_are_whole_nonnegative_seconds_rounded_down(
    world: World, pinned: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = world.store
    by = owner(40002)
    record = thread(store, by, NOW - 500)
    old = add(store, record, NOW - 21.9, "completed", finished_at=NOW - 5)
    future = add(store, record, NOW + 5, "running")

    found = {record["task_id"]: record for record in rows(listing(world, monkeypatch, by=by))}
    assert found[old.id]["age_s"] == 21
    assert found[future.id]["age_s"] == 0


def test_the_limit_applies_last_and_no_implicit_limit_hides_tasks(
    world: World, pinned: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = world.store
    by = owner(40003)
    record = thread(store, by, NOW - 5000)
    created = [NOW - 4000 + index for index in range(20)]
    tasks = [add(store, record, value, "completed", finished_at=value + 1) for value in created]

    everything = rows(listing(world, monkeypatch, by=by))
    assert [row["task_id"] for row in everything] == [task.id for task in reversed(tasks)]

    capped = rows(listing(world, monkeypatch, "--limit", "3", by=by))
    assert [row["task_id"] for row in capped] == [task.id for task in reversed(tasks[-3:])]


def test_status_and_target_filters_keep_the_record_shape(
    world: World, pinned: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = world.store
    by = owner(40004)
    record = thread(store, by, NOW - 500)
    done = add(store, record, NOW - 300, "completed", finished_at=NOW - 200)
    live = add(store, record, NOW - 100, "running")

    found = rows(listing(world, monkeypatch, "--status", "running", by=by))
    assert [row["task_id"] for row in found] == [live.id]
    assert tuple(found[0]) == LS_KEYS and found[0]["path"] is None

    missing = listing(world, monkeypatch, "--target", "absent", by=by)
    assert missing.records == () and missing.code == 0
    assert done.id not in {row["task_id"] for row in rows(missing)}


def test_an_unreadable_history_is_skipped_without_failing_the_listing(
    world: World, pinned: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = world.store
    by = owner(40005)
    orphan = thread(store, by, NOW - 300, depth=2)
    orphan_task = add(store, orphan, NOW - 250, "running")
    visible = thread(store, by, NOW - 200)
    visible_task = add(store, visible, NOW - 100, "completed", finished_at=NOW - 50)
    absent = store.new_thread_id("fake")
    store.save(replace(orphan, owner=replace(orphan.owner, parent_thread=absent)))

    result = listing(world, monkeypatch, "--all", by=by)
    assert result.code == 0
    assert [row["task_id"] for row in rows(result)] == [visible_task.id]
    assert orphan_task.id not in {row["task_id"] for row in rows(result)}


def test_a_failed_task_still_lists_with_exit_zero(
    world: World, pinned: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = world.store
    by = owner(40006)
    record = thread(store, by, NOW - 300)
    failed = add(store, record, NOW - 200, "failed", failure="supervisor_lost")

    result = listing(world, monkeypatch, by=by)
    assert (result.code, rows(result)[0]["status"]) == (0, "failed")
    assert rows(result)[0]["task_id"] == failed.id


def test_fields_project_into_one_shared_report_keyed_by_task(
    world: World, pinned: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = world.store
    by = owner(40007)
    record = thread(store, by, NOW - 500)
    first = add(store, record, NOW - 300, "completed", finished_at=NOW - 200)
    second = add(store, record, NOW - 100, "running")

    result = listing(world, monkeypatch, "--fields", "task_id,status,usage", by=by)
    found = rows(result)
    assert len(found) == 2
    assert all(tuple(record) == LS_KEYS for record in found)
    paths = {record["path"] for record in found}
    assert len(paths) == 1
    report = Path(paths.pop())
    assert report.name == "ls.json"
    assert report.parent.parent == store.root / "reports"
    assert report.is_absolute()

    projected = json.loads(report.read_text())
    assert list(projected) == [second.id, first.id]
    for task_id, value in projected.items():
        assert list(value) == ["task_id", "status", "usage"]
        assert value["task_id"] == task_id
    assert projected[second.id]["usage"]["turns"] == 0
    assert projected[first.id]["usage"]["input_tokens"] == 1


def test_an_empty_selection_writes_no_report(
    world: World, pinned: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = world.store
    by = owner(40008)
    record = thread(store, by, NOW - 300)
    add(store, record, NOW - 100, "running")

    result = listing(world, monkeypatch, "--status", "failed", "--fields", "task_id", by=by)
    assert result.records == () and result.code == 0
    assert not list((store.root / "reports").rglob("ls.json"))


def test_group_records_repeat_their_folder_in_membership_order(
    world: World, pinned: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = world.store
    by = owner(40009)
    record = thread(store, by, NOW - 300)
    first = add(store, record, NOW - 200, "completed", finished_at=NOW - 150, result="done")
    second = add(store, record, NOW - 100, "running")
    with store.lock(by):
        store.join_group(by, "batch", first.id)
        store.join_group(by, "batch", second.id)

    monkeypatch.setattr("delegate.cli.agent_owner", lambda _ctx: by)
    ctx = context(world.env)
    assert isinstance(ctx, Context)
    result = group_command(build_parser().parse_args(["group", "batch"]), ctx)
    assert isinstance(result, Outcome)
    found = rows(result)
    assert [record["task_id"] for record in found] == [first.id, second.id]
    assert all(tuple(record) == GROUP_KEYS for record in found)
    folder = store.group_folder(by, "batch")
    assert {Path(record["folder"]).resolve() for record in found} == {folder.resolve()}
    assert [record["status"] for record in found] == ["completed", "running"]
    assert [record["elapsed_s"] for record in found] == [50, 100]
    assert found[0]["path"] is not None
    assert Path(found[0]["path"]).name == "result.txt"
    assert found[1]["path"] is None
    assert result.code == 0


def test_group_does_not_report_task_outcomes_through_its_exit_code(
    world: World, pinned: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = world.store
    by = owner(40010)
    record = thread(store, by, NOW - 300)
    failed = add(store, record, NOW - 200, "failed", failure="protocol")
    with store.lock(by):
        store.join_group(by, "batch", failed.id)

    monkeypatch.setattr("delegate.cli.agent_owner", lambda _ctx: by)
    ctx = context(world.env)
    assert isinstance(ctx, Context)
    result = group_command(build_parser().parse_args(["group", "batch"]), ctx)
    assert isinstance(result, Outcome)
    assert (result.code, rows(result)[0]["status"]) == (0, "failed")


def test_an_unknown_group_is_refused(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    by = owner(40011)
    monkeypatch.setattr("delegate.cli.agent_owner", lambda _ctx: by)
    ctx = context(world.env)
    assert isinstance(ctx, Context)
    result = group_command(build_parser().parse_args(["group", "absent"]), ctx)
    assert isinstance(result, Refusal)
    assert result.kind == "group_unknown"


def test_ls_writes_exact_tsv_and_json_lines(world: World) -> None:
    store = world.store
    by = owner(os.getpid())
    record = thread(store, by, time.time() + 60)
    task = add(store, record, time.time() + 60, "completed", finished_at=time.time() + 61)

    plain = world.shell().dg("ls", json_output=False)
    assert (plain.code, plain.stderr) == (0, "")
    cells = plain.stdout.rstrip("\n").split("\t")
    assert cells[:4] == [task.id, "\\N", "fake", "completed"]
    assert cells[5:] == ["task", "\\N"]

    structured = world.shell().dg("ls")
    assert (structured.code, structured.stderr) == (0, "")
    [found] = [json.loads(line) for line in structured.stdout.splitlines()]
    assert found == {
        "task_id": task.id,
        "parent_worker_id": None,
        "target": "fake",
        "status": "completed",
        "age_s": int(found["age_s"]),
        "title": "task",
        "path": None,
    }
    assert cells[4] == str(found["age_s"])


def test_titles_escape_and_decode_once_in_both_encodings(world: World) -> None:
    store = world.store
    by = owner(os.getpid())
    record = thread(store, by, time.time() + 60)
    title = "a\tb\\N\r\nc\\"
    task = add(store, record, time.time() + 60, "running", title=title)

    plain = world.shell().dg("ls", json_output=False)
    assert plain.code == 0
    cells = plain.stdout.rstrip("\n").split("\t")
    assert cells[0] == task.id
    assert cells[5] == "a\\tb\\\\N\\r\\nc\\\\"

    structured = world.shell().dg("ls")
    assert structured.code == 0
    [found] = [json.loads(line) for line in structured.stdout.splitlines()]
    assert found["title"] == title


def test_duplicate_and_empty_fields_are_usage_errors(world: World) -> None:
    shell = world.shell()
    for value in ("status,status", ""):
        ran = shell.dg("ls", "--fields", value, json_output=False)
        assert ran.code == 2, ran
        assert ran.stdout == ""
        cells = ran.stderr.rstrip("\n").split("\t")
        assert cells[0] == "bad_arguments"
        assert len(cells) == 4
