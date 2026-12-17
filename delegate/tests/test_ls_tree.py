import os
import time
from collections.abc import Iterator
from dataclasses import replace
from types import SimpleNamespace

import pytest
from conftest import World

from delegate.cli import COMPACT_COLUMNS, build_parser, context, ls_command
from delegate.config import Target
from delegate.machine import new_task
from delegate.model import Owner, Task, Thread
from delegate.output import Context, Outcome
from delegate.store import Store, hostname
from delegate.types import ProcRef
from delegate.usage import UsageTotals

NOW = 1797361200.0
FIELD_ORDER = [
    "task_id",
    "thread_id",
    "parent_thread",
    "owner_gone",
    "depth",
    "title",
    "target",
    "harness",
    "model",
    "permissions",
    "plan",
    "pinned_permissions",
    "status",
    "waiting_inputs",
    "unsuccessful_inputs",
    "silent",
    "activity",
    "note",
    "age_s",
    "started_at",
    "usage",
    "host",
    "asks",
]


@pytest.fixture
def pinned(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(
        "delegate.cli.time",
        SimpleNamespace(time=lambda: NOW, localtime=time.localtime, strftime=time.strftime),
    )
    yield


def owner(pid: int) -> Owner:
    return Owner(
        proc=ProcRef(pid=pid, start_key=f"boot:{pid}", host=hostname(), started=NOW - 8000),
        harness="fake",
        parent_thread=None,
    )


def thread(store: Store, by: Owner, created: float, depth: int = 1) -> Thread:
    return Thread(
        id=store.new_thread_id(),
        target=Target(name="fake", harness="fake", model="scripted"),
        cwd=store.root,
        owner=by,
        runtime_mode="auto",
        interaction_mode="default",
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
    tokens: tuple[int, int] = (0, 0),
    last_event_at: float | None = None,
    finished_at: float | None = None,
    failure: str | None = None,
    delivery: str = "pending",
) -> Task:
    task = replace(
        new_task(
            task_id=store.new_task_id(),
            thread_id=record.id,
            title="task",
            created=created,
        ),
        status=status,
        usage=UsageTotals(input_tokens=tokens[0], output_tokens=tokens[1]),
        last_event_at=last_event_at,
        finished_at=finished_at,
        failure=failure,
        delivery=delivery,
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


def task_rows(lines: list[str], ids: set[str]) -> list[str]:
    return [line for line in lines[1:-1] if line.split()[0] in ids]


def totals_lines(lines: list[str]) -> list[str]:
    return [line for line in lines[1:-1] if line.strip().startswith("totals:")]


def test_followups_stay_before_child_threads_and_keep_their_order(
    world: World, pinned: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = world.store
    by = owner(40001)
    parent = thread(store, by, NOW - 500)
    child = thread(store, replace(by, parent_thread=parent.id), NOW - 400, depth=2)
    first = add(store, parent, NOW - 300, "completed", tokens=(10, 5), finished_at=NOW - 200)
    follow = add(store, parent, NOW - 100, "running", tokens=(20, 10), last_event_at=NOW - 5)
    child_task = add(store, child, NOW - 50, "completed", tokens=(1, 1), finished_at=NOW - 20)

    result = listing(world, monkeypatch, by=by)
    lines = result.text.splitlines()
    assert lines[0].split() == list(COMPACT_COLUMNS)
    assert lines[-1].startswith("total")
    rows = task_rows(lines, {first.id, follow.id, child_task.id})
    assert [line.split()[0] for line in rows] == [follow.id, first.id, child_task.id]
    assert rows[0].startswith(follow.id) and rows[1].startswith(first.id)
    assert rows[2].startswith("  " + child_task.id)
    assert [row["task_id"] for row in result.envelope["tasks"]] == [
        follow.id,
        child_task.id,
        first.id,
    ]


def test_a_completed_subtree_gets_one_totals_line_after_its_child(
    world: World, pinned: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = world.store
    by = owner(40002)
    parent = thread(store, by, NOW - 300)
    child = thread(store, replace(by, parent_thread=parent.id), NOW - 200, depth=2)
    parent_task = add(
        store, parent, NOW - 250, "completed", tokens=(100, 20), finished_at=NOW - 200
    )
    child_task = add(store, child, NOW - 150, "completed", tokens=(10, 5), finished_at=NOW - 50)

    result = listing(world, monkeypatch, by=by)
    lines = result.text.splitlines()
    rows = task_rows(lines, {parent_task.id, child_task.id})
    assert [line.split()[0] for line in rows] == [parent_task.id, child_task.id]
    assert rows[1].startswith("  " + child_task.id)
    assert totals_lines(lines) == ["totals: 135 tokens, 0 unsettled, latest 50s"]
    assert lines[-1].startswith("total")


def test_a_settled_middle_thread_keeps_its_running_child_and_its_totals(
    world: World, pinned: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = world.store
    by = owner(40003)
    top = thread(store, by, NOW - 500)
    middle = thread(store, replace(by, parent_thread=top.id), NOW - 400, depth=2)
    leaf = thread(
        store,
        replace(by, parent_thread=middle.id),
        NOW - 300,
        depth=3,
    )
    top_task = add(store, top, NOW - 490, "completed", tokens=(10, 5), finished_at=NOW - 450)
    middle_task = add(store, middle, NOW - 390, "completed", tokens=(10, 5), finished_at=NOW - 350)
    leaf_task = add(store, leaf, NOW - 200, "running", tokens=(2, 3), last_event_at=NOW - 10)

    result = listing(world, monkeypatch, by=by)
    lines = result.text.splitlines()
    rows = task_rows(lines, {top_task.id, middle_task.id, leaf_task.id})
    assert [line.split()[0] for line in rows] == [top_task.id, middle_task.id, leaf_task.id]
    assert rows[0].startswith(top_task.id)
    assert rows[1].startswith("  " + middle_task.id)
    assert rows[2].startswith("    " + leaf_task.id)
    assert totals_lines(lines) == [
        "  totals: 20 tokens, 1 unsettled, latest 10s",
        "totals: 35 tokens, 1 unsettled, latest 10s",
    ]
    assert lines[-1].startswith("total")


def test_a_thread_whose_parent_is_not_listed_becomes_a_root(
    world: World, pinned: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = world.store
    by = owner(40004)
    missing = thread(store, by, NOW - 500)
    store.save(missing)
    child = thread(store, replace(by, parent_thread=missing.id), NOW - 400, depth=2)
    child_task = add(store, child, NOW - 300, "running", tokens=(1, 2), last_event_at=NOW - 30)
    newer = thread(store, by, NOW - 200)
    newer_task = add(store, newer, NOW - 100, "completed", tokens=(3, 4), finished_at=NOW - 50)

    result = listing(world, monkeypatch, "--all")
    lines = result.text.splitlines()
    rows = task_rows(lines, {child_task.id, newer_task.id})
    assert [line.split()[0] for line in rows] == [newer_task.id, child_task.id]
    assert rows[1].startswith(child_task.id)
    assert totals_lines(lines) == []


def test_a_parent_cycle_breaks_at_its_newest_member_and_lists_every_task_once(
    world: World, pinned: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = world.store
    by = owner(40012)
    older = thread(store, by, NOW - 500)
    newer = thread(store, replace(by, parent_thread=older.id), NOW - 400, depth=2)
    older = replace(older, owner=replace(older.owner, parent_thread=newer.id))
    descendant = thread(store, replace(by, parent_thread=older.id), NOW - 300, depth=3)
    other = thread(store, by, NOW - 200)
    older_task = add(store, older, NOW - 490, "completed", tokens=(1, 1), finished_at=NOW - 480)
    newer_task = add(store, newer, NOW - 390, "completed", tokens=(2, 2), finished_at=NOW - 380)
    descendant_task = add(
        store, descendant, NOW - 290, "completed", tokens=(3, 3), finished_at=NOW - 280
    )
    other_task = add(store, other, NOW - 190, "completed", tokens=(4, 4), finished_at=NOW - 180)

    result = listing(world, monkeypatch, "--all")
    lines = result.text.splitlines()
    ids = {older_task.id, newer_task.id, descendant_task.id, other_task.id}
    rows = task_rows(lines, ids)
    assert [line.split()[0] for line in rows] == [
        other_task.id,
        newer_task.id,
        older_task.id,
        descendant_task.id,
    ]
    assert rows[0].startswith(other_task.id)
    assert rows[1].startswith(newer_task.id)
    assert rows[2].startswith("  " + older_task.id)
    assert rows[3].startswith("    " + descendant_task.id)
    assert totals_lines(lines) == [
        "  totals: 8 tokens, 0 unsettled, latest 4m",
        "totals: 12 tokens, 0 unsettled, latest 4m",
    ]
    assert result.envelope["total"]["tasks"] == 4
    assert lines[-1].startswith("total")


def test_a_task_missing_an_ancestor_record_is_unreadable_and_skipped(
    world: World, pinned: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = world.store
    by = owner(40013)
    orphan = thread(store, by, NOW - 300, depth=2)
    orphan_task = add(store, orphan, NOW - 250, "running", tokens=(5, 5), last_event_at=NOW - 10)
    visible = thread(store, by, NOW - 200)
    visible_task = add(store, visible, NOW - 100, "completed", tokens=(1, 2), finished_at=NOW - 50)
    absent = store.new_thread_id()
    store.save(replace(orphan, owner=replace(orphan.owner, parent_thread=absent)))

    result = listing(world, monkeypatch, "--all")
    lines = result.text.splitlines()
    assert result.envelope["unreadable"] == [orphan_task.id]
    assert orphan_task.id not in {line.split()[0] for line in lines}
    assert [line.split()[0] for line in task_rows(lines, {visible_task.id})] == [visible_task.id]
    assert totals_lines(lines) == []
    assert result.envelope["total"]["tasks"] == 1
    assert lines[-1].startswith("total")


def test_all_roots_follow_thread_creation_and_children_follow_start_order(
    world: World, pinned: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = world.store
    first = owner(40005)
    second = owner(40006)
    top = thread(store, first, NOW - 500)
    early_child = thread(store, replace(first, parent_thread=top.id), NOW - 400, depth=2)
    late_child = thread(store, replace(first, parent_thread=top.id), NOW - 200, depth=2)
    other = thread(store, second, NOW - 100)
    top_task = add(store, top, NOW - 10, "running", tokens=(10, 1), last_event_at=NOW - 5)
    early_task = add(
        store, early_child, NOW - 350, "completed", tokens=(1, 1), finished_at=NOW - 300
    )
    late_task = add(store, late_child, NOW - 250, "completed", tokens=(2, 2), finished_at=NOW - 200)
    other_task = add(store, other, NOW - 300, "completed", tokens=(3, 3), finished_at=NOW - 250)

    result = listing(world, monkeypatch, "--all")
    lines = result.text.splitlines()
    ids = {top_task.id, early_task.id, late_task.id, other_task.id}
    rows = task_rows(lines, ids)
    assert [line.split()[0] for line in rows] == [
        other_task.id,
        top_task.id,
        early_task.id,
        late_task.id,
    ]
    assert rows[0].startswith(other_task.id)
    assert rows[1].startswith(top_task.id)
    assert rows[2].startswith("  " + early_task.id)
    assert rows[3].startswith("  " + late_task.id)
    assert totals_lines(lines) == ["totals: 17 tokens, 1 unsettled, latest 5s"]
    assert lines[-1].startswith("total")


def test_totals_count_statuses_and_use_created_for_zero_event_and_lost_tasks(
    world: World, pinned: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = world.store
    by = owner(40007)
    parent = thread(store, by, NOW - 4000)
    child = thread(store, replace(by, parent_thread=parent.id), NOW - 3000, depth=2)
    parent_task = add(store, parent, NOW - 3600, "waiting", tokens=(1_000_000, 2_000_000))
    child_task = add(store, child, NOW - 1800, "failed", tokens=(2, 2), failure="supervisor_lost")

    result = listing(world, monkeypatch, by=by)
    lines = result.text.splitlines()
    rows = task_rows(lines, {parent_task.id, child_task.id})
    assert [line.split()[0] for line in rows] == [parent_task.id, child_task.id]
    assert totals_lines(lines) == ["totals: 3.0M tokens, 1 unsettled, latest 30m"]
    assert lines[-1].startswith("total")


def test_totals_combine_starting_waiting_and_running_into_one_unsettled_count(
    world: World, pinned: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = world.store
    by = owner(40011)
    parent = thread(store, by, NOW - 500)
    early = thread(store, replace(by, parent_thread=parent.id), NOW - 400, depth=2)
    late = thread(store, replace(by, parent_thread=parent.id), NOW - 200, depth=2)
    parent_task = add(store, parent, NOW - 450, "starting", tokens=(1, 0))
    waiting_task = add(store, early, NOW - 350, "waiting", tokens=(2, 0))
    running_task = add(store, late, NOW - 150, "running", tokens=(4, 0), last_event_at=NOW - 3)
    done_task = add(store, late, NOW - 100, "completed", tokens=(8, 0), finished_at=NOW - 50)

    result = listing(world, monkeypatch, by=by)
    lines = result.text.splitlines()
    rows = task_rows(lines, {parent_task.id, waiting_task.id, running_task.id, done_task.id})
    assert [line.split()[0] for line in rows] == [
        parent_task.id,
        waiting_task.id,
        done_task.id,
        running_task.id,
    ]
    assert rows[0].startswith(parent_task.id)
    assert rows[1].startswith("  " + waiting_task.id)
    assert rows[2].startswith("  " + done_task.id)
    assert rows[3].startswith("  " + running_task.id)
    assert totals_lines(lines) == ["totals: 15 tokens, 3 unsettled, latest 3s"]
    assert lines[-1].startswith("total")


def test_json_rows_stay_flat_with_the_same_fields_and_order(
    world: World, pinned: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = world.store
    by = owner(40008)
    top = thread(store, by, NOW - 500)
    middle = thread(store, replace(by, parent_thread=top.id), NOW - 400, depth=2)
    leaf = thread(store, replace(by, parent_thread=middle.id), NOW - 300, depth=3)
    top_task = add(store, top, NOW - 490, "completed", tokens=(1, 0), finished_at=NOW - 450)
    middle_task = add(store, middle, NOW - 390, "completed", tokens=(1, 0), finished_at=NOW - 350)
    leaf_task = add(store, leaf, NOW - 200, "running", tokens=(1, 0), last_event_at=NOW - 10)

    result = listing(world, monkeypatch, "--verbose", by=by)
    assert [row["task_id"] for row in result.envelope["tasks"]] == [
        leaf_task.id,
        middle_task.id,
        top_task.id,
    ]
    assert list(result.envelope["tasks"][0]) == FIELD_ORDER


def test_group_listing_keeps_its_digest_shape(
    world: World, pinned: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = world.store
    by = owner(40009)
    record = thread(store, by, NOW - 300)
    first = add(store, record, NOW - 200, "completed", tokens=(1, 1), finished_at=NOW - 150)
    second = add(store, record, NOW - 100, "running", tokens=(2, 2), last_event_at=NOW - 5)
    with store.lock(by):
        store.join_group(by, "batch", first.id)
        store.join_group(by, "batch", second.id)

    from delegate.cli import build_parser, context, group_command
    from delegate.output import Context, Outcome

    monkeypatch.setattr("delegate.cli.agent_owner", lambda _ctx: by)
    monkeypatch.setattr("delegate.cli.time.time", lambda: NOW)
    ctx = context(world.env)
    assert isinstance(ctx, Context)
    result = group_command(build_parser().parse_args(["group", "batch"]), ctx)
    assert isinstance(result, Outcome)
    lines = result.text.splitlines()
    assert lines[0] == str(store.group_folder(by, "batch"))
    assert [line.split()[0] for line in lines[1:]] == [second.id, first.id]
    assert totals_lines(lines) == []
    assert all(not line.startswith(" ") for line in lines[1:])
    assert {"fields", "result"} <= set(result.envelope["tasks"][0])


def test_pending_listing_keeps_the_flat_table(
    world: World, pinned: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = world.store
    by = owner(40010)
    record = thread(store, by, NOW - 300)
    done = add(
        store, record, NOW - 200, "completed", tokens=(1, 1), finished_at=NOW - 150, delivery="read"
    )
    active = add(store, record, NOW - 100, "running", tokens=(2, 2), last_event_at=NOW - 5)

    result = listing(world, monkeypatch, "--pending", by=by)
    lines = result.text.splitlines()
    assert lines[0].split() == list(COMPACT_COLUMNS)
    assert lines[-1].startswith("total")
    assert totals_lines(lines) == []
    assert [line.split()[0] for line in lines[1:-1]] == [active.id]
    assert [row["task_id"] for row in result.envelope["tasks"]] == [active.id]
    assert done.id not in result.text


def test_the_default_cli_prints_a_real_thread_tree(world: World) -> None:
    owner = world.orchestrator()
    parent = owner.delegate("@say done")
    world.settled(parent)
    parent_thread = world.store.thread(world.task(parent).thread_id)
    child_thread = replace(
        parent_thread,
        id=world.store.new_thread_id(),
        owner=replace(parent_thread.owner, parent_thread=parent_thread.id),
        created=parent_thread.created - 100,
        depth=parent_thread.depth + 1,
    )
    child_task = add(
        world.store,
        child_thread,
        time.time() - 50,
        "completed",
        tokens=(7, 3),
        finished_at=time.time() - 10,
    )

    result = owner.dg("ls", json_output=False)
    assert result.code == 0, result
    lines = result.stdout.splitlines()
    parent_row = next(line for line in lines if line.split()[0] == parent)
    child_row = next(line for line in lines if line.split()[0] == child_task.id)
    assert parent_row.startswith(parent)
    assert child_row.startswith("  " + child_task.id)
    totals = [line for line in lines if line.strip().startswith("totals:")]
    assert len(totals) == 1
    assert totals[0].startswith("totals: 130 tokens, 0 unsettled, latest ")


TODAY = 1797343500.0
EARLIER = 1797024600.0


@pytest.fixture
def pinned_tz(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    before = os.environ.get("TZ")
    monkeypatch.setenv("TZ", "XXX5")
    time.tzset()
    yield
    if before is None:
        monkeypatch.delenv("TZ")
    else:
        monkeypatch.setenv("TZ", before)
    time.tzset()


def test_start_times_in_the_table_digest_and_json(
    world: World, monkeypatch: pytest.MonkeyPatch, pinned: None, pinned_tz: None
) -> None:
    from test_store import created

    store = world.store
    today = created(store)
    earlier = created(store)
    store.save(replace(today, created=TODAY, status="completed"))
    store.save(replace(earlier, created=EARLIER, status="completed"))
    owner = store.thread(today.thread_id).owner
    for task in (today, earlier):
        with store.lock(owner):
            store.join_group(owner, "batch", task.id)
    monkeypatch.setattr("delegate.cli.agent_owner", lambda _: owner)
    ctx = context(world.env)
    assert isinstance(ctx, Context)

    tree = ls_command(build_parser().parse_args(["ls", "--all", "--verbose"]), ctx)
    assert isinstance(tree, Outcome)
    text = tree.text.splitlines()
    header = text[0].split()
    assert header[header.index("AGE") + 1] == "STARTED"
    lines = {line.split()[0]: line for line in text[1:]}
    assert "09:05" in lines[today.id]
    assert "Dec 11 16:30" in lines[earlier.id]
    rows = {row["task_id"]: row for row in tree.envelope["tasks"]}
    assert rows[today.id]["started_at"] == "2026-12-15T09:05:00-05:00"
    assert rows[earlier.id]["started_at"] == "2026-12-11T16:30:00-05:00"

    from delegate.cli import group_command

    digest = group_command(build_parser().parse_args(["group", "batch"]), ctx)
    assert isinstance(digest, Outcome)
    lines = {line.split()[0]: line for line in digest.text.splitlines()[1:]}
    assert "09:05" in lines[today.id]
    assert "Dec 11 16:30" in lines[earlier.id]
