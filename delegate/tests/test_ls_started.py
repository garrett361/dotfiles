import os
import time
from collections.abc import Iterator
from dataclasses import replace
from types import SimpleNamespace

import pytest
from conftest import World

from delegate.cli import build_parser, context, ls_command
from delegate.output import Context, Outcome

NOW = 1797361200.0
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
    world: World, monkeypatch: pytest.MonkeyPatch, pinned_tz: None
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
    monkeypatch.setattr(
        "delegate.cli.time",
        SimpleNamespace(time=lambda: NOW, localtime=time.localtime, strftime=time.strftime),
    )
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

    digest = ls_command(build_parser().parse_args(["ls", "--group", "batch"]), ctx)
    assert isinstance(digest, Outcome)
    lines = {line.split()[0]: line for line in digest.text.splitlines()[1:]}
    assert "09:05" in lines[today.id]
    assert "Dec 11 16:30" in lines[earlier.id]
