from dataclasses import replace
from pathlib import Path

import pytest
from conftest import World
from test_codex_replay import SCENARIOS, spec

from delegate.harnesses.agy import AgyWorker
from delegate.harnesses.codex import thread_config


def test_scratch_is_a_workspace_root(tmp_path: Path) -> None:
    scratch = tmp_path / "group" / "task"
    scratch.mkdir(parents=True)
    session = replace(
        spec(SCENARIOS["start"], tmp_path / "work", {"DG_SCRATCH": str(scratch)}),
        scratch_group=scratch.parent,
    )
    roots = thread_config(session).get("sandbox_workspace_write.writable_roots", [])
    assert str(scratch) in roots
    assert str(scratch.parent) in roots


def test_agy_adds_scratch_workspace(tmp_path: Path) -> None:
    scratch = tmp_path / "group" / "task"
    scratch.mkdir(parents=True)
    session = replace(
        spec(SCENARIOS["start"], tmp_path / "work", {"DG_SCRATCH": str(scratch)}),
        scratch_group=scratch.parent,
    )
    argv = AgyWorker().argv(session)
    assert [argv[i + 1] for i, arg in enumerate(argv) if arg == "--add-dir"] == [
        str(scratch),
        str(scratch.parent),
    ]


def test_group_scratch_folder(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    from test_failure_paths import in_process

    from delegate.cli import build_parser, context, ls_command
    from delegate.output import Context, Outcome
    from delegate.store import owner_key

    store, _, task = in_process(world, "unused", lambda: 1.0)
    owner = store.thread(task.thread_id).owner
    with store.lock(owner):
        store.join_group(owner, "batch", task.id)
    expected = store.root / "groups" / owner_key(owner) / "batch" / task.id
    assert store.scratch(task.id).resolve() == expected
    assert expected.is_dir()
    monkeypatch.setattr("delegate.cli.agent_owner", lambda _: owner)
    ctx = context(world.env)
    assert isinstance(ctx, Context)
    listed = ls_command(build_parser().parse_args(["ls", "--group", "batch"]), ctx)
    assert isinstance(listed, Outcome)
    assert listed.envelope["folder"] == str(expected.parent)


def test_collected_group_task_removes_its_scratch(tmp_path: Path) -> None:
    from dataclasses import replace

    from test_store import created

    from delegate.listing import collect
    from delegate.store import Store

    store = Store(tmp_path)
    task = created(store)
    owner = store.thread(task.thread_id).owner
    with store.lock(owner):
        store.join_group(owner, "batch", task.id)
    folder = store.scratch(task.id)
    (folder / "artifact").write_text("done")
    store.save(replace(task, status="completed"))
    assert collect(store, 0) == [task.thread_id]
    assert not folder.exists()


@pytest.mark.slow
def test_group_follow_up_writes_to_its_own_scratch(world: World) -> None:
    owner = world.orchestrator()
    first = owner.delegate("@say first", "--group", "batch")
    world.settled(first)
    sent = owner.dg("send", first, input='@shell printf done > "$DG_SCRATCH/follow-up"\n@say done')
    second = sent.json["task_id"]
    world.settled(second)
    assert (world.store.scratch(second) / "follow-up").read_text() == "done"
    assert not (world.store.scratch(first) / "follow-up").exists()


def test_scratch_gc_does_not_follow_external_symlinks(tmp_path: Path) -> None:
    from dataclasses import replace

    from test_store import created

    from delegate.listing import clear_scratch
    from delegate.store import Store

    store = Store(tmp_path / "state")
    task = created(store)
    store.save(replace(task, status="completed"))
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep").write_text("keep")
    scratch = store.task_dir(task.id) / "scratch"
    scratch.rmdir()
    scratch.symlink_to(outside, target_is_directory=True)
    clear_scratch(store)
    assert (outside / "keep").read_text() == "keep"


def test_ungrouped_scratch_does_not_grant_task_record_access(tmp_path: Path) -> None:
    scratch = tmp_path / "tasks" / "abcd" / "scratch"
    scratch.mkdir(parents=True)
    session = spec(SCENARIOS["start"], tmp_path / "work", {"DG_SCRATCH": str(scratch)})
    roots = thread_config(session)["sandbox_workspace_write.writable_roots"]
    assert tuple(roots) == (str(scratch),)


@pytest.mark.slow
def test_startup_sandbox_roots_refresh_on_follow_up(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import contextlib
    import io
    from collections.abc import AsyncIterator

    from test_failure_paths import in_process

    from delegate.harnesses.base import Session, SessionSpec, writable_roots
    from delegate.machine import IdleTick, Prompt, initial_state
    from delegate.supervisor import Shell

    store, deps, task = in_process(world, "unused", lambda: 1.0)
    worker = deps.harnesses["fake"].worker
    original = worker.open
    roots = []

    @contextlib.asynccontextmanager
    async def opened(session_spec: SessionSpec) -> AsyncIterator[Session]:
        roots.append(writable_roots(session_spec))
        async with original(session_spec) as session:
            yield session

    monkeypatch.setattr(worker, "open", opened)
    monkeypatch.setattr(worker, "scratch_roots_at_open", True)
    following = replace(task, id=store.unused_task_id())
    store.follow_up(following, "next")

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            shell = Shell(store.thread(task.thread_id), deps, group, io.StringIO())
            try:
                await shell.open(task.id)
                await shell.carry_out(
                    Prompt(text="@say done"), initial_state(following), IdleTick(now=2)
                )
            finally:
                await shell.close()

    asyncio.run(scenario())
    assert roots == [(str(store.scratch(task.id)),), (str(store.scratch(following.id)),)]
