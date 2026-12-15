from conftest import World


def test_scratch_lifecycle(world: World) -> None:
    owner = world.orchestrator()
    done = owner.delegate("@say done")
    world.settled(done)
    active = owner.delegate("@gate")
    scratch = world.store.task_dir(done) / "scratch"
    assert scratch.is_dir()
    (scratch / "note").write_text("done")
    running_scratch = world.store.task_dir(active) / "scratch"
    (running_scratch / "note").write_text("running")
    assert owner.dg("gc", "--scratch").code == 0
    assert not (scratch / "note").exists()
    assert (running_scratch / "note").read_text() == "running"
    assert world.task(done).result == "done"


def test_worker_receives_scratch(world: World) -> None:
    import asyncio
    import io

    from test_failure_paths import in_process

    from delegate.supervisor import Shell

    store, deps, task = in_process(world, "@say done", lambda: 1.0)

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            shell = Shell(store.thread(task.thread_id), deps, group, io.StringIO())
            await shell.open(task.id)
            assert shell.live is not None
            await shell.close()

    asyncio.run(scenario())
    assert (store.task_dir(task.id) / "scratch").is_dir()
