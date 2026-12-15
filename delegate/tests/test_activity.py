import pytest
from conftest import World


@pytest.mark.parametrize("brief,kind", [("@burst 1\n@gate", "message"), ("@gate", "tool")])
def test_ls_and_digest_show_latest_activity(world: World, brief: str, kind: str) -> None:
    owner = world.orchestrator()
    task_id = owner.delegate(brief, "--group", "workers")
    if kind == "tool":
        from delegate.types import ToolCall

        world.started(task_id)
        task = world.task(task_id)
        world.store.append_event(
            task.thread_id, ToolCall(turn_id="t1", name="search", summary="scanning"), task.id
        )
    world.until(
        lambda: any(
            event["type"] in ("Message", "ToolCall")
            for event in world.store.task_events(world.task(task_id))
        )
    )
    for args in [("ls",), ("ls", "--group", "workers")]:
        result = owner.dg(*args)
        row = next(row for row in result.json["tasks"] if row["task_id"] == task_id)
        assert row["activity"]["kind"] == kind
        assert row["activity"]["age_s"] >= 0
        assert kind in owner.dg(*args, json_output=False).stdout
