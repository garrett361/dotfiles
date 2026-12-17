import pytest
from conftest import World


@pytest.mark.slow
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


@pytest.mark.slow
def test_groups_select_only_their_members(world: World) -> None:
    owner = world.orchestrator()
    first = owner.dg("delegate", "fake", "--group", "batch", input="@gate")
    assert first.code == 0, first
    second = owner.dg("delegate", "fake", "--group", "batch", input="@gate")
    assert second.code == 0, second
    unrelated = owner.delegate("@gate")
    ids = {first.json["task_id"], second.json["task_id"]}
    listed = owner.dg("ls", "--group", "batch")
    assert {row["task_id"] for row in listed.json["tasks"]} == ids
    assert owner.dg("usage", "--group", "batch").json["total"]["tasks"] == 2
    owner.dg("cancel", "--group", "batch")
    assert all(world.task(task_id).status == "cancelled" for task_id in ids)
    assert world.task(unrelated).status == "running"
    waited = owner.dg("wait", "--group", "batch", "--all", "--timeout", "1")
    assert {task["id"] for task in waited.json["tasks"]} == ids
    owner.dg("close", "--group", "batch")
    for task_id in ids:
        assert owner.dg("send", task_id, input="again").json["error"]["kind"] == "thread_ended"


def test_invalid_group_creates_no_tasks(world: World) -> None:
    owner = world.orchestrator()
    result = owner.dg("delegate", "fake", "--group", " ", input="@say no")
    assert result.code != 0
    assert world.store.tasks().tasks == ()


def test_multi_target_validates_all_then_starts_group(world: World) -> None:
    owner = world.orchestrator()
    refused = owner.dg("delegate", "fake", "missing", input="@say no")
    assert refused.code != 0
    assert world.store.tasks().tasks == ()
    assert list(world.store.tasks_dir.iterdir()) == []
    result = owner.dg("delegate", "fake", "rigid", "--title", "fanout", input="@say yes")
    assert result.code == 0, result
    assert len(result.json["task_ids"]) == 2
    assert result.json["group"] == "fanout"
    rows = owner.dg("ls", "--group", "fanout").json["tasks"]
    assert {row["target"] for row in rows} == {"fake", "rigid"}


@pytest.mark.slow
def test_repeatable_brief_files_are_joined_in_order(world: World) -> None:
    owner = world.orchestrator()
    first, second = world.root / "first.md", world.root / "second.md"
    first.write_text("@say first")
    second.write_text("@say second")
    result = owner.dg("delegate", "fake", "--brief-file", str(first), "--brief-file", str(second))
    assert result.code == 0, result
    task_id = result.json["task_id"]
    world.settled(task_id)
    assert world.store.prompt(task_id).endswith("@say first\n\n@say second")
    follow = owner.dg("send", task_id, "--brief-file", str(second), "--brief-file", str(first))
    assert follow.code == 0, follow
    assert world.settled(follow.json["task_id"]).result == "first"
    bad = owner.dg(
        "delegate", "fake", "--brief-file", str(first), "--brief-file", str(world.root / "missing")
    )
    assert bad.code != 0
    assert len(world.store.tasks().tasks) == 2


def test_wait_fields_without_a_structured_result_prints_only_the_pointer(world: World) -> None:
    owner = world.orchestrator()
    task_id = owner.delegate("@say plain")
    world.settled(task_id)
    waited = owner.dg("wait", task_id, "--fields", "score", json_output=False)
    assert waited.code == 0, waited
    assert "score=" not in waited.stdout
    assert f"dg status {task_id}" in waited.stdout
    enveloped = owner.dg("wait", task_id, "--fields", "score")
    assert enveloped.json["tasks"][0]["fields"] is None


@pytest.mark.slow
def test_reducer_waits_for_settled_inputs_and_writes_manifest(world: World) -> None:
    import json

    owner = world.orchestrator()
    first = owner.delegate("@gate\n@say first")
    second = owner.delegate("@gate")
    started = owner.dg(
        "delegate",
        "fake",
        "--after",
        f"{first},{second}",
        input='@shell test -f "$DG_SCRATCH/inputs/manifest.json" '
        '&& printf ready > "$DG_SCRATCH/checked"\n@say reduced',
    )
    assert started.code == 0, started
    reducer = started.json["task_id"]
    assert world.task(reducer).status == "starting"
    assert not world.store.procs(world.task(reducer).thread_id)
    row = next(
        row for row in owner.dg("ls", "--verbose").json["tasks"] if row["task_id"] == reducer
    )
    assert row["waiting_inputs"] == [first, second]
    shown = owner.dg("status", reducer, json_output=False).stdout
    assert f"waiting for inputs: {first}, {second}" in shown
    follow = owner.dg("send", reducer, input="@say followup")
    assert follow.code == 0, follow
    assert world.task(reducer).status == "starting"
    assert not world.store.procs(world.task(reducer).thread_id)
    pending = owner.background("wait", reducer, "--timeout", "5")
    world.gate(first)
    owner.dg("cancel", second)
    world.until(lambda: any(row.get("background") == pending for row in owner.inbox()))
    assert world.task(reducer).result == "reduced"
    details = owner.dg("status", reducer)
    assert details.json["task"]["unsuccessful_inputs"] == [second]
    assert f"unsuccessful inputs: {second}" in owner.dg("status", reducer, json_output=False).stdout
    assert world.settled(follow.json["task_id"]).result == "followup"
    assert (world.store.scratch(reducer) / "checked").read_text() == "ready"
    folder = world.store.scratch(reducer) / "inputs"
    assert (folder / f"{first}.md").read_text() == "first"
    manifest = json.loads((folder / "manifest.json").read_text())
    assert {row["task"]: row["status"] for row in manifest} == {
        first: "completed",
        second: "cancelled",
    }
    assert all({"task", "target", "title", "status", "failure"} <= row.keys() for row in manifest)
    assert all(row["schema_version"] == 1 for row in manifest)


def test_unknown_reducer_input_creates_nothing(world: World) -> None:
    owner = world.orchestrator()
    result = owner.dg("delegate", "fake", "--after", "abcd", input="@say no")
    assert result.code != 0
    assert world.store.tasks().tasks == ()
    assert list(world.store.tasks_dir.iterdir()) == []


@pytest.mark.slow
def test_group_digest_selects_structured_fields(world: World) -> None:
    owner = world.orchestrator()
    schema = world.root / "schema.json"
    schema.write_text(
        '{"type":"object","properties":{"score":{"type":"integer"}},"required":["score"]}'
    )
    result = owner.dg(
        "delegate",
        "fake",
        "--group",
        "digest",
        "--output-schema",
        str(schema),
        input='@say {"score": 3}',
    )
    task_id = result.json["task_id"]
    world.settled(task_id)
    digest = owner.dg("ls", "--group", "digest", "--fields", "score", json_output=False)
    assert digest.code == 0, digest
    group_owner = world.store.thread(world.task(task_id).thread_id).owner
    assert digest.stdout.splitlines()[0] == str(world.store.group_folder(group_owner, "digest"))
    assert len(digest.stdout.strip().splitlines()) == 2
    assert "score=3" in digest.stdout
    assert "completed" in digest.stdout
    plain = owner.dg("ls", "--group", "digest", json_output=False)
    assert '{"score": 3}' in plain.stdout


@pytest.mark.slow
def test_pending_lists_only_tasks_that_need_this_caller(world: World) -> None:
    from dataclasses import replace

    owner = world.orchestrator()
    done = owner.delegate("@say done")
    world.settled(done)
    owner.dg("close", done)
    active = owner.delegate("@gate")
    question = owner.delegate("@ask ready?")
    world.until(lambda: world.task(question).status == "waiting")
    other = world.orchestrator().delegate("@gate")
    rows = owner.dg("ls", "--pending")
    assert rows.code == 0, rows
    assert {row["task_id"] for row in rows.json["tasks"]} == {active, question}
    world.store.save(replace(world.task(done), delivery="pending"))
    rows = owner.dg("ls", "--pending").json["tasks"]
    assert {row["task_id"] for row in rows} == {done, active, question}
    assert other not in {row["task_id"] for row in rows}


@pytest.mark.slow
def test_task_deadline_cancels_running_and_dependent_work(world: World) -> None:
    owner = world.orchestrator()
    started = owner.dg("delegate", "fake", "--deadline", "1s", input="@gate")
    assert started.code == 0, started
    task_id = started.json["task_id"]
    assert world.settled(task_id).status == "cancelled"
    world.until(lambda: any(task_id in row.get("text", "") for row in owner.inbox()))
    assert len([row for row in owner.inbox() if task_id in row.get("text", "")]) == 1
    assert task_id in {row["task_id"] for row in owner.dg("ls", "--pending").json["tasks"]}
    dependency = owner.delegate("@gate")
    reducer = owner.dg(
        "delegate", "fake", "--after", dependency, "--deadline", "1s", input="@say late"
    )
    assert reducer.code == 0, reducer
    assert world.settled(reducer.json["task_id"]).status == "cancelled"
    assert world.task(dependency).status == "running"


def test_invalid_deadline_is_refused_before_creation(
    world: World, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.cli import main
    from delegate.model import Owner
    from delegate.store import proc_ref

    owner = Owner(proc=proc_ref(), harness="fake", parent_thread=None)
    monkeypatch.setattr("delegate.cli.find_owner", lambda _: owner)
    for name, value in world.env.items():
        monkeypatch.setenv(name, value)
    import io
    import sys

    for duration in ("-1", "0", "nan", "inf", "bad"):
        monkeypatch.setattr(sys, "stdin", io.StringIO("@say no"))
        assert main(["delegate", "fake", "--deadline", duration, "--json"]) == 2
        capsys.readouterr()
    assert world.store.tasks().tasks == ()
    assert list(world.store.tasks_dir.iterdir()) == []


def test_result_headers_include_tokens_cost_and_wall_time(world: World) -> None:
    owner = world.orchestrator()
    task_id = owner.delegate("@say measured")
    world.settled(task_id)
    world.until(lambda: bool(owner.inbox()))
    pushed = next(row["text"] for row in owner.inbox() if "text" in row)
    assert "tokens" in pushed.splitlines()[0]
    assert "$" in pushed.splitlines()[0]
    assert "wall=" in pushed.splitlines()[0]
    waited = owner.dg("wait", task_id, json_output=False)
    assert "tokens" in waited.stdout.splitlines()[0]
    assert "wall=" in waited.stdout.splitlines()[0]
    assert world.task(task_id).finished_at >= world.task(task_id).created


@pytest.mark.slow
def test_followup_worker_uses_its_current_task_scratch(world: World) -> None:
    owner = world.orchestrator()
    first = owner.delegate('@shell printf first > "$DG_SCRATCH/note"')
    world.settled(first)
    second = owner.dg("send", first, input='@shell printf second > "$DG_SCRATCH/note"').json[
        "task_id"
    ]
    world.settled(second)
    assert (world.store.scratch(first) / "note").read_text() == "first"
    assert (world.store.scratch(second) / "note").read_text() == "second"


@pytest.mark.slow
def test_reducer_survives_idle_close_while_inputs_run(world: World) -> None:
    import time

    world.configure("idle_close_s = 0")
    owner = world.orchestrator()
    source = owner.delegate("@gate\n@say source")
    reducer = owner.dg("delegate", "fake", "--after", source, input="@say reduced").json["task_id"]
    time.sleep(0.3)
    assert world.task(reducer).status == "starting"
    world.gate(source)
    assert world.settled(reducer).result == "reduced"


@pytest.mark.parametrize("case", ["group", "cwd", "depth", "request", "after"])
def test_invalid_batch_group_and_options_create_nothing(world: World, case: str) -> None:
    owner = world.orchestrator()
    invalid = {
        "group": ("fake", "rigid", "--group", ""),
        "cwd": ("fake", "--cwd", str(world.root / "missing")),
        "depth": ("fake", "--max-depth", "0"),
        "request": ("fake", "--request-id", "../invalid"),
        "after": ("fake", "--after", ""),
    }
    result = owner.dg("delegate", *invalid[case], input="@say no")
    assert result.code != 0, result
    assert world.store.tasks().tasks == ()
    assert list(world.store.tasks_dir.iterdir()) == []


def test_json_digest_preserves_requested_values(world: World) -> None:
    owner = world.orchestrator()
    schema = world.root / "output.json"
    schema.write_text('{"type":"object"}')
    task_id = owner.dg(
        "delegate",
        "fake",
        "--group",
        "values",
        "--output-schema",
        str(schema),
        input='@json {"score": 7, "status": "reviewed"}',
    ).json["task_id"]
    world.settled(task_id)
    result = owner.dg("ls", "--group", "values", "--fields", "score,status")
    [row] = result.json["tasks"]
    assert row["status"] == "completed"
    assert row["fields"] == {"score": 7, "status": "reviewed"}


def test_relative_state_directory_exports_usable_scratch(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import time

    from test_failure_paths import in_process

    from delegate.supervisor import supervise

    monkeypatch.chdir(world.root)
    world.env["DG_STATE_DIR"] = "state"
    world.configure("idle_close_s = 0")
    store, deps, task = in_process(world, '@shell printf usable > "$DG_SCRATCH/note"', time.time)
    asyncio.run(supervise(task.thread_id, deps))
    assert (store.scratch(task.id) / "note").read_text() == "usable"


def test_multi_target_refuses_the_whole_batch_over_max_running(world: World) -> None:
    world.configure("max_running = 1")
    owner = world.orchestrator()
    result = owner.dg("delegate", "fake", "rigid", input="@gate")
    assert result.code != 0
    assert world.store.tasks().tasks == ()
    assert list(world.store.tasks_dir.iterdir()) == []
    assert list(world.store.threads_dir.iterdir()) == []


def test_gc_scratch_refuses_older_than(world: World) -> None:
    owner = world.orchestrator()
    task_id = owner.delegate("@say done")
    world.settled(task_id)
    note = world.store.scratch(task_id) / "note"
    note.write_text("keep")
    result = owner.dg("gc", "--scratch", "--older-than", "7d")
    assert result.code != 0
    assert result.json["error"]["kind"] == "bad_arguments"
    assert note.read_text() == "keep"


@pytest.mark.slow
def test_gc_prunes_group_members_and_empty_groups(world: World) -> None:
    from delegate.store import is_running

    owner = world.orchestrator()
    empty = owner.delegate("@say done", "--group", "empty")
    removed = owner.delegate("@say done", "--group", "mixed")
    active = owner.delegate("@gate", "--group", "mixed")
    for task_id in (empty, removed):
        world.settled(task_id)
        owner.dg("close", task_id)
        world.until(lambda task_id=task_id: not is_running(world.task(task_id).supervisor))
    group_owner = world.store.thread(world.task(active).thread_id).owner
    path = world.store.group_path(group_owner, "empty")
    assert path.exists()
    assert owner.dg("gc", "--older-than", "0s").code == 0
    assert not path.exists()
    assert world.store.group(group_owner, "mixed").members == (active,)
    assert world.task(active).status == "running"


def test_gc_refuses_an_explicitly_empty_age(world: World) -> None:
    result = world.orchestrator().dg("gc", "--older-than", "")
    assert result.code != 0
    assert result.json["error"]["kind"] == "bad_arguments"


@pytest.mark.slow
def test_wait_fields_prints_the_selected_fields_instead_of_the_result(world: World) -> None:
    owner = world.orchestrator()
    schema = world.root / "schema.json"
    schema.write_text('{"type":"object"}')
    brief = '@json {"score": 7, "report": "LONG_REPORT_TEXT"}'
    texts, jsons = (
        owner.dg(
            "delegate", "fake", "--title", "t", "--output-schema", str(schema), input=brief
        ).json["task_id"]
        for _ in range(2)
    )
    waited = owner.dg("wait", texts, "--fields", "score,missing", json_output=False)
    assert waited.code == 0, waited
    assert "score=7 missing=null" in waited.stdout
    assert f"dg status {texts}" in waited.stdout
    assert "LONG_REPORT_TEXT" not in waited.stdout
    enveloped = owner.dg("wait", jsons, "--fields", "score")
    assert enveloped.json["tasks"][0]["fields"] == {"score": 7}
    assert "LONG_REPORT_TEXT" not in enveloped.stdout
    assert "LONG_REPORT_TEXT" in owner.dg("status", texts, json_output=False).stdout
