import string
from dataclasses import replace
from pathlib import Path
from typing import get_args

import pytest

from delegate.config import ConfigIssue
from delegate.machine import new_task
from delegate.model import Task
from delegate.prompts import render as render_module
from delegate.prompts.keys import COMMANDS, FIELDS, Command, PromptKey, template_fields
from delegate.prompts.render import (
    PROMPTS,
    ErrorText,
    TemplateError,
    render,
    render_delivery,
    render_error,
    render_help,
    render_issue,
    render_results,
)
from delegate.types import (
    CONFIG_ISSUE_KINDS,
    ERROR_FIELDS,
    ConfigIssueKind,
    ErrorKind,
    Refusal,
    TaskId,
    ThreadId,
)

OVERRIDE_FOLDERS = sorted(
    path.name
    for path in PROMPTS.iterdir()
    if path.is_dir() and path.name not in ("base", "__pycache__")
)
AUDIENCES = (None, *OVERRIDE_FOLDERS)
TEMPLATES = template_fields()


def placeholders(text: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(text) if name is not None}


def test_each_declared_template_has_exactly_one_base_definition() -> None:
    on_disk = {
        path.relative_to(PROMPTS / "base").with_suffix("").as_posix()
        for path in (PROMPTS / "base").rglob("*.md")
    }
    catalog = render_module.catalog().keys()
    assert on_disk.isdisjoint(catalog)
    assert on_disk | catalog == set(TEMPLATES)


def test_every_error_kind_and_prompt_key_has_declared_fields() -> None:
    assert set(ERROR_FIELDS) == set(get_args(ErrorKind))
    assert set(FIELDS) == set(PromptKey)


@pytest.mark.parametrize("name", sorted(TEMPLATES))
@pytest.mark.parametrize("audience", AUDIENCES)
def test_every_template_renders_for_every_harness(name: str, audience: str | None) -> None:
    used = placeholders(render_module.find(name, audience, None))
    assert used <= TEMPLATES[name]
    samples = {field: f"<{field}>" for field in TEMPLATES[name]}
    text = render_module.fill(name, samples, audience_harness=audience, prompts_dir=None)
    assert all(samples[field] in text for field in used)
    assert text.strip()


@pytest.mark.parametrize("kind", get_args(ErrorKind))
def test_a_refusal_accepts_exactly_its_kinds_fields(kind: ErrorKind) -> None:
    fields = {name: name for name in ERROR_FIELDS[kind]}
    assert Refusal(kind=kind, fields=fields).fields == fields
    with pytest.raises(ValueError):
        Refusal(kind=kind, fields={**fields, "extra": "x"})


def test_a_refusal_renders_into_a_message_and_a_next_command() -> None:
    refusal = Refusal(kind="unknown_target", fields={"target": "astra2", "targets": "astra"})
    assert render_error(refusal, audience_harness=None, prompts_dir=None) == ErrorText(
        message="No target named astra2. Use one of: astra.", next="dg capabilities --json"
    )


@pytest.mark.parametrize("kind", CONFIG_ISSUE_KINDS)
def test_a_config_issue_names_its_place(kind: ConfigIssueKind) -> None:
    issue = ConfigIssue(kind=kind, where="routes.example.headers", detail="EXAMPLE_TEAM_ID")
    assert "routes.example.headers" in render_issue(issue, audience_harness=None, prompts_dir=None)


@pytest.mark.parametrize("command", COMMANDS)
def test_every_command_has_a_one_paragraph_description(command: Command) -> None:
    text = render_help(command, audience_harness=None, prompts_dir=None)
    assert text.endswith(".")


FIELD_MISMATCHES = {
    "missing field": {},
    "extra field": {"schema": "{}", "user": "u"},
}


@pytest.mark.parametrize("fields", FIELD_MISMATCHES.values(), ids=FIELD_MISMATCHES.keys())
def test_render_refuses_fields_that_differ_from_the_declared_ones(fields: dict[str, str]) -> None:
    with pytest.raises(TemplateError):
        render(PromptKey.OUTPUT_SCHEMA, audience_harness=None, prompts_dir=None, **fields)


def write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


OVERRIDES = {
    "personal harness override wins": (
        ["mine/claude", "mine/base", "package/claude", "package/base"],
        "mine/claude",
    ),
    "personal base beats the package's harness override": (
        ["mine/base", "package/claude", "package/base"],
        "mine/base",
    ),
    "package harness override beats package base": (
        ["package/claude", "package/base"],
        "package/claude",
    ),
    "package base is the fallback": (["package/base"], "package/base"),
    "another harness's override is ignored": (["mine/codex", "package/base"], "package/base"),
}


@pytest.mark.parametrize(("present", "winner"), OVERRIDES.values(), ids=OVERRIDES.keys())
def test_overrides_win_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, present: list[str], winner: str
) -> None:
    for folder in present:
        write(tmp_path, f"{folder}/output_schema.md", f"{folder} {{schema}}\n")
    monkeypatch.setattr(render_module, "PROMPTS", tmp_path / "package")
    text = render(
        PromptKey.OUTPUT_SCHEMA,
        audience_harness="claude",
        prompts_dir=tmp_path / "mine",
        schema="{}",
    )
    assert text == f"{winner} {{}}"


def finished(task_id: str, result: str | None) -> Task:
    task = new_task(task_id=TaskId(task_id), thread_id=ThreadId("b7e2"), title="t", created=1.0)
    return replace(task, status="completed", result=result, finished_at=task.created)


def whole(task_id: str, result: str) -> str:
    return f"{task_id} [completed] t\n{result}"


def pointer(task_id: str) -> str:
    return f"{task_id} [completed] t (use dg status {task_id})"


LABEL_BYTES = len(whole("a000", "").encode())
BUDGETS = {
    "both fit": (2 * LABEL_BYTES + 10, ["x" * 5, "y" * 5], [True, True]),
    "the budget is shared, so the second becomes a pointer": (
        2 * LABEL_BYTES + 9,
        ["x" * 5, "y" * 5],
        [True, False],
    ),
    "an exact fit is delivered whole": (LABEL_BYTES + 5, ["x" * 5], [True]),
    "bytes are counted in UTF-8": (LABEL_BYTES + 5, ["é" * 3], [False]),
    "a later small result still fits after a large one": (
        LABEL_BYTES + 5,
        ["x" * 100, "y" * 5],
        [False, True],
    ),
    "the largest result spills first so smaller ones stay inline": (
        2 * LABEL_BYTES + 20,
        ["x" * 20, "y" * 10, "z" * 10],
        [False, True, True],
    ),
    "no result is a pointer": (10_000, [None], [False]),
}


@pytest.mark.parametrize(("budget", "results", "inline"), BUDGETS.values(), ids=BUDGETS.keys())
def test_results_are_whole_until_the_shared_budget_runs_out(
    budget: int, results: list[str | None], inline: list[bool]
) -> None:
    tasks = [finished(f"a00{i}", result) for i, result in enumerate(results)]
    expected = [
        whole(task.id, task.result) if keep and task.result is not None else pointer(task.id)
        for task, keep in zip(tasks, inline, strict=True)
    ]
    text = render_results(tasks, budget_bytes=budget, audience_harness=None, prompts_dir=None)
    assert text == "\n\n".join(expected)


def test_result_wall_uses_now_for_a_lost_task(monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    monkeypatch.setattr(time, "time", lambda: 61.0)
    task = replace(
        finished("a41c", None), status="failed", failure="supervisor_lost", finished_at=None
    )
    text = render_results(
        [task], budget_bytes=1000, audience_harness=None, prompts_dir=None, verbose=True
    )
    assert "wall=60.0s" in text


def test_a_reducer_delivery_names_the_inputs_that_failed() -> None:
    task = replace(finished("d215", "percentile result"), unsuccessful_inputs=("c6b4", "9e01"))
    text = render_results([task], budget_bytes=1000, audience_harness=None, prompts_dir=None)
    assert "[completed (ran with unsuccessful inputs: c6b4, 9e01)]" in text
    plain = render_results(
        [finished("d216", "ok")], budget_bytes=1000, audience_harness=None, prompts_dir=None
    )
    assert "[completed]" in plain


def test_status_never_points_at_itself_for_a_task_with_no_result() -> None:
    task = replace(finished("9cf6", None), status="failed", failure="protocol")
    text = render_results(
        [task], budget_bytes=1000, audience_harness=None, prompts_dir=None, refer=False
    )
    assert "[failed]" in text and "dg status" not in text
    pointed = render_results([task], budget_bytes=1000, audience_harness=None, prompts_dir=None)
    assert "(use dg status 9cf6)" in pointed


def test_a_settled_task_without_a_final_message_says_so_with_its_last_activity() -> None:
    task = finished("a41c", None)
    text = render_results(
        [task],
        budget_bytes=1000,
        audience_harness=None,
        prompts_dir=None,
        empty={"a41c": "search: scanning (4m ago)"},
    )
    assert text == (
        "a41c [completed] t (no final message; last activity: search: scanning (4m ago); "
        "dg status a41c --messages=-3:)"
    )
    bare = render_results([task], budget_bytes=1000, audience_harness=None, prompts_dir=None)
    assert "no final message" not in bare


def test_an_empty_result_without_recorded_activity_names_none() -> None:
    task = finished("a41c", None)
    text = render_results(
        [task],
        budget_bytes=1000,
        audience_harness=None,
        prompts_dir=None,
        empty={"a41c": "none recorded"},
    )
    assert "last activity: none recorded;" in text


def test_an_empty_result_waited_with_fields_keeps_the_pointer() -> None:
    task = finished("a41c", None)
    text = render_results(
        [task],
        budget_bytes=1000,
        audience_harness=None,
        prompts_dir=None,
        fields=("verdict",),
        empty={"a41c": "none recorded"},
    )
    assert "no final message" not in text
    assert "(use dg status a41c)" in text


def stalled(task_id: str) -> Task:
    task = new_task(task_id=TaskId(task_id), thread_id=ThreadId("b7e2"), title="t", created=1.0)
    return replace(task, status="running", stall_at=40.0, last_event_at=1.0)


def test_a_stall_notice_names_the_delegated_tasks_the_worker_waits_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    monkeypatch.setattr(time, "time", lambda: 61.0)
    task = stalled("9ab5")
    child = replace(stalled("c31d"), stall_at=None, last_event_at=57.0)
    text = render_delivery(
        [task],
        budget_bytes=1000,
        audience_harness=None,
        prompts_dir=None,
        waiting=lambda blocked: (child,) if blocked is task else (),
    )
    assert "has been silent 1m, waiting on c31d, active 4s ago." in text
    assert "The worker is still running." in text


def test_a_stalled_task_without_delegated_work_keeps_the_plain_notice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    monkeypatch.setattr(time, "time", lambda: 61.0)
    text = render_delivery(
        [stalled("9ab5")],
        budget_bytes=1000,
        audience_harness=None,
        prompts_dir=None,
        waiting=lambda task: (),
    )
    assert text == "Task 9ab5 has been silent 1m. The worker is still running."


def test_tool_errors_map_to_actionable_tools_and_adopt_required_states_fact() -> None:
    from delegate.prompts.render import render_tool_error

    cases = [
        (Refusal(kind="no_running_turn", fields={"task_id": "t1"}), "next: send"),
        (
            Refusal(
                kind="send_blocked",
                fields={"thread_id": "th1", "task_id": "t1", "request_id": "r1"},
            ),
            "next: status",
        ),
        (
            Refusal(kind="request_required", fields={"task_id": "t1", "request_ids": "r1, r2"}),
            "next: status",
        ),
    ]
    for refusal, expected_next in cases:
        rendered = render_tool_error(refusal, audience_harness=None, prompts_dir=None)
        assert rendered.endswith(expected_next), (refusal.kind, rendered)
    adopt = render_tool_error(
        Refusal(kind="adopt_required", fields={"task_id": "t1"}),
        audience_harness=None,
        prompts_dir=None,
    )
    assert adopt == "adopt_required: Task t1 belongs to another orchestrator.\nnext: send"
