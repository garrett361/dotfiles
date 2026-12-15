import string
from pathlib import Path

import pytest

from delegate.config import ConfigIssue
from delegate.prompts import render as render_module
from delegate.prompts.keys import (
    COMMANDS,
    ERROR_FIELDS,
    FIELDS,
    Command,
    PromptKey,
    template_fields,
)
from delegate.prompts.render import (
    PROMPTS,
    ErrorText,
    Finished,
    TemplateError,
    render,
    render_error,
    render_help,
    render_issue,
    render_results,
)
from delegate.types import CONFIG_ISSUE_KINDS, ERROR_KINDS, ConfigIssueKind, Refusal

AUDIENCES = (None, "claude", "codex", "agy", "prime-agent")
TEMPLATES = template_fields()


def placeholders(text: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(text) if name is not None}


def test_every_base_template_file_is_declared_and_every_declared_template_has_one() -> None:
    on_disk = {
        path.relative_to(PROMPTS / "base").with_suffix("").as_posix()
        for path in (PROMPTS / "base").rglob("*.md")
    }
    assert on_disk == set(TEMPLATES)


def test_every_error_kind_and_prompt_key_has_declared_fields() -> None:
    assert set(ERROR_FIELDS) == set(ERROR_KINDS)
    assert set(FIELDS) == set(PromptKey)


@pytest.mark.parametrize("name", sorted(TEMPLATES))
@pytest.mark.parametrize("audience", AUDIENCES)
def test_every_template_renders_for_every_harness(name: str, audience: str | None) -> None:
    path = render_module.find(name, audience, None)
    used = placeholders(path.read_text())
    assert used <= TEMPLATES[name]
    samples = {field: f"<{field}>" for field in TEMPLATES[name]}
    text = render_module.fill(name, samples, audience_harness=audience, prompts_dir=None)
    assert all(samples[field] in text for field in used)
    assert text.strip()


def test_the_brief_arrives_with_one_line_naming_its_sender() -> None:
    text = render(
        PromptKey.SENT_BY,
        audience_harness="codex",
        harness="claude",
        session="019b",
        brief="Review {this} diff.",
    )
    assert text == (
        '[dg: the agent in claude session "019b" sent this message, not the user.]'
        "\n\nReview {this} diff."
    )


def test_a_refusal_renders_into_a_message_and_a_next_command() -> None:
    refusal = Refusal(kind="unknown_target", fields={"target": "astra2"})
    assert render_error(refusal, audience_harness=None) == ErrorText(
        message="No target named astra2.", next="dg capabilities --json"
    )


@pytest.mark.parametrize("kind", CONFIG_ISSUE_KINDS)
def test_a_config_issue_names_its_place(kind: ConfigIssueKind) -> None:
    issue = ConfigIssue(kind=kind, where="routes.example.headers", detail="EXAMPLE_TEAM_ID")
    assert "routes.example.headers" in render_issue(issue, audience_harness=None)


@pytest.mark.parametrize("command", COMMANDS)
def test_every_command_has_a_one_paragraph_description(command: Command) -> None:
    text = render_help(command, audience_harness=None)
    assert text.endswith(".")


FIELD_MISMATCHES = {
    "missing field": {"harness": "claude", "session": "s"},
    "extra field": {"harness": "claude", "session": "s", "brief": "b", "user": "u"},
}


@pytest.mark.parametrize("fields", FIELD_MISMATCHES.values(), ids=FIELD_MISMATCHES.keys())
def test_render_refuses_fields_that_differ_from_the_declared_ones(fields: dict[str, str]) -> None:
    with pytest.raises(TemplateError):
        render(PromptKey.SENT_BY, audience_harness=None, **fields)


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
        write(tmp_path, f"{folder}/wake_advice.md", f"{folder} {{wait_command}}\n")
    monkeypatch.setattr(render_module, "PROMPTS", tmp_path / "package")
    text = render(
        PromptKey.WAKE_ADVICE,
        audience_harness="claude",
        prompts_dir=tmp_path / "mine",
        wait_command="dg wait a41c",
    )
    assert text == f"{winner} dg wait a41c"


def finished(task_id: str, result: str | None) -> Finished:
    return Finished(task_id=task_id, title="t", thread_id="b7e2", status="completed", result=result)


def whole(task_id: str, result: str) -> str:
    return f"Delegated task {task_id} (t) in child thread b7e2 [completed]:\n{result}"


def pointer(task_id: str) -> str:
    return (
        f"Delegated task {task_id} (t) in child thread b7e2 [completed]. "
        f"Use dg status {task_id} to read the result."
    )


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
    "no result is a pointer": (10_000, [None], [False]),
}


@pytest.mark.parametrize(("budget", "results", "inline"), BUDGETS.values(), ids=BUDGETS.keys())
def test_results_are_whole_until_the_shared_budget_runs_out(
    budget: int, results: list[str | None], inline: list[bool]
) -> None:
    tasks = [finished(f"a00{i}", result) for i, result in enumerate(results)]
    expected = [
        whole(task.task_id, task.result)
        if keep and task.result is not None
        else pointer(task.task_id)
        for task, keep in zip(tasks, inline, strict=True)
    ]
    text = render_results(tasks, budget_bytes=budget, audience_harness=None)
    assert text == "\n\n".join(expected)
