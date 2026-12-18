import string
from pathlib import Path
from typing import get_args

import pytest

from delegate.config import ConfigIssue
from delegate.prompts import render as render_module
from delegate.prompts.keys import COMMANDS, FIELDS, Command, PromptKey, template_fields
from delegate.prompts.render import (
    PROMPTS,
    ErrorText,
    TemplateError,
    render,
    render_error,
    render_help,
    render_issue,
)
from delegate.types import (
    CONFIG_ISSUE_KINDS,
    ERROR_FIELDS,
    ConfigIssueKind,
    ErrorKind,
    Refusal,
)

OVERRIDE_FOLDERS = {
    path.name
    for path in PROMPTS.iterdir()
    if path.is_dir() and path.name not in ("base", "__pycache__")
}
AUDIENCES = (None, *sorted(OVERRIDE_FOLDERS | {"prime-agent"}))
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
    used = placeholders(render_module.find(name, audience))
    samples = {field: f"<{field}>" for field in TEMPLATES[name]}
    text = render_module.fill(name, samples, audience_harness=audience)
    if "task_id" in samples:
        samples["worker_id"] = samples["task_id"]
    assert used <= samples.keys()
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
    assert render_error(refusal, audience_harness=None) == ErrorText(
        message="No target named astra2. Use one of: astra.", next="dg capabilities"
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
    "missing field": {},
    "extra field": {"schema": "{}", "user": "u"},
}


@pytest.mark.parametrize("fields", FIELD_MISMATCHES.values(), ids=FIELD_MISMATCHES.keys())
def test_render_refuses_fields_that_differ_from_the_declared_ones(fields: dict[str, str]) -> None:
    with pytest.raises(TemplateError):
        render(PromptKey.OUTPUT_SCHEMA, audience_harness=None, **fields)


def write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


OVERRIDES = {
    "package harness override beats package base": (
        ["package/claude", "package/base"],
        "package/claude",
    ),
    "package base is the fallback": (["package/base"], "package/base"),
    "another harness's override is ignored": (["package/codex", "package/base"], "package/base"),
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
        schema="{}",
    )
    assert text == f"{winner} {{}}"
