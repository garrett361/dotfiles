import re
import shlex
from pathlib import Path

import pytest

from delegate.cli import BadArguments, build_parser, main

SKILL = Path(__file__).resolve().parents[1] / "skills" / "delegate"
MAX_WORDS = 500
HARNESSES = ("claude", "codex", "agy", "prime-agent")
GUIDE = SKILL.parents[1] / "delegate" / "prompts" / "help" / "guide.md"
DOCUMENTS = [GUIDE, SKILL / "SKILL.md", *(SKILL / harness / "NOTES.md" for harness in HARNESSES)]
INLINE = re.compile(r"`dg ([^`\n]+)`")


def frontmatter(path: Path) -> dict[str, str]:
    lines = path.read_text().splitlines()
    assert lines[0] == "---"
    end = lines.index("---", 1)
    return dict(line.split(": ", 1) for line in lines[1:end])


def invocations(path: Path) -> list[list[str]]:
    """Every `dg ...` in a document's code spans and fenced blocks, as argv after dg."""
    text = path.read_text()
    found = INLINE.findall(text)
    fenced = False
    for line in text.splitlines():
        if line.startswith("```"):
            fenced = not fenced
        elif fenced and line.lstrip().startswith("dg "):
            found.append(line.lstrip()[3:])
    return [shlex.split(command) for command in found]


def test_the_skill_names_itself_and_says_when_to_use_it() -> None:
    fields = frontmatter(SKILL / "SKILL.md")
    assert fields["name"] == "delegate"
    assert fields["description"].startswith("Hand part of a task")


def test_the_skill_stays_short() -> None:
    assert len((SKILL / "SKILL.md").read_text().split()) <= MAX_WORDS


def test_installed_skill_opens_the_full_guide(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("DG_FAKE", raising=False)
    assert main(["skills", "--install"]) == 0
    capsys.readouterr()
    (command,) = invocations(tmp_path / ".agents/skills/delegate/SKILL.md")
    with pytest.raises(SystemExit) as exit_info:
        main(command)
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.startswith(GUIDE.read_text().strip())


@pytest.mark.parametrize(
    "path",
    DOCUMENTS,
    ids=lambda path: path.name if path == GUIDE else path.relative_to(SKILL).as_posix(),
)
def test_every_documented_command_parses(path: Path) -> None:
    parser = build_parser()
    for argv in invocations(path):
        if len(argv) == 1 and argv[0] not in ("capabilities", "ls", "--help"):
            continue
        try:
            parser.parse_args(argv)
        except SystemExit as error:
            assert argv == ["--help", "--verbose"] and error.code == 0
        except BadArguments as error:
            pytest.fail(f"{path.name}: dg {shlex.join(argv)}: {error.detail}")


def test_the_skill_documents_the_commands_an_orchestrator_needs() -> None:
    used = {argv[0] for argv in invocations(GUIDE)}
    assert {"capabilities", "models", "delegate", "send", "answer", "status"} <= used


def test_the_guide_covers_count_and_effort_mapping() -> None:
    text = GUIDE.read_text()
    commands = invocations(GUIDE)
    assert any(argv[0] == "delegate" and "--effort" in argv for argv in commands)
    assert "closest" in text and "accepted" in text


def test_the_guide_defers_commit_attribution_to_the_repository() -> None:
    text = GUIDE.read_text()
    assert "follow the repository's attribution rules" in text
    assert "DG_TARGET and DG_HARNESS" in text
    assert "Co-Authored-By" not in text
    assert "DG_MODEL and DG_HARNESS for model attribution" not in text
