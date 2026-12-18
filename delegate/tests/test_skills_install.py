import json
from pathlib import Path

import pytest

from delegate.cli import main


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("DG_FAKE", raising=False)
    return tmp_path


def test_preview_writes_nothing(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["skills"]) == 0
    output = capsys.readouterr().out
    assert str(home / ".agents/skills/delegate") in output
    assert str(home / ".claude/skills/delegate") in output
    assert list(home.iterdir()) == []


def test_install_merges_hooks_and_is_idempotent(home: Path) -> None:
    settings = home / "settings.json"
    existing = {"permissions": {"allow": ["Read"]}, "hooks": {"Stop": [{"hooks": []}]}}
    settings.write_text(json.dumps(existing))
    args = ["skills", "--install", "--claude-settings", str(settings)]
    assert main(args) == 0
    first = settings.read_bytes()
    merged = json.loads(first)
    assert merged["permissions"] == existing["permissions"]
    assert merged["hooks"]["Stop"] == existing["hooks"]["Stop"]
    assert merged["hooks"]["PreToolUse"] == [
        {"matcher": "*", "hooks": [{"type": "command", "command": "dg hook claude pre-tool-use"}]}
    ]
    for folder in (".agents", ".claude"):
        link = home / folder / "skills/delegate"
        assert link.is_symlink() and (link / "SKILL.md").is_file()
    assert main(args) == 0
    assert settings.read_bytes() == first


def test_override_and_repair_owned_dangling_link(home: Path) -> None:
    folder = home / "custom"
    args = [
        "skills",
        "--install",
        "--dir",
        str(folder),
        "--claude-settings",
        str(home / "settings.json"),
    ]
    assert main(args) == 0
    assert not (home / ".agents").exists()
    link = folder / "delegate"
    receipt = folder / ".delegate-install.json"
    state = json.loads(receipt.read_text())
    missing = home / "moved/skills/delegate"
    state["target"] = str(missing)
    receipt.write_text(json.dumps(state))
    link.unlink()
    link.symlink_to(missing)
    assert main(args) == 0
    assert (link / "SKILL.md").is_file()


@pytest.mark.parametrize("kind", ["directory", "file", "symlink"])
def test_foreign_destination_refuses_before_other_writes(home: Path, kind: str) -> None:
    link = home / ".agents/skills/delegate"
    link.parent.mkdir(parents=True)
    if kind == "directory":
        link.mkdir()
    elif kind == "file":
        link.write_text("foreign")
    else:
        link.symlink_to(home / "missing")
    assert main(["skills", "--install"]) == 2
    assert not (home / ".claude").exists()
    assert link.is_symlink() or link.exists()


@pytest.mark.parametrize("text", ["{", "[]", '{"hooks": []}'])
def test_bad_settings_refuses_before_links(home: Path, text: str) -> None:
    settings = home / "settings.json"
    settings.write_text(text)
    assert main(["skills", "--install", "--claude-settings", str(settings)]) != 0
    assert settings.read_text() == text
    assert not (home / ".agents").exists()
    assert not (home / ".claude").exists()


def test_foreign_receipt_is_preserved(home: Path) -> None:
    folder = home / "custom"
    folder.mkdir()
    receipt = folder / ".delegate-install.json"
    receipt.write_text("null")
    assert main(["skills", "--install", "--dir", str(folder)]) != 0
    assert receipt.read_text() == "null"
    assert not (folder / "delegate").exists()


def test_receipt_write_failure_is_repairable(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from delegate import skills

    original = skills.write_atomic

    def fail(path: Path, text: str) -> None:
        raise OSError("disk")

    monkeypatch.setattr(skills, "write_atomic", fail)
    assert main(["skills", "--install"]) == 5
    assert not (home / ".agents/skills/.delegate-install.json").exists()
    monkeypatch.setattr(skills, "write_atomic", original)
    assert main(["skills", "--install"]) == 0
    folder = home / ".agents/skills"
    assert (folder / "delegate/SKILL.md").is_file()
    assert json.loads((folder / ".delegate-install.json").read_text())["target"] == str(
        (folder / "delegate").resolve()
    )


def test_settings_failure_keeps_link_receipt(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from delegate import skills

    settings = home / "settings.json"
    original = skills.write_atomic

    def write(path: Path, text: str) -> None:
        if path == settings:
            raise PermissionError
        original(path, text)

    monkeypatch.setattr(skills, "write_atomic", write)
    args = ["skills", "--dir", str(home), "--claude-settings", str(settings)]
    assert main([*args, "--install", "--json"]) == 5
    output = capsys.readouterr()
    assert json.loads(output.err)["subject"] == str(settings)
    source = (home / "delegate").resolve()
    assert json.loads(output.out) == {
        "kind": "link",
        "action": "installed",
        "path": str(home / "delegate"),
        "source": str(source),
    }
    assert main(args) == 0
    assert capsys.readouterr().out == (
        f"link\tpreview\t{home}/delegate\t{source}\nsettings\tpreview\t{settings}\t\\N\n"
    )
