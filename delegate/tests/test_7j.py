from pathlib import Path

from test_codex_replay import SCENARIOS, spec

from delegate.harnesses.agy import AgyWorker
from delegate.harnesses.codex import thread_config


def test_scratch_is_a_workspace_root(tmp_path: Path) -> None:
    scratch = tmp_path / "group" / "task"
    scratch.mkdir(parents=True)
    session = spec(SCENARIOS["start"], tmp_path / "work", {"DG_SCRATCH": str(scratch)})
    roots = thread_config(session).get("sandbox_workspace_write.writable_roots", [])
    assert str(scratch) in roots
    assert str(scratch.parent) in roots


def test_agy_adds_scratch_workspace(tmp_path: Path) -> None:
    scratch = tmp_path / "group" / "task"
    scratch.mkdir(parents=True)
    session = spec(SCENARIOS["start"], tmp_path / "work", {"DG_SCRATCH": str(scratch)})
    argv = AgyWorker().argv(session)
    assert [argv[i + 1] for i, arg in enumerate(argv) if arg == "--add-dir"] == [
        str(scratch),
        str(scratch.parent),
    ]
