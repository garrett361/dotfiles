import json
from pathlib import Path

from conftest import World

from delegate.control import build_id, stale
from delegate.store import proc_adapter


def test_stale_on_protocol_build_or_unknown() -> None:
    assert not stale(same_protocol=True, recorded="e3b0c44298fc", own="e3b0c44298fc")
    assert stale(same_protocol=True, recorded="e3b0c44298fc", own="af2b86b93e27")
    assert stale(same_protocol=True, recorded=None, own="af2b86b93e27")
    assert stale(same_protocol=False, recorded="af2b86b93e27", own="af2b86b93e27")


def test_a_supervisor_started_before_build_ids_counts_as_stale() -> None:
    record = json.dumps({"pid": 7, "start_key": "boot:7", "host": "login1", "started": 2.5})
    proc = proc_adapter().validate_json(record)
    assert stale(same_protocol=True, recorded=proc.build_id, own=build_id())


def test_build_id_tracks_source_and_template_files(tmp_path: Path) -> None:
    package = tmp_path / "delegate"
    (package / "prompts").mkdir(parents=True)
    (package / "control.py").write_text("CONTROL_VERSION = 2\n")
    (package / "prompts" / "result.md").write_text("done\n")
    first = build_id(package)
    assert build_id(package) == first
    (package / "prompts" / "result.md").write_text("settled\n")
    templates = build_id(package)
    assert templates != first
    (package / "control.py").write_text("CONTROL_VERSION = 3\n")
    assert build_id(package) != templates


def test_build_id_ignores_bytecode_and_stray_files(tmp_path: Path) -> None:
    package = tmp_path / "delegate"
    package.mkdir()
    (package / "types.py").write_text("PROC = 1\n")
    first = build_id(package)
    (package / "__pycache__").mkdir()
    (package / "__pycache__" / "types.cpython-311.pyc").write_text("bytecode")
    (package / ".DS_Store").write_text("finder junk")
    assert build_id(package) == first


def test_a_new_supervisor_records_its_build_id(world: World) -> None:
    owner = world.orchestrator()
    task_id = owner.delegate("@say done")
    settled = world.settled(task_id)
    supervisor = settled.supervisor
    assert supervisor is not None
    assert supervisor.build_id == build_id()
